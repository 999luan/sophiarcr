"""Sophia: the reference architecture of the paper built from the rcr parts.

Primary layer (Logical, Affective, Intuition agents) -> profile-weighted
consensus -> pre-refinement gate -> metacognitive refinement loop.
"""

from __future__ import annotations

import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Sequence

from . import prompts
from .coherence import Semantics
from .gate import Action, GateConfig, GateDecision, decide
from .llm import LLM, Message, MeteredLLM
from .loop import LoopConfig, refine
from .semantics import SimilarityNLI
from .state import State, parse_state
from .trace import Trace


@dataclass
class Agent:
    name: str
    system: str
    affinity: dict[str, float] = field(default_factory=dict)


DEFAULT_AGENTS = [
    Agent("logical", prompts.LOGICAL, {"rigor": 1.0}),
    Agent("affective", prompts.AFFECTIVE, {"empathy": 1.0}),
    Agent("intuitive", prompts.INTUITIVE, {"curiosity": 1.0}),
]


@dataclass
class Profile:
    """Bounded trait profile theta in [0,1]^d (paper, Sec. 4.4, Prop. 1).

    theta_{t+1} = theta_t + eta (u_t - theta_t) + gamma (baseline - theta_t)
    """

    traits: dict[str, float] = field(default_factory=lambda: {"rigor": 0.5, "empathy": 0.5, "curiosity": 0.5})
    baseline: dict[str, float] | None = None
    eta: float = 0.1
    gamma: float = 0.02

    def __post_init__(self):
        if not (0 <= self.eta <= 1 and 0 <= self.gamma <= 1 and self.eta + self.gamma <= 1):
            raise ValueError("need eta, gamma in [0,1] and eta + gamma <= 1")
        for name, v in self.traits.items():
            if not 0 <= v <= 1:
                raise ValueError(f"trait {name}={v} outside [0,1]")
        if self.baseline is None:
            self.baseline = dict(self.traits)

    def update(self, evidence: dict[str, float]) -> None:
        """One step of the bounded update; traits without evidence only decay."""
        for k, theta in self.traits.items():
            u = min(1.0, max(0.0, evidence.get(k, theta)))
            self.traits[k] = theta + self.eta * (u - theta) + self.gamma * (self.baseline.get(k, theta) - theta)

    def weights(self, agents: Sequence[Agent], beta: float) -> list[float]:
        logits = [beta * sum(a * self.traits.get(k, 0.0) for k, a in ag.affinity.items()) for ag in agents]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        z = sum(exps)
        return [e / z for e in exps]


@dataclass
class Result:
    answer: str
    action: Action
    state: State | None
    gate: GateDecision
    trace: Trace

    def __str__(self) -> str:
        return self.answer


class Sophia:
    def __init__(
        self,
        llm: LLM,
        semantics: Semantics | None = None,
        *,
        agents: Sequence[Agent] | None = None,
        profile: Profile | None = None,
        gate: GateConfig | None = None,
        loop: LoopConfig | None = None,
        beta: float = 2.0,
        top_m: int = 2,
        temperature: float = 0.8,
        max_tokens: int = 800,
        parallel: bool = True,
    ):
        self.llm = llm
        self.semantics = semantics or Semantics.default()
        self.agents = list(agents or DEFAULT_AGENTS)
        self.profile = profile or Profile()
        self.gate = gate or GateConfig()
        self.loop = loop or LoopConfig(tau=self.gate.tau)
        self.beta, self.top_m = beta, top_m
        self.temperature, self.max_tokens, self.parallel = temperature, max_tokens, parallel
        if isinstance(self.semantics.nli, SimilarityNLI):
            warnings.warn(
                "Sophia is using the lexical fallback NLI: contradictions are not detected and "
                "gate decisions are rough. Install sophiarcr[nli] for meaningful coherence scores.",
                stacklevel=2,
            )

    # -- helpers --------------------------------------------------------------
    def _chat(self, llm: LLM, system: str, user: str, temperature: float) -> str:
        msgs = [Message("system", system), Message("user", user)]
        return llm.complete(msgs, temperature=temperature, max_tokens=self.max_tokens).text

    def _propose(self, llm: LLM, question: str, memory: Sequence[str]) -> list[State]:
        user = prompts.agent_user(question, memory)
        run = lambda ag: parse_state(self._chat(llm, ag.system, user, self.temperature))  # noqa: E731
        if self.parallel and len(self.agents) > 1:
            with ThreadPoolExecutor(max_workers=len(self.agents)) as pool:
                return list(pool.map(run, self.agents))
        return [run(ag) for ag in self.agents]

    # -- one cognitive cycle (Algorithm 1) --------------------------------------
    def ask(self, question: str, memory: Sequence[str] = ()) -> Result:
        memory = list(memory)
        llm = MeteredLLM(self.llm)
        t0 = time.perf_counter()
        trace = Trace(question=question, memory=memory, config=self._config())

        # primary layer + profile-weighted consensus
        states = self._propose(llm, question, memory)
        weights = self.profile.weights(self.agents, self.beta)
        ranked = []
        for ag, st, w in zip(self.agents, states, weights):
            q = self.semantics.coherence(st.text, memory) * (st.confidence if st.confidence is not None else 0.5)
            ranked.append((w * q, ag.name, st, w, q))
            trace.proposals.append(
                {"agent": ag.name, "answer": st.answer, "details": st.details,
                 "confidence": st.confidence, "weight": w, "quality": q, "score": w * q}
            )
        ranked.sort(key=lambda r: r[0], reverse=True)
        top = ranked[: max(1, self.top_m)]
        if len(top) == 1:
            p0 = top[0][2]
        else:
            fused = self._chat(
                llm, prompts.FUSE,
                prompts.fuse_user(question, [(n, s, st.to_prompt()) for s, n, st, _, _ in top], memory),
                0.3,
            )
            p0 = parse_state(fused)
        kappa0 = self.semantics.coherence(p0.text, memory)
        trace.initial_state = p0.text

        # gate
        decision = decide(self.semantics, [s.answer for s in states], kappa0, self.gate)
        trace.gate = decision.to_dict()
        trace.kappas = [kappa0]

        final: State | None
        if decision.action is Action.CLARIFY:
            seen, distinct = set(), []
            for label, st in zip(decision.clusters, states):
                if label not in seen:
                    seen.add(label)
                    distinct.append(st.answer)
            answer = self._chat(llm, prompts.CLARIFY, prompts.clarify_user(question, distinct), 0.3).strip()
            final = None
        elif decision.action is Action.ACCEPT:
            final, answer = p0, p0.text
        else:
            res = refine(llm, question, p0, kappa0, self.semantics, memory, self.loop)
            final, answer = res.best, res.best.text
            trace.steps = [asdict(s) for s in res.steps]
            trace.stop_reason = res.stop_reason
            trace.best_index = res.best_index
            trace.kappas = res.kappas

        trace.answer = answer
        trace.usage = llm.usage()
        trace.seconds = time.perf_counter() - t0
        return Result(answer, decision.action, final, decision, trace)

    def _config(self) -> dict:
        return {
            "agents": [a.name for a in self.agents],
            "profile": dict(self.profile.traits),
            "beta": self.beta,
            "top_m": self.top_m,
            "gate": asdict(self.gate),
            "loop": asdict(self.loop),
            "lambda": self.semantics.lam,
            "embedder": type(self.semantics.embedder).__name__,
            "nli": type(self.semantics.nli).__name__,
        }
