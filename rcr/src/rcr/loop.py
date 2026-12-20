"""Recursive refinement loop (paper, Algorithm 1, lines 6-12, and Sec. 4.5).

Each iteration: Reflect (monitor) -> Synthesise (control) -> measure
delta_k = d(P_k, P_{k+1}) and kappa_{k+1} = K(P_{k+1}, M). Stops when

* converged       -- delta_k < epsilon and kappa_{k+1} >= tau;
* no_contraction  -- rho_k = delta_k / delta_{k-1} >= 1 (oscillation or divergence);
* no_issues       -- the Reflection agent found nothing to fix;
* budget          -- k_max iterations were used.

Returns the visited state with the highest coherence (ties: the latest), so a
step that made things worse is rolled back.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Sequence

from . import prompts
from .coherence import Semantics
from .llm import LLM, Message
from .state import State, parse_state

_NO_ISSUES = re.compile(r"^\W*no[_ ]issues\b", re.I)


@dataclass
class LoopConfig:
    k_max: int = 3
    epsilon: float = 0.1
    tau: float = 0.75
    temperature: float = 0.3
    max_tokens: int = 800


@dataclass
class Step:
    k: int
    critique: str
    state: str | None = None
    delta: float | None = None
    kappa: float | None = None
    rho: float | None = None


@dataclass
class LoopResult:
    best: State
    best_index: int  # 0 = the initial state P0
    stop_reason: str
    steps: list[Step] = field(default_factory=list)
    kappas: list[float] = field(default_factory=list)


def _ask(llm: LLM, system: str, user: str, cfg: LoopConfig) -> str:
    msgs = [Message("system", system), Message("user", user)]
    return llm.complete(msgs, temperature=cfg.temperature, max_tokens=cfg.max_tokens).text


def refine(
    llm: LLM,
    question: str,
    p0: State,
    kappa0: float,
    semantics: Semantics,
    memory: Sequence[str] = (),
    cfg: LoopConfig | None = None,
) -> LoopResult:
    cfg = cfg or LoopConfig()
    states, kappas, deltas, steps = [p0], [kappa0], [], []
    stop = "budget"
    for k in range(cfg.k_max):
        current = states[-1]
        critique = _ask(llm, prompts.REFLECT, prompts.reflect_user(question, current.to_prompt(), memory), cfg).strip()
        if _NO_ISSUES.match(critique):
            steps.append(Step(k, critique))
            stop = "no_issues"
            break
        nxt = parse_state(
            _ask(llm, prompts.SYNTHESISE, prompts.synthesise_user(question, current.to_prompt(), critique, memory), cfg)
        )
        delta = semantics.distance(current.text, nxt.text)
        kappa = semantics.coherence(nxt.text, memory)
        rho = None
        if deltas:
            prev = deltas[-1]
            rho = delta / prev if prev > 0 else (math.inf if delta > 0 else None)
        states.append(nxt)
        kappas.append(kappa)
        deltas.append(delta)
        steps.append(Step(k, critique, nxt.text, delta, kappa, rho))
        if delta < cfg.epsilon and kappa >= cfg.tau:
            stop = "converged"
            break
        if rho is not None and rho >= 1:
            stop = "no_contraction"
            break
    best = max(range(len(states)), key=lambda i: (kappas[i], i))
    return LoopResult(states[best], best, stop, steps, kappas)
