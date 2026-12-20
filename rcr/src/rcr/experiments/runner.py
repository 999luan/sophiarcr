"""Run Experiments 1 and 2 and write one JSONL record per item and phase.

To isolate recurrence from the agent society, a single agent answers and the
metacognitive loop (Reflect -> Synthesise) is applied to its answer:

* ``p0``      -- one answer with a verbal confidence (k = 0);
* ``samples`` -- extra answers at high temperature, for semantic entropy with
  1..N samples (the compute-matched single-pass baseline);
* ``intact``  -- K *forced* iterations (no early stopping, gate off), recording the
  state and its signals after every step, so k = 1..K are prefixes of one trajectory;
* ``lesion``  -- the same loop from the same ``p0`` for ``lesion_k`` steps, but the
  Synthesis agent receives the critique written for *another* item. The own
  Reflection call is still made (and discarded) so the cost matches.

Re-running with the same output file resumes: (id, phase) pairs already present are skipped.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from .. import prompts
from ..coherence import Semantics
from ..llm import LLM, LLMError, Message, MeteredLLM
from ..state import State, parse_state
from .data import Item, score

ANSWER_SYSTEM = "You answer questions accurately and concisely."
FORMAT = (
    "Reply in exactly this format:\n"
    "ANSWER: <the final answer only: a few words, a number, or yes/no>\n"
    "DETAILS: <brief reasoning, at most 150 words>\n"
    "CONFIDENCE: <probability between 0 and 1 that ANSWER is correct>"
)
_NO_ISSUES = re.compile(r"^\W*no[_ ]issues\b", re.I)


@dataclass
class ExpConfig:
    k_max: int = 4  # forced iterations in the intact trajectory
    lesion_k: int = 2  # iterations in the lesion condition
    n_samples: int = 8  # extra samples for semantic entropy (2 calls per iteration up to k=4)
    answer_temperature: float = 0.3
    sample_temperature: float = 1.0
    loop_temperature: float = 0.3
    max_tokens: int = 500
    model: str = ""


# -- one item ------------------------------------------------------------------------------
def _user(question: str) -> str:
    return f"Question: {question}\n\n{FORMAT}"


def _ask(llm: LLM, system: str, user: str, temperature: float, cfg: ExpConfig) -> str:
    return llm.complete([Message("system", system), Message("user", user)],
                        temperature=temperature, max_tokens=cfg.max_tokens).text


def _state_dict(s: State) -> dict:
    return {"answer": s.answer, "details": s.details, "confidence": s.confidence}


def _tokens(m: MeteredLLM) -> int:
    return m.input_tokens + m.output_tokens


def trajectory(
    llm: MeteredLLM,
    item: Item,
    p0: State,
    k_max: int,
    semantics: Semantics,
    cfg: ExpConfig,
    foreign_critique: Callable[[int], str] | None = None,
) -> list[dict]:
    """``k_max`` forced Reflect -> Synthesise steps; one record per step.

    ``calls`` and ``tokens`` in each step are cumulative and include whatever the
    meter already held (the cost of producing ``p0``).
    """
    states, deltas, steps = [p0], [], []
    for k in range(1, k_max + 1):
        cur = states[-1]
        own = _ask(llm, prompts.REFLECT, prompts.reflect_user(item.question, cur.to_prompt(), ()),
                   cfg.loop_temperature, cfg).strip()
        critique = foreign_critique(k) if foreign_critique else own
        no_issues = foreign_critique is None and bool(_NO_ISSUES.match(own))
        if no_issues:
            nxt = cur  # the critic is satisfied: the state is a fixed point of this step
        else:
            user = (f"Question: {item.question}\n\nCurrent answer:\n{cur.to_prompt()}\n\n"
                    f"Critique:\n{critique}\n\n{FORMAT}")
            nxt = parse_state(_ask(llm, prompts.SYNTHESISE, user, cfg.loop_temperature, cfg))
            if not nxt.answer:  # unparseable revision: keep the previous state
                nxt = State(cur.answer, cur.details, cur.confidence, nxt.raw)
        delta = semantics.distance(cur.text, nxt.text)
        rho = delta / deltas[-1] if deltas and deltas[-1] > 0 else None
        deltas.append(delta)
        states.append(nxt)
        steps.append({
            "k": k,
            **_state_dict(nxt),
            "correct": score(item, nxt.answer),
            "kappa": semantics.coherence(nxt.text),
            "delta": delta,
            "rho": rho,
            "drift": semantics.distance(p0.text, nxt.text),  # cumulative change from P0
            "no_issues": no_issues,
            "critique": own,
            "used_critique": critique if foreign_critique else None,
            "calls": llm.calls,
            "tokens": _tokens(llm),
        })
    return steps


def run_intact(llm: LLM, item: Item, semantics: Semantics, cfg: ExpConfig) -> dict:
    t0 = time.perf_counter()
    m = MeteredLLM(llm)  # P0 + loop (the cost of condition k)
    p0 = parse_state(_ask(m, ANSWER_SYSTEM, _user(item.question), cfg.answer_temperature, cfg))
    p0_calls, p0_tokens = m.calls, _tokens(m)
    ms = MeteredLLM(llm)  # extra samples (the cost of the semantic-entropy baseline)
    samples = [parse_state(_ask(ms, ANSWER_SYSTEM, _user(item.question), cfg.sample_temperature, cfg))
               for _ in range(cfg.n_samples)]
    answers = [p0.answer] + [s.answer for s in samples]
    se, agree = {}, {}
    for n in range(1, cfg.n_samples + 1):
        h, labels = semantics.semantic_entropy(answers[: n + 1])
        se[str(n)] = h
        agree[str(n)] = sum(lab == labels[0] for lab in labels[1:]) / n
    steps = trajectory(m, item, p0, cfg.k_max, semantics, cfg)
    return {
        "id": item.id, "phase": "intact", "kind": item.kind, "question": item.question,
        "gold": item.answers, "model": cfg.model,
        "p0": {**_state_dict(p0), "correct": score(item, p0.answer), "kappa": semantics.coherence(p0.text),
               "calls": p0_calls, "tokens": p0_tokens},
        "samples": [{"answer": s.answer, "confidence": s.confidence, "correct": score(item, s.answer)}
                    for s in samples],
        "sample_tokens": _tokens(ms),
        "se": se,  # normalised semantic entropy of P0 + n samples
        "agreement": agree,  # fraction of the n samples in P0's meaning cluster
        "steps": steps,
        "seconds": time.perf_counter() - t0,
        "created": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
    }


def run_lesion(llm: LLM, item: Item, intact: dict, donors: list[dict], semantics: Semantics, cfg: ExpConfig) -> dict:
    """Same P0 as the intact run, but every critique comes from another item."""
    p0 = State(intact["p0"]["answer"], intact["p0"]["details"], intact["p0"]["confidence"])
    m = MeteredLLM(llm)
    m.calls, m.input_tokens = intact["p0"]["calls"], intact["p0"]["tokens"]  # same starting cost
    used: list[str] = []

    def foreign(k: int) -> str:
        crit, donor_id = _donor_critique(donors, k)
        used.append(donor_id)
        return crit

    t0 = time.perf_counter()
    steps = trajectory(m, item, p0, cfg.lesion_k, semantics, cfg, foreign_critique=foreign)
    return {
        "id": item.id, "phase": "lesion", "kind": item.kind, "model": cfg.model,
        "donors": used, "steps": steps, "seconds": time.perf_counter() - t0,
        "created": datetime.now().isoformat(timespec="seconds"), "config": asdict(cfg),
    }


def _donor_critique(donors: list[dict], k: int) -> tuple[str, str]:
    """A substantive critique written for another item, preferably at the same step."""
    for d in donors:
        real = [s for s in d.get("steps", []) if not _NO_ISSUES.match(s.get("critique") or "")]
        same = [s for s in real if s["k"] == k]
        if same or real:
            return (same or real)[0]["critique"], d["id"]
    return "- The answer may be wrong; reconsider it.", ""


# -- whole runs ----------------------------------------------------------------------------
def read_records(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_experiment(
    llm: LLM,
    items: Sequence[Item],
    out: str | Path,
    semantics: Semantics,
    cfg: ExpConfig | None = None,
    *,
    phases: Sequence[str] = ("intact", "lesion"),
    workers: int = 1,
    log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Run the phases over ``items``, appending to ``out``; returns counts."""
    cfg = cfg or ExpConfig()
    log = log or (lambda s: print(s, file=sys.stderr))
    lock = threading.Lock()
    counts = {"intact": 0, "lesion": 0, "failed": 0, "skipped": 0}

    def write(rec: dict) -> None:
        with lock, open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def guarded(phase: str, item: Item, fn: Callable[[], dict]) -> None:
        try:
            write(fn())
            with lock:
                counts[phase] += 1
                n = counts[phase]
            log(f"[{phase}] {n} done ({item.id})")
        except LLMError as e:
            with lock:
                counts["failed"] += 1
            log(f"[{phase}] FAILED {item.id}: {e}")

    def run_phase(phase: str, todo: list) -> None:
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda t: guarded(phase, *t), todo))
        else:
            for t in todo:
                guarded(phase, *t)

    def done() -> tuple[set, dict]:
        recs = read_records(out)
        return {(r["id"], r["phase"]) for r in recs}, {r["id"]: r for r in recs if r["phase"] == "intact"}

    finished, _ = done()
    if "intact" in phases:
        todo = []
        for it in items:
            if (it.id, "intact") in finished:
                counts["skipped"] += 1
            else:
                todo.append((it, lambda it=it: run_intact(llm, it, semantics, cfg)))
        run_phase("intact", todo)

    if "lesion" in phases:
        finished, intact = done()
        order = [it for it in items if it.id in intact]
        todo = []
        for i, it in enumerate(order):
            if (it.id, "lesion") in finished:
                counts["skipped"] += 1
                continue
            donors = [intact[order[(i + j) % len(order)].id] for j in range(1, len(order))]
            todo.append((it, lambda it=it, donors=donors: run_lesion(llm, it, intact[it.id], donors, semantics, cfg)))
        run_phase("lesion", todo)
    return counts
