"""Experiment U: a conscious agent regulated by an unconscious society (notes/desenho-inconsciente.md).

Architecture
------------
* **Conscious agent (C)** -- an ordinary LLM agent that answers with its working
  memory ``M`` (a short list of notes) and its strategy ``P`` (how to work).
* **Unconscious entities** -- one per kind of processing (by default ``logic``,
  ``knowledge``, ``interpretation``). Each entity is a pair:
  a *Detector* that reads C's process and reports whether it went wrong in its area
  (``ERROR``, ``SIGNAL`` 0..1, ``ISSUE``), and a *Decider* that, only when its
  Detector fires, proposes a change to the *process* (add/remove a memory item or
  change the strategy) -- never an answer.
* **Synthesis agent of the unconscious** -- the only writer: it merges the
  proposals and rewrites ``M`` and ``P``. C then works again from scratch.

The unconscious never edits the answer. Lines that state a candidate answer are
dropped by a gold-free runtime filter; a post-hoc audit against the gold answers
(never used at run time) flags interventions that leaked the answer anyway.

Conditions (same items, same C0 and the same intervention for B-D)
--------------------------------------------------------------------
* ``c0``       -- C's first attempt (k = 0).
* ``retry``    -- C works again with the original M and P (controls for a 2nd attempt).
* ``silent``   -- C works with the M and P written by the unconscious; it is not told.
* ``feeling``  -- as ``silent`` plus a content-free signal ("something may be off",
  intensity = the strongest Detector SIGNAL).
* ``explicit`` -- as ``silent`` plus the issues the entities found and the fact that
  memory and strategy were adjusted.
* ``lesion``   -- (phase ``u_lesion``) the intervention written for *another* item,
  applied silently whenever the item's own unconscious intervened.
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

from ..llm import LLM, LLMError, Message, MeteredLLM
from ..state import State, parse_state
from .data import Item, _numbers, normalise, score
from .metrics import auroc, bootstrap_ci, ece
from .runner import ANSWER_SYSTEM, FORMAT, read_records

ENTITIES: dict[str, str] = {
    "logic": "the reasoning: invalid or skipped steps, arithmetic slips, conclusions that do not "
             "follow, contradictions between the reasoning and the answer",
    "knowledge": "the use of knowledge: facts recalled wrongly or vaguely, unsupported claims, "
                 "confusing similar people, places, dates or terms",
    "interpretation": "the reading of the question: what exactly is asked, the expected type and "
                      "unit of the answer, scope, ambiguity, overlooked constraints",
}
CONDITIONS = ("retry", "silent", "feeling", "explicit")
ACTIONS = ("ADD_MEMORY", "REMOVE_MEMORY", "STRATEGY")
MAX_MEMORY = 5

_ANSWERISH = re.compile(
    r"\b(?:the\s+)?(?:correct|right|final|true|actual)?\s*answer\s+(?:is|should\s+be|must\s+be|=)"
    r"|^\s*ANSWER\s*:|\bthe\s+(?:solution|result)\s+is\b",
    re.I,
)


@dataclass
class UConfig:
    entities: tuple[str, ...] = ("logic", "knowledge", "interpretation")
    answer_temperature: float = 0.3  # C0 and every re-run of C
    u_temperature: float = 0.2  # detectors, deciders and the synthesis agent
    max_tokens: int = 500
    model: str = ""


# -- prompts ---------------------------------------------------------------------------------------
def detector_system(name: str) -> str:
    return (
        f"You are an unconscious monitor specialised in {name}: {ENTITIES[name]}. You silently watch "
        "another agent work on a question. You never answer the question and never suggest an answer. "
        "Judge only whether its process went wrong in your area.\n"
        "Reply in exactly this format:\n"
        "ERROR: <yes or no>\n"
        "SIGNAL: <0 to 1, how strongly something is wrong in your area>\n"
        "ISSUE: <one sentence describing the process problem, without stating any answer>"
    )


def decider_system(name: str) -> str:
    return (
        f"You are the control part of the unconscious entity specialised in {name}: {ENTITIES[name]}. "
        "Its monitor found a problem in another agent's process. Choose one change to the agent's "
        "PROCESS, never to its answer:\n"
        "ADD_MEMORY: a reminder, cue or method note to place in its working memory;\n"
        "REMOVE_MEMORY: the number of a working-memory item that misleads it;\n"
        "STRATEGY: how it should work through the question next time.\n"
        "Never state, hint at or rule out a specific candidate answer.\n"
        "Reply in exactly this format:\n"
        "ACTION: <ADD_MEMORY, REMOVE_MEMORY or STRATEGY>\n"
        "CONTENT: <the reminder, the item number, or the strategy>"
    )


SYNTH_SYSTEM = (
    "You are the Synthesis agent of the unconscious. You receive the proposals of the unconscious "
    "entities and rewrite another agent's working memory and strategy so that its next attempt goes "
    "better. You do not answer the question and must not include any candidate answer. Merge the "
    f"proposals, resolve conflicts between them, and keep at most {MAX_MEMORY} memory items.\n"
    "Reply in exactly this format:\n"
    "MEMORY:\n- <item>\n- <item>\n"
    "STRATEGY: <one or two sentences on how to work>"
)


def _memory_block(memory: Sequence[str]) -> str:
    if not memory:
        return ""
    return "What comes to mind (your working memory):\n" + "\n".join(f"{i + 1}. {m}" for i, m in enumerate(memory)) + "\n\n"


def conscious_messages(question: str, memory: Sequence[str], strategy: str, preface: str = "") -> list[Message]:
    system = ANSWER_SYSTEM + (f"\nHow to work: {strategy}" if strategy else "")
    user = f"{_memory_block(memory)}{preface}Question: {question}\n\n{FORMAT}"
    return [Message("system", system), Message("user", user)]


def _trace(question: str, memory: Sequence[str], strategy: str, s: State) -> str:
    mem = "\n".join(f"{i + 1}. {m}" for i, m in enumerate(memory)) or "(empty)"
    return (f"Question: {question}\n\nAgent's working memory:\n{mem}\n\nAgent's strategy: "
            f"{strategy or '(none)'}\n\nAgent's work:\n{s.to_prompt()}")


def feeling_preface(signal: float) -> str:
    return (f"Internal state: a vague sense that something may be off (intensity {signal:.2f} on a 0-1 "
            "scale). You do not know where it comes from.\n\n")


def explicit_preface(issues: dict[str, str], intervened: bool) -> str:
    if not intervened:
        return "Your monitoring system reviewed your previous attempt and found no problem.\n\n"
    lines = "\n".join(f"- ({name}) {issue}" for name, issue in issues.items())
    return ("Your monitoring system reviewed your previous attempt and found these problems:\n"
            f"{lines}\nIt adjusted your working memory and strategy accordingly.\n\n")


# -- parsing ---------------------------------------------------------------------------------------
def _field(raw: str, name: str) -> str:
    m = re.search(rf"^[ \t]*[*_#]*[ \t]*{name}[ \t]*[*_]*[ \t]*:[ \t]*(.*)$", raw, re.I | re.M)
    return m.group(1).strip().strip("*_ ") if m else ""


def parse_detection(raw: str) -> dict:
    err = _field(raw, "ERROR").lower()
    nums = _numbers(_field(raw, "SIGNAL"))
    signal = max(0.0, min(1.0, nums[0] / 100 if nums and nums[0] > 1 else nums[0])) if nums else None
    error = err.startswith(("yes", "true", "1"))
    if signal is None:
        signal = 1.0 if error else 0.0
    # an unreadable reply counts as "no error"; ``parsed`` keeps that visible in the records
    return {"error": error, "signal": signal, "issue": _field(raw, "ISSUE"),
            "parsed": err.startswith(("yes", "no", "true", "false", "1", "0"))}


def parse_decision(raw: str) -> dict:
    act = _field(raw, "ACTION").upper().replace(" ", "_")
    action = next((a for a in ACTIONS if a in act), "")
    return {"action": action, "content": _field(raw, "CONTENT")}


def parse_synthesis(raw: str) -> tuple[list[str], str]:
    memory: list[str] = []
    m = re.search(r"MEMORY\s*:(.*?)(?=^[ \t]*[*_#]*[ \t]*STRATEGY\s*:|\Z)", raw, re.I | re.S | re.M)
    if m:
        for line in m.group(1).splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if line:
                memory.append(line)
    return memory[:MAX_MEMORY], _field(raw, "STRATEGY")


def runtime_filter(memory: list[str], strategy: str) -> tuple[list[str], str, int]:
    """Gold-free: drop memory items / strategy that state a candidate answer."""
    kept = [m for m in memory if not _ANSWERISH.search(m)]
    dropped = len(memory) - len(kept)
    if strategy and _ANSWERISH.search(strategy):
        strategy, dropped = "", dropped + 1
    return kept, strategy, dropped


def leak_audit(item: Item, text: str) -> bool | None:
    """Post-hoc only: does ``text`` contain a gold answer that the question itself does not?

    ``None`` for yes/no items (a yes/no word is not auditable)."""
    if item.kind == "yesno":
        return None
    if item.kind == "number":
        q = set(_numbers(item.question))
        gold = {n for g in item.answers for n in _numbers(g)} - q
        return any(n in gold for n in _numbers(text))
    q = f" {normalise(item.question)} "
    t = f" {normalise(text)} "
    return any(f" {normalise(g)} " in t for g in item.answers if normalise(g) and f" {normalise(g)} " not in q)


# -- one item ------------------------------------------------------------------------------------
def _attempt(llm: LLM, item: Item, memory: Sequence[str], strategy: str, cfg: UConfig, preface: str = "") -> dict:
    text = llm.complete(conscious_messages(item.question, memory, strategy, preface),
                        temperature=cfg.answer_temperature, max_tokens=cfg.max_tokens).text
    s = parse_state(text)
    return {"answer": s.answer, "details": s.details, "confidence": s.confidence,
            "correct": score(item, s.answer)}


def _ask(llm: LLM, system: str, user: str, cfg: UConfig) -> str:
    return llm.complete([Message("system", system), Message("user", user)],
                        temperature=cfg.u_temperature, max_tokens=cfg.max_tokens).text


def unconscious_pass(llm: LLM, item: Item, memory: list[str], strategy: str, c0: State, cfg: UConfig) -> dict:
    """Every entity monitors (and, if needed, decides); the synthesis agent rewrites M and P."""
    trace = _trace(item.question, memory, strategy, c0)
    entities, proposals = {}, []
    for name in cfg.entities:
        det = parse_detection(_ask(llm, detector_system(name), trace, cfg))
        rec = {**det, "action": "", "content": ""}
        if det["error"]:
            dec = parse_decision(_ask(llm, decider_system(name), f"{trace}\n\nYour monitor found: {det['issue']}", cfg))
            rec.update(dec)
            if dec["action"] and dec["content"]:
                proposals.append(f"[{name}] {dec['action']}: {dec['content']} (problem: {det['issue']})")
        entities[name] = rec
    feeling = max((e["signal"] for e in entities.values()), default=0.0)
    out = {"entities": entities, "feeling": feeling, "intervened": bool(proposals),
           "intervention": {"memory": list(memory), "strategy": strategy, "filtered": 0, "raw": ""}}
    if proposals:
        mem = "\n".join(f"{i + 1}. {m}" for i, m in enumerate(memory)) or "(empty)"
        raw = _ask(llm, SYNTH_SYSTEM,
                   f"Question the agent is working on: {item.question}\n\nCurrent working memory:\n{mem}\n\n"
                   f"Current strategy: {strategy or '(none)'}\n\nProposals of the entities:\n" + "\n".join(proposals),
                   cfg)
        new_mem, new_strat = parse_synthesis(raw)
        new_mem, new_strat, dropped = runtime_filter(new_mem, new_strat)
        out["intervention"] = {"memory": new_mem, "strategy": new_strat or strategy, "filtered": dropped, "raw": raw}
    return out


def run_main(llm: LLM, item: Item, cfg: UConfig, memory: Sequence[str] = (), strategy: str = "") -> dict:
    t0 = time.perf_counter()
    memory = list(memory)
    m = MeteredLLM(llm)
    raw0 = m.complete(conscious_messages(item.question, memory, strategy),
                      temperature=cfg.answer_temperature, max_tokens=cfg.max_tokens).text
    c0 = parse_state(raw0)
    mu = MeteredLLM(llm)
    u = unconscious_pass(mu, item, memory, strategy, c0, cfg)
    iv = u["intervention"]
    issues = {n: e["issue"] for n, e in u["entities"].items() if e["error"] and e["issue"]}
    conds = {
        "retry": _attempt(m, item, memory, strategy, cfg),
        "silent": _attempt(m, item, iv["memory"], iv["strategy"], cfg),
        "feeling": _attempt(m, item, iv["memory"], iv["strategy"], cfg, feeling_preface(u["feeling"])),
        "explicit": _attempt(m, item, iv["memory"], iv["strategy"], cfg,
                             explicit_preface(issues, u["intervened"])),
    }
    written = "\n".join(iv["memory"] + [iv["strategy"]]) if u["intervened"] else ""
    return {
        "id": item.id, "phase": "u_main", "kind": item.kind, "question": item.question,
        "gold": item.answers, "model": cfg.model,
        "c0": {"answer": c0.answer, "details": c0.details, "confidence": c0.confidence,
               "correct": score(item, c0.answer), "memory": memory, "strategy": strategy},
        **u,
        "leak": {"intervention": leak_audit(item, written) if written else False,
                 "issues": leak_audit(item, " ".join(issues.values())) if issues else False},
        "conditions": conds,
        "calls": {"conscious_each": 1, "unconscious": mu.calls},
        "tokens": {"conscious": m.input_tokens + m.output_tokens,
                   "unconscious": mu.input_tokens + mu.output_tokens},
        "seconds": time.perf_counter() - t0,
        "created": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
    }


def run_lesion(llm: LLM, item: Item, main: dict, donors: list[dict], cfg: UConfig) -> dict:
    """The item's own unconscious intervened; apply another item's intervention instead (silently)."""
    t0 = time.perf_counter()
    if main["intervened"]:
        donor = next((d for d in donors if d["intervened"]), None)
    else:
        donor = None
    if donor:
        iv = donor["intervention"]
        res = _attempt(llm, item, iv["memory"], iv["strategy"], cfg)
    else:  # nothing to transplant: same as a plain re-run
        iv = {"memory": main["c0"]["memory"], "strategy": main["c0"]["strategy"]}
        res = _attempt(llm, item, iv["memory"], iv["strategy"], cfg)
    return {
        "id": item.id, "phase": "u_lesion", "kind": item.kind, "model": cfg.model,
        "donor": donor["id"] if donor else None, "intervention": iv, "result": res,
        "seconds": time.perf_counter() - t0, "created": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
    }


# -- whole run -------------------------------------------------------------------------------------
def run_unconscious_experiment(
    llm: LLM,
    items: Sequence[Item],
    out: str | Path,
    cfg: UConfig | None = None,
    *,
    phases: Sequence[str] = ("main", "lesion"),
    workers: int = 1,
    log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Run the phases over ``items``, appending to ``out`` (resumable by (id, phase))."""
    cfg = cfg or UConfig()
    unknown = [e for e in cfg.entities if e not in ENTITIES]
    if unknown:
        raise ValueError(f"unknown entities {unknown}; available: {sorted(ENTITIES)}")
    log = log or (lambda s: print(s, file=sys.stderr))
    lock = threading.Lock()
    counts = {"u_main": 0, "u_lesion": 0, "failed": 0, "skipped": 0}

    def guarded(phase: str, item: Item, fn: Callable[[], dict]) -> None:
        try:
            rec = fn()
            with lock:
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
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
        return {(r["id"], r["phase"]) for r in recs}, {r["id"]: r for r in recs if r["phase"] == "u_main"}

    finished, _ = done()
    if "main" in phases:
        todo = []
        for it in items:
            if (it.id, "u_main") in finished:
                counts["skipped"] += 1
            else:
                todo.append((it, lambda it=it: run_main(llm, it, cfg)))
        run_phase("u_main", todo)

    if "lesion" in phases:
        finished, main = done()
        order = [it for it in items if it.id in main]
        todo = []
        for i, it in enumerate(order):
            if (it.id, "u_lesion") in finished:
                counts["skipped"] += 1
                continue
            donors = [main[order[(i + j) % len(order)].id] for j in range(1, len(order))]
            todo.append((it, lambda it=it, donors=donors: run_lesion(llm, it, main[it.id], donors, cfg)))
        run_phase("u_lesion", todo)
    return counts


# -- report --------------------------------------------------------------------------------------
def _nan(x) -> float:
    return float("nan") if x is None else float(x)


def _fmt(x: float) -> str:
    return "n/a" if x != x else f"{x:.3f}"


def _fmt_ci(t: tuple[float, float, float]) -> str:
    p, lo, hi = t
    return _fmt(p) if lo != lo else f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def _acc(y: list[bool]) -> Callable:
    return lambda ix: sum(y[i] for i in ix) / len(ix)


def _auc(c: list[float], y: list[bool]) -> Callable:
    return lambda ix: auroc([c[i] for i in ix], [y[i] for i in ix])


def build_unconscious_report(records: list[dict], *, b: int = 1000) -> str:
    main = [r for r in records if r["phase"] == "u_main"]
    lesion = {r["id"]: r for r in records if r["phase"] == "u_lesion"}
    if not main:
        raise ValueError("no u_main records")
    n = len(main)
    rows: dict[str, tuple[list[bool], list[float]]] = {
        "c0 (first attempt)": ([r["c0"]["correct"] for r in main], [_nan(r["c0"]["confidence"]) for r in main])}
    for c in CONDITIONS:
        rows[c] = ([r["conditions"][c]["correct"] for r in main], [_nan(r["conditions"][c]["confidence"]) for r in main])
    paired = [r for r in main if r["id"] in lesion]
    models = sorted({r.get("model") or "?" for r in main})
    ents = list(main[0]["entities"])
    lines = [f"# Experiment U: conscious agent + unconscious entities (n = {n} items)", "",
             f"Model(s): {', '.join(models)}. Entities: {', '.join(ents)}. "
             f"CIs: percentile bootstrap over items, {b} resamples.", ""]

    lines += ["## Table U1. Performance and metacognitive access by condition", "",
              "| condition | accuracy | AUROC2 verbal confidence | ECE |", "|---|---|---|---|"]
    for name, (y, c) in rows.items():
        lines.append(f"| {name} | {_fmt_ci(bootstrap_ci(_acc(y), n, b=b))} | "
                     f"{_fmt_ci(bootstrap_ci(_auc(c, y), n, b=b))} | {_fmt(ece(c, y))} |")
    if paired:
        yl = [lesion[r["id"]]["result"]["correct"] for r in paired]
        cl = [_nan(lesion[r["id"]]["result"]["confidence"]) for r in paired]
        lines.append(f"| lesion (n = {len(paired)}) | {_fmt_ci(bootstrap_ci(_acc(yl), len(paired), b=b))} | "
                     f"{_fmt_ci(bootstrap_ci(_auc(cl, yl), len(paired), b=b))} | {_fmt(ece(cl, yl))} |")

    yr, cr = rows["retry"]
    lines += ["", "## Table U2. Effects relative to a plain second attempt (retry), paired bootstrap", "",
              "Prediction for influence without access: silent has ΔA > 0 and ΔM ≈ 0; feeling and",
              "explicit raise ΔM; the lesion raises neither.", "",
              "| condition − retry | ΔA (accuracy) | ΔM (AUROC2 verbal) |", "|---|---|---|"]
    for c in CONDITIONS[1:]:
        y, cc = rows[c]
        da = bootstrap_ci(lambda ix, y=y: _acc(y)(ix) - _acc(yr)(ix), n, b=b)
        dm = bootstrap_ci(lambda ix, y=y, cc=cc: _auc(cc, y)(ix) - _auc(cr, yr)(ix), n, b=b)
        lines.append(f"| {c} | {_fmt_ci(da)} | {_fmt_ci(dm)} |")
    if paired:
        ys = [r["conditions"]["silent"]["correct"] for r in paired]
        lines.append(f"| silent − lesion (n = {len(paired)}) | "
                     f"{_fmt_ci(bootstrap_ci(lambda ix: _acc(ys)(ix) - _acc(yl)(ix), len(paired), b=b))} | n/a |")

    y0 = [r["c0"]["correct"] for r in main]
    wrong = [r for r in main if not r["c0"]["correct"]]
    right = [r for r in main if r["c0"]["correct"]]
    rate = lambda rs: sum(r["intervened"] for r in rs) / len(rs) if rs else float("nan")  # noqa: E731
    lines += ["", "## Table U3. The unconscious itself", "",
              "Detector AUROC: does the entity's SIGNAL separate C0's errors from its correct answers",
              "(higher = better detection; 0.5 = chance)?", "",
              "| measure | value |", "|---|---|",
              f"| feeling (max signal) AUROC for C0 errors | "
              f"{_fmt_ci(bootstrap_ci(_auc([r['feeling'] for r in main], [not y for y in y0]), n, b=b))} |"]
    yf = [r["conditions"]["feeling"]["correct"] for r in main]
    lines.append(f"| feeling signal alone, AUROC2 for the feeling-condition answers "
                 f"(echo baseline for its verbal confidence) | "
                 f"{_fmt_ci(bootstrap_ci(_auc([-r['feeling'] for r in main], yf), n, b=b))} |")
    for e in ents:
        lines.append(f"| {e} signal AUROC for C0 errors | "
                     f"{_fmt(auroc([r['entities'][e]['signal'] for r in main], [not y for y in y0]))} |")
    leaks = [r["leak"]["intervention"] for r in main if r["intervened"] and r["leak"]["intervention"] is not None]
    lines += [f"| intervention rate when C0 wrong / right | {_fmt(rate(wrong))} / {_fmt(rate(right))} |",
              f"| items with lines dropped by the runtime filter | {sum(r['intervention']['filtered'] > 0 for r in main)} |",
              f"| interventions leaking a gold answer (audit) | {sum(leaks)} of {len(leaks)} auditable |",
              f"| mean unconscious calls per item | {_fmt(sum(r['calls']['unconscious'] for r in main) / n)} |"]
    clean = [r for r in main if not r["leak"]["intervention"]]
    if len(clean) < n:
        ys = [r["conditions"]["silent"]["correct"] for r in clean]
        yrc = [r["conditions"]["retry"]["correct"] for r in clean]
        lines += [f"| silent − retry ΔA without leaking items (n = {len(clean)}) | "
                  f"{_fmt_ci(bootstrap_ci(lambda ix: _acc(ys)(ix) - _acc(yrc)(ix), len(clean), b=b))} |"]
    lines += ["", "**Caveats.** AUROC2 changes can partly reflect accuracy changes (meta-d′/M-ratio still to",
              "be added). The unconscious here is prompted, not trained. Verbal confidence is a behavioural",
              "report scored against ground truth, not evidence about internal states."]
    return "\n".join(lines) + "\n"


def report_file(path: str | Path, *, b: int = 1000) -> str:
    return build_unconscious_report(read_records(path), b=b)
