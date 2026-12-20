"""Feasibility check for an Experiment U pilot.

A pilot answers "does the instrument work on this model?", not "is the hypothesis
true?". The criteria are fixed here, before any data, and never look at the
contrasts between conditions.
"""

from __future__ import annotations

from dataclasses import dataclass

MIN_ITEMS = 10


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    ok: bool
    rule: str
    hint: str


def _mean(xs: list) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def pilot_checks(records: list[dict]) -> list[Check]:
    main = [r for r in records if r["phase"] == "u_main"]
    if not main:
        raise ValueError("no u_main records")
    attempts = [a for r in main for a in (r["c0"], *r["conditions"].values())]
    detections = [e for r in main for e in r["entities"].values()]
    fired = [e for e in detections if e["error"]]
    no_conf = _mean([a["confidence"] is None for a in attempts])
    unread = _mean([not e.get("parsed", True) for e in detections])
    undecided = _mean([not (e["action"] and e["content"]) for e in fired])
    acc = _mean([r["c0"]["correct"] for r in main])
    intervened = [r for r in main if r["intervened"]]
    rate = len(intervened) / len(main)
    empty = _mean([not r["intervention"]["memory"] and not r["intervention"]["strategy"] for r in intervened])
    leaks = [r["leak"]["intervention"] for r in intervened if r["leak"]["intervention"] is not None]
    distinct = len({a["confidence"] for a in attempts if a["confidence"] is not None})
    return [
        Check("items", len(main), len(main) >= MIN_ITEMS, f">= {MIN_ITEMS}", "run more items"),
        Check("attempts without a confidence", no_conf, no_conf <= 0.10, "<= 0.10",
              "the model ignores the answer format: try a stronger model"),
        Check("distinct confidence values", distinct, distinct >= 3, ">= 3",
              "confidence is (almost) constant, so AUROC2 cannot be measured"),
        Check("unreadable detector replies", unread, unread <= 0.10, "<= 0.10",
              "detectors ignore the format and count as 'no error'"),
        Check("detections without a usable decision", undecided, not undecided > 0.20, "<= 0.20",
              "deciders ignore the format"),
        Check("first-attempt accuracy", acc, 0.25 <= acc <= 0.85, "0.25 to 0.85",
              "items too easy or too hard to show a change"),
        Check("intervention rate", rate, 0.10 <= rate <= 0.90, "0.10 to 0.90",
              "detectors (almost) never or always fire"),
        Check("interventions left empty", empty, not empty > 0.20, "<= 0.20",
              "synthesis output is unreadable or removed by the filter"),
        Check("interventions leaking the answer", _mean(leaks), not _mean(leaks) > 0.20, "<= 0.20",
              "the unconscious is answering instead of regulating"),
    ]


def seconds_per_item(records: list[dict]) -> float:
    main = _mean([r["seconds"] for r in records if r["phase"] == "u_main"])
    lesion = [r["seconds"] for r in records if r["phase"] == "u_lesion"]
    return main + (_mean(lesion) if lesion else 0.0)


def pilot_summary(records: list[dict]) -> tuple[str, bool]:
    checks = pilot_checks(records)
    ok = all(c.ok for c in checks)
    lines = ["# Pilot check: does the instrument work?", "", "| check | value | required | status |", "|---|---|---|---|"]
    for c in checks:
        value = "n/a" if c.value != c.value else (f"{c.value:.2f}" if isinstance(c.value, float) else str(c.value))
        lines.append(f"| {c.name} | {value} | {c.rule} | {'ok' if c.ok else 'FAIL: ' + c.hint} |")
    lines += ["", f"Time: {seconds_per_item(records):.0f} s per item.",
              f"Verdict: {'GO' if ok else 'FIX FIRST'}. This says nothing about the hypotheses."]
    return "\n".join(lines) + "\n", ok
