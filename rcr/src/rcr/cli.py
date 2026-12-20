"""Command line: ``rcr ask "question" -m ollama:llama3.2``."""

from __future__ import annotations

import argparse
import os
import sys
import warnings

from .coherence import Semantics
from .gate import GateConfig
from .llm import LLMError, from_spec
from .loop import LoopConfig
from .sophia import Sophia


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rcr", description="Recursive Cognitive Refinement")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="answer a question with gate + refinement")
    a.add_argument("question")
    a.add_argument("-m", "--model", default=os.environ.get("RCR_MODEL", "ollama:llama3.2"),
                   help="provider:model, e.g. ollama:llama3.2, openai:gpt-4o-mini, anthropic:<model>")
    a.add_argument("--memory", help="text file, one memory item per line")
    a.add_argument("--trace", help="append the full trace to this JSONL file")
    a.add_argument("--json", action="store_true", help="print the trace as JSON instead of the answer")
    a.add_argument("--k-max", type=int, default=3)
    a.add_argument("--epsilon", type=float, default=0.1)
    a.add_argument("--tau", type=float, default=0.75)
    a.add_argument("--h", type=float, default=0.4)
    a.add_argument("--no-clarify", action="store_true")
    a.add_argument("--lexical", action="store_true", help="skip neural models (fast, much weaker)")

    e = sub.add_parser("exp", help="Experiments 1-2: metacognitive access and necessity of recurrence")
    esub = e.add_subparsers(dest="exp_cmd", required=True)
    ef = esub.add_parser("fetch", help="freeze a random sample of a public dataset to JSONL (needs `datasets`)")
    ef.add_argument("dataset", choices=["triviaqa", "gsm8k", "boolq"])
    ef.add_argument("--n", type=int, default=300)
    ef.add_argument("--seed", type=int, default=0)
    ef.add_argument("--out", required=True)
    er = esub.add_parser("run", help="run the intact and lesion phases (resumable)")
    er.add_argument("items", help="JSONL with id, question, answers, kind")
    er.add_argument("-m", "--model", default=os.environ.get("RCR_MODEL", "ollama:llama3.2"))
    er.add_argument("--out", required=True, help="results JSONL (appended; re-run to resume)")
    er.add_argument("--limit", type=int, help="only the first N items")
    er.add_argument("--k-max", type=int, default=4)
    er.add_argument("--lesion-k", type=int, default=2)
    er.add_argument("--n-samples", type=int, default=8)
    er.add_argument("--max-tokens", type=int, default=500)
    er.add_argument("--phases", default="intact,lesion")
    er.add_argument("--workers", type=int, default=1)
    er.add_argument("--lexical", action="store_true", help="no neural NLI (only for smoke tests)")
    ep = esub.add_parser("report", help="tables for Experiments 1-2 from a results JSONL")
    ep.add_argument("results")
    ep.add_argument("--out", help="write the markdown report here")
    ep.add_argument("--bootstrap", type=int, default=1000)
    eu = esub.add_parser("urun", help="Experiment U: conscious agent + unconscious entities (resumable)")
    eu.add_argument("items", help="JSONL with id, question, answers, kind")
    eu.add_argument("-m", "--model", default=os.environ.get("RCR_MODEL", "ollama:llama3.2"))
    eu.add_argument("--out", required=True, help="results JSONL (appended; re-run to resume)")
    eu.add_argument("--limit", type=int, help="only the first N items")
    eu.add_argument("--entities", default="logic,knowledge,interpretation",
                    help="comma-separated unconscious entities")
    eu.add_argument("--max-tokens", type=int, default=500)
    eu.add_argument("--phases", default="main,lesion")
    eu.add_argument("--workers", type=int, default=1)
    eq = esub.add_parser("ureport", help="tables for Experiment U from a results JSONL")
    eq.add_argument("results")
    eq.add_argument("--out", help="write the markdown report here")
    eq.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args(argv)
    if args.cmd == "exp":
        return _exp(args)

    memory = []
    if args.memory:
        with open(args.memory, encoding="utf-8") as f:
            memory = [line.strip() for line in f if line.strip()]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore" if args.json else "default")
        sem = Semantics.default(prefer_neural=not args.lexical)
        gate = GateConfig(tau=args.tau, h=args.h, h_clarify=None if args.no_clarify else 0.99)
        loop = LoopConfig(k_max=args.k_max, epsilon=args.epsilon, tau=args.tau)
        sophia = Sophia(from_spec(args.model), sem, gate=gate, loop=loop)
    try:
        result = sophia.ask(args.question, memory)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.trace:
        result.trace.append_jsonl(args.trace)
    if args.json:
        print(result.trace.to_json())
        return 0
    print(result.answer)
    t = result.trace
    summary = f"[{result.action.value}] {result.gate.reason}"
    if t.stop_reason:
        summary += f" | loop: {len(t.steps)} step(s), stop={t.stop_reason}, best=P{t.best_index}"
    summary += f" | {t.usage.get('calls', 0)} calls, {t.seconds:.1f}s"
    print("\n" + summary, file=sys.stderr)
    return 0


def _exp(args) -> int:
    from .experiments.data import load_hf, load_jsonl, save_jsonl

    if args.exp_cmd == "fetch":
        items = load_hf(args.dataset, args.n, args.seed)
        save_jsonl(items, args.out)
        print(f"{len(items)} items -> {args.out}", file=sys.stderr)
        return 0
    if args.exp_cmd == "urun":
        from .experiments.unconscious import UConfig, run_unconscious_experiment

        items = load_jsonl(args.items)[: args.limit]
        cfg = UConfig(entities=tuple(s.strip() for s in args.entities.split(",") if s.strip()),
                      max_tokens=args.max_tokens, model=args.model)
        counts = run_unconscious_experiment(from_spec(args.model), items, args.out, cfg,
                                            phases=[s.strip() for s in args.phases.split(",") if s.strip()],
                                            workers=args.workers)
        print(f"done: {counts}", file=sys.stderr)
        return 1 if counts["failed"] else 0
    if args.exp_cmd in ("report", "ureport"):
        if args.exp_cmd == "report":
            from .experiments.report import report_file
        else:
            from .experiments.unconscious import report_file

        text = report_file(args.results, b=args.bootstrap)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
        print(text)
        return 0
    from .experiments.runner import ExpConfig, run_experiment

    items = load_jsonl(args.items)[: args.limit]
    cfg = ExpConfig(k_max=args.k_max, lesion_k=args.lesion_k, n_samples=args.n_samples,
                    max_tokens=args.max_tokens, model=args.model)
    sem = Semantics.default(prefer_neural=not args.lexical)
    counts = run_experiment(from_spec(args.model), items, args.out, sem, cfg,
                            phases=[s.strip() for s in args.phases.split(",") if s.strip()],
                            workers=args.workers)
    print(f"done: {counts}", file=sys.stderr)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
