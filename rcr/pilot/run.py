"""Pilot of Experiment U. Needs only Python and a running Ollama.

    python pilot/run.py items                # freeze 40 questions (once)
    python pilot/run.py smoke                # 12 easy items: does everything run?
    python pilot/run.py pilot                # the 40 frozen items; safe to stop and re-run
    python pilot/run.py report               # check + tables from what is already done

Outputs stay in pilot/out (ignored by git).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from rcr.experiments.data import load_hf, load_jsonl, save_jsonl  # noqa: E402
from rcr.experiments.pilot import pilot_summary  # noqa: E402
from rcr.experiments.runner import read_records  # noqa: E402
from rcr.experiments.unconscious import UConfig, build_unconscious_report, run_unconscious_experiment  # noqa: E402
from rcr.llm import OllamaLLM  # noqa: E402

OUT = HERE / "out"
ITEMS = OUT / "items.jsonl"
PER_DATASET, SEED = 20, 2026


def preflight(model: str) -> OllamaLLM:
    llm = OllamaLLM(model)
    try:
        with urllib.request.urlopen(f"{llm.host}/api/tags", timeout=10) as r:
            names = [m["name"] for m in json.load(r)["models"]]
    except OSError as e:
        sys.exit(f"Ollama is not answering at {llm.host} ({e}). Install or open it and try again.")
    if model not in names and f"{model}:latest" not in names:
        sys.exit(f"Model {model!r} is not installed. Run: ollama pull {model}")
    return llm


def freeze_items() -> None:
    if ITEMS.exists():
        sys.exit(f"{ITEMS} already exists; the sample is frozen. Delete it yourself to draw another.")
    items = load_hf("triviaqa", PER_DATASET, SEED) + load_hf("gsm8k", PER_DATASET, SEED)
    random.Random(SEED).shuffle(items)  # an interrupted run still covers both datasets
    save_jsonl(items, ITEMS)
    print(f"{len(items)} items -> {ITEMS}")


def report(results: Path) -> bool:
    records = read_records(results)
    if not any(r["phase"] == "u_main" for r in records):
        sys.exit(f"no results in {results}")
    summary, ok = pilot_summary(records)
    results.with_suffix(".md").write_text(summary + "\n" + build_unconscious_report(records), encoding="utf-8")
    print("\n" + summary + f"\nFull tables: {results.with_suffix('.md')}")
    return ok


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["items", "smoke", "pilot", "report"])
    p.add_argument("-m", "--model", default=os.environ.get("RCR_MODEL", "ollama:llama3.2").removeprefix("ollama:"))
    args = p.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    tag = args.model.replace(":", "-").replace("/", "-")
    if args.stage == "items":
        freeze_items()
        return 0
    if args.stage == "report":
        return 0 if report(OUT / f"pilot_{tag}.jsonl") else 1
    source = HERE.parent / "examples" / "exp_items_sample.jsonl" if args.stage == "smoke" else ITEMS
    if not source.exists():
        sys.exit("No frozen sample yet. Run: python pilot/run.py items")
    results = OUT / f"{args.stage}_{tag}.jsonl"
    counts = run_unconscious_experiment(preflight(args.model), load_jsonl(source), results,
                                        UConfig(model=f"ollama:{args.model}"))
    print(f"done: {counts}")
    ok = report(results)
    if args.stage == "smoke":
        print("Smoke test: easy items, so an accuracy FAIL here is expected; the format checks are what matter.")
    return 0 if ok and not counts["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
