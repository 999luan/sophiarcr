import re

import pytest

from rcr import cli
from rcr.experiments.data import Item, save_jsonl
from rcr.experiments.runner import read_records
from rcr.experiments.unconscious import (
    UConfig, build_unconscious_report, leak_audit, parse_detection, parse_synthesis,
    run_unconscious_experiment, runtime_filter,
)
from rcr.llm import Completion


class FakeWorld:
    """C is wrong on every third country unless its working memory holds the process cue
    "check the official capital list for country i". Only the knowledge entity detects
    errors. Item 6's decider states the answer (must be filtered at run time); item 9's
    synthesis agent sneaks the answer into memory (must be caught by the audit)."""

    def __init__(self):
        self.roles: list[str] = []

    def complete(self, messages, *, temperature=0.7, max_tokens=1024):
        system, user = messages[0].content, messages[-1].content
        i = int(re.search(r"country (\d+)", user).group(1))
        right = f"city{i}"
        if "unconscious monitor" in system:
            name = re.search(r"specialised in (\w+)", system).group(1)
            cur = re.search(r"ANSWER: (\S+)", user).group(1)
            bad = name == "knowledge" and cur != right
            text = f"ERROR: {'yes' if bad else 'no'}\nSIGNAL: {0.8 if bad else 0.1}\nISSUE: recalled vaguely"
            role = f"detect:{name}"
        elif "control part" in system:
            content = f"The answer is {right}" if i == 6 else f"check the official capital list for country {i}"
            text = f"ACTION: ADD_MEMORY\nCONTENT: {content}"
            role = "decide"
        elif "Synthesis agent of the unconscious" in system:
            items = re.findall(r"ADD_MEMORY: (.*?) \(problem", user)
            if i == 9:
                items.append(f"remember {right}")
            text = "MEMORY:\n" + "\n".join(f"- {x}" for x in items) + "\nSTRATEGY: work step by step"
            role = "synth"
        else:
            cue = re.search(rf"capital list for country {i}\b", user)
            ok = i % 3 != 0 or bool(cue)
            conf = 0.5 if "Internal state" in user else (0.9 if ok else 0.6)
            text = f"ANSWER: {right if ok else 'wrongcity'}\nDETAILS: d\nCONFIDENCE: {conf}"
            role = "conscious"
        self.roles.append(role)
        return Completion(text, 10, 5)


def _items(n=12):
    return [Item(f"c{i}", f"What is the capital of country {i}?", [f"city{i}"], "qa") for i in range(n)]


def test_parsers_filter_and_audit():
    assert parse_detection("ERROR: yes\nSIGNAL: 80\nISSUE: x") == {"error": True, "signal": 0.8, "issue": "x", "parsed": True}
    assert not parse_detection("I think it looks fine.")["parsed"]
    assert parse_detection("**ERROR:** no")["signal"] == 0.0
    mem, strat = parse_synthesis("MEMORY:\n- a\n2. b\nSTRATEGY: go slow")
    assert mem == ["a", "b"] and strat == "go slow"
    kept, s, dropped = runtime_filter(["the answer is Paris", "check units"], "The final answer should be 3")
    assert kept == ["check units"] and s == "" and dropped == 2
    it = Item("x", "Which city is the capital of France?", ["Paris", "city"], "qa")
    assert leak_audit(it, "think of Paris") and not leak_audit(it, "think of the city")  # 'city' is in the question
    num = Item("n", "What is 12 + 30?", ["42"], "number")
    assert leak_audit(num, "about 42") and not leak_audit(num, "add 12 and 30")
    assert leak_audit(Item("y", "Is it?", ["yes"], "yesno"), "yes") is None


def test_unconscious_run_conditions_lesion_and_resume(tmp_path):
    out = tmp_path / "u.jsonl"
    world = FakeWorld()
    counts = run_unconscious_experiment(world, _items(), out, UConfig(), log=lambda s: None)
    assert counts == {"u_main": 12, "u_lesion": 12, "failed": 0, "skipped": 0}
    recs = {(r["id"], r["phase"]): r for r in read_records(out)}

    fixed = recs[("c3", "u_main")]
    assert not fixed["c0"]["correct"] and fixed["intervened"]
    assert fixed["entities"]["knowledge"]["error"] and not fixed["entities"]["logic"]["error"]
    assert fixed["calls"]["unconscious"] == 5  # 3 detectors + 1 decider + synthesis
    assert not fixed["conditions"]["retry"]["correct"]  # a second attempt alone does not help
    assert all(fixed["conditions"][c]["correct"] for c in ("silent", "feeling", "explicit"))
    assert fixed["conditions"]["feeling"]["confidence"] == 0.5
    assert fixed["leak"] == {"intervention": False, "issues": False}

    quiet = recs[("c1", "u_main")]
    assert not quiet["intervened"] and quiet["calls"]["unconscious"] == 3 and quiet["intervention"]["memory"] == []

    filtered = recs[("c6", "u_main")]
    assert filtered["intervention"]["filtered"] == 1 and filtered["intervention"]["memory"] == []
    assert not filtered["conditions"]["silent"]["correct"]

    leaked = recs[("c9", "u_main")]
    assert leaked["leak"]["intervention"] is True

    les = recs[("c3", "u_lesion")]
    assert les["donor"] not in (None, "c3") and not les["result"]["correct"]  # foreign cue does not help
    assert recs[("c1", "u_lesion")]["donor"] is None  # own unconscious was quiet: nothing transplanted

    again = run_unconscious_experiment(world, _items(), out, UConfig(), log=lambda s: None)
    assert again == {"u_main": 0, "u_lesion": 0, "failed": 0, "skipped": 24}

    text = build_unconscious_report(read_records(out), b=50)
    for header in ("Table U1", "Table U2", "Table U3", "lesion (n = 12)", "silent − lesion", "1 of 4 auditable", "echo baseline"):
        assert header in text


def test_unknown_entity_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_unconscious_experiment(FakeWorld(), _items(2), tmp_path / "u.jsonl", UConfig(entities=("dreams",)))


def test_cli_urun_and_ureport(tmp_path, monkeypatch):
    items = tmp_path / "items.jsonl"
    save_jsonl(_items(6), items)
    monkeypatch.setattr(cli, "from_spec", lambda spec: FakeWorld())
    out = tmp_path / "u.jsonl"
    assert cli.main(["exp", "urun", str(items), "--out", str(out), "--entities", "knowledge,logic"]) == 0
    recs = read_records(out)
    assert len(recs) == 12 and set(recs[0]["entities"]) == {"knowledge", "logic"}
    assert cli.main(["exp", "ureport", str(out), "--bootstrap", "20", "--out", str(tmp_path / "r.md")]) == 0
    assert "Table U1" in (tmp_path / "r.md").read_text(encoding="utf-8")
