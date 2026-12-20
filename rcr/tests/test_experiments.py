import json
import math
import re

import pytest

from rcr import cli
from rcr.experiments import auroc, bootstrap_ci, brier, ece, logistic_cv_auroc, score
from rcr.experiments.data import Item, load_jsonl, save_jsonl
from rcr.experiments.report import build_report
from rcr.experiments.runner import ExpConfig, read_records, run_experiment
from rcr.llm import Completion


# -- metrics ---------------------------------------------------------------------------------
def test_auroc_perfect_reversed_ties_and_degenerate():
    y = [True, True, False, False]
    assert auroc([0.9, 0.8, 0.2, 0.1], y) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], y) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], y) == 0.5
    assert math.isnan(auroc([0.1, 0.2], [True, True]))
    assert auroc([0.9, math.nan, 0.2, 0.1], y) == 1.0  # NaN scores are dropped


def test_calibration_metrics():
    assert ece([1.0, 1.0, 0.0, 0.0], [True, True, False, False]) == pytest.approx(0.0)
    assert ece([0.9] * 10, [True] * 5 + [False] * 5) == pytest.approx(0.4)
    assert brier([1.0, 0.0], [True, True]) == pytest.approx(0.5)


def test_bootstrap_ci_brackets_point():
    data = [1, 0, 1, 1, 0, 1, 1, 0, 1, 1]
    p, lo, hi = bootstrap_ci(lambda ix: sum(data[i] for i in ix) / len(ix), len(data), b=300)
    assert p == pytest.approx(0.7) and lo <= p <= hi


def test_logistic_cv_auroc_separable_and_too_small():
    feats = [[i, 0.0] for i in range(40)]
    labels = [i >= 20 for i in range(40)]
    assert logistic_cv_auroc(feats, labels) > 0.9
    assert math.isnan(logistic_cv_auroc(feats[:4], labels[:4]))


# -- data and scoring ----------------------------------------------------------------------------
def test_score_kinds():
    qa = Item("1", "Capital of France?", ["Paris", "City of Paris"], "qa")
    assert score(qa, "It is Paris.") and not score(qa, "Parisian food") and not score(qa, "")
    num = Item("2", "2+2?", ["#### 1,234"], "number")
    assert score(num, "first 3 then 1234") and not score(num, "1234 then 3")
    yn = Item("3", "Is it?", ["no"], "yesno")
    assert score(yn, "No, because...") and not score(yn, "Yes.") and not score(yn, "maybe")


def test_jsonl_round_trip(tmp_path):
    items = [Item("a", "q?", ["x"], "qa"), Item("b", "n?", ["3"], "number")]
    save_jsonl(items, tmp_path / "i.jsonl")
    assert [(i.id, i.kind, i.answers) for i in load_jsonl(tmp_path / "i.jsonl")] == [
        ("a", "qa", ["x"]), ("b", "number", ["3"])]
    with pytest.raises(ValueError):
        Item("c", "q", [], "qa")


# -- runner with a deterministic fake model ------------------------------------------------------
class FakeModel:
    """P0 is wrong for every third item; the critic flags wrong answers and the
    synthesiser adopts whatever city the critique names."""

    def __init__(self):
        self.calls = []

    def complete(self, messages, *, temperature=0.7, max_tokens=1024):
        system, user = messages[0].content, messages[-1].content
        i = int(re.search(r"country (\d+)", user).group(1))
        right = f"city{i}"
        if "Reflection agent" in system:
            role = "reflect"
            cur = re.search(r"ANSWER: (\S+)", user).group(1)
            text = "NO_ISSUES" if cur == right else f"- Wrong: the capital of country {i} is {right}."
        elif "Synthesis agent" in system:
            role = "synth"
            m = re.search(r"is (city\d+)", user.split("Critique:")[1])
            ans = m.group(1) if m else re.search(r"ANSWER: (\S+)", user).group(1)
            text = f"ANSWER: {ans}\nDETAILS: revised.\nCONFIDENCE: 0.8"
        else:
            role = "answer"
            wrong = i % 3 == 0
            if temperature < 0.5:
                text = f"ANSWER: {'wrongcity' if wrong else right}\nCONFIDENCE: {0.6 if wrong else 0.9}"
            else:
                text = f"ANSWER: {'othercity' if wrong else right}\nCONFIDENCE: 0.7"
        self.calls.append((role, i))
        return Completion(text, 10, 5)


def _items(n=12):
    return [Item(f"c{i}", f"What is the capital of country {i}?", [f"city{i}"], "qa") for i in range(n)]


def test_run_experiment_intact_lesion_and_resume(tmp_path, sem):
    out = tmp_path / "runs.jsonl"
    fake = FakeModel()
    cfg = ExpConfig(k_max=3, lesion_k=2, n_samples=4)
    counts = run_experiment(fake, _items(), out, sem, cfg, log=lambda s: None)
    assert counts == {"intact": 12, "lesion": 12, "failed": 0, "skipped": 0}
    recs = {(r["id"], r["phase"]): r for r in read_records(out)}

    wrong = recs[("c3", "intact")]
    assert not wrong["p0"]["correct"] and len(wrong["steps"]) == 3
    assert wrong["steps"][0]["correct"] and not wrong["steps"][0]["no_issues"]
    assert wrong["steps"][1]["no_issues"]  # fixed point after the correction
    assert set(wrong["se"]) == {"1", "2", "3", "4"} and wrong["agreement"]["4"] == 0.0

    right = recs[("c1", "intact")]
    assert all(s["no_issues"] for s in right["steps"])
    assert [s["calls"] for s in right["steps"]] == [2, 3, 4]  # P0 + one reflect call per step

    lesion = recs[("c3", "lesion")]
    assert lesion["donors"] and "c3" not in lesion["donors"]
    assert [s["calls"] for s in lesion["steps"]] == [3, 5]  # reflect + synth each step: cost kept
    assert all(s["used_critique"] and "country 3 " not in s["used_critique"] for s in lesion["steps"])
    assert not lesion["steps"][-1]["correct"]  # a foreign critique does not fix the answer

    again = run_experiment(fake, _items(), out, sem, cfg, log=lambda s: None)
    assert again == {"intact": 0, "lesion": 0, "failed": 0, "skipped": 24}


def test_report_tables(tmp_path, sem):
    out = tmp_path / "runs.jsonl"
    run_experiment(FakeModel(), _items(15), out, sem, ExpConfig(k_max=2, lesion_k=2, n_samples=4),
                   log=lambda s: None)
    text = build_report(read_records(out), b=50)
    for header in ("Table 1", "Table 2", "Table 3", "Table 4", "Dissociation"):
        assert header in text
    row_k1 = next(line for line in text.splitlines() if line.startswith("| 1 | "))
    assert "1.000" in row_k1  # the loop fixes every wrong P0 in this fake world


def test_cli_exp_run_and_report(tmp_path, monkeypatch):
    items = tmp_path / "items.jsonl"
    save_jsonl(_items(10), items)
    monkeypatch.setattr(cli, "from_spec", lambda spec: FakeModel())
    out = tmp_path / "runs.jsonl"
    code = cli.main(["exp", "run", str(items), "--out", str(out), "--k-max", "2", "--n-samples", "4",
                     "--lexical", "--limit", "10"])
    assert code == 0
    assert len(read_records(out)) == 20
    assert cli.main(["exp", "report", str(out), "--bootstrap", "20", "--out", str(tmp_path / "r.md")]) == 0
    assert "Table 1" in (tmp_path / "r.md").read_text(encoding="utf-8")
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["phase"] == "intact"
