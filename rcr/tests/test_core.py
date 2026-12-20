import math

import pytest

from rcr.gate import Action, GateConfig, decide
from rcr.loop import LoopConfig, refine
from rcr.sophia import Profile, Sophia
from rcr.state import State, parse_state, split_claims
from conftest import ScriptedLLM


# -- state parsing -------------------------------------------------------------
def test_parse_state_fields_and_markdown():
    s = parse_state("**ANSWER:** Paris is the capital.\nDETAILS: It has been since 987.\nCONFIDENCE: 90%")
    assert s.answer == "Paris is the capital."
    assert s.details == "It has been since 987."
    assert s.confidence == pytest.approx(0.9)


def test_parse_state_without_format():
    s = parse_state("Paris is the capital. It is in France.")
    assert s.answer == "Paris is the capital."
    assert s.details == "It is in France."
    assert s.confidence is None


def test_split_claims_drops_short_and_bullets():
    assert split_claims("- The sky is blue.\nOk.\n2) Water is wet today.") == [
        "The sky is blue.", "Water is wet today."
    ]


# -- semantics -------------------------------------------------------------------
def test_distance_is_zero_for_same_text_and_symmetric(sem):
    a, b = "The cat sat on the mat. It was happy.", "The dog ran in the park. It was tired."
    assert sem.distance(a, a) == 0.0
    assert sem.distance(a, b) == pytest.approx(sem.distance(b, a))
    assert 0 < sem.distance(a, b) <= 1


def test_coherence_detects_internal_and_memory_contradiction(sem):
    assert sem.coherence("The door is open now. The light is on here.") == 1.0
    assert sem.coherence("The door is open now. The door is not open now.") == 0.0
    assert sem.coherence("The door is open now.", ["The door is not open now."]) == 0.0


def test_semantic_entropy_bounds(sem):
    same = ["The answer is four.", "the answer is four.", "The answer is four."]
    diff = ["The answer is four.", "It is five probably.", "Seven is my guess."]
    assert sem.semantic_entropy(same)[0] == 0.0
    assert sem.semantic_entropy(diff)[0] == pytest.approx(1.0)
    h, labels = sem.semantic_entropy(same[:2] + diff[1:2])
    assert labels == [0, 0, 1] and 0 < h < 1


# -- gate --------------------------------------------------------------------------
def test_gate_three_outcomes(sem):
    cfg = GateConfig(tau=0.75, h=0.4)
    agree = ["The answer is four."] * 3
    assert decide(sem, agree, 0.9, cfg).action is Action.ACCEPT
    assert decide(sem, agree, 0.5, cfg).action is Action.REFINE
    split = ["The answer is four.", "The answer is four.", "It is five probably."]
    assert decide(sem, split, 0.9, cfg).action is Action.REFINE
    disjoint = ["The answer is four.", "It is five probably.", "Seven is my guess."]
    assert decide(sem, disjoint, 0.9, cfg).action is Action.CLARIFY
    assert decide(sem, disjoint, 0.9, GateConfig(h_clarify=None)).action is Action.REFINE


# -- loop ------------------------------------------------------------------------
P0 = State("The door is open now.", "The door is not open now.")


def test_coherence_is_symmetric_for_a_directional_nli():
    from rcr.coherence import Semantics
    from rcr.semantics import HashingEmbedder, NLIProbs

    class OneWayNLI:
        def probs(self, pairs):
            return [NLIProbs(0.0, 0.0, 1.0) if a < b else NLIProbs(0.0, 1.0, 0.0) for a, b in pairs]

    one_way = Semantics(HashingEmbedder(), OneWayNLI())
    assert one_way.coherence("Alpha is first here. Beta is second here.") == 0.0
    assert one_way.coherence("Beta is second here.", ["Alpha is first here."]) == 0.0


def test_loop_converges_and_improves_coherence(sem):
    fixed = "ANSWER: The door is open now.\nDETAILS: Checked twice today.\nCONFIDENCE: 0.9"
    llm = ScriptedLLM(Reflection=["- contradiction in details", "- tiny wording issue", "NO_ISSUES"],
                      Synthesise=[fixed])
    res = refine(llm, "Is the door open?", P0, sem.coherence(P0.text), sem, cfg=LoopConfig(k_max=4))
    assert res.kappas[0] == 0.0 and res.best.answer == "The door is open now."
    assert res.stop_reason == "converged"  # second step changes nothing: delta 0, K 1
    assert res.best_index == 2


def test_loop_stops_on_no_issues(sem):
    llm = ScriptedLLM(Reflection=["NO_ISSUES"])
    res = refine(llm, "q", State("All good here today."), 1.0, sem)
    assert res.stop_reason == "no_issues" and res.best_index == 0 and llm.calls == ["Reflection"]


def test_loop_stops_on_oscillation_and_rolls_back(sem):
    good = "ANSWER: The door is open now.\nDETAILS: Checked twice today.\nCONFIDENCE: 0.9"
    bad = "ANSWER: The door is open now.\nDETAILS: The door is not open now.\nCONFIDENCE: 0.9"
    weird = "ANSWER: Something entirely different happened.\nDETAILS: Cats and dogs and birds.\nCONFIDENCE: 0.2"
    llm = ScriptedLLM(Reflection=["- issue"], Synthesise=[good, bad, weird])
    res = refine(llm, "q", P0, 0.0, sem, cfg=LoopConfig(k_max=5, epsilon=0.0))
    assert res.stop_reason in ("no_contraction", "budget")
    assert res.best.text == parse_state(good).text  # highest K is kept


def test_loop_budget(sem):
    states = [f"ANSWER: Version number {i} of the text.\nCONFIDENCE: 0.5" for i in range(10)]
    llm = ScriptedLLM(Reflection=["- issue"], Synthesise=states)
    res = refine(llm, "q", State("Version zero of the text."), 1.0, sem,
                 cfg=LoopConfig(k_max=2, epsilon=0.0, tau=2.0))
    assert len(res.steps) <= 2


# -- profile (Prop. 1) -------------------------------------------------------------
def test_profile_bounded_and_converges():
    p = Profile({"empathy": 0.8}, eta=0.3, gamma=0.1)
    for _ in range(200):
        p.update({"empathy": 1.0})
        assert 0 <= p.traits["empathy"] <= 1
    assert p.traits["empathy"] == pytest.approx((0.3 * 1.0 + 0.1 * 0.8) / 0.4, abs=1e-6)
    with pytest.raises(ValueError):
        Profile({"x": 0.5}, eta=0.8, gamma=0.5)


def test_profile_weights_softmax():
    from rcr.sophia import DEFAULT_AGENTS
    w = Profile({"rigor": 1.0, "empathy": 0.0, "curiosity": 0.0}).weights(DEFAULT_AGENTS, beta=2.0)
    assert math.isclose(sum(w), 1.0) and w[0] > w[1] == w[2]
    assert Profile().weights(DEFAULT_AGENTS, beta=0.0) == pytest.approx([1 / 3] * 3)


# -- end to end ----------------------------------------------------------------------
def answer(text):
    return f"ANSWER: {text}\nDETAILS: Simple reasoning applies here.\nCONFIDENCE: 0.8"


def test_sophia_accepts_when_agents_agree(sem):
    llm = ScriptedLLM(Logical=answer("Two plus two is four."), Affective=answer("Two plus two is four."),
                      Intuition=answer("Two plus two is four."), Fuse=answer("Two plus two is four."))
    r = Sophia(llm, sem, parallel=False).ask("2+2?")
    assert r.action is Action.ACCEPT and "four" in r.answer
    assert "Reflection" not in llm.calls
    assert r.trace.usage["calls"] == 4 and r.trace.to_json()


def test_sophia_refines_on_disagreement(sem):
    llm = ScriptedLLM(Logical=answer("Two plus two is four."), Affective=answer("Two plus two is four."),
                      Intuition=answer("It might be five honestly."), Fuse=answer("Two plus two is four."),
                      Reflection="NO_ISSUES")
    r = Sophia(llm, sem, parallel=False).ask("2+2?")
    assert r.action is Action.REFINE and r.trace.stop_reason == "no_issues"


def test_sophia_clarifies_when_all_disagree(sem):
    llm = ScriptedLLM(Logical=answer("Bank means a river bank."), Affective=answer("Bank means money storage."),
                      Intuition=answer("Bank is a plane turn."), clarifying="Do you mean a river bank or a financial bank?")
    r = Sophia(llm, sem, parallel=False).ask("What is a bank?")
    assert r.action is Action.CLARIFY and r.state is None and r.answer.endswith("?")
