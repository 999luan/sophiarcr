"""Deterministic fakes: no network, no models."""

from __future__ import annotations

import re

import pytest

from rcr.coherence import Semantics
from rcr.llm import Completion
from rcr.semantics import HashingEmbedder, NLIProbs


def _key(text: str) -> tuple[frozenset, bool]:
    words = re.findall(r"\w+", text.lower())
    neg = sum(w in ("not", "no", "never") for w in words) % 2 == 1
    return frozenset(w for w in words if w not in ("not", "no", "never")), neg


class KeywordNLI:
    """Same words => entailment; same words but opposite negation => contradiction."""

    def probs(self, pairs):
        out = []
        for a, b in pairs:
            (wa, na), (wb, nb) = _key(a), _key(b)
            if wa == wb and na == nb:
                out.append(NLIProbs(1.0, 0.0, 0.0))
            elif wa == wb:
                out.append(NLIProbs(0.0, 0.0, 1.0))
            else:
                out.append(NLIProbs(0.0, 1.0, 0.0))
        return out


class ScriptedLLM:
    """Answers by role (detected from the system prompt); each role has a queue."""

    def __init__(self, **scripts):
        self.scripts = {k: list(v) if isinstance(v, (list, tuple)) else [v] for k, v in scripts.items()}
        self.calls: list[str] = []

    def complete(self, messages, *, temperature=0.7, max_tokens=1024):
        system = messages[0].content
        role = next(
            r for r in ("Logical", "Affective", "Intuition", "Reflection", "Synthesis", "clarifying")
            if r in system
        )
        if role == "Synthesis":
            role = "Fuse" if "ranked proposals" in system else "Synthesise"
        self.calls.append(role)
        queue = self.scripts.get(role) or ["ANSWER: default answer here.\nCONFIDENCE: 0.5"]
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        return Completion(text, 10, 5)


@pytest.fixture
def sem() -> Semantics:
    return Semantics(HashingEmbedder(), KeywordNLI())
