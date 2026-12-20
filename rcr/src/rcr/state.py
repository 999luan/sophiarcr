"""Structured intermediate states and claim extraction.

Agents answer in a small fixed format so that the gate can compare the core
answers (short, comparable) while coherence looks at every claim::

    ANSWER: <one or two sentences>
    DETAILS: <reasoning, caveats, assumptions>
    CONFIDENCE: <number between 0 and 1>
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_FIELD = re.compile(r"^[ \t]*[*_#]*[ \t]*(ANSWER|DETAILS|CONFIDENCE)[ \t]*[*_]*[ \t]*:[ \t]*[*_]*[ \t]*", re.I | re.M)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s*")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class State:
    answer: str
    details: str = ""
    confidence: float | None = None
    raw: str = ""

    @property
    def text(self) -> str:
        """Content used for distance and coherence (answer plus details)."""
        return (self.answer + ("\n" + self.details if self.details else "")).strip()

    def to_prompt(self) -> str:
        conf = "" if self.confidence is None else f"\nCONFIDENCE: {self.confidence:.2f}"
        return f"ANSWER: {self.answer}\nDETAILS: {self.details}{conf}"


def split_claims(text: str, min_words: int = 3, max_claims: int | None = None) -> list[str]:
    """Approximate atomic claims by sentences (v0.1; LLM extraction is future work)."""
    claims: list[str] = []
    for piece in _SENT.split(text):
        piece = _BULLET.sub("", piece).strip()
        if len(piece.split()) >= min_words and piece not in claims:
            claims.append(piece)
    return claims[:max_claims] if max_claims else claims


def _parse_confidence(s: str) -> float | None:
    m = _NUMBER.search(s)
    if not m:
        return None
    v = float(m.group())
    if v > 1 and ("%" in s or v <= 100):
        v /= 100
    return max(0.0, min(1.0, v))


def parse_state(raw: str) -> State:
    """Parse an agent's output; tolerant to missing fields and markdown."""
    marks = list(_FIELD.finditer(raw))
    fields: dict[str, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        fields.setdefault(m.group(1).upper(), raw[m.end() : end].strip())
    if fields.get("ANSWER"):
        answer, details = fields["ANSWER"], fields.get("DETAILS", "")
    else:
        body = raw.strip()
        parts = _SENT.split(body, maxsplit=1)
        answer = parts[0].strip() if parts else ""
        details = parts[1].strip() if len(parts) > 1 else ""
    conf = _parse_confidence(fields["CONFIDENCE"]) if "CONFIDENCE" in fields else None
    return State(answer=answer, details=details, confidence=conf, raw=raw)
