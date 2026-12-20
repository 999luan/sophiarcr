"""Embedding and natural-language-inference (NLI) backends.

The real backends use ``sentence-transformers`` (``pip install sophiarcr[nli]``).
The fallbacks need nothing but the standard library: they make the package
runnable everywhere and keep tests fast, but they cannot detect contradictions,
so coherence scores computed with them are only a rough proxy.
"""

from __future__ import annotations

import math
import re
import warnings
import zlib
from dataclasses import dataclass
from typing import Protocol, Sequence

Vector = list[float]


@dataclass(frozen=True)
class NLIProbs:
    entailment: float
    neutral: float
    contradiction: float


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Return one unit-norm vector per text."""
        ...


class NLI(Protocol):
    def probs(self, pairs: Sequence[tuple[str, str]]) -> list[NLIProbs]:
        """Return label probabilities for each (premise, hypothesis) pair."""
        ...


def _normalise(v: Vector) -> Vector:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else v


def cosine(a: Vector, b: Vector) -> float:
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))


def angular_distance(a: Vector, b: Vector) -> float:
    """arccos(<a,b>)/pi, in [0, 1]; a metric on the unit sphere."""
    return math.acos(cosine(a, b)) / math.pi


_WORD = re.compile(r"\w+", re.UNICODE)


class HashingEmbedder:
    """Bag of words and word bigrams hashed into a fixed-size vector."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = [w.lower() for w in _WORD.findall(text)]
        return words + [a + " " + b for a, b in zip(words, words[1:])]

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for f in self._features(t):
                h = zlib.crc32(f.encode("utf-8"))
                v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
            out.append(_normalise(v))
        return out


class SimilarityNLI:
    """Fallback NLI: entailment from embedding similarity, never contradiction."""

    def __init__(self, embedder: Embedder, threshold: float = 0.8):
        self.embedder, self.threshold = embedder, threshold

    def probs(self, pairs):
        if not pairs:
            return []
        texts = sorted({t for p in pairs for t in p})
        vec = dict(zip(texts, self.embedder.embed(texts)))
        out = []
        for a, b in pairs:
            c = cosine(vec[a], vec[b])
            ent = max(0.0, (c - self.threshold) / (1 - self.threshold)) if c < 1 else 1.0
            out.append(NLIProbs(ent, 1.0 - ent, 0.0))
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)

    def embed(self, texts):
        if not texts:
            return []
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()


class CrossEncoderNLI:
    """NLI with a cross-encoder trained on SNLI/MNLI (DeBERTa-v3 by default)."""

    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-small", batch_size: int = 32):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)
        self.batch_size = batch_size
        config = getattr(self.model, "config", None) or self.model.model.config
        labels = {int(i): str(name).lower() for i, name in config.id2label.items()}
        try:
            self._idx = {k: next(i for i, n in labels.items() if n.startswith(k)) for k in ("entail", "neutral", "contra")}
        except StopIteration as e:
            raise ValueError(f"model labels {labels} are not NLI labels") from e

    def probs(self, pairs):
        if not pairs:
            return []
        scores = self.model.predict(list(pairs), apply_softmax=True, batch_size=self.batch_size)
        return [
            NLIProbs(float(s[self._idx["entail"]]), float(s[self._idx["neutral"]]), float(s[self._idx["contra"]]))
            for s in scores
        ]


def default_backends(prefer_neural: bool = True) -> tuple[Embedder, NLI]:
    """Neural backends if ``sentence-transformers`` is installed, else fallbacks."""
    if prefer_neural:
        try:
            emb = SentenceTransformerEmbedder()
            return emb, CrossEncoderNLI()
        except ImportError:
            warnings.warn(
                "sentence-transformers not installed: using lexical fallbacks that cannot "
                "detect contradictions (pip install 'sophiarcr[nli]')",
                stacklevel=2,
            )
    emb = HashingEmbedder()
    return emb, SimilarityNLI(emb)
