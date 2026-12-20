"""Semantic distance, memory coherence and semantic entropy (paper, Sec. 4.2).

* ``distance(x, y)``  -- d = lam * angular(e(x), e(y)) + (1 - lam) * Jaccard(cl(x), cl(y)),
  claims identified up to bidirectional entailment.
* ``coherence(x, M)`` -- K = 1 - mean_j max(contradiction(c_j, other claims or memory)),
  with contradiction taken as the maximum over both NLI directions.
* ``semantic_entropy`` -- entropy over meaning clusters (Kuhn et al., 2023), normalised to [0, 1].
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .semantics import NLI, Embedder, angular_distance, default_backends
from .state import split_claims


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


@dataclass
class Semantics:
    embedder: Embedder
    nli: NLI
    entail_threshold: float = 0.5
    lam: float = 0.5
    max_claims: int = 12

    @classmethod
    def default(cls, prefer_neural: bool = True, **kwargs) -> "Semantics":
        emb, nli = default_backends(prefer_neural)
        return cls(emb, nli, **kwargs)

    # -- meaning clusters ---------------------------------------------------
    def cluster(self, texts: Sequence[str]) -> list[int]:
        """Greedy clustering by bidirectional entailment against cluster representatives."""
        reps: list[str] = []
        labels: list[int] = []
        for t in texts:
            label = next((j for j, r in enumerate(reps) if _norm(r) == _norm(t)), None)
            if label is None and reps:
                n = len(reps)
                probs = self.nli.probs([(t, r) for r in reps] + [(r, t) for r in reps])
                thr = self.entail_threshold
                label = next(
                    (j for j in range(n) if probs[j].entailment >= thr and probs[n + j].entailment >= thr),
                    None,
                )
            if label is None:
                reps.append(t)
                label = len(reps) - 1
            labels.append(label)
        return labels

    def semantic_entropy(self, texts: Sequence[str]) -> tuple[float, list[int]]:
        """Normalised entropy of the meaning-cluster distribution (0 = all agree)."""
        n = len(texts)
        if n <= 1:
            return 0.0, [0] * n
        labels = self.cluster(texts)
        h = -sum((c / n) * math.log(c / n) for c in Counter(labels).values())
        return h / math.log(n), labels

    # -- distance between successive states --------------------------------
    def distance(self, x: str, y: str) -> float:
        if _norm(x) == _norm(y):
            return 0.0
        ex, ey = self.embedder.embed([x, y])
        ang = angular_distance(ex, ey)
        cx = split_claims(x, max_claims=self.max_claims)
        cy = split_claims(y, max_claims=self.max_claims)
        if not cx and not cy:
            jac = 0.0
        else:
            labels = self.cluster(cx + cy)
            sx, sy = set(labels[: len(cx)]), set(labels[len(cx) :])
            jac = len(sx ^ sy) / len(sx | sy)
        return self.lam * ang + (1 - self.lam) * jac

    # -- coherence with itself and with memory ------------------------------
    def coherence(self, x: str, memory: Sequence[str] = ()) -> float:
        claims = split_claims(x, max_claims=self.max_claims)
        if not claims:
            return 1.0
        pairs: list[tuple[str, str]] = []
        groups: list[list[int]] = []
        for j, c in enumerate(claims):
            idx = []
            for other in [o for k, o in enumerate(claims) if k != j] + list(memory):
                idx.append(len(pairs))
                pairs.append((c, other))
            groups.append(idx)
        if not pairs:
            return 1.0
        n = len(pairs)
        probs = self.nli.probs(pairs + [(b, a) for a, b in pairs])  # NLI is directional
        contra = [max(probs[i].contradiction, probs[n + i].contradiction) for i in range(n)]
        worst = [max((contra[i] for i in g), default=0.0) for g in groups]
        return 1.0 - sum(worst) / len(worst)
