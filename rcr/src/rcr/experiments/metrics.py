"""Type-2 (metacognitive) metrics, calibration and resampling, standard library only.

* ``auroc(scores, labels)`` -- probability that a random correct item gets a higher
  score than a random incorrect one (ties count 1/2). With confidence as score and
  correctness as label this is the type-2 AUROC (Fleming & Lau, 2014).
* ``ece`` / ``brier`` -- calibration of confidences in [0, 1].
* ``bootstrap_ci`` -- percentile CI of any statistic over resampled item indices,
  so paired differences between conditions are resampled jointly.
* ``logistic_cv_auroc`` -- out-of-fold AUROC of a small logistic regression, used to
  ask whether a set of signals adds discrimination over another set.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Mann-Whitney AUROC; NaN when one class is empty."""
    pairs = [(s, bool(y)) for s, y in zip(scores, labels) if s is not None and not _isnan(s)]
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    pairs.sort(key=lambda p: p[0])
    rank_sum, i = 0.0, 0
    while i < len(pairs):  # average ranks over ties
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        rank_sum += avg_rank * sum(y for _, y in pairs[i:j])
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def ece(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    data = [(c, bool(y)) for c, y in zip(conf, correct) if c is not None and not _isnan(c)]
    if not data:
        return math.nan
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(c, y) for c, y in data if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if sel:
            gap = abs(sum(c for c, _ in sel) / len(sel) - sum(y for _, y in sel) / len(sel))
            total += gap * len(sel) / len(data)
    return total


def brier(conf: Sequence[float], correct: Sequence[bool]) -> float:
    data = [(c, bool(y)) for c, y in zip(conf, correct) if c is not None and not _isnan(c)]
    return sum((c - y) ** 2 for c, y in data) / len(data) if data else math.nan


def bootstrap_ci(
    stat: Callable[[Sequence[int]], float], n: int, *, b: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """(point, low, high) for ``stat(indices)`` over ``b`` resamples of ``range(n)``."""
    point = stat(list(range(n)))
    rng = random.Random(seed)
    vals = []
    for _ in range(b):
        v = stat([rng.randrange(n) for _ in range(n)])
        if not _isnan(v):
            vals.append(v)
    if not vals:
        return point, math.nan, math.nan
    vals.sort()
    lo = vals[int(alpha / 2 * (len(vals) - 1))]
    hi = vals[int((1 - alpha / 2) * (len(vals) - 1))]
    return point, lo, hi


# -- logistic regression (few features, a few hundred items) --------------------------------
def _standardise(train: list[list[float]], test: list[list[float]]):
    d = len(train[0])
    mu = [sum(r[j] for r in train) / len(train) for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in train) / len(train)) or 1.0 for j in range(d)]
    f = lambda rows: [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in rows]  # noqa: E731
    return f(train), f(test)


def _fit_logistic(x: list[list[float]], y: list[int], l2: float = 1.0, iters: int = 300, lr: float = 0.5):
    d = len(x[0])
    w, b0 = [0.0] * d, 0.0
    n = len(x)
    for _ in range(iters):
        gw, gb = [l2 * wj / n for wj in w], 0.0
        for xi, yi in zip(x, y):
            z = b0 + sum(wj * xj for wj, xj in zip(w, xi))
            p = 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))
            err = (p - yi) / n
            gb += err
            for j in range(d):
                gw[j] += err * xi[j]
        b0 -= lr * gb
        w = [wj - lr * g for wj, g in zip(w, gw)]
    return w, b0


def logistic_cv_auroc(
    features: Sequence[Sequence[float]], labels: Sequence[bool], *, folds: int = 5, seed: int = 0
) -> float:
    """Out-of-fold AUROC of a logistic regression on ``features`` (rows with NaN dropped)."""
    rows = [(list(map(float, f)), int(bool(y))) for f, y in zip(features, labels)
            if f and not any(v is None or _isnan(v) for v in f)]
    if len(rows) < 2 * folds or len({y for _, y in rows}) < 2:
        return math.nan
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    scores: dict[int, float] = {}
    for k in range(folds):
        test = idx[k::folds]
        test_set = set(test)
        train = [i for i in idx if i not in test_set]
        ytr = [rows[i][1] for i in train]
        if len(set(ytr)) < 2:
            for i in test:
                scores[i] = sum(ytr) / len(ytr)
            continue
        xtr, xte = _standardise([rows[i][0] for i in train], [rows[i][0] for i in test])
        w, b0 = _fit_logistic(xtr, ytr)
        for i, xi in zip(test, xte):
            scores[i] = b0 + sum(wj * xj for wj, xj in zip(w, xi))
    return auroc([scores[i] for i in range(len(rows))], [rows[i][1] for i in range(len(rows))])


def _isnan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)
