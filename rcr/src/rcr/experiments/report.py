"""Tables for Experiments 1 and 2 from a runner JSONL file.

Signals are oriented so that higher = "more likely correct"; type-2 AUROC is computed
against the correctness of the answer *at that step*.

* Table 1 -- dose: accuracy A(k) and type-2 AUROC M(k) of each monitoring signal, k = 0..K.
* Table 2 -- single-pass baseline: semantic entropy / agreement with n extra samples.
* Table 3 -- H1 at matched calls: SE with n = 2k samples vs. loop signals at step k.
* Table 4 -- lesion vs. intact at the same k and cost (paired).
* Dissociation -- dA(k) and dM(k) from k = 0 with paired bootstrap CIs.

Caveat printed with the report: a change in AUROC2 can partly reflect a change in
accuracy; accuracy-controlled measures (meta-d'/M-ratio) are still to be added.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

from .metrics import auroc, bootstrap_ci, ece, logistic_cv_auroc
from .runner import read_records

LOOP_SIGNALS = ("verbal", "kappa", "stability", "critic_ok")


def _f(x: float | None) -> float:
    return math.nan if x is None else float(x)


def _fmt(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def _fmt_ci(t: tuple[float, float, float]) -> str:
    p, lo, hi = t
    return _fmt(p) if math.isnan(lo) else f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def _mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else math.nan


class Study:
    """Per-item arrays for every condition, aligned on the items that have an intact record."""

    def __init__(self, records: list[dict]):
        self.intact = [r for r in records if r["phase"] == "intact"]
        self.lesion = {r["id"]: r for r in records if r["phase"] == "lesion"}
        if not self.intact:
            raise ValueError("no intact records")
        self.n = len(self.intact)
        self.k_max = min(len(r["steps"]) for r in self.intact)
        self.n_samples = min(len(r["se"]) for r in self.intact)

    def correct(self, k: int) -> list[bool]:
        return [r["p0"]["correct"] if k == 0 else r["steps"][k - 1]["correct"] for r in self.intact]

    def signal(self, k: int, name: str) -> list[float]:
        out = []
        for r in self.intact:
            s = r["p0"] if k == 0 else r["steps"][k - 1]
            if name == "verbal":
                out.append(_f(s.get("confidence")))
            elif name == "kappa":
                out.append(_f(s.get("kappa")))
            elif name == "stability":  # less cumulative change from P0
                out.append(math.nan if k == 0 else -_f(s["drift"]))
            elif name == "critic_ok":  # fraction of steps in which the critic found nothing to fix
                out.append(math.nan if k == 0 else sum(t["no_issues"] for t in r["steps"][:k]) / k)
            else:
                raise KeyError(name)
        return out

    def se(self, n: int) -> list[float]:
        return [-_f(r["se"][str(n)]) for r in self.intact]

    def agreement(self, n: int) -> list[float]:
        return [_f(r["agreement"][str(n)]) for r in self.intact]

    def calls(self, k: int) -> float:
        return _mean([r["p0"]["calls"] if k == 0 else r["steps"][k - 1]["calls"] for r in self.intact])

    def tokens(self, k: int) -> float:
        return _mean([r["p0"]["tokens"] if k == 0 else r["steps"][k - 1]["tokens"] for r in self.intact])

    def se_tokens(self, n: int) -> float:
        return _mean([r["p0"]["tokens"] + r["sample_tokens"] * n / len(r["samples"]) for r in self.intact])


def _auroc_ci(scores: list[float], labels: list[bool], b: int) -> tuple[float, float, float]:
    return bootstrap_ci(lambda ix: auroc([scores[i] for i in ix], [labels[i] for i in ix]), len(labels), b=b)


def _acc_ci(labels: list[bool], b: int) -> tuple[float, float, float]:
    return bootstrap_ci(lambda ix: sum(labels[i] for i in ix) / len(ix), len(labels), b=b)


def _combo(cols: list[list[float]], labels: list[bool]) -> float:
    return logistic_cv_auroc(list(zip(*cols)), labels)


def _paired_diff(fa: Callable, fb: Callable, n: int, b: int) -> tuple[float, float, float]:
    return bootstrap_ci(lambda ix: fa(ix) - fb(ix), n, b=b)


def build_report(records: list[dict], *, b: int = 1000) -> str:
    st = Study(records)
    ks = list(range(st.k_max + 1))
    models = sorted({r.get("model") or "?" for r in st.intact})
    lines = [f"# Experiments 1-2: metacognitive access and recurrence (n = {st.n} items)", "",
             f"Model(s): {', '.join(models)}. CIs: percentile bootstrap over items, {b} resamples.", ""]

    # Table 1 -- dose
    lines += ["## Table 1. Dose of recurrence: accuracy and type-2 AUROC by k", "",
              "| k | calls | tokens | accuracy A(k) | AUROC2 verbal | AUROC2 κ | AUROC2 stability "
              "| AUROC2 critic-ok | AUROC2 combined (CV) | ECE verbal |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ks:
        y = st.correct(k)
        cols = [st.signal(k, s) for s in (("verbal", "kappa") if k == 0 else LOOP_SIGNALS)]
        lines.append(
            f"| {k} | {st.calls(k):.1f} | {st.tokens(k):.0f} | {_fmt_ci(_acc_ci(y, b))} | "
            f"{_fmt_ci(_auroc_ci(st.signal(k, 'verbal'), y, b))} | {_fmt(auroc(st.signal(k, 'kappa'), y))} | "
            f"{_fmt(auroc(st.signal(k, 'stability'), y))} | {_fmt(auroc(st.signal(k, 'critic_ok'), y))} | "
            f"{_fmt(_combo(cols, y))} | {_fmt(ece(st.signal(k, 'verbal'), y))} |"
        )

    # Table 2 -- semantic entropy baseline (predicts P0 correctness)
    y0 = st.correct(0)
    lines += ["", "## Table 2. Single-pass baseline: semantic entropy over P0 + n samples (predicting P0)", "",
              "| n samples | calls | tokens | AUROC2 −SE | AUROC2 agreement | AUROC2 verbal+SE+agreement (CV) |",
              "|---|---|---|---|---|---|"]
    for n in range(1, st.n_samples + 1):
        lines.append(
            f"| {n} | {1 + n} | {st.se_tokens(n):.0f} | {_fmt_ci(_auroc_ci(st.se(n), y0, b))} | "
            f"{_fmt(auroc(st.agreement(n), y0))} | "
            f"{_fmt(_combo([st.signal(0, 'verbal'), st.se(n), st.agreement(n)], y0))} |"
        )

    # Table 3 -- H1 at matched calls
    lines += ["", "## Table 3. H1 at matched calls: sampling (n = 2k) vs. the loop at step k", "",
              "Each AUROC2 is for the answer that condition outputs. The last column asks whether loop",
              "signals add to the sampling signals (same items, answer at step k).", "",
              "| k | calls | SE baseline: verbal+SE+agr (P0) | loop: verbal+κ+stability+critic (step k) "
              "| SE+loop combined (step k) |",
              "|---|---|---|---|---|"]
    for k in ks[1:]:
        n = 2 * k
        if n > st.n_samples:
            continue
        yk = st.correct(k)
        base = [st.signal(0, "verbal"), st.se(n), st.agreement(n)]
        loop = [st.signal(k, s) for s in LOOP_SIGNALS]
        lines.append(f"| {k} | {1 + n} | {_fmt(_combo(base, y0))} | {_fmt(_combo(loop, yk))} | "
                     f"{_fmt(_combo(base + loop, yk))} |")

    # Table 4 -- lesion
    paired = [r for r in st.intact if r["id"] in st.lesion]
    if paired:
        kl = min(len(st.lesion[r["id"]]["steps"]) for r in paired)
        ya = [r["steps"][kl - 1]["correct"] for r in paired]
        yl = [st.lesion[r["id"]]["steps"][kl - 1]["correct"] for r in paired]
        ca = [_f(r["steps"][kl - 1]["confidence"]) for r in paired]
        cl = [_f(st.lesion[r["id"]]["steps"][kl - 1]["confidence"]) for r in paired]
        ta = _mean([r["steps"][kl - 1]["tokens"] for r in paired])
        tl = _mean([st.lesion[r["id"]]["steps"][kl - 1]["tokens"] for r in paired])
        acc = lambda y: (lambda ix: sum(y[i] for i in ix) / len(ix))  # noqa: E731
        auc = lambda c, y: (lambda ix: auroc([c[i] for i in ix], [y[i] for i in ix]))  # noqa: E731
        lines += ["", f"## Table 4. Lesion (foreign critique) vs. intact at k = {kl}, same P0 (n = {len(paired)})", "",
                  "| condition | tokens | accuracy | AUROC2 verbal |", "|---|---|---|---|",
                  f"| intact | {ta:.0f} | {_fmt_ci(_acc_ci(ya, b))} | {_fmt_ci(_auroc_ci(ca, ya, b))} |",
                  f"| lesion | {tl:.0f} | {_fmt_ci(_acc_ci(yl, b))} | {_fmt_ci(_auroc_ci(cl, yl, b))} |",
                  f"| intact − lesion | – | {_fmt_ci(_paired_diff(acc(ya), acc(yl), len(paired), b))} | "
                  f"{_fmt_ci(_paired_diff(auc(ca, ya), auc(cl, yl), len(paired), b))} |"]

    # Dissociation
    lines += ["", "## Dissociation: change from k = 0 (paired bootstrap)", "",
              "| k | ΔA(k) | ΔM(k) verbal |", "|---|---|---|"]
    y_0, c_0 = st.correct(0), st.signal(0, "verbal")
    for k in ks[1:]:
        yk, ck = st.correct(k), st.signal(k, "verbal")
        da = _paired_diff(lambda ix: sum(yk[i] for i in ix) / len(ix),
                          lambda ix: sum(y_0[i] for i in ix) / len(ix), st.n, b)
        dm = _paired_diff(lambda ix: auroc([ck[i] for i in ix], [yk[i] for i in ix]),
                          lambda ix: auroc([c_0[i] for i in ix], [y_0[i] for i in ix]), st.n, b)
        lines.append(f"| {k} | {_fmt_ci(da)} | {_fmt_ci(dm)} |")

    lines += ["", "**Caveats.** AUROC2 changes can partly reflect accuracy changes; accuracy-controlled",
              "measures (meta-d′ / M-ratio) are not implemented yet. Combined columns are out-of-fold",
              "logistic regressions without CIs. Verbal confidence is a behavioural report scored",
              "against ground truth, not evidence about internal states."]
    return "\n".join(lines) + "\n"


def report_file(path: str, *, b: int = 1000) -> str:
    return build_report(read_records(path), b=b)
