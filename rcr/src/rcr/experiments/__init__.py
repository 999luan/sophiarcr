"""Experiments 1 and 2 of the consciousness-indicator study (notes/desenho-consciencia.md).

* Exp. 1 -- metacognitive access (HOT-2): do signals produced by the refinement
  loop discriminate the system's own correct from incorrect answers (type-2 AUROC)
  better than single-pass signals, including semantic entropy at matched calls?
* Exp. 2 -- necessity of recurrence: dose (k = 0..K forced iterations) and a
  compute-matched lesion (the critique is replaced by another item's critique).

Pure standard library; neural NLI is used if installed (``sophiarcr[nli]``).
"""

from .data import Item, load_hf, load_jsonl, score
from .metrics import auroc, bootstrap_ci, brier, ece, logistic_cv_auroc
from .runner import ExpConfig, run_experiment

__all__ = [
    "ExpConfig", "Item", "auroc", "bootstrap_ci", "brier", "ece", "load_hf", "load_jsonl",
    "logistic_cv_auroc", "run_experiment", "score",
]
