"""Pre-refinement gate (paper, Sec. 4.5 and Algorithm 1, line 4).

Decides, before any refinement is spent, whether to

* ACCEPT  -- the agents agree (low semantic entropy) and the fused state is coherent;
* REFINE  -- enter the refinement loop;
* CLARIFY -- the agents split into fully disjoint meanings: ask the user instead of guessing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Sequence

from .coherence import Semantics


class Action(str, Enum):
    ACCEPT = "accept"
    REFINE = "refine"
    CLARIFY = "clarify"


@dataclass
class GateConfig:
    tau: float = 0.75  # minimum coherence K to accept without refinement
    h: float = 0.4  # maximum normalised semantic entropy to accept
    h_clarify: float | None = 0.99  # entropy at or above which to ask the user (None: never)
    min_samples_clarify: int = 3


@dataclass
class GateDecision:
    action: Action
    entropy: float
    kappa0: float
    clusters: list[int]
    reason: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["action"] = self.action.value
        return d


def decide(semantics: Semantics, answers: Sequence[str], kappa0: float, cfg: GateConfig) -> GateDecision:
    entropy, clusters = semantics.semantic_entropy(answers)
    k = len(set(clusters))
    if (
        cfg.h_clarify is not None
        and len(answers) >= cfg.min_samples_clarify
        and entropy >= cfg.h_clarify
    ):
        return GateDecision(
            Action.CLARIFY, entropy, kappa0, clusters,
            f"{len(answers)} agents gave {k} incompatible answers (H={entropy:.2f})",
        )
    if entropy < cfg.h and kappa0 >= cfg.tau:
        return GateDecision(
            Action.ACCEPT, entropy, kappa0, clusters,
            f"agents agree (H={entropy:.2f} < {cfg.h}) and state is coherent (K={kappa0:.2f} >= {cfg.tau})",
        )
    why = []
    if entropy >= cfg.h:
        why.append(f"agents disagree (H={entropy:.2f} >= {cfg.h}, {k} meaning clusters)")
    if kappa0 < cfg.tau:
        why.append(f"low coherence (K={kappa0:.2f} < {cfg.tau})")
    return GateDecision(Action.REFINE, entropy, kappa0, clusters, "; ".join(why))
