"""Auditable record of one call: everything the paper's evaluation needs."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any


def _clean(x: Any) -> Any:
    if is_dataclass(x) and not isinstance(x, type):
        return _clean(asdict(x))
    if isinstance(x, Enum):
        return x.value
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float):
        if math.isinf(x):
            return "inf"
        if math.isnan(x):
            return None
        return round(x, 6)
    return x


@dataclass
class Trace:
    question: str
    memory: list[str]
    proposals: list[dict] = field(default_factory=list)
    initial_state: str = ""
    gate: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    stop_reason: str | None = None
    best_index: int = 0
    kappas: list[float] = field(default_factory=list)
    answer: str = ""
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _clean(asdict(self))

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def append_jsonl(self, path: str | Path) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(self.to_json(indent=None) + "\n")
