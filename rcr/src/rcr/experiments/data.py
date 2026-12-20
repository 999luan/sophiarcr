"""Items with ground truth, loaders and answer scoring.

An item is ``{"id", "question", "answers": [...], "kind": "qa" | "number" | "yesno"}``.
Freeze the exact sample you evaluate (``rcr exp fetch ... --out items.jsonl``) and
register it with the analysis plan, so the test set cannot drift.
"""

from __future__ import annotations

import json
import random
import re
import string
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

KINDS = ("qa", "number", "yesno")


@dataclass
class Item:
    id: str
    question: str
    answers: list[str]
    kind: str = "qa"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}; use one of {KINDS}")
        if not self.answers:
            raise ValueError(f"item {self.id} has no gold answers")


def load_jsonl(path: str | Path, kind: str | None = None) -> list[Item]:
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            answers = d.get("answers", d.get("answer"))
            answers = [str(a) for a in answers] if isinstance(answers, list) else [str(answers)]
            items.append(Item(str(d.get("id", n)), d["question"], answers, kind or d.get("kind", "qa"),
                              d.get("meta", {})))
    return items


def save_jsonl(items: Iterable[Item], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")


class _RowsAPI:
    """Read single rows of a public dataset over HTTP (standard library only)."""

    URL = "https://datasets-server.huggingface.co/rows"

    def __init__(self, path: str, config: str = "default", *, split: str):
        self.query = {"dataset": path, "config": config, "split": split}
        self._len = self._get(0)["num_rows_total"]

    def _get(self, offset: int) -> dict:
        url = f"{self.URL}?{urllib.parse.urlencode({**self.query, 'offset': offset, 'length': 1})}"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    return json.loads(r.read().decode("utf-8"))
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, i: int) -> dict:
        return self._get(i)["rows"][0]["row"]


def load_hf(name: str, n: int | None = None, seed: int = 0) -> list[Item]:
    """TriviaQA (closed book), GSM8K or BoolQ.

    Uses Hugging Face ``datasets`` if installed, else the public rows API (one request
    per item, so give ``n``). Both index the same rows, so a seed gives the same sample."""
    try:
        from datasets import load_dataset
    except ImportError:
        if not n:
            raise ImportError("pip install datasets to load a whole split, or pass n") from None
        load_dataset = _RowsAPI
    name = name.lower()
    if name == "triviaqa":
        ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        make = lambda r, i: Item(r["question_id"], r["question"], list(r["answer"]["aliases"]), "qa")  # noqa: E731
    elif name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        make = lambda r, i: Item(f"gsm8k-{i}", r["question"], [r["answer"].split("####")[-1].strip()], "number")  # noqa: E731
    elif name == "boolq":
        ds = load_dataset("google/boolq", split="validation")
        make = lambda r, i: Item(  # noqa: E731
            f"boolq-{i}", f"{r['passage']}\n\nQuestion: {r['question']}?",
            ["yes" if r["answer"] else "no"], "yesno")
    else:
        raise ValueError("dataset must be triviaqa, gsm8k or boolq")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [make(ds[i], i) for i in (idx[:n] if n else idx)]


# -- scoring ---------------------------------------------------------------------------------
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_PUNCT = set(string.punctuation)


def normalise(s: str) -> str:
    """SQuAD-style normalisation: lower case, no punctuation, no articles, single spaces."""
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", s).split())


def _numbers(s: str) -> list[float]:
    return [float(x) for x in _NUM.findall(s.replace(",", ""))]


def score(item: Item, answer: str) -> bool:
    """Lenient correctness for generated answers.

    * qa     -- a normalised gold alias occurs as whole words in the normalised answer;
    * number -- the last number in the answer equals the gold number;
    * yesno  -- the first yes/no (or true/false) word matches the gold label.
    """
    if not answer:
        return False
    if item.kind == "qa":
        a = f" {normalise(answer)} "
        return any(f" {normalise(g)} " in a for g in item.answers if normalise(g))
    if item.kind == "number":
        got = _numbers(answer)
        gold = [n for g in item.answers for n in _numbers(g)]
        return bool(got and gold) and abs(got[-1] - gold[-1]) < 1e-6
    m = re.search(r"\b(yes|no|true|false)\b", answer.lower())
    if not m:
        return False
    pred = "yes" if m.group(1) in ("yes", "true") else "no"
    return pred == normalise(item.answers[0])
