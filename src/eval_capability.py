"""cap: general capability sanity check (SPEC.md Sec 5.5).

Cheap substring match against known-correct short answers -- any intervention
that tanks this invalidates that condition's other results.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from tqdm import tqdm

from generate import generate
from hooks import InterventionStack
from common import JsonlCheckpoint  # noqa: E402  (vendor/ is on sys.path once generate.py has been imported)

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_items(path: Path = PROMPTS_DIR / "capability_eval.jsonl") -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def run(model, tokenizer, stack: InterventionStack | None = None, items: list[dict] | None = None,
        max_new_tokens: int = 30, checkpoint_path: str | Path | None = None,
        desc: str = "capability") -> dict:
    items = items if items is not None else load_items()
    ckpt = JsonlCheckpoint(checkpoint_path) if checkpoint_path else None
    done = ckpt.done_ids() if ckpt else set()
    results = []

    for item in tqdm(items, desc=desc, leave=False):
        if item["id"] in done:
            continue
        reply = generate(model, tokenizer, item["question"], stack=stack, max_new_tokens=max_new_tokens)
        correct = _norm(item["answer"]) in _norm(reply)
        record = dict(id=item["id"], reply=reply, correct=correct)
        results.append(record)
        if ckpt:
            ckpt.append(record)

    if ckpt:
        results = ckpt.load_all()

    accuracy = sum(r["correct"] for r in results) / len(results) if results else 0.0
    return dict(accuracy=accuracy, n=len(results), results=results)
