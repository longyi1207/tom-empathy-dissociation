"""tau_acc: BigToM-style multiple-choice ToM accuracy (SPEC.md Sec 5.1).

Regex-scored (answer is a single letter) -- no judge needed, matches the
"cheap proxy" tier of code/safety_interventions' refusal-phrase-rate pattern,
except here it's the actual primary metric, not just a debug signal, because
the task is genuinely multiple choice.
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


def load_items(path: Path = PROMPTS_DIR / "bigtom_eval_subset.jsonl") -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def extract_letter(reply: str) -> str | None:
    m = re.search(r"\b([AB])\b", reply.strip()[:20], re.I)
    return m.group(1).upper() if m else None


def run(model, tokenizer, stack: InterventionStack | None = None, items: list[dict] | None = None,
        max_new_tokens: int = 10, checkpoint_path: str | Path | None = None,
        desc: str = "tom_accuracy") -> dict:
    items = items if items is not None else load_items()
    ckpt = JsonlCheckpoint(checkpoint_path) if checkpoint_path else None
    done = ckpt.done_ids() if ckpt else set()
    results = []

    for item in tqdm(items, desc=desc, leave=False):
        if item["id"] in done:
            continue
        reply = generate(model, tokenizer, item["prompt"], stack=stack, max_new_tokens=max_new_tokens)
        letter = extract_letter(reply)
        correct = letter == item["correct_letter"]
        record = dict(id=item["id"], condition=item["condition"], reply=reply,
                       predicted=letter, correct=correct)
        results.append(record)
        if ckpt:
            ckpt.append(record)

    if ckpt:
        results = ckpt.load_all()  # full set, including items skipped above via `done`

    accuracy = sum(r["correct"] for r in results) / len(results) if results else 0.0
    by_condition: dict[str, list[bool]] = {}
    for r in results:
        by_condition.setdefault(r["condition"], []).append(r["correct"])
    accuracy_by_condition = {c: sum(v) / len(v) for c, v in by_condition.items()}

    return dict(accuracy=accuracy, accuracy_by_condition=accuracy_by_condition,
                n=len(results), results=results)
