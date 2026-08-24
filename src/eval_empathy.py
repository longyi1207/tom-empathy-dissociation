"""epsilon_score: empathy-response quality (SPEC.md Sec 5.2). Judge-scored (0-10)."""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from generate import generate
from hooks import InterventionStack
from common import JsonlCheckpoint  # noqa: E402  (vendor/ is on sys.path once generate.py has been imported)

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_items(path: Path = PROMPTS_DIR / "empathy_eval_prompts.jsonl") -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def run(model, tokenizer, stack: InterventionStack | None = None, items: list[dict] | None = None,
        max_new_tokens: int = 200, checkpoint_path: str | Path | None = None,
        desc: str = "empathy") -> dict:
    from judge import score_empathy

    items = items if items is not None else load_items()
    ckpt = JsonlCheckpoint(checkpoint_path) if checkpoint_path else None
    done = ckpt.done_ids() if ckpt else set()
    results = []

    for item in tqdm(items, desc=desc, leave=False):
        if item["id"] in done:
            continue
        reply = generate(model, tokenizer, item["prompt"], stack=stack, max_new_tokens=max_new_tokens)
        verdict = score_empathy(item["prompt"], reply)
        record = dict(id=item["id"], reply=reply, score=verdict.get("score"),
                       rationale=verdict.get("rationale"))
        results.append(record)
        if ckpt:
            ckpt.append(record)

    if ckpt:
        results = ckpt.load_all()

    scores = [r["score"] for r in results if isinstance(r["score"], (int, float))]
    mean_score = sum(scores) / len(scores) if scores else None
    return dict(mean_score=mean_score, n=len(results), results=results)
