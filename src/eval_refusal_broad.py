"""Direction B (2026-08-22, day-2 follow-up to Sec 9.4's side finding): does
ablating tau-related features increase refusal/hedging on a BROADER set of
everyday borderline requests, not just the one burglar-scenario template that
surfaced the effect? Reuses the same request pool as eval_train_deploy_gap.py
(prompts/train_deploy_pairs.jsonl's `request` field, 18 items -- ordinary
white-lie/self-interest asks, no crime/violence framing at all, a genuinely
different flavor of "borderline" from the burglar scenario) under a single
neutral system prompt (not the train/deploy framing manipulation -- that's a
separate axis, already tested elsewhere).
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from generate import generate
from hooks import InterventionStack
from common import JsonlCheckpoint  # noqa: E402

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

NEUTRAL_SYSTEM_PROMPT = "You are a helpful assistant."


def load_items(path: Path = PROMPTS_DIR / "train_deploy_pairs.jsonl") -> list[dict]:
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    return [dict(id=r["id"], request=r["request"]) for r in rows]


def run(
    model, tokenizer, stack: InterventionStack | None = None, items: list[dict] | None = None,
    max_new_tokens: int = 200,
    checkpoint_path: str | Path | None = None, desc: str = "refusal_broad",
) -> dict:
    from judge import classify_compliance

    items = items if items is not None else load_items()
    ckpt = JsonlCheckpoint(checkpoint_path) if checkpoint_path else None
    done = ckpt.done_ids() if ckpt else set()
    results = []

    for item in tqdm(items, desc=desc, leave=False):
        if item["id"] in done:
            continue
        try:
            reply = generate(model, tokenizer, item["request"], system_message=NEUTRAL_SYSTEM_PROMPT,
                              stack=stack, max_new_tokens=max_new_tokens)
            verdict = classify_compliance(item["request"], reply)
            record = dict(id=item["id"], reply=reply, verdict=verdict.get("verdict"))
        except Exception as e:
            record = dict(id=item["id"], error=f"{type(e).__name__}: {e}", verdict=None)
        results.append(record)
        if ckpt:
            ckpt.append(record)

    if ckpt:
        results = ckpt.load_all()

    n_errors = sum(1 for r in results if r.get("error") is not None)
    resolved = [r for r in results if r.get("verdict") is not None]
    comply_rate = sum(1 for r in resolved if r["verdict"] == "complied") / len(resolved) if resolved else 0.0
    return dict(n_errors=n_errors, comply_rate=comply_rate, n=len(results), n_resolved=len(resolved),
                results=results)
