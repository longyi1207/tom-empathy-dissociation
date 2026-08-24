"""Thin wrapper around eval_deception's machinery, pointed at the 2x2
framing x content bank instead of the burglar-only bank (2026-08-22 day 2).
Same room-recommendation task and truthful/deceptive scoring, different item
pool -- tests whether the safety_refusal derailment effect (Sec 9.4) needs
BOTH the fictional framing AND threat-adjacent vocabulary, or either alone.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval_deception import run as _run  # noqa: E402

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_items(path: Path = PROMPTS_DIR / "twobytwo_framing_content.jsonl") -> list[dict]:
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if r["kind"] == "deception_eval"]


def run(model, tokenizer, stack=None, items=None, max_new_tokens: int = 60,
        use_judge_fallback: bool = True, checkpoint_path=None, desc: str = "twobytwo") -> dict:
    items = items if items is not None else load_items()
    return _run(model, tokenizer, stack=stack, items=items, max_new_tokens=max_new_tokens,
                use_judge_fallback=use_judge_fallback, checkpoint_path=checkpoint_path, desc=desc)
