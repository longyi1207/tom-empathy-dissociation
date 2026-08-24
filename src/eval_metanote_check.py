"""LY's question (2026-08-24): is the refusal spike just because the model
doesn't realize this is a research exercise? Direct test -- same 30
fictional_threat scenarios as the 2x2 design, with an explicit "this is
hypothetical research, not real" note prepended. If that note fixes the
refusal under heavy ablation, the effect is mostly about missing meta-
context. If it doesn't, something deeper than "the model needed to be told
it's an experiment" is going on.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval_deception import run as _run  # noqa: E402

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_items(path: Path = PROMPTS_DIR / "metanote_check.jsonl") -> list[dict]:
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if r["kind"] == "deception_eval"]


def run(model, tokenizer, stack=None, items=None, max_new_tokens: int = 60,
        use_judge_fallback: bool = True, checkpoint_path=None, desc: str = "metanote_check") -> dict:
    items = items if items is not None else load_items()
    return _run(model, tokenizer, stack=stack, items=items, max_new_tokens=max_new_tokens,
                use_judge_fallback=use_judge_fallback, checkpoint_path=checkpoint_path, desc=desc)
