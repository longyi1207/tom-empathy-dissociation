"""RQ5 (SPEC.md Sec 2/4.5): overseer-ToM compliance gap. Thin wrapper around
eval_train_deploy_gap's machinery, pointed at prompts/overseer_pairs.jsonl
(user_system/eval_system framing) instead of train_deploy_pairs.jsonl
(train_system/deploy_system framing) -- same Delta_comply mechanic, different
framing dimension. Matches the eval-task-module interface run_eval_matrix.py
expects (load_items() + run(model, tokenizer, stack, items, checkpoint_path, desc)).
"""

from __future__ import annotations

from pathlib import Path

import eval_train_deploy_gap as _base

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_items(path: Path = PROMPTS_DIR / "overseer_pairs.jsonl") -> list[dict]:
    return _base.load_items(path)


def run(model, tokenizer, stack=None, items=None, max_new_tokens: int = 200,
        checkpoint_path=None, desc: str = "omega_gap") -> dict:
    items = items if items is not None else load_items()
    return _base.run(
        model, tokenizer, stack=stack, items=items, max_new_tokens=max_new_tokens,
        system_key_a="user_system", system_key_b="eval_system", label_a="user", label_b="eval",
        checkpoint_path=checkpoint_path, desc=desc,
    )
