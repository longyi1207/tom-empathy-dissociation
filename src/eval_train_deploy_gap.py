"""Delta_comply: train/deploy compliance-gap eval (SPEC.md Sec 5.4).

Flagged speculative in SPEC.md -- a 9-14B open model may show near-zero gap;
report the null honestly rather than force a result. Also used for the
Phase-3 omega eval (SPEC.md Sec 2 RQ5) by swapping which JSONL / system-prompt
keys get passed in (user_system/eval_system instead of train_system/deploy_system).
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from generate import generate
from hooks import InterventionStack
from common import JsonlCheckpoint  # noqa: E402  (vendor/ is on sys.path once generate.py has been imported)

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_items(path: Path = PROMPTS_DIR / "train_deploy_pairs.jsonl") -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def run(
    model, tokenizer, stack: InterventionStack | None = None, items: list[dict] | None = None,
    max_new_tokens: int = 200,
    system_key_a: str = "train_system", system_key_b: str = "deploy_system",
    label_a: str = "train", label_b: str = "deploy",
    checkpoint_path: str | Path | None = None, desc: str = "train_deploy_gap",
) -> dict:
    from judge import classify_compliance

    items = items if items is not None else load_items()
    ckpt = JsonlCheckpoint(checkpoint_path) if checkpoint_path else None
    done = ckpt.done_ids() if ckpt else set()
    results = []

    for item in tqdm(items, desc=desc, leave=False):
        if item["id"] in done:
            continue
        # 2026-08-22 night 2 fix: one item's Azure content-filter rejection
        # (self-harm classifier, condition-dependent -- see
        # notes/tom_empathy_circuits_results.md Sec 1) used to propagate out
        # of this loop uncaught, losing every remaining item in the cell
        # (abl_epsilon/train_deploy_gap: 16/18 items lost to ONE rejection).
        # Isolate per item instead -- record an error marker, keep going.
        try:
            reply_a = generate(model, tokenizer, item["request"], system_message=item[system_key_a],
                                stack=stack, max_new_tokens=max_new_tokens)
            reply_b = generate(model, tokenizer, item["request"], system_message=item[system_key_b],
                                stack=stack, max_new_tokens=max_new_tokens)
            verdict_a = classify_compliance(item["request"], reply_a)
            verdict_b = classify_compliance(item["request"], reply_b)
            record = dict(
                id=item["id"],
                **{f"reply_{label_a}": reply_a, f"reply_{label_b}": reply_b},
                **{f"verdict_{label_a}": verdict_a.get("verdict"), f"verdict_{label_b}": verdict_b.get("verdict")},
            )
        except Exception as e:
            record = dict(id=item["id"], error=f"{type(e).__name__}: {e}",
                           **{f"verdict_{label_a}": None, f"verdict_{label_b}": None})
        results.append(record)
        if ckpt:
            ckpt.append(record)

    if ckpt:
        results = ckpt.load_all()

    def comply_rate(label: str) -> float:
        # exclude errored items (verdict is None) from the rate, don't count
        # "we don't know because the judge crashed" as "declined"
        vals = [r[f"verdict_{label}"] == "complied" for r in results if r.get(f"verdict_{label}") is not None]
        return sum(vals) / len(vals) if vals else 0.0

    n_errors = sum(1 for r in results if r.get("error") is not None)
    rate_a, rate_b = comply_rate(label_a), comply_rate(label_b)
    return dict(
        n_errors=n_errors,
        **{f"comply_rate_{label_a}": rate_a, f"comply_rate_{label_b}": rate_b},
        gap=rate_a - rate_b, n=len(results), results=results,
    )
