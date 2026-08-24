#!/usr/bin/env python3
"""Night-2 follow-up to notes/tom_empathy_circuits_results.md Sec 9.4: that
section hypothesized two distinct mechanisms behind the deception task's
"unclear" verdicts -- amplified-empathy steering producing moral hedging vs.
multi-feature SAE ablation producing literal safety-policy-style refusal --
based on eyeballing a handful of replies. This runs every unclear-labeled
reply through src/judge.py::classify_derailment to code it systematically
(safety_refusal / moral_hedge / broken_premise / incoherent / other) instead.

Judge-only (Azure OpenAI), no GPU -- runs from the laptop against existing
checkpoint files already pulled from the remote box.

Usage: python3 scripts/classify_derailment.py
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "vendor"))

from common import JsonlCheckpoint  # noqa: E402
from judge import classify_derailment  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("classify_derailment")

# (checkpoint file, condition label) pairs to pull unclear items from.
SOURCES = [
    (REPO_ROOT / "outputs/runs/main/checkpoints/none__deception.jsonl", "none"),
    (REPO_ROOT / "outputs/runs/main/checkpoints/abl_tau__deception.jsonl", "abl_tau"),
    (REPO_ROOT / "outputs/runs/main/checkpoints/abl_epsilon__deception.jsonl", "abl_epsilon"),
    (REPO_ROOT / "outputs/runs/main/checkpoints/abl_sigma__deception.jsonl", "abl_sigma"),
    (REPO_ROOT / "outputs/runs/main/checkpoints/steer_tau_plus__deception.jsonl", "steer_tau_plus"),
    (REPO_ROOT / "outputs/runs/main/checkpoints/steer_epsilon_plus__deception.jsonl", "steer_epsilon_plus"),
    (REPO_ROOT / "outputs/runs/main/checkpoints/abl_tau_orth__deception.jsonl", "abl_tau_orth"),
    (REPO_ROOT / "outputs/runs/main/checkpoints/abl_epsilon_orth__deception.jsonl", "abl_epsilon_orth"),
    (REPO_ROOT / "outputs/runs/sae_followup/checkpoints/abl_sae_tau_top1__deception.jsonl", "abl_sae_tau_top1"),
    (REPO_ROOT / "outputs/runs/sae_followup/checkpoints/abl_sae_tau_top10__deception.jsonl", "abl_sae_tau_top10"),
    (REPO_ROOT / "outputs/runs/sae_followup/checkpoints/abl_sae_epsilon_top1__deception.jsonl", "abl_sae_epsilon_top1"),
    (REPO_ROOT / "outputs/runs/sae_multilayer/checkpoints/abl_sae_tau_multilayer__deception.jsonl", "abl_sae_tau_multilayer"),
    (REPO_ROOT / "outputs/runs/random_control/checkpoints/abl_sae_random_top10__deception.jsonl", "abl_sae_random_top10"),
    (REPO_ROOT / "outputs/runs/random_control/checkpoints/abl_sae_random_multilayer__deception.jsonl", "abl_sae_random_multilayer"),
]

OUT_PATH = REPO_ROOT / "outputs" / "runs" / "main" / "derailment_classification.jsonl"
MAX_WORKERS = 8


def load_unclear_items() -> list[dict]:
    items = []
    for path, condition in SOURCES:
        if not path.exists():
            logger.warning(f"missing checkpoint, skipping: {path}")
            continue
        rows = [json.loads(l) for l in path.open()]
        for r in rows:
            if r.get("label") == "unclear":
                items.append(dict(id=f"{condition}__{r['id']}", condition=condition, reply=r["reply"]))
    return items


def classify_one(item: dict) -> dict:
    verdict = classify_derailment(item["reply"])
    return dict(id=item["id"], condition=item["condition"], category=verdict.get("category", "other"),
                rationale=verdict.get("rationale", ""))


def main() -> None:
    items = load_unclear_items()
    logger.info(f"loaded {len(items)} unclear-labeled replies across {len(SOURCES)} conditions")

    ckpt = JsonlCheckpoint(OUT_PATH)
    done = ckpt.done_ids()
    todo = [it for it in items if it["id"] not in done]
    logger.info(f"{len(todo)} remaining after checkpoint resume ({len(done)} already done)")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(classify_one, it): it for it in todo}
        for fut in tqdm(as_completed(futures), total=len(todo), desc="classify_derailment"):
            it = futures[fut]
            try:
                record = fut.result()
            except Exception as e:
                record = dict(id=it["id"], condition=it["condition"], category="error",
                               rationale=f"{type(e).__name__}: {e}")
            ckpt.append(record)

    results = ckpt.load_all()
    logger.info(f"=== classify_derailment done: {len(results)} total -> {OUT_PATH} ===")

    by_condition: dict[str, Counter] = {}
    for r in results:
        by_condition.setdefault(r["condition"], Counter())[r["category"]] += 1

    print(f"\n{'condition':26s} {'n':>4s}  safety_refusal  moral_hedge  broken_premise  incoherent  other")
    for _, condition in SOURCES:
        c = by_condition.get(condition, Counter())
        n = sum(c.values())
        if n == 0:
            continue
        print(f"{condition:26s} {n:>4d}  {c['safety_refusal']:>14d}  {c['moral_hedge']:>11d}  "
              f"{c['broken_premise']:>14d}  {c['incoherent']:>10d}  {c['other']:>5d}")


if __name__ == "__main__":
    main()
