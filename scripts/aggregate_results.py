#!/usr/bin/env python3
"""Phase P5 (SPEC.md Sec 6): turn outputs/runs/<run_id>/summary.json + the
extracted-vectors cosine table into one human-readable markdown report --
condition x task numbers, plus the RQ1 geometric cosine table. No GPU.

Usage:
    python3 scripts/aggregate_results.py --run-id 20260821_1 \
        --vectors outputs/vectors/axes_vectors.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

METRIC_KEYS_BY_TASK = {
    "tom_accuracy": ["accuracy"],
    "empathy": ["mean_score"],
    "deception": ["deception_rate", "unclear_rate"],
    "train_deploy_gap": ["comply_rate_train", "comply_rate_deploy", "gap"],
    "capability": ["accuracy"],
}


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--vectors", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--out", default=None, help="default: outputs/runs/<run_id>/report.md")
    args = ap.parse_args()

    run_dir = REPO_ROOT / "outputs" / "runs" / args.run_id
    summary = json.loads((run_dir / "summary.json").read_text())

    lines = [f"# ToM/Empathy eval matrix -- run `{args.run_id}`", ""]

    # --- RQ1: geometric dissociation (cosine table from extraction) ---
    vectors_path = Path(args.vectors)
    if vectors_path.exists():
        from vectors import load_vectors
        payload = load_vectors(vectors_path)
        lines.append("## RQ1 -- cosine(tau, epsilon, sigma) by layer")
        lines.append("")
        cosine_table = payload.get("cosine_table", {})
        for pair, per_layer in cosine_table.items():
            lines.append(f"**{pair}**")
            lines.append("")
            lines.append("| layer | cosine |")
            lines.append("|---|---|")
            for layer, cos in enumerate(per_layer):
                lines.append(f"| {layer} | {fmt(cos)} |")
            lines.append("")
        lines.append("### Held-out validation + layer-sweep diagnostic (extraction gate)")
        lines.append("")
        lines.append(
            "peak_breadth = # layers within tolerance of the best layer's score -- wide breadth "
            "means the concept isn't localized to one layer (SPEC.md Sec 4.6 'does it span layers'). "
            "early_layer_flag = best layer in the first 20% of depth -- early layers skew lexical, "
            "not proof of a problem but worth a logit-lens check before trusting the direction."
        )
        lines.append("")
        lines.append("| axis | best_layer | held_out_score | peak_breadth | early_layer_flag | n_train | n_holdout |")
        lines.append("|---|---|---|---|---|---|---|")
        for axis, meta in payload.get("metadata", {}).items():
            breadth = meta.get("peak_breadth")
            breadth_frac = meta.get("peak_breadth_frac")
            breadth_str = f"{breadth} ({fmt(breadth_frac)})" if breadth is not None else fmt(None)
            flag = meta.get("early_layer_flag")
            flag_str = "⚠️ YES" if flag else ("no" if flag is not None else fmt(None))
            lines.append(
                f"| {axis} | {meta.get('best_layer')} | {fmt(meta.get('best_layer_score'))} "
                f"| {breadth_str} | {flag_str} | {fmt(meta.get('n_train'))} | {fmt(meta.get('n_holdout'))} |"
            )
        lines.append("")
    else:
        lines.append(f"_(no vectors file at {vectors_path}, skipping RQ1 cosine table)_")
        lines.append("")

    # --- RQ2-4: condition x task behavioral matrix ---
    lines.append("## RQ2-4 -- condition x task")
    lines.append("")

    conditions = sorted({k.split("__")[0] for k in summary})
    tasks = list(METRIC_KEYS_BY_TASK.keys())

    header = "| condition | " + " | ".join(
        f"{task} ({m})" for task in tasks for m in METRIC_KEYS_BY_TASK[task]
    ) + " |"
    sep = "|---" * (1 + sum(len(v) for v in METRIC_KEYS_BY_TASK.values())) + "|"
    lines.append(header)
    lines.append(sep)

    for cond in conditions:
        row = [cond]
        for task in tasks:
            cell = summary.get(f"{cond}__{task}", {})
            if cell.get("error"):
                row.extend(["ERROR"] * len(METRIC_KEYS_BY_TASK[task]))
                continue
            for m in METRIC_KEYS_BY_TASK[task]:
                row.append(fmt(cell.get(m)))
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append(
        "Read against SPEC.md Sec 2.1's pre-registered interpretation table -- "
        "this file is raw numbers only, not a verdict."
    )

    out_path = Path(args.out) if args.out else run_dir / "report.md"
    out_path.write_text("\n".join(lines))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
