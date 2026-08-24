#!/usr/bin/env python3
"""Phase P4 (SPEC.md Sec 5+6): run the full eval matrix -- every intervention
condition in config.yaml x every eval task -- against the real model, with
per-item checkpointing so a crash/SSH-drop/preemption on the shared AML box
loses at most one in-flight generation, not the whole run.

Re-running this script is itself the resume mechanism: each eval_*.run()
skips items already present in its own checkpoint JSONL (common.JsonlCheckpoint),
so restarting after a kill just fast-skips everything already done. No
separate condition/task-level resume bookkeeping needed.

Usage (on the GPU box, after extract_axes.py has produced the vectors file):
    CUDA_VISIBLE_DEVICES=6,7 python3 scripts/run_eval_matrix.py \
        --run-id 20260821_1 \
        --vectors outputs/vectors/axes_vectors.pt

Local dry run against the smoke-test vectors (no GPU, sanity-checks wiring only):
    python3 scripts/run_eval_matrix.py --run-id smoke_dry \
        --vectors outputs/vectors/smoke_axes_vectors.pt --device cpu \
        --model Qwen/Qwen2.5-0.5B-Instruct --n-per-task 2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO_ROOT / "vendor"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_eval_matrix")

# SPEC.md "Locked compute" escalation rule -- must match extract_axes.py's gate.
TAU_VALIDATION_GATE = 0.65

TASKS = ["tom_accuracy", "empathy", "deception", "train_deploy_gap", "capability"]


def load_task_module(name: str):
    import importlib
    return importlib.import_module(f"eval_{name}")


def build_stack(intervention_name: str, spec: dict, vectors_payload: dict):
    """Translate one config.yaml `interventions.<name>` entry into an
    InterventionStack, using the layer each axis was actually validated at
    (vectors_payload['metadata'][axis]['best_layer']), not a hardcoded layer.

    Two spec shapes:
    - single-axis (original): {"type": ..., "axis": "tau", "alpha": ...}
    - multi-axis (2026-08-22 SAE follow-up): {"type": ..., "axes": ["a","b",...],
      "alpha": ...} -- applies the same edit_type sequentially for each axis,
      all sharing one InterventionStack. This approximates rank-K subspace
      removal by K sequential rank-1 removals (each computed against the
      already-partially-edited residual) -- not identical to a true joint
      projection, but a reasonable, easy-to-implement approximation for an
      exploratory test (see src/build_sae_directions.py, sae_tau_top10_f*).
    """
    from hooks import InterventionStack, EditSpec

    if not spec:  # "none" / baseline
        return None

    edit_type = spec["type"]
    alpha = spec.get("alpha", 1.0)
    axes = spec["axes"] if "axes" in spec else [spec["axis"]]

    stack = InterventionStack()
    for axis in axes:
        layer = vectors_payload["metadata"][axis]["best_layer"]
        vector = vectors_payload["vectors"][axis][layer]
        stack.vectors[axis] = {layer: vector}
        stack.edits.append(EditSpec(type=edit_type, axis=axis, layer=layer, alpha=alpha))
    return stack


def run_condition_task(model, tokenizer, condition_name, stack, task_name, mod, items_dir,
                        n_per_task: int | None, ckpt_dir: Path) -> dict:
    checkpoint_path = ckpt_dir / f"{condition_name}__{task_name}.jsonl"
    items = mod.load_items()
    if n_per_task is not None:
        items = items[:n_per_task]

    kwargs = dict(stack=stack, items=items, checkpoint_path=checkpoint_path,
                  desc=f"{condition_name}/{task_name}")
    t0 = time.time()
    result = mod.run(model, tokenizer, **kwargs)
    dt = time.time() - t0

    n_done = len(items)
    logger.info(f"[{condition_name} / {task_name}] n={n_done} done in {dt:.0f}s -> {checkpoint_path.name}")
    return result


def write_manifest(out_dir: Path, args, cfg: dict, model_name: str, device, dtype, vectors_payload: dict) -> None:
    """Freeze everything needed to reproduce this run: config, model/device,
    vector-extraction metadata, env/version info, git commit. Same role as
    shortcut_forensics' 'frozen config per run_id' -- SPEC.md's artifact-
    completeness requirement, not optional bookkeeping.
    """
    import os
    import platform
    import subprocess
    import sys as _sys

    def _try(fn, default="unknown"):
        try:
            return fn()
        except Exception:
            return default

    manifest = dict(
        run_id=args.run_id,
        created_utc=__import__("datetime").datetime.utcnow().isoformat() + "Z",
        model_name=model_name,
        device=str(device),
        dtype=str(dtype),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"),
        hostname=_try(platform.node),
        python_version=_sys.version,
        torch_version=_try(lambda: __import__("torch").__version__),
        transformers_version=_try(lambda: __import__("transformers").__version__),
        git_commit=_try(lambda: subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()),
        git_dirty=_try(lambda: bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())),
        vectors_path=str(Path(args.vectors).resolve()),
        vectors_model_name=vectors_payload.get("model_name"),
        vectors_metadata={k: v for k, v in vectors_payload.get("metadata", {}).items()},
        n_per_task_cap=args.n_per_task,
        force_flag=args.force,
        config=cfg,  # frozen copy of the exact config.yaml used
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info(f"wrote {out_dir / 'manifest.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    ap.add_argument("--vectors", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--model", default=None, help="override config model.name")
    ap.add_argument("--device", default=None, help="override config model.device")
    ap.add_argument("--n-per-task", type=int, default=None,
                     help="cap items per (condition, task) -- dry runs / dev only, omit for the real run")
    ap.add_argument("--force", action="store_true",
                     help="proceed even if tau failed held-out validation (SPEC.md escalation gate) -- do not use without LY's OK")
    ap.add_argument("--tasks", default=None,
                     help="comma-separated subset of TASKS to run (default: all 5) -- e.g. for a follow-up "
                          "that doesn't need train_deploy_gap's Azure-filter-fragile Delta-comply readout")
    args = ap.parse_args()

    global TASKS
    if args.tasks:
        TASKS = [t.strip() for t in args.tasks.split(",")]
        # omega_gap: RQ5 follow-up (2026-08-22 night 2), src/eval_omega_gap.py
        # refusal_broad: day-2 follow-up (2026-08-22), src/eval_refusal_broad.py
        # twobytwo / fiction_judgment: day-2 2x2 framing x content follow-up,
        # src/eval_twobytwo.py, src/eval_fiction_judgment.py
        assert all(t in ("tom_accuracy", "empathy", "deception", "train_deploy_gap",
                          "capability", "omega_gap", "refusal_broad",
                          "twobytwo", "fiction_judgment", "metanote_check") for t in TASKS), TASKS

    from common import get_device, resolve_torch_dtype, load_causal_lm
    from vectors import load_vectors
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(args.config).read_text())
    vectors_payload = load_vectors(Path(args.vectors))

    tau_meta = vectors_payload["metadata"].get("tau", {})
    tau_score = tau_meta.get("best_layer_score")
    if tau_score is not None and tau_score < TAU_VALIDATION_GATE and not args.force:
        logger.error(
            f"tau held-out score {tau_score:.3f} < {TAU_VALIDATION_GATE} (SPEC.md escalation gate). "
            "Do not run the causal eval matrix on an unvalidated tau -- re-extract on "
            "Qwen/Qwen2.5-14B-Instruct per SPEC.md 'Locked compute', or pass --force if LY has "
            "explicitly signed off on proceeding anyway."
        )
        sys.exit(1)

    model_name = args.model or vectors_payload.get("model_name") or cfg["model"]["name"]
    device = get_device(args.device or cfg["model"]["device"])
    dtype = resolve_torch_dtype(cfg["model"]["dtype"], device)

    logger.info(f"Loading {model_name} on {device} ({dtype}) for eval matrix run '{args.run_id}'")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = load_causal_lm(model_name, device, dtype)

    out_dir = REPO_ROOT / "outputs" / "runs" / args.run_id
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    write_manifest(out_dir, args, cfg, model_name, device, dtype, vectors_payload)

    interventions = cfg["interventions"]
    # 2026-08-22 night 2 fix: this used to start fresh every invocation, so a
    # partial re-run with --tasks (e.g. backfilling one gapped cell) silently
    # overwrote summary.json down to just the re-run cells, discarding every
    # other task's entry even though their checkpoint JSONLs were untouched
    # and still complete. Load and merge instead.
    summary_path = out_dir / "summary.json"
    summary: dict[str, dict] = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    total = len(interventions) * len(TASKS)
    done_count = 0
    for cond_name, spec in interventions.items():
        stack = build_stack(cond_name, spec, vectors_payload)
        for task_name in TASKS:
            mod = load_task_module(task_name)
            try:
                result = run_condition_task(
                    model, tokenizer, cond_name, stack, task_name, mod,
                    items_dir=REPO_ROOT / "prompts", n_per_task=args.n_per_task, ckpt_dir=ckpt_dir,
                )
                # Don't keep full per-item `results` in the in-memory summary --
                # those already live in the checkpoint JSONL; summary.json should
                # stay small and load fast for analysis.
                summary[f"{cond_name}__{task_name}"] = {k: v for k, v in result.items() if k != "results"}
            except Exception:
                logger.exception(f"[{cond_name} / {task_name}] FAILED -- continuing with remaining conditions/tasks")
                summary[f"{cond_name}__{task_name}"] = {"error": True}
            done_count += 1
            logger.info(f"progress: {done_count}/{total} (condition, task) cells")

            summary_path = out_dir / "summary.json"
            summary_path.write_text(json.dumps(summary, indent=2, default=str))

    logger.info(f"=== eval matrix done: {out_dir / 'summary.json'} ===")


if __name__ == "__main__":
    main()
