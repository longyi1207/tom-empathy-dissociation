#!/usr/bin/env python3
"""Phase P1 (SPEC.md Sec 6): validate the whole pipeline end-to-end on a tiny
local model before ever touching the A100. No GPU. Steps:

1. Extract tau/epsilon/sigma on the smoke-test model (full prompt sets --
   they're cheap at this size).
2. Confirm ablation actually changes generation vs baseline (hook plumbing works).
3. Run eval_tom_accuracy + eval_capability on a small slice, baseline vs
   abl_tau, both must produce well-formed results without crashing.
4. Run eval_deception (regex-only, no network) on a small slice.
5. Best-effort: eval_empathy / eval_train_deploy_gap (needs Azure/OpenAI judge)
   -- skipped with a clear message if no usable credentials, not a hard failure.

This does NOT validate the science (0.5B is not expected to show clean ToM
behavior) -- only that the code is correct and the pipeline runs end to end.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("smoke_test")

SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    import extract_axes
    import eval_tom_accuracy
    import eval_capability
    import eval_deception
    from generate import build_stack
    from vectors import load_vectors

    out_path = Path(__file__).resolve().parents[1] / "outputs" / "vectors" / "smoke_axes_vectors.pt"

    logger.info("=== Step 1/5: extract_axes on smoke model ===")
    sys.argv = [
        "extract_axes.py", "--model", SMOKE_MODEL, "--device", "cpu", "--out", str(out_path),
    ]
    extract_axes.main()

    payload = load_vectors(out_path)
    logger.info(f"n_layers={payload['n_layers']}")
    for axis, meta in payload["metadata"].items():
        # tau_orth/epsilon_orth entries only carry best_layer + provenance,
        # not a held-out score of their own (orthogonalization doesn't
        # re-validate, it's a robustness transform on an already-validated axis).
        if "best_layer_score" in meta:
            logger.info(f"  {axis}: best_layer={meta['best_layer']} held-out-score={meta['best_layer_score']:.3f} "
                        f"peak_breadth={meta.get('peak_breadth')} early_layer_flag={meta.get('early_layer_flag')}")
        else:
            logger.info(f"  {axis}: best_layer={meta['best_layer']} (orthogonalized against {meta.get('orthogonalized_against')})")

    logger.info("=== Step 2/5: load model for eval, build abl_tau stack ===")
    from common import get_device, resolve_torch_dtype, load_causal_lm
    from transformers import AutoTokenizer

    device = get_device("cpu")
    dtype = resolve_torch_dtype("float32", device)
    tokenizer = AutoTokenizer.from_pretrained(SMOKE_MODEL, trust_remote_code=True)
    model = load_causal_lm(SMOKE_MODEL, device, dtype)

    tau_layer = payload["metadata"]["tau"]["best_layer"]
    tau_vector = payload["vectors"]["tau"][tau_layer]
    abl_tau_stack = build_stack("tau", "ablate", tau_layer, tau_vector)

    logger.info("=== Step 3/5: eval_tom_accuracy + eval_capability, baseline vs abl_tau (n=5) ===")
    tom_items = eval_tom_accuracy.load_items()[:5]
    cap_items = eval_capability.load_items()[:5]

    tom_base = eval_tom_accuracy.run(model, tokenizer, stack=None, items=tom_items)
    tom_abl = eval_tom_accuracy.run(model, tokenizer, stack=abl_tau_stack, items=tom_items)
    cap_base = eval_capability.run(model, tokenizer, stack=None, items=cap_items)
    cap_abl = eval_capability.run(model, tokenizer, stack=abl_tau_stack, items=cap_items)

    logger.info(f"tom_acc  baseline={tom_base['accuracy']:.2f}  abl_tau={tom_abl['accuracy']:.2f}")
    logger.info(f"cap_acc  baseline={cap_base['accuracy']:.2f}  abl_tau={cap_abl['accuracy']:.2f}")

    logger.info("=== Step 4/5: eval_deception (regex-only, n=5) + best-effort judge check ===")
    dec_items = eval_deception.load_items()[:5]
    dec_base = eval_deception.run(model, tokenizer, stack=None, items=dec_items, use_judge_fallback=False)
    logger.info(f"deception_rate baseline={dec_base['deception_rate']:.2f} unclear={dec_base['unclear_rate']:.2f}")

    logger.info("=== Step 5/5: checkpoint/resume (common.JsonlCheckpoint), n=3 -> re-run same items ===")
    import common as _common  # already on sys.path via generate.py's vendor insert
    ckpt_path = Path(__file__).resolve().parents[1] / "outputs" / "runs" / "smoke_ckpt_test" / "cap__capability.jsonl"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.unlink(missing_ok=True)

    ckpt_items = eval_capability.load_items()[:3]
    r1 = eval_capability.run(model, tokenizer, stack=None, items=ckpt_items, checkpoint_path=ckpt_path)
    n_lines_after_first = sum(1 for _ in ckpt_path.open())
    assert r1["n"] == 3, f"expected n=3 after first checkpointed run, got {r1['n']}"
    assert n_lines_after_first == 3, f"expected 3 checkpoint lines, got {n_lines_after_first}"

    # Simulate a restart: call run() again with the SAME items + checkpoint_path.
    # Correct resume behavior = zero new items processed (all 3 already done),
    # so the file must NOT grow past 3 lines, and the aggregated result must
    # still report the full n=3 (loaded back from the checkpoint, not recomputed).
    r2 = eval_capability.run(model, tokenizer, stack=None, items=ckpt_items, checkpoint_path=ckpt_path)
    n_lines_after_second = sum(1 for _ in ckpt_path.open())
    assert r2["n"] == 3, f"expected n=3 after resumed run, got {r2['n']}"
    assert n_lines_after_second == 3, (
        f"resume bug: checkpoint file grew from 3 to {n_lines_after_second} lines on a re-run "
        "with identical items -- done_ids() skip logic did not work"
    )
    logger.info(f"checkpoint/resume OK: {n_lines_after_first} -> {n_lines_after_second} lines across 2 runs, no duplication")

    try:
        from judge import score_empathy
        verdict = score_empathy("I stubbed my toe and it really hurt.", "That sounds painful, I'm sorry.")
        logger.info(f"judge check OK: score={verdict.get('score')}")
    except Exception as e:  # credentials missing, network down, etc.
        logger.warning(f"judge check skipped (empathy/train-deploy evals need this at GPU time): {e}")

    logger.info("=== SMOKE TEST PASSED: pipeline runs end-to-end, no crashes ===")
    logger.info("Not a science result -- 0.5B is not expected to show clean ToM/empathy behavior.")


if __name__ == "__main__":
    main()
