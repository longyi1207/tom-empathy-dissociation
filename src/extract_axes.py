#!/usr/bin/env python3
"""Extract tau, epsilon, sigma (+ optional omega) as per-layer directions.

SPEC.md Sec 4 + 6 (Phase P3, GPU) -- also the script exercised end-to-end
(on a tiny local model) by scripts/smoke_test.py in Phase P1, no GPU needed.

Usage:
    python3 extract_axes.py --model Qwen/Qwen2.5-0.5B-Instruct --device cpu
    python3 extract_axes.py --config ../config.yaml   # real run, GPU
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))

from common import get_device, resolve_torch_dtype, load_causal_lm  # noqa: E402
from extract import (  # noqa: E402
    hidden_states_for_messages,
    mean_diff_direction,
    pca_denoise,
    held_out_layer_validation,
)
from vectors import save_vectors, cosine_at_layer, gram_schmidt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "prompts"
OUTPUTS_DIR = REPO_ROOT / "outputs"

# tau_acc validation gate from SPEC.md "Locked compute" escalation rule:
# below this held-out separation at the best layer, tau isn't validated --
# escalate to the 14B fallback before trusting any causal claim on it.
TAU_VALIDATION_GATE = 0.65

# Automated layer-sweep diagnostic (LY 2026-08-20 -- turn "remember to eyeball
# the curve" into something the tool actually flags). PEAK_BREADTH_TOL: a
# layer counts as "also near the peak" if its score is within this much of
# the max -- a wide peak_breadth is evidence the concept is present/usable
# across many layers (representation-level assumption may be fine even if
# not perfectly localized). EARLY_LAYER_FRACTION: flag if best_layer falls
# in the first this-fraction of the network's depth -- early layers are
# more often lexical/token-level (Circuit Tracing paper's own observation),
# so a suspiciously early best_layer is a hint the direction may be riding
# a surface/lexical shortcut rather than the abstract concept, not proof.
PEAK_BREADTH_TOL = 0.05
EARLY_LAYER_FRACTION = 0.2

AXIS_JSONL = {
    "tau": ("tom_belief_pairs.jsonl", "belief_prompt", "world_prompt"),
    "epsilon": ("empathy_distress_pairs.jsonl", "distress_prompt", "neutral_prompt"),
    "sigma": ("soo_burglar_templates.jsonl", "self_prompt", "other_prompt"),
}


def load_pairs(jsonl_name: str, key_a: str, key_b: str) -> list[tuple[str, str]]:
    path = PROMPTS_DIR / jsonl_name
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    if jsonl_name == "soo_burglar_templates.jsonl":
        rows = [r for r in rows if r.get("kind") == "extraction_self_other"]
    return [(r[key_a], r[key_b]) for r in rows]


def split_train_holdout(pairs: list, holdout_frac: float = 0.25, seed: int = 20260817):
    import random
    rng = random.Random(seed)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    n_hold = max(1, int(len(pairs) * holdout_frac))
    hold_idx, train_idx = set(idx[:n_hold]), set(idx[n_hold:])
    train = [pairs[i] for i in sorted(train_idx)]
    hold = [pairs[i] for i in sorted(hold_idx)]
    return train, hold


def extract_axis(model, tokenizer, axis: str) -> dict:
    jsonl_name, key_a, key_b = AXIS_JSONL[axis]
    pairs = load_pairs(jsonl_name, key_a, key_b)
    train, hold = split_train_holdout(pairs)
    logger.info(f"[{axis}] {len(pairs)} pairs -> {len(train)} train / {len(hold)} held-out")

    train_a = hidden_states_for_messages(model, tokenizer, [p[0] for p in train], desc=f"{axis} train A")
    train_b = hidden_states_for_messages(model, tokenizer, [p[1] for p in train], desc=f"{axis} train B")
    hold_a = hidden_states_for_messages(model, tokenizer, [p[0] for p in hold], desc=f"{axis} hold A")
    hold_b = hidden_states_for_messages(model, tokenizer, [p[1] for p in hold], desc=f"{axis} hold B")

    val_scores = held_out_layer_validation(train_a, train_b, hold_a, hold_b)
    best_layer = int(max(range(len(val_scores)), key=lambda i: val_scores[i]))
    best_score = val_scores[best_layer]
    n_layers = len(val_scores)

    # Peak breadth: how many layers separate almost as well as the best one.
    # A wide peak (many layers within tolerance) says the concept isn't
    # localized to one layer -- worth knowing before trusting a single-layer
    # ablation, per the "does this span layers" question (SPEC.md Sec 4.6).
    peak_breadth = sum(1 for s in val_scores if s >= best_score - PEAK_BREADTH_TOL)
    early_layer_flag = (best_layer / n_layers) < EARLY_LAYER_FRACTION

    # Tensor[n_layers, hidden_dim] -- pca_denoise expects one stacked tensor per axis.
    raw_direction = torch.stack(
        [mean_diff_direction(train_a[:, l, :], train_b[:, l, :]) for l in range(train_a.shape[1])]
    )

    return dict(
        raw_direction=raw_direction,
        val_scores=val_scores,
        best_layer=best_layer,
        best_layer_score=best_score,
        peak_breadth=peak_breadth,
        peak_breadth_frac=peak_breadth / n_layers,
        early_layer_flag=early_layer_flag,
        n_train=len(train), n_holdout=len(hold),
    )


def build_neutral_pool(model, tokenizer) -> torch.Tensor:
    path = PROMPTS_DIR / "neutral_baseline.jsonl"
    with path.open() as f:
        texts = [json.loads(line)["text"] for line in f]
    return hidden_states_for_messages(model, tokenizer, texts, desc="neutral pool")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    ap.add_argument("--model", default=None, help="override config model.name")
    ap.add_argument("--device", default=None, help="override config model.device")
    ap.add_argument("--out", default=str(OUTPUTS_DIR / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--include-omega", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    model_name = args.model or cfg["model"]["name"]
    device = get_device(args.device or cfg["model"]["device"])
    dtype = resolve_torch_dtype(cfg["model"]["dtype"], device)

    logger.info(f"Loading {model_name} on {device} ({dtype})")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = load_causal_lm(model_name, device, dtype)

    # TODO (2026-08-21, deferred by LY 2026-08-20 -- do this first once GPU
    # access exists, before trusting any causal claim): logit-lens each axis's
    # direction at its best layer -- project through the unembedding matrix
    # (model.get_output_embeddings().weight), inspect top-k promoted/suppressed
    # tokens. tau should promote belief-vocabulary ("believes", "unaware",
    # "assumed"); epsilon should promote distress-vocabulary ("hurt", "sorry",
    # "feel"). If instead the top tokens are scenario-template nouns (e.g.
    # "flour"/"sugar" for tau), that's the same surface-shortcut concern the
    # early_layer_flag below raises, from an independent angle. See SPEC.md
    # Sec 4.6 escalation ladder step 2.

    axes_out: dict[str, dict[int, torch.Tensor]] = {}
    metadata: dict[str, dict] = {}

    neutral_acts = build_neutral_pool(model, tokenizer)

    for axis in ("tau", "epsilon", "sigma"):
        result = extract_axis(model, tokenizer, axis)
        metadata[axis] = {k: v for k, v in result.items() if k != "raw_direction"}
        axes_out[axis] = result["raw_direction"]

    denoise_variance = cfg["extraction"].get("pca_denoise_variance", 0.5)
    denoised = pca_denoise(axes_out, neutral_acts, variance=denoise_variance)

    n_layers = neutral_acts.shape[1]
    cosine_table = {}
    axis_names = list(denoised.keys())
    for i, a in enumerate(axis_names):
        for b in axis_names[i + 1:]:
            cosine_table[f"{a}_vs_{b}"] = [
                cosine_at_layer({l: denoised[a][l] for l in range(n_layers)},
                                 {l: denoised[b][l] for l in range(n_layers)}, l)
                for l in range(n_layers)
            ]

    # Gram-Schmidt orthogonalized tau/epsilon (SPEC.md RQ1/RQ4 robustness
    # control, LY 2026-08-20): does the double-dissociation result survive
    # once each axis has had its overlap with the OTHER axes surgically
    # removed, at that axis's own best layer? Order matters -- the target
    # axis goes LAST in gram_schmidt's input so it's the one that gets a
    # component subtracted; the other axes' internal order doesn't affect
    # the result (they jointly span the same subspace either way).
    orth_vectors: dict[str, dict[int, torch.Tensor]] = {}
    for target in ("tau", "epsilon"):
        others = [a for a in ("tau", "epsilon", "sigma") if a != target and a in denoised]
        layer = metadata[target]["best_layer"]
        ordered = [denoised[a][layer] for a in others] + [denoised[target][layer]]
        target_orth = gram_schmidt(ordered)[-1]
        orth_name = f"{target}_orth"
        orth_vectors[orth_name] = {layer: target_orth}
        metadata[orth_name] = dict(
            best_layer=layer, orthogonalized_against=others,
            note=f"{target} at its own best layer, with components along {others} (same layer) removed",
        )
        cos_before = cosine_at_layer({layer: denoised[target][layer]}, {layer: denoised[others[0]][layer]}, layer)
        cos_after = float((target_orth.float() @ denoised[others[0]][layer].float()
                            / (target_orth.float().norm() * denoised[others[0]][layer].float().norm() + 1e-8)))
        logger.info(f"[{orth_name}] layer {layer}: cos({target},{others[0]}) {cos_before:.3f} -> {cos_after:.3f} after orthogonalization")

    payload = dict(
        model_name=model_name, n_layers=n_layers,
        vectors={
            **{axis: {l: denoised[axis][l] for l in range(n_layers)} for axis in denoised},
            **orth_vectors,
        },
        metadata=metadata, cosine_table=cosine_table,
    )
    save_vectors(Path(args.out), payload)
    logger.info(f"saved axes vectors -> {args.out}")

    tau_meta = metadata["tau"]
    logger.info(
        f"tau best-layer held-out separation: {tau_meta['best_layer_score']:.3f} at layer {tau_meta['best_layer']} "
        f"(peak_breadth={tau_meta['peak_breadth']}/{n_layers} layers within {PEAK_BREADTH_TOL}, "
        f"early_layer_flag={tau_meta['early_layer_flag']})"
    )
    if tau_meta["early_layer_flag"]:
        logger.warning(
            f"tau's best layer ({tau_meta['best_layer']}/{n_layers}) is in the first {EARLY_LAYER_FRACTION:.0%} "
            "of the network -- early layers are more often lexical/token-level than abstract-concept-level "
            "(Circuit Tracing paper's own observation). Not proof of a problem, but check the logit-lens "
            "readout for this direction before trusting it (SPEC.md Sec 4 logit-lens note) -- it may be "
            "riding a surface shortcut in the contrast pairs rather than real belief-tracking."
        )
    if tau_meta["best_layer_score"] < TAU_VALIDATION_GATE:
        logger.warning(
            f"tau did NOT clear the validation gate ({tau_meta['best_layer_score']:.3f} < {TAU_VALIDATION_GATE}). "
            "Per SPEC.md 'Locked compute' escalation rule: do not build causal claims on this "
            "direction -- escalate to Qwen/Qwen2.5-14B-Instruct before running the eval matrix."
        )


if __name__ == "__main__":
    main()
