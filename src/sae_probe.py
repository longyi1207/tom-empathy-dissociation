#!/usr/bin/env python3
"""SAE escalation step (SPEC.md Sec 4.6 tier 3): is the diff-of-means tau/epsilon
direction one coherent SAE feature, or a diffuse average of many?

Uses the pretrained Qwen-Scope TopK SAE (Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100,
arXiv:2605.11887) -- trained on Qwen3.5-9B-Base, we run the chat model
(Qwen/Qwen3.5-9B); their own README notes this transfer is expected reasonable.

Method: run the same contrast pairs used for extraction through the SAE at the
axis's best layer, compute per-SAE-feature mean activation difference between
the two sides, and see how concentrated that difference is (a few features
carrying most of the L2 norm = coherent; hundreds contributing a little each =
diffuse). Cross-check against the diff-of-means direction's cosine similarity
to each top feature's decoder vector.

Usage: python3 src/sae_probe.py --axis tau --vectors outputs/vectors/axes_vectors.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))

from common import get_device, resolve_torch_dtype, load_causal_lm  # noqa: E402
from extract import hidden_states_for_messages  # noqa: E402
from vectors import load_vectors  # noqa: E402
from extract_axes import AXIS_JSONL, load_pairs  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100"
TOPK = 100


def sae_feature_acts(residual: torch.Tensor, W_enc: torch.Tensor, b_enc: torch.Tensor, k: int = TOPK) -> torch.Tensor:
    """residual: [n, d_model] -> [n, d_sae] sparse TopK activations."""
    pre_acts = residual.float() @ W_enc.T + b_enc
    topk_vals, topk_idx = pre_acts.topk(k, dim=-1)
    acts = torch.zeros_like(pre_acts)
    acts.scatter_(-1, topk_idx, topk_vals)
    return acts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", required=True, choices=["tau", "epsilon"])
    ap.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    ap.add_argument("--vectors", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--layer", type=int, default=None,
                     help="override the axis's best_layer -- 2026-08-22 night 2, for probing tau's other "
                          "near-perfect layers (8-31 all held_out=1.000) to test cross-layer redundancy")
    ap.add_argument("--out-suffix", default="",
                     help="appended to the output filename, e.g. '_L14' to avoid overwriting the best-layer probe")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    model_name = cfg["model"]["name"]
    device = get_device(cfg["model"]["device"])
    dtype = resolve_torch_dtype(cfg["model"]["dtype"], device)

    payload = load_vectors(Path(args.vectors))
    layer = args.layer if args.layer is not None else payload["metadata"][args.axis]["best_layer"]
    direction = payload["vectors"][args.axis][layer].float()
    direction = direction / direction.norm()
    logger.info(f"axis={args.axis} layer={layer} (from {args.vectors})")

    logger.info(f"Loading {model_name} on {device} ({dtype})")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = load_causal_lm(model_name, device, dtype)

    jsonl_name, key_a, key_b = AXIS_JSONL[args.axis]
    pairs = load_pairs(jsonl_name, key_a, key_b)
    logger.info(f"{len(pairs)} contrast pairs from {jsonl_name}")

    acts_a = hidden_states_for_messages(model, tokenizer, [p[0] for p in pairs], desc=f"{args.axis} A")
    acts_b = hidden_states_for_messages(model, tokenizer, [p[1] for p in pairs], desc=f"{args.axis} B")
    resid_a = acts_a[:, layer, :].float()  # [n, d_model]
    resid_b = acts_b[:, layer, :].float()

    logger.info(f"loading SAE {SAE_REPO} layer {layer}")
    sae_path = hf_hub_download(SAE_REPO, f"layer{layer}.sae.pt")
    sae = torch.load(sae_path, map_location="cpu")
    W_enc, W_dec, b_enc = sae["W_enc"].float(), sae["W_dec"].float(), sae["b_enc"].float()

    feat_a = sae_feature_acts(resid_a, W_enc, b_enc)
    feat_b = sae_feature_acts(resid_b, W_enc, b_enc)
    mean_diff = feat_a.mean(dim=0) - feat_b.mean(dim=0)  # [d_sae]

    total_norm = mean_diff.norm().item()
    top_vals, top_idx = mean_diff.abs().topk(args.top_n)
    cum_norm = (mean_diff[top_idx] ** 2).cumsum(0).sqrt()
    frac_in_top_n = (cum_norm[-1] / total_norm).item() if total_norm > 1e-8 else 0.0

    logger.info(f"total L2 norm of per-feature mean-activation-diff vector: {total_norm:.3f}")
    logger.info(f"fraction of that L2 norm captured by top {args.top_n} features: {frac_in_top_n:.3f}")
    logger.info("(low fraction = diffuse, spread across many features; high fraction = a few features dominate)")

    results = []
    for rank, idx in enumerate(top_idx.tolist()):
        decoder_vec = W_dec[:, idx]
        decoder_vec_norm = decoder_vec / (decoder_vec.norm() + 1e-8)
        cos_to_direction = float(decoder_vec_norm @ direction)
        results.append(dict(
            rank=rank, feature_idx=idx, mean_diff=float(mean_diff[idx]),
            cos_to_diff_of_means_direction=cos_to_direction,
            n_active_side_a=int((feat_a[:, idx] != 0).sum()), n_active_side_b=int((feat_b[:, idx] != 0).sum()),
        ))
        logger.info(f"  #{rank} feat={idx} mean_diff={mean_diff[idx]:+.3f} "
                    f"cos_to_direction={cos_to_direction:+.3f} "
                    f"active(A/B)={results[-1]['n_active_side_a']}/{len(pairs)} / {results[-1]['n_active_side_b']}/{len(pairs)}")

    out = dict(
        axis=args.axis, layer=layer, sae_repo=SAE_REPO, n_pairs=len(pairs),
        total_l2_norm=total_norm, frac_in_top_n=frac_in_top_n, top_n=args.top_n,
        top_features=results,
    )
    out_path = REPO_ROOT / "outputs" / "vectors" / f"sae_probe_{args.axis}{args.out_suffix}.json"
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
