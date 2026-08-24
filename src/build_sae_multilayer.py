#!/usr/bin/env python3
"""Multi-layer SAE ablation test (2026-08-22 night 2, follow-up to the
single-layer top-10 result): tau is held-out=1.000 at EVERY layer 8-31 (24
consecutive layers). Ablating the top-10 features at just layer 8 moved
tom_accuracy from 0.750 to 0.694 -- a real but modest effect. This builds an
ablation across several of those layers at once (8, 14, 20, 27) to test
whether the redundancy really is cross-layer (bigger effect from hitting
several points along the stretch) vs. already saturated at one layer.

Usage: python3 src/build_sae_multilayer.py --vectors outputs/vectors/axes_vectors.pt \
    --out outputs/vectors/axes_vectors_multilayer.pt
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100"
LAYERS = [8, 14, 20, 27]
TOP_N = 10


def decoder_vec(sae: dict, idx: int) -> torch.Tensor:
    v = sae["W_dec"][:, idx].float()
    return v / (v.norm() + 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors_multilayer.pt"))
    args = ap.parse_args()

    payload = torch.load(args.vectors, map_location="cpu", weights_only=False)
    axis_names = []

    for layer in LAYERS:
        suffix = "" if layer == payload["metadata"]["tau"]["best_layer"] else f"_L{layer}"
        probe_path = REPO_ROOT / "outputs" / "vectors" / f"sae_probe_tau{suffix}.json"
        probe = json.load(open(probe_path))
        assert probe["layer"] == layer, (probe["layer"], layer)
        sae_path = hf_hub_download(SAE_REPO, f"layer{layer}.sae.pt")
        sae = torch.load(sae_path, map_location="cpu")
        feat_idxs = [f["feature_idx"] for f in probe["top_features"][:TOP_N]]
        for i, idx in enumerate(feat_idxs):
            name = f"sae_tau_multilayer_L{layer}_f{i}"
            payload["vectors"][name] = {layer: decoder_vec(sae, idx)}
            payload["metadata"][name] = dict(best_layer=layer, sae_feature_idx=idx,
                                              note=f"multilayer tau ablation, layer {layer} member {i}/{TOP_N}")
            axis_names.append(name)
        logger.info(f"layer {layer}: added top-{TOP_N} features {feat_idxs}")

    torch.save(payload, args.out)
    logger.info(f"saved -> {args.out} ({len(axis_names)} total ablation axes across {len(LAYERS)} layers)")
    print(",".join(axis_names))  # for pasting into config


if __name__ == "__main__":
    main()
