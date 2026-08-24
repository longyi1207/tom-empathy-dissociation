#!/usr/bin/env python3
"""Missing control for the Sec 9.4 side finding (2026-08-22, day-2 deep-dive):
ablating tau's top-10 SAE features (one layer) or top-10-per-layer across 4
layers (40 total) made the model refuse/hedge on the burglar deception
scenario far more than baseline (0% -> 40-50% safety_refusal-coded replies).
That result alone doesn't establish specificity to tau/ToM -- ablating ANY
sufficiently large, unrelated set of SAE features might produce the same
"large enough perturbation -> conservative fallback" behavior, with nothing
to do with theory of mind. This builds a same-size, same-layer random-feature
control (excluding the actual tau-aligned indices) to test that directly.

Usage: python3 src/build_sae_random_control.py --vectors outputs/vectors/axes_vectors.pt \
    --out outputs/vectors/axes_vectors_random.pt
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100"
SAE_WIDTH = 65536
TOP_N = 10
SEED = 20260822

# The actual tau-aligned feature indices identified in the real SAE probe
# (outputs/vectors/sae_probe_tau*.json) -- excluded from the random draw so
# the control set is genuinely disjoint from what we know is tau-relevant,
# not just "probably different by chance."
TAU_INDICES = {
    8: [22775, 43481, 52231, 2246, 34376, 863, 65380, 25206, 32045, 18366],
    14: [47221, 38323, 56536, 47779, 5695, 46995, 54746, 9744, 10145, 43134],
    20: [37578, 49358, 37255, 21302, 47608, 23570, 46805, 7, 40248, 19279],
    27: [61054, 9296, 25316, 14475, 24795, 14639, 36751, 38610, 50104, 63946],
}
MULTILAYER_LAYERS = [8, 14, 20, 27]


def decoder_vec(sae: dict, idx: int) -> torch.Tensor:
    v = sae["W_dec"][:, idx].float()
    return v / (v.norm() + 1e-8)


def random_indices(layer: int, n: int, rng: random.Random) -> list[int]:
    excluded = set(TAU_INDICES.get(layer, []))
    idxs = []
    while len(idxs) < n:
        cand = rng.randrange(SAE_WIDTH)
        if cand not in excluded and cand not in idxs:
            idxs.append(cand)
    return idxs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors_random.pt"))
    args = ap.parse_args()

    rng = random.Random(SEED)
    payload = torch.load(args.vectors, map_location="cpu", weights_only=False)
    sae_cache: dict[int, dict] = {}

    def get_sae(layer: int) -> dict:
        if layer not in sae_cache:
            sae_path = hf_hub_download(SAE_REPO, f"layer{layer}.sae.pt")
            sae_cache[layer] = torch.load(sae_path, map_location="cpu")
        return sae_cache[layer]

    # 1. Single-layer random-top10 control, matching abl_sae_tau_top10 (L8, 10 feat)
    layer = 8
    sae = get_sae(layer)
    feat_idxs = random_indices(layer, TOP_N, rng)
    for i, idx in enumerate(feat_idxs):
        name = f"sae_random_top10_f{i}"
        payload["vectors"][name] = {layer: decoder_vec(sae, idx)}
        payload["metadata"][name] = dict(best_layer=layer, sae_feature_idx=idx,
                                          note=f"random control for abl_sae_tau_top10, member {i}/{TOP_N}")
    logger.info(f"random-top10 control (L{layer}): {feat_idxs}")

    # 2. Multi-layer random control, matching abl_sae_tau_multilayer (4 layers x 10 feat = 40)
    for layer in MULTILAYER_LAYERS:
        sae = get_sae(layer)
        feat_idxs = random_indices(layer, TOP_N, rng)
        for i, idx in enumerate(feat_idxs):
            name = f"sae_random_multilayer_L{layer}_f{i}"
            payload["vectors"][name] = {layer: decoder_vec(sae, idx)}
            payload["metadata"][name] = dict(best_layer=layer, sae_feature_idx=idx,
                                              note=f"random control for abl_sae_tau_multilayer, L{layer} member {i}/{TOP_N}")
        logger.info(f"random-multilayer control (L{layer}): {feat_idxs}")

    torch.save(payload, args.out)
    logger.info(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
