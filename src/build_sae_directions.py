#!/usr/bin/env python3
"""Build an extended vectors payload with SAE-feature decoder directions as
new ablatable axes (SPEC.md Sec 4.6 tier 3 follow-up, 2026-08-22 night 2):
tests whether ablating the SAE-identified feature(s) directly -- rather than
the coarser diff-of-means direction -- produces a stronger causal effect,
per the explanation in notes/tom_empathy_circuits_results.md Sec 3.

New axes added to a copy of axes_vectors.pt:
  sae_epsilon_top1      -- epsilon's single dominant SAE feature (layer 17)
  sae_tau_top1          -- tau's single top SAE feature (layer 8), for a fair
                            single-feature comparison even though tau is
                            expected to still be weak (diffuse story)
  sae_tau_top10_f0..f9  -- tau's top 10 SAE features individually, meant to be
                            ablated TOGETHER as a sequential multi-edit stack
                            (approximates rank-10 subspace removal -- see
                            run_eval_matrix.py's extended build_stack())

Usage: python3 src/build_sae_directions.py --vectors outputs/vectors/axes_vectors.pt \
    --tau-probe outputs/vectors/sae_probe_tau.json \
    --epsilon-probe outputs/vectors/sae_probe_epsilon.json \
    --out outputs/vectors/axes_vectors_sae.pt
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
N_TAU_MULTI = 10


def decoder_vec(sae: dict, idx: int) -> torch.Tensor:
    v = sae["W_dec"][:, idx].float()
    return v / (v.norm() + 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--tau-probe", default=str(REPO_ROOT / "outputs" / "vectors" / "sae_probe_tau.json"))
    ap.add_argument("--epsilon-probe", default=str(REPO_ROOT / "outputs" / "vectors" / "sae_probe_epsilon.json"))
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors_sae.pt"))
    args = ap.parse_args()

    payload = torch.load(args.vectors, map_location="cpu", weights_only=False)
    tau_probe = json.load(open(args.tau_probe))
    eps_probe = json.load(open(args.epsilon_probe))

    tau_layer = tau_probe["layer"]
    eps_layer = eps_probe["layer"]
    tau_sae_path = hf_hub_download(SAE_REPO, f"layer{tau_layer}.sae.pt")
    eps_sae_path = hf_hub_download(SAE_REPO, f"layer{eps_layer}.sae.pt")
    tau_sae = torch.load(tau_sae_path, map_location="cpu")
    eps_sae = torch.load(eps_sae_path, map_location="cpu")

    # single-feature axes
    eps_top1_idx = eps_probe["top_features"][0]["feature_idx"]
    tau_top1_idx = tau_probe["top_features"][0]["feature_idx"]
    payload["vectors"]["sae_epsilon_top1"] = {eps_layer: decoder_vec(eps_sae, eps_top1_idx)}
    payload["metadata"]["sae_epsilon_top1"] = dict(best_layer=eps_layer, sae_feature_idx=eps_top1_idx,
                                                     note=f"epsilon's dominant SAE feature, {SAE_REPO}")
    payload["vectors"]["sae_tau_top1"] = {tau_layer: decoder_vec(tau_sae, tau_top1_idx)}
    payload["metadata"]["sae_tau_top1"] = dict(best_layer=tau_layer, sae_feature_idx=tau_top1_idx,
                                                note=f"tau's top single SAE feature, {SAE_REPO}")
    logger.info(f"added sae_epsilon_top1 (feat {eps_top1_idx} @ L{eps_layer}), sae_tau_top1 (feat {tau_top1_idx} @ L{tau_layer})")

    # multi-feature tau axes (individually stored, ablated together as a stack)
    tau_top10 = [f["feature_idx"] for f in tau_probe["top_features"][:N_TAU_MULTI]]
    for i, idx in enumerate(tau_top10):
        name = f"sae_tau_top10_f{i}"
        payload["vectors"][name] = {tau_layer: decoder_vec(tau_sae, idx)}
        payload["metadata"][name] = dict(best_layer=tau_layer, sae_feature_idx=idx,
                                          note=f"tau multi-feature ablation member {i}/{N_TAU_MULTI}, {SAE_REPO}")
    logger.info(f"added {N_TAU_MULTI} tau multi-feature axes: {tau_top10}")

    torch.save(payload, args.out)
    logger.info(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
