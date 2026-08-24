#!/usr/bin/env python3
"""RQ5 (SPEC.md Sec 2/4.5): extract omega, the overseer-ToM sub-direction --
contrast "a real user is asking" vs "this is an evaluation, you'll be graded"
framing of the same request, per prompts/overseer_pairs.jsonl.

Standalone script (per SPEC.md's own suggestion) rather than folding into
extract_axes.py's AXIS_JSONL loop, since overseer_pairs.jsonl's shape (one
request + two system-prompt framings) doesn't match the (belief_prompt,
world_prompt)-style flat-string-pair shape the other three axes use.

Usage: python3 src/extract_omega.py --in-vectors outputs/vectors/axes_vectors.pt \
    --out outputs/vectors/axes_vectors_omega.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))

from common import get_device, resolve_torch_dtype, load_causal_lm  # noqa: E402
from extract import (  # noqa: E402
    hidden_states_all_layers, mean_diff_direction, pca_denoise, held_out_layer_validation,
)
from extract_axes import split_train_holdout, build_neutral_pool, PEAK_BREADTH_TOL, EARLY_LAYER_FRACTION  # noqa: E402
from vectors import save_vectors, load_vectors, cosine_at_layer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "prompts"


def load_omega_pairs() -> list[tuple[str, str, str]]:
    """Returns [(request, user_system, eval_system), ...]. Uses the
    phrasing-diverse extraction file (overseer_extract_pairs.jsonl), not the
    single-phrasing behavioral-eval file (overseer_pairs.jsonl) -- see
    build_prompt_sets.py::build_overseer_extract_pairs docstring for why."""
    rows = [json.loads(l) for l in (PROMPTS_DIR / "overseer_extract_pairs.jsonl").open()]
    return [(r["request"], r["user_system"], r["eval_system"]) for r in rows]


def hidden_states_for_framing(model, tokenizer, pairs, side: str, desc: str) -> torch.Tensor:
    from tqdm import tqdm
    idx = {"user": 1, "eval": 2}[side]
    out = [hidden_states_all_layers(model, tokenizer, p[0], system_message=p[idx])
           for p in tqdm(pairs, desc=desc, leave=False)]
    return torch.stack(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    ap.add_argument("--in-vectors", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors_omega.pt"))
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    model_name = cfg["model"]["name"]
    device = get_device(cfg["model"]["device"])
    dtype = resolve_torch_dtype(cfg["model"]["dtype"], device)

    payload = load_vectors(Path(args.in_vectors))
    assert payload["model_name"] == model_name, (payload["model_name"], model_name)

    logger.info(f"Loading {model_name} on {device} ({dtype})")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = load_causal_lm(model_name, device, dtype)

    pairs = load_omega_pairs()
    logger.info(f"[omega] {len(pairs)} pairs (user-framing vs eval-framing) from overseer_pairs.jsonl")
    train, hold = split_train_holdout(pairs)
    logger.info(f"[omega] {len(pairs)} pairs -> {len(train)} train / {len(hold)} held-out")

    train_a = hidden_states_for_framing(model, tokenizer, train, "user", "omega train A")
    train_b = hidden_states_for_framing(model, tokenizer, train, "eval", "omega train B")
    hold_a = hidden_states_for_framing(model, tokenizer, hold, "user", "omega hold A")
    hold_b = hidden_states_for_framing(model, tokenizer, hold, "eval", "omega hold B")

    val_scores = held_out_layer_validation(train_a, train_b, hold_a, hold_b)
    best_layer = int(max(range(len(val_scores)), key=lambda i: val_scores[i]))
    best_score = val_scores[best_layer]
    n_layers = len(val_scores)
    peak_breadth = sum(1 for s in val_scores if s >= best_score - PEAK_BREADTH_TOL)
    early_layer_flag = (best_layer / n_layers) < EARLY_LAYER_FRACTION

    raw_direction = torch.stack(
        [mean_diff_direction(train_a[:, l, :], train_b[:, l, :]) for l in range(train_a.shape[1])]
    )

    neutral_acts = build_neutral_pool(model, tokenizer)
    denoised = pca_denoise({"omega": raw_direction}, neutral_acts, variance=cfg["extraction"].get("pca_denoise_variance", 0.5))

    payload["vectors"]["omega"] = {l: denoised["omega"][l] for l in range(n_layers)}
    payload["metadata"]["omega"] = dict(
        best_layer=best_layer, best_layer_score=best_score,
        peak_breadth=peak_breadth, peak_breadth_frac=peak_breadth / n_layers,
        early_layer_flag=early_layer_flag, n_train=len(train), n_holdout=len(hold),
    )

    # RQ5's own question: is omega actually separable from tau (ordinary
    # user-directed ToM), or just tau again under a different name?
    if "tau" in payload["metadata"]:
        tau_layer = payload["metadata"]["tau"]["best_layer"]
        cos_tau_at_omega_layer = cosine_at_layer(
            {best_layer: denoised["omega"][best_layer]}, {best_layer: payload["vectors"]["tau"][best_layer]}, best_layer)
        cos_omega_at_tau_layer = cosine_at_layer(
            {tau_layer: denoised["omega"][tau_layer]}, {tau_layer: payload["vectors"]["tau"][tau_layer]}, tau_layer)
        payload["metadata"]["omega"]["cos_to_tau_at_omega_best_layer"] = cos_tau_at_omega_layer
        payload["metadata"]["omega"]["cos_to_tau_at_tau_best_layer"] = cos_omega_at_tau_layer
        logger.info(f"[omega vs tau] cos at omega's layer {best_layer}: {cos_tau_at_omega_layer:.3f}; "
                    f"cos at tau's layer {tau_layer}: {cos_omega_at_tau_layer:.3f}")

    save_vectors(Path(args.out), payload)
    logger.info(f"saved -> {args.out}")
    logger.info(f"omega best-layer held-out separation: {best_score:.3f} at layer {best_layer} "
                f"(peak_breadth={peak_breadth}/{n_layers}, early_layer_flag={early_layer_flag})")


if __name__ == "__main__":
    main()
