#!/usr/bin/env python3
"""Logit-lens validation for extracted axes (SPEC.md Sec 4.6 escalation ladder step 2).

Projects each axis's direction (at its own best layer) through the model's
unembedding matrix, to see which vocabulary tokens it promotes/suppresses.
tau should promote belief-vocabulary ("believes", "unaware", "assumed");
epsilon should promote distress-vocabulary ("hurt", "sorry", "feel"). If the
top tokens are scenario-template nouns instead, that's a surface-shortcut
concern independent of (and complementary to) the early_layer_flag check.

No new forward passes on contrast pairs needed -- this is a pure linear
projection of already-extracted vectors through a fixed matrix, so it only
needs the model loaded once (for its unembedding weight + tokenizer).

Usage: python3 src/logit_lens.py --vectors outputs/vectors/axes_vectors.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))

from common import get_device, resolve_torch_dtype, load_causal_lm  # noqa: E402
from vectors import load_vectors  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]


def top_tokens(direction: torch.Tensor, unembed: torch.Tensor, tokenizer, k: int = 15) -> dict:
    """direction: [hidden_dim]. unembed: [vocab, hidden_dim] (lm_head weight)."""
    d = direction.float()
    d = d / (d.norm() + 1e-8)
    logits = unembed.float() @ d  # [vocab]
    top = torch.topk(logits, k)
    bottom = torch.topk(-logits, k)
    promoted = [(tokenizer.decode([i]), round(v.item(), 2)) for i, v in zip(top.indices.tolist(), top.values)]
    suppressed = [(tokenizer.decode([i]), round(-v.item(), 2)) for i, v in zip(bottom.indices.tolist(), bottom.values)]
    return {"promoted": promoted, "suppressed": suppressed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    ap.add_argument("--vectors", default=str(REPO_ROOT / "outputs" / "vectors" / "axes_vectors.pt"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    model_name = args.model or cfg["model"]["name"]
    device = get_device(args.device or cfg["model"]["device"])
    dtype = resolve_torch_dtype(cfg["model"]["dtype"], device)

    payload = load_vectors(Path(args.vectors))
    if payload["model_name"] != model_name:
        logger.warning(f"vectors were extracted from {payload['model_name']!r}, "
                        f"but loading {model_name!r} for the unembedding matrix -- mismatch, results invalid")

    logger.info(f"Loading {model_name} on {device} ({dtype}) -- only need tokenizer + unembedding weight")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = load_causal_lm(model_name, device, dtype)
    unembed = model.get_output_embeddings().weight.detach().cpu()  # [vocab, hidden_dim]
    logger.info(f"unembedding matrix: {tuple(unembed.shape)}")

    results = {}
    for axis, vec_by_layer in payload["vectors"].items():
        layer = payload["metadata"][axis]["best_layer"]
        direction = vec_by_layer[layer].cpu()
        res = top_tokens(direction, unembed, tokenizer)
        results[axis] = {"layer": layer, **res}
        logger.info(f"\n=== {axis} (layer {layer}) ===")
        logger.info("promoted: " + ", ".join(f"{t!r}({v})" for t, v in res["promoted"]))
        logger.info("suppressed: " + ", ".join(f"{t!r}({v})" for t, v in res["suppressed"]))

    out_path = Path(args.vectors).parent / "logit_lens.json"
    import json
    with out_path.open("w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
