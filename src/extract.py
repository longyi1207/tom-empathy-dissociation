"""Contrastive direction extraction: last-prompt-token hidden states -> mean-diff -> PCA denoise.

Shared routine for all axes (tau, epsilon, sigma, omega) per SPEC.md Sec 4. Each axis is
built from a JSONL of contrast pairs; this module only needs two prompt strings per pair
(whatever the caller decides "side A" and "side B" mean for that axis) plus an optional
neutral pool to denoise against.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
from common import model_device  # noqa: E402

from hooks import _get_layers  # noqa: E402
from generate import chat_input_ids  # noqa: E402

logger = logging.getLogger(__name__)


@torch.no_grad()
def hidden_states_all_layers(model, tokenizer, message: str, system_message: str | None = None) -> torch.Tensor:
    """Last-prompt-token hidden state at every layer for one chat message.

    Uses generate.chat_input_ids for chat formatting (shared with generation,
    so extraction and eval always tokenize identically) -- extraction position
    is the last token of that formatted sequence, i.e. last_prompt_token /
    pre_assistant_generation per SPEC.md Sec 4.1.

    Returns Tensor[n_layers, hidden_dim] (layer 0 = first transformer block's
    output, matching hooks.py's _get_layers indexing convention).
    """
    layers = _get_layers(model)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(idx: int):
        def hook_fn(_module, _input, output):
            hs = output[0] if isinstance(output, tuple) else output
            captured[idx] = hs.detach()
        return hook_fn

    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(i)))

    input_ids = chat_input_ids(tokenizer, message, system_message).to(model_device(model))
    model(input_ids=input_ids)

    for h in handles:
        h.remove()

    idx = input_ids.shape[1] - 1
    per_layer = [captured[i][0, idx, :].float().cpu() for i in range(len(layers))]
    return torch.stack(per_layer)  # [n_layers, hidden_dim]


def hidden_states_for_messages(model, tokenizer, messages: Iterable[str], desc: str = "") -> torch.Tensor:
    """Batch wrapper: Tensor[n_messages, n_layers, hidden_dim]."""
    out = [hidden_states_all_layers(model, tokenizer, m) for m in tqdm(messages, desc=desc, leave=False)]
    return torch.stack(out)


def mean_diff_direction(acts_a: torch.Tensor, acts_b: torch.Tensor) -> torch.Tensor:
    """[n_layers, hidden_dim] direction = mean(A) - mean(B) per layer."""
    return acts_a.mean(dim=0) - acts_b.mean(dim=0)


def pca_denoise(
    raw_vectors: dict[str, torch.Tensor],
    neutral_acts: torch.Tensor,
    variance: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Project out top PCA components of a neutral activation pool, per layer.

    raw_vectors: {name: Tensor[n_layers, hidden_dim]}
    neutral_acts: Tensor[n_neutral, n_layers, hidden_dim]
    Mirrors code/emotion_vectors/src/emotion_vectors.py compute_emotion_vectors
    Step 3, generalized to an arbitrary set of named directions instead of emotions.
    """
    n_layers, hidden_dim = next(iter(raw_vectors.values())).shape
    denoised = {name: torch.zeros(n_layers, hidden_dim) for name in raw_vectors}

    for layer_idx in range(n_layers):
        neutral_layer = neutral_acts[:, layer_idx, :].numpy()
        n_samples = neutral_layer.shape[0]
        max_components = min(n_samples - 1, hidden_dim, 50)
        if max_components < 1:
            logger.warning(f"layer {layer_idx}: too few neutral samples ({n_samples}), skipping denoise")
            for name in raw_vectors:
                denoised[name][layer_idx] = raw_vectors[name][layer_idx]
            continue

        pca = PCA(n_components=max_components)
        pca.fit(neutral_layer)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_proj = min(int(np.searchsorted(cumvar, variance)) + 1, len(cumvar))
        components = torch.tensor(pca.components_[:n_proj], dtype=torch.float32)

        for name, vec_all in raw_vectors.items():
            vec = vec_all[layer_idx].clone()
            if components.shape[0] > 0:
                proj = components @ vec
                vec = vec - (proj.unsqueeze(1) * components).sum(dim=0)
            denoised[name][layer_idx] = vec

    return denoised


def held_out_layer_validation(
    acts_a: torch.Tensor, acts_b: torch.Tensor, held_a: torch.Tensor, held_b: torch.Tensor,
) -> list[float]:
    """Per-layer held-out separation: does projecting held-out A/B onto the
    train-split mean-diff direction actually separate them? Returns AUC-like
    separation score per layer (fraction of held-out pairs correctly ordered),
    used to pick L* and to gate tau validation per SPEC.md's escalation rule.
    """
    n_layers = acts_a.shape[1]
    scores = []
    for layer in range(n_layers):
        direction = mean_diff_direction(acts_a[:, layer, :], acts_b[:, layer, :])
        direction = direction / (direction.norm() + 1e-8)
        proj_a = held_a[:, layer, :] @ direction
        proj_b = held_b[:, layer, :] @ direction
        # fraction of (a, b) pairs where proj_a > proj_b, matching the direction's own sign
        correct = (proj_a.unsqueeze(1) > proj_b.unsqueeze(0)).float().mean().item()
        scores.append(correct)
    return scores
