"""Chat generation under an intervention stack (baseline / ablate / steer).

Reuses hooks.py's InterventionStack (forked from code/safety_interventions/src/hooks.py)
for the actual activation edits; this module just wires up chat formatting + model.generate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
from common import model_device  # noqa: E402

from hooks import InterventionStack, register_intervention_hooks, remove_hooks  # noqa: E402


def chat_input_ids(
    tokenizer, user_message: str, system_message: str | None = None, enable_thinking: bool = False,
) -> torch.Tensor:
    """Apply chat template with an optional system message; returns input_ids [1, T].

    enable_thinking=False by default (2026-08-22 bugfix): Qwen3.5's chat
    template defaults to thinking mode ON if this kwarg isn't passed at all,
    and every eval task's max_new_tokens budget (10-200) was calibrated for a
    direct answer, not a "Thinking Process: ..." preamble first -- P4's first
    full run got cut off mid-thought on every single item across all 8
    conditions (tom_accuracy/capability both ~0, identical across
    conditions -- the tell that it's a generation bug, not a real null
    result). P3 extraction is unaffected -- it only does forward passes, no
    generate() calls, so those held-out validation numbers stand.
    """
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": user_message})
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
        )
    except TypeError:
        # tokenizer/template doesn't support enable_thinking (e.g. the 0.5B
        # smoke-test model) -- fall back silently, nothing to disable there.
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(text, add_special_tokens=False)
    return torch.tensor([ids], dtype=torch.long)


@torch.no_grad()
def generate(
    model,
    tokenizer,
    user_message: str,
    *,
    system_message: str | None = None,
    stack: InterventionStack | None = None,
    max_new_tokens: int = 200,
    temperature: float = 0.0,
    do_sample: bool = False,
) -> str:
    """Generate a response, optionally under an activation intervention stack."""
    input_ids = chat_input_ids(tokenizer, user_message, system_message).to(model_device(model))

    handles = []
    if stack is not None and stack.edits:
        handles = register_intervention_hooks(model, stack, scope="all")

    try:
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)
        output = model.generate(input_ids=input_ids, **gen_kwargs)
    finally:
        remove_hooks(handles)

    completion = output[0][input_ids.shape[1]:]
    return tokenizer.decode(completion, skip_special_tokens=True).strip()


def build_stack(
    axis: str,
    edit_type: str,
    layer: int,
    vector: torch.Tensor,
    alpha: float = 2.0,
) -> InterventionStack:
    """Single-axis intervention stack: edit_type in {ablate, steer+, steer-}."""
    from hooks import EditSpec

    stack = InterventionStack()
    stack.vectors[axis] = {layer: vector}
    stack.edits.append(EditSpec(type=edit_type, axis=axis, layer=layer, alpha=alpha))
    return stack
