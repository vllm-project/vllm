# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The flag that marks a draft pass in the forward context.

A draft pass runs the target's own layers. The few target layers that act
differently in it (a layer that the adapter changes, a MoE router with a
draft rule) read this flag. The speculator sets them up once, at load time; no
pass changes them. Code that torch.compile traces reads the flag at trace
time: the draft pass has a compiled graph of its own, so each graph fixes its
branch. Code inside a custom op reads the flag at run time.
"""

from vllm.forward_context import get_forward_context, is_forward_context_available

_DRAFT_PASS = "solospec_draft_pass"


def mark_draft_pass() -> None:
    """Marks the current forward pass as a SoloSpec draft pass."""
    get_forward_context().additional_kwargs[_DRAFT_PASS] = True


def in_draft_pass() -> bool:
    """Whether the current forward pass is a SoloSpec draft pass."""
    return is_forward_context_available() and bool(
        get_forward_context().additional_kwargs.get(_DRAFT_PASS, False)
    )
