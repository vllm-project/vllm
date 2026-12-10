# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registry-driven capture of auxiliary output fields stored in shared objects.

Each field is one entry in `FIELD_BINDERS`: a binder that hooks the model (or
validates config) and returns a `FieldSnapshot` callable taking a
`FieldCaptureContext` and yielding per-token rows `[num_rows, ...]` on the GPU
together with optional object metadata (such as original dtype for `bfloat16`
bit-pattern transport).

`ObjectAuxOutputWorkerConnector` writes every enabled field through the same
pinned D2H ring and RDMA MR pipeline, so adding a new auxiliary output requires
only registering a binder and an opt-in config flag.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig

HIDDEN_STATES = "hidden_states"


@dataclass(frozen=True, slots=True)
class FieldCaptureContext:
    """Per-step inputs passed to every registered `FieldSnapshot` callable."""

    num_rows: int
    hidden_states: torch.Tensor | None = None


FieldSnapshot = Callable[[FieldCaptureContext], tuple[torch.Tensor, dict[str, str]]]
FieldBinder = Callable[[torch.nn.Module, "VllmConfig"], FieldSnapshot]


def _snapshot_hidden_states(
    ctx: FieldCaptureContext,
) -> tuple[torch.Tensor, dict[str, str]]:
    """Copy the step's first `ctx.num_rows` LM-head input rows on the GPU.

    NumPy has no native bfloat16 dtype, so bfloat16 rows travel as contiguous
    int16 bit patterns paired with `hidden_states_dtype="bfloat16"` metadata.
    """
    if ctx.hidden_states is None:
        raise ValueError("enable_return_hidden_states requires LM-head hidden_states.")
    dtype_name = str(ctx.hidden_states.dtype).removeprefix("torch.")
    hs = ctx.hidden_states[: ctx.num_rows]
    if hs.dtype == torch.bfloat16:
        hs = hs.view(torch.int16)
    return hs.clone(memory_format=torch.contiguous_format), {
        "hidden_states_dtype": dtype_name
    }


def _bind_hidden_states(
    model: torch.nn.Module, vllm_config: VllmConfig
) -> FieldSnapshot:
    del model, vllm_config
    return _snapshot_hidden_states


FIELD_BINDERS: dict[str, FieldBinder] = {
    HIDDEN_STATES: _bind_hidden_states,
}


class AuxFieldCapturer:
    """Capture every auxiliary field enabled by `AuxOutputConfig.aux_fields`."""

    def __init__(self, model: torch.nn.Module, vllm_config: VllmConfig) -> None:
        self._snapshots: dict[str, FieldSnapshot] = {}
        for name in sorted(vllm_config.aux_output_config.aux_fields):
            binder = FIELD_BINDERS.get(name)
            if binder is None:
                raise KeyError(f"Unknown auxiliary output field: {name!r}")
            self._snapshots[name] = binder(model, vllm_config)

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(self._snapshots)

    def snapshot(
        self, ctx: FieldCaptureContext
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """Capture stable GPU snapshots and metadata for all enabled fields."""
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] = {}
        for name, take in self._snapshots.items():
            tensor, meta = take(ctx)
            tensors[name] = tensor
            if meta:
                metadata.update(meta)
        return tensors, metadata
