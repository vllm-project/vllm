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
    """Per-step model outputs passed to every registered `FieldSnapshot`."""

    hidden_states: torch.Tensor | None = None


FieldSnapshot = Callable[
    [int, FieldCaptureContext], tuple[torch.Tensor, dict[str, str]]
]
FieldBinder = Callable[[torch.nn.Module, "VllmConfig"], FieldSnapshot]


def snapshot_field_tensor(
    field: str,
    tensor: torch.Tensor,
    num_rows: int,
) -> tuple[torch.Tensor, dict[str, str]]:
    """Copy the first `num_rows` rows of `tensor` into a contiguous GPU snapshot.

    NumPy has no native bfloat16 dtype, so bfloat16 rows travel as contiguous
    int16 bit patterns paired with `f"{field}_dtype"` metadata for generic
    restoration by `read_aux_tensors(_batch)`.
    """
    rows = tensor[:num_rows]
    dtype_name = str(rows.dtype).removeprefix("torch.")
    if rows.dtype == torch.bfloat16:
        rows = rows.view(torch.int16)
    return rows.clone(memory_format=torch.contiguous_format), {
        f"{field}_dtype": dtype_name
    }


def _snapshot_hidden_states(
    num_rows: int,
    ctx: FieldCaptureContext,
) -> tuple[torch.Tensor, dict[str, str]]:
    if ctx.hidden_states is None:
        raise ValueError("enable_return_hidden_states requires LM-head hidden_states.")
    return snapshot_field_tensor(HIDDEN_STATES, ctx.hidden_states, num_rows)


FIELD_BINDERS: dict[str, FieldBinder] = {
    HIDDEN_STATES: lambda _model, _vllm_config: _snapshot_hidden_states,
}


class AuxFieldCapturer:
    """Capture every auxiliary field enabled by `AuxOutputConfig.aux_fields`."""

    def __init__(self, model: torch.nn.Module, vllm_config: VllmConfig) -> None:
        self._snapshots: dict[str, FieldSnapshot] = {
            name: FIELD_BINDERS[name](model, vllm_config)
            for name in sorted(vllm_config.aux_output_config.aux_fields)
        }

    def snapshot(
        self,
        num_rows: int,
        ctx: FieldCaptureContext | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """Capture stable GPU snapshots and metadata for all enabled fields."""
        capture_ctx = ctx if ctx is not None else FieldCaptureContext()
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] = {}
        for name, take in self._snapshots.items():
            tensors[name], meta = take(num_rows, capture_ctx)
            if meta:
                metadata.update(meta)
        return tensors, metadata
