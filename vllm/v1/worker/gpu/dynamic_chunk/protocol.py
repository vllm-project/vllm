# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model protocol for dual-clock dynamic-chunking architectures."""

from collections.abc import Callable, Sequence
from typing import Protocol

import torch

GlobalPrefillRunner = Callable[
    [
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        torch.Tensor,
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[int, int] | None,
    ],
    torch.Tensor,
]

GlobalDecodeRunner = Callable[
    [int, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]


class DualClockModel(Protocol):
    """Execution interface implemented by dynamic-chunking causal LMs.

    Models implementing this protocol pair a byte-rate local encoder/decoder
    with a chunk-rate global Transformer backbone driven by `DualClockExecutor`.
    """

    is_two_stage: bool
    num_global_layers: int
    expected_boundary_prob: float
    eos_byte_id: int

    def allocate_slot_pools(self, max_slots: int, device: torch.device) -> None: ...

    def reset_slot(self, slot_id: int) -> None: ...

    def prepare_decode_slots(
        self, slot_ids: Sequence[int], extra_steps: int
    ) -> None: ...

    def prefill_batch(
        self,
        slot_ids: Sequence[int],
        byte_slices: Sequence[torch.Tensor],
        is_first_slices: Sequence[bool],
        is_last_slices: Sequence[bool],
        temperatures: Sequence[float],
        chunk_lens_pool: torch.Tensor,
        prefill_attn: GlobalPrefillRunner,
    ) -> tuple[list[int], list[int]]: ...

    def local_pre_step(self, slot_ids: torch.Tensor) -> torch.Tensor: ...

    def stage1_pre_step(self, slot_ids: torch.Tensor) -> torch.Tensor: ...

    def global_step(
        self,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
        decode_attn: GlobalDecodeRunner,
    ) -> None: ...

    def stage1_post_step(self, slot_ids: torch.Tensor) -> None: ...

    def local_post_step(
        self,
        slot_ids: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...
