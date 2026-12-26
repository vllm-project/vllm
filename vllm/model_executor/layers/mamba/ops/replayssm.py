# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared inputs for Mamba2 ReplaySSM decode."""

from typing import NamedTuple, Protocol, Self

import torch

from vllm.v1.kv_cache_interface import MambaSpec


class ReplaySSMWorkspaceConfig(NamedTuple):
    spec: MambaSpec
    max_num_seqs: int
    capture_size: int
    verification_len: int
    logical_window: int
    dtype: torch.dtype
    device: torch.device
    use_trackers: bool


class ReplaySSMWorkspace(Protocol):
    """Builder-owned storage with address-stable batch views."""

    def for_batch(self, size: int) -> Self: ...


class ReplayDecodePlan(NamedTuple):
    write_pos: torch.Tensor
    is_flush: torch.Tensor
    seq_lens: torch.Tensor | None
    align_block_size: int


class ReplaySSMBatchMetadata(NamedTuple):
    state_batch_indices: torch.Tensor
    cu_seqlens: torch.Tensor | None
    verification_len: int
    logical_window: int
    plan: ReplayDecodePlan | None
    workspace: ReplaySSMWorkspace | None


class TrackerReplayState(NamedTuple):
    ring_start: torch.Tensor
    num_committed: torch.Tensor


class CursorReplayState(NamedTuple):
    ring_pos: torch.Tensor


class ReplaySSMLayerAux:
    """Backend-owned per-layer data."""

    __slots__ = ()


class ReplaySSMDecodeContext(NamedTuple):
    """Batch inputs and the current layer's page views."""

    batch: ReplaySSMBatchMetadata
    x_cache: torch.Tensor
    B_cache: torch.Tensor
    dt_cache: torch.Tensor
    history: TrackerReplayState | CursorReplayState
    is_planner_layer: bool
    state_scale: torch.Tensor | None
    aux: ReplaySSMLayerAux | None

    def tracker(self) -> TrackerReplayState:
        assert isinstance(self.history, TrackerReplayState)
        indices = self.batch.state_batch_indices
        assert indices.ndim == 1 and indices.is_contiguous()
        assert self.x_cache.size(2) == (
            self.batch.logical_window + self.batch.verification_len
        )
        return self.history
