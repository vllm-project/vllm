# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.v1.kv_cache_interface import MambaSpec

from .base import SSUBuffers, SSUDecodeMetadata
from .replayssm_base import MambaReplaySSMKernel

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True, slots=True)
class TrackerBuffers(SSUBuffers):
    # Contiguous decode slots: full CUDA graphs read this address.
    state_indices_d: torch.Tensor


class TrackerReplaySSMKernel(MambaReplaySSMKernel):
    """A ReplaySSM kernel whose rings follow the trackers the model runner
    commits after each step, so accepted speculative tokens stay in the ring."""

    uses_ring_trackers = True

    @classmethod
    def allocate_buffers(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_spec: MambaSpec,
        max_cudagraph_decodes: int,
        device: torch.device,
    ) -> TrackerBuffers:
        return TrackerBuffers(
            torch.empty((max_cudagraph_decodes,), dtype=torch.int32, device=device)
        )

    @classmethod
    def prepare_metadata(
        cls,
        buffers: SSUBuffers | None,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor | None,
        seq_lens: torch.Tensor,
        padded: bool,
    ) -> SSUDecodeMetadata:
        # The trackers' kernels read one contiguous slot per row.
        assert isinstance(buffers, TrackerBuffers)
        slots = state_indices[:, 0]
        if padded:
            num_rows = slots.shape[0]
            buffers.state_indices_d[:num_rows].copy_(slots, non_blocking=True)
            slots = buffers.state_indices_d[:num_rows]
        else:
            slots = slots.contiguous()
        return SSUDecodeMetadata(slots, query_start_loc, num_accepted_tokens)
