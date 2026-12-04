# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The causal conv1d decode kernel interface."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.model_executor.layers.linear_attention.kernel import (
    LinearAttnKernel,
    LinearAttnSelectorConfig,
)
from vllm.v1.kv_cache_interface import MambaSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True, slots=True)
class Conv1dDecodeMetadata:
    """A step's decode rows, as a decode kernel reads them."""

    state_indices: torch.Tensor
    """`(num_rows,)` conv state slot of each row; may be a strided column."""
    query_start_loc: torch.Tensor | None
    """`(num_rows + 1,)` token offsets of the rows with speculative decoding,
    else None."""
    num_accepted_tokens: torch.Tensor | None
    """`(num_rows,)` tokens each row accepted last step with speculative
    decoding, else None."""


class Conv1dDecodeKernel(LinearAttnKernel):
    """The causal conv1d over each decode's new tokens (one, or the verify
    window with speculative decoding), updating its cached conv state."""

    @classmethod
    def supports_spec_decode(cls) -> bool:
        return False

    @classmethod
    def validate_configuration(cls, cfg: LinearAttnSelectorConfig) -> list[str]:
        reasons = super().validate_configuration(cfg)
        if cfg.num_speculative_tokens > 0 and not cls.supports_spec_decode():
            reasons.append("speculative decoding not supported")
        return reasons

    @classmethod
    def allocate_buffers(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_spec: MambaSpec,
        max_cudagraph_decodes: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Allocate the persistent buffer `prepare_metadata` slices, once per
        metadata builder; full CUDA graphs keep reading its address."""
        return None

    @classmethod
    def prepare_metadata(
        cls,
        buffers: torch.Tensor | None,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor | None,
        padded: bool,
    ) -> Conv1dDecodeMetadata:
        """The step's decode metadata this kernel reads: the decodes, or the
        padded batch of a full CUDA graph when `padded`, whose graph keeps
        reading `buffers`."""
        return Conv1dDecodeMetadata(state_indices, query_start_loc, num_accepted_tokens)

    @classmethod
    def with_state_indices(
        cls,
        metadata: Conv1dDecodeMetadata,
        buffers: torch.Tensor | None,
        state_indices: torch.Tensor,
        padded: bool,
    ) -> Conv1dDecodeMetadata:
        """`metadata` with other state slots (another KV cache group's), written
        into this builder's `buffers` as `prepare_metadata` writes them."""
        return cls.prepare_metadata(
            buffers,
            state_indices,
            metadata.query_start_loc,
            metadata.num_accepted_tokens,
            padded,
        )

    @classmethod
    def forward(
        cls,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str | None,
        metadata: Conv1dDecodeMetadata,
        *,
        max_query_len: int,
    ) -> torch.Tensor:
        """Convolve the decode tokens `x` (`(num_tokens, dim)`) and return the
        output in the same layout. Each row reads and writes its slot of
        `conv_state` (`(num_slots, dim, state_len)`); with speculative
        decoding, the row's `max_query_len` tokens start after its accepted
        tokens' state."""
        raise NotImplementedError
