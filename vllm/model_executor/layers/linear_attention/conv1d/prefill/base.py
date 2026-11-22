# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The causal conv1d prefill kernel interface."""

from dataclasses import dataclass, replace

import torch

from vllm.model_executor.layers.linear_attention.kernel import LinearAttnKernel


@dataclass(frozen=True, slots=True)
class Conv1dPrefillMetadata:
    """A step's prefills, as a prefill kernel reads them."""

    query_start_loc: torch.Tensor
    """`(num_seqs + 1,)` token offsets of the prefills in `x`."""
    state_indices: torch.Tensor
    """`(num_seqs,)` conv state slot of each prefill."""
    has_initial_state: torch.Tensor
    """`(num_seqs,)` whether each prefill starts from its cached state."""


class Conv1dPrefillKernel(LinearAttnKernel):
    """The causal conv1d over each prefill's tokens, starting from its cached
    conv state and writing back the state at its end."""

    @classmethod
    def register_warmup(
        cls,
        *,
        conv_state: torch.Tensor,
        x_row_stride: int,
        weight_dtype: torch.dtype,
        bias_dtype: torch.dtype | None,
        width: int,
        activation: str | None,
        state_indices_strides: tuple[int, ...],
        max_num_seqs: int,
        max_num_batched_tokens: int,
    ) -> None:
        """Register the JIT warmup of this kernel's launches for a layer, once its
        KV cache is bound: `conv_state` as `forward` takes it, inputs whose rows
        are `x_row_stride` elements apart, and slots `state_indices_strides`
        apart, as the layer's metadata builder passes them."""

    @classmethod
    def prepare_metadata(
        cls,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
    ) -> Conv1dPrefillMetadata:
        """The step's prefill metadata this kernel reads; `query_start_loc_cpu`
        is a host copy of `query_start_loc`."""
        return Conv1dPrefillMetadata(query_start_loc, state_indices, has_initial_state)

    @classmethod
    def with_state_indices(
        cls, metadata: Conv1dPrefillMetadata, state_indices: torch.Tensor
    ) -> Conv1dPrefillMetadata:
        """`metadata` for another KV cache group, whose prefills use these
        slots."""
        return replace(metadata, state_indices=state_indices)

    @classmethod
    def forward(
        cls,
        x: torch.Tensor,
        conv_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str | None,
        metadata: Conv1dPrefillMetadata,
    ) -> torch.Tensor:
        """Convolve the prefill tokens `x` (`(dim, num_tokens)`) and return the
        output in a new tensor of the same layout, leaving `x` intact. Each
        prefill reads its initial state from, and writes its final state to,
        its slot of `conv_states` (`(num_slots, dim, width - 1)`)."""
        raise NotImplementedError
