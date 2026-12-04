# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from functools import cache

import torch

from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform
from vllm.platforms.interface import PlatformEnum
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
)

from .base import Conv1dPrefillKernel, Conv1dPrefillMetadata


@dataclass(frozen=True, slots=True)
class TritonConv1dPrefillMetadata(Conv1dPrefillMetadata):
    """The prefills plus the chunk map `causal_conv1d_fn` reads."""

    nums_dict: dict
    batch_ptr: torch.Tensor
    token_chunk_offset_ptr: torch.Tensor


class TritonConv1dPrefillKernel(Conv1dPrefillKernel):
    backend = MambaBackendEnum.TRITON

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
        dim, state_len = conv_state.shape[1:]
        for state_indices_stride in state_indices_strides:
            _WARMUP.register_warmup(
                _WarmupCase(
                    dim,
                    state_len,
                    tuple(conv_state.stride()),
                    conv_state.dtype,
                    x_row_stride,
                    weight_dtype,
                    bias_dtype,
                    width,
                    activation,
                    state_indices_stride,
                )
            )

    @classmethod
    def supports_platform(cls, platform: PlatformEnum) -> bool:
        return platform != PlatformEnum.CPU

    @classmethod
    def prepare_metadata(
        cls,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
    ) -> TritonConv1dPrefillMetadata:
        nums_dict, batch_ptr, token_chunk_offset_ptr = compute_causal_conv1d_metadata(
            query_start_loc_cpu, device=query_start_loc.device
        )
        return TritonConv1dPrefillMetadata(
            query_start_loc,
            state_indices,
            has_initial_state,
            nums_dict,
            batch_ptr,
            token_chunk_offset_ptr,
        )

    @staticmethod
    @cache
    def _fn():
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_fn,
        )

        return causal_conv1d_fn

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
        assert isinstance(metadata, TritonConv1dPrefillMetadata)
        return cls._fn()(
            x,
            weight,
            bias,
            conv_states=conv_states,
            query_start_loc=metadata.query_start_loc,
            cache_indices=metadata.state_indices,
            has_initial_state=metadata.has_initial_state,
            activation=activation,
            metadata=metadata,
        )


@dataclass(frozen=True, slots=True)
class _WarmupCase:
    """A layer's prefill as `causal_conv1d_fn` compiles it: the conv state's
    strides and the slots' stride are compile-time constants."""

    dim: int
    state_len: int
    state_strides: tuple[int, ...]
    state_dtype: torch.dtype
    x_row_stride: int
    weight_dtype: torch.dtype
    bias_dtype: torch.dtype | None
    width: int
    activation: str | None
    state_indices_stride: int


class _PrefillWarmup(VllmJitKernel[_WarmupCase]):
    """Compiles `causal_conv1d_fn` for a layer's prefills, which it otherwise
    compiles on the layer's first prefill."""

    def get_warmup_keys(self, case: _WarmupCase) -> list[_WarmupCase]:
        return [case]

    @torch.inference_mode()
    def compile(self, compile_key: _WarmupCase) -> None:
        case = compile_key
        device = torch.device(current_platform.device_type)
        # Two slots with the cache's strides, and one token of a sequence in
        # the null block, which the kernel skips.
        state = torch.empty_strided(
            (2, case.dim, case.state_len),
            case.state_strides,
            device=device,
            dtype=case.state_dtype,
        )
        rows = torch.empty(1, case.x_row_stride, device=device, dtype=case.weight_dtype)
        weight = torch.empty(
            case.dim, case.width, device=device, dtype=case.weight_dtype
        )
        bias = (
            None
            if case.bias_dtype is None
            else torch.empty(case.dim, device=device, dtype=case.bias_dtype)
        )
        slots = torch.full(
            (1, case.state_indices_stride),
            NULL_BLOCK_ID,
            dtype=torch.int32,
            device=device,
        )[:, 0]
        query_start_loc = torch.tensor([0, 1], dtype=torch.int32)
        kernel = TritonConv1dPrefillKernel
        metadata = kernel.prepare_metadata(
            query_start_loc.to(device),
            query_start_loc,
            slots,
            torch.zeros(1, dtype=torch.bool, device=device),
        )
        kernel.forward(
            rows[:, : case.dim].T, state, weight, bias, case.activation, metadata
        )


_WARMUP = _PrefillWarmup()
