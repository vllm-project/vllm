# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
from dataclasses import dataclass

import torch

from vllm.config.mamba import MambaBackendEnum
from vllm.platforms.interface import PlatformEnum
from vllm.v1.kv_cache_interface import MambaSpec

from .base import MambaSSDKernel, SSDLayerParams, SSDPrefillMetadata, SSDWarmupKey


@dataclass(frozen=True, slots=True)
class CPUSSDPrefillMetadata(SSDPrefillMetadata):
    """The prefills plus the chunk size the CPU scan splits them by."""

    chunk_size: int


class CPUSSDKernel(MambaSSDKernel):
    backend = MambaBackendEnum.CPU

    @classmethod
    def _register_warmups(cls, key: SSDWarmupKey) -> None:
        """Nothing to compile: the CPU kernel launches no Triton."""

    @classmethod
    def supports_platform(cls, platform: PlatformEnum) -> bool:
        return platform == PlatformEnum.CPU

    @staticmethod
    @functools.cache
    def _fn():
        from vllm.model_executor.layers.mamba.ops.cpu.mamba_ssm import (
            _mamba_chunk_scan_combined_fwd_cpu,
        )

        return _mamba_chunk_scan_combined_fwd_cpu

    @classmethod
    def prepare_metadata(
        cls,
        kv_cache_spec: MambaSpec,
        chunk_size: int,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        num_computed_tokens_cpu: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        checkpoint_offsets: torch.Tensor | None,
        checkpoint_offsets_cpu: list[int] | None,
    ) -> CPUSSDPrefillMetadata:
        assert checkpoint_offsets is None, (
            "The CPU SSD kernel cannot export prefill checkpoints."
        )
        return CPUSSDPrefillMetadata(
            query_start_loc, state_indices, has_initial_state, None, chunk_size
        )

    @classmethod
    def gather_states(
        cls,
        ssm_state: torch.Tensor,
        indices: torch.Tensor,
        has_initial_states: torch.Tensor,
    ) -> torch.Tensor:
        return torch.where(
            has_initial_states[:, None, None, None], ssm_state[indices], 0
        )

    @classmethod
    def write_final_states(
        cls,
        ssm_state: torch.Tensor,
        final_states: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        ssm_state[indices] = final_states

    @classmethod
    def _scan(
        cls,
        layer: SSDLayerParams,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        out: torch.Tensor,
        ssm_state: torch.Tensor,
        metadata: SSDPrefillMetadata,
        initial_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        assert isinstance(metadata, CPUSSDPrefillMetadata)
        final_states = cls._fn()(
            x,
            dt,
            layer.A,
            B,
            C,
            metadata.chunk_size,
            out,
            D=layer.D,
            dt_bias=layer.dt_bias,
            initial_states=initial_states,
            cu_seqlens=metadata.query_start_loc,
            dt_softplus=True,
            state_dtype=ssm_state.dtype,
        )
        return final_states, None
