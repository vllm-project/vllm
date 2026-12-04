# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
from dataclasses import dataclass

import torch

from vllm.config.mamba import MambaBackendEnum
from vllm.platforms.interface import PlatformEnum
from vllm.v1.kv_cache_interface import MambaSpec

from .base import (
    MambaSSDKernel,
    SSDLayerParams,
    SSDPrefillMetadata,
    SSDScanWarmup,
    SSDWarmupKey,
)


@dataclass(frozen=True, slots=True)
class TritonSSDPrefillMetadata(SSDPrefillMetadata):
    """The prefills plus the chunk layout `mamba_chunk_scan_combined_varlen`
    reads: chunks of one prefill each, ending on the `chunk_size` grid and on
    each checkpoint."""

    chunk_size: int
    cu_chunk_seqlens: torch.Tensor
    """`(num_chunks + 1,)` token offsets of the chunks."""
    last_chunk_indices: torch.Tensor
    """`(num_seqs,)` each prefill's last chunk."""
    seq_idx: torch.Tensor
    """`(num_chunks,)` each chunk's prefill."""


class TritonSSDKernel(MambaSSDKernel):
    backend = MambaBackendEnum.TRITON

    @classmethod
    def _register_warmups(cls, key: SSDWarmupKey) -> None:
        super()._register_warmups(key)
        _SCAN_WARMUP.register_warmup(key)

    @classmethod
    def supports_platform(cls, platform: PlatformEnum) -> bool:
        return platform != PlatformEnum.CPU

    @staticmethod
    @functools.cache
    def _fn():
        from vllm.model_executor.layers.mamba.ops.ssd_combined import (
            mamba_chunk_scan_combined_varlen,
        )

        return mamba_chunk_scan_combined_varlen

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
    ) -> TritonSSDPrefillMetadata:
        from vllm.v1.attention.backends.mamba_attn import (
            BaseMambaAttentionMetadataBuilder,
        )

        # The host offsets place a chunk boundary on each checkpoint, whose
        # chunk's state is that prefill's checkpoint row.
        cu_chunk_seqlens, seq_idx, last_chunk_indices, checkpoint_rows = (
            BaseMambaAttentionMetadataBuilder._build_chunk_metadata_tensors(
                chunk_size,
                num_computed_tokens_cpu,
                query_start_loc_cpu,
                query_start_loc.device,
                checkpoint_offsets_cpu,
            )
        )
        return TritonSSDPrefillMetadata(
            query_start_loc,
            state_indices,
            has_initial_state,
            checkpoint_rows,
            chunk_size,
            cu_chunk_seqlens,
            last_chunk_indices,
            seq_idx,
        )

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
        assert isinstance(metadata, TritonSSDPrefillMetadata)
        # With checkpoints the kernel returns every chunk's state; otherwise it
        # writes the final states itself.
        exports = metadata.checkpoint_rows is not None
        states = cls._fn()(
            x,
            dt,
            layer.A,
            B,
            C,
            metadata.chunk_size,
            cu_seqlens=metadata.query_start_loc,
            cu_chunk_seqlens=metadata.cu_chunk_seqlens,
            last_chunk_indices=metadata.last_chunk_indices,
            seq_idx=metadata.seq_idx,
            out=out,
            D=layer.D,
            dt_bias=layer.dt_bias,
            initial_states=initial_states,
            dt_softplus=True,
            return_intermediate_states=exports,
            state_dtype=ssm_state.dtype,
            final_states_out=None if exports else ssm_state,
            final_state_indices=None if exports else metadata.state_indices,
        )
        if not exports:
            return None, None
        return states[metadata.last_chunk_indices], states


_SCAN_WARMUP = SSDScanWarmup(TritonSSDKernel)
