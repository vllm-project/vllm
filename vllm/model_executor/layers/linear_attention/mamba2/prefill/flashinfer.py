# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
from dataclasses import dataclass, replace

import torch

from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.linear_attention.kernel import LinearAttnSelectorConfig
from vllm.platforms.interface import DeviceCapability, PlatformEnum
from vllm.v1.kv_cache_interface import MambaSpec

from .base import (
    MambaSSDKernel,
    SSDLayerParams,
    SSDPrefillMetadata,
    SSDScanWarmup,
    SSDWarmupKey,
)

# Shapes and activation dtype FlashInfer's SSD scan is built for.
FLASHINFER_SSD_HEAD_DIM = 64
FLASHINFER_SSD_STATE_SIZE = 128
FLASHINFER_SSD_DTYPE = torch.bfloat16


@dataclass(frozen=True, slots=True)
class FlashInferSSDPrefillMetadata(SSDPrefillMetadata):
    """The prefills plus the buffers `ssd_combined_fwd` reads and writes."""

    checkpoint_token_indices: torch.Tensor | None
    """`(num_seqs,)` each prefill's checkpoint token in `x`, or -1 where it has
    none."""
    checkpoint_states: torch.Tensor | None
    """`(num_seqs, *state_shape)` the checkpoint states, one row per
    prefill."""


class FlashInferSSDKernel(MambaSSDKernel):
    backend = MambaBackendEnum.FLASHINFER

    @classmethod
    def _register_warmups(cls, key: SSDWarmupKey) -> None:
        """Only the scan: it reads and writes the state cache itself."""
        _SCAN_WARMUP.register_warmup(key)

    @classmethod
    def supports_platform(cls, platform: PlatformEnum) -> bool:
        return platform == PlatformEnum.CUDA

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability | None) -> bool:
        return capability is not None and capability.major == 10

    @classmethod
    def supports_dtype(cls, dtype: torch.dtype) -> bool:
        return dtype == FLASHINFER_SSD_DTYPE

    @classmethod
    def is_available(cls) -> bool:
        try:
            from flashinfer.mamba import ssd_combined_fwd  # noqa: F401
        except ImportError:
            return False
        return True

    @staticmethod
    @functools.cache
    def _fn():
        from flashinfer.mamba import ssd_combined_fwd

        return ssd_combined_fwd

    @classmethod
    def validate_kernel(cls, cfg: LinearAttnSelectorConfig) -> list[str]:
        reasons = []
        if isinstance(cfg.kv_cache_spec, MambaSpec):
            _, head_dim, state_size = cfg.kv_cache_spec.shapes[1]
            if head_dim != FLASHINFER_SSD_HEAD_DIM:
                reasons.append(
                    f"FlashInfer SSD requires head_dim {FLASHINFER_SSD_HEAD_DIM}, "
                    f"got {head_dim}"
                )
            if state_size != FLASHINFER_SSD_STATE_SIZE:
                reasons.append(
                    "FlashInfer SSD requires ssm_state_size "
                    f"{FLASHINFER_SSD_STATE_SIZE}, got {state_size}"
                )
        return reasons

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
    ) -> FlashInferSSDPrefillMetadata:
        device = query_start_loc.device
        num_prefills = query_start_loc_cpu.numel() - 1
        states_shape = (num_prefills, *kv_cache_spec.shapes[1])
        state_dtype = kv_cache_spec.dtypes[1]
        metadata = FlashInferSSDPrefillMetadata(
            query_start_loc,
            state_indices,
            has_initial_state,
            checkpoint_rows=None,
            checkpoint_token_indices=None,
            checkpoint_states=None,
        )
        if checkpoint_offsets is None:
            return metadata
        # Each row's checkpoint goes to its own row of the output; rows without
        # one have no token to capture.
        return replace(
            metadata,
            checkpoint_rows=torch.arange(
                num_prefills, dtype=torch.int32, device=device
            ),
            checkpoint_token_indices=torch.where(
                checkpoint_offsets > 0, query_start_loc[:-1] + checkpoint_offsets, -1
            ),
            checkpoint_states=torch.empty(
                states_shape, dtype=state_dtype, device=device
            ),
        )

    @classmethod
    def read_initial_states(
        cls, ssm_state: torch.Tensor, metadata: SSDPrefillMetadata
    ) -> None:
        """None: the scan reads each prefill's cached state from its slot."""
        return None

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
        assert isinstance(metadata, FlashInferSSDPrefillMetadata)
        slots, flags = metadata.state_indices, metadata.has_initial_state
        # Each prefill starts from its slot's state (zeros where its flag is
        # off) and its final state is written back to the slot.
        cls._fn()(
            x.unsqueeze(0),
            dt.unsqueeze(0),
            layer.A,
            B.unsqueeze(0),
            C.unsqueeze(0),
            D=layer.D,
            dt_bias=layer.dt_bias,
            dt_softplus=True,
            initial_states=ssm_state if flags is not None else None,
            initial_state_slots=slots if flags is not None else None,
            initial_state_flags=flags,
            final_states=ssm_state,
            final_state_slots=slots,
            state_dtype=ssm_state.dtype,
            cu_seqlens=metadata.query_start_loc,
            checkpoint_token_indices=metadata.checkpoint_token_indices,
            checkpoint_state_slots=metadata.checkpoint_rows,
            checkpoint_states=metadata.checkpoint_states,
            out=out.unsqueeze(0),
        )
        return None, metadata.checkpoint_states


_SCAN_WARMUP = SSDScanWarmup(FlashInferSSDKernel)
