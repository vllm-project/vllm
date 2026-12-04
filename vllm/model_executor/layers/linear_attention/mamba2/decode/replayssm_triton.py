# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.linear_attention.kernel import LinearAttnSelectorConfig
from vllm.model_executor.layers.linear_attention.replayssm.plan import (
    ReplaySSMDecodePlan,
    ReplaySSMRingPlanner,
    get_replayssm_align_block_size,
)
from vllm.platforms.interface import PlatformEnum
from vllm.v1.kv_cache_interface import MambaSpec

from .base import SSUBuffers, SSUDecodeMetadata, SSULayer
from .replayssm_base import MambaReplaySSMKernel, ReplaySSMLayer
from .triton import triton_stochastic_rounding_reasons

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.linear_attention.lifecycle import GroupLayers
    from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadata


@dataclass(frozen=True, slots=True)
class TritonReplaySSMBuffers(SSUBuffers):
    # Filled on the GPU each step by `plan_replayssm_decode`.
    write_pos: torch.Tensor
    is_flush: torch.Tensor
    # Precomputed B·C products, (rows, ngroups, buffer_len).
    bc_pre: torch.Tensor
    # The ring alignment with prefix caching, else 0.
    align_block_size: int


@dataclass(frozen=True, slots=True)
class TritonReplaySSMDecodeMetadata(SSUDecodeMetadata):
    """The decode rows plus the step's ring plan, which the step lifecycle
    fills before the forward, and the B·C scratch."""

    bc_pre: torch.Tensor
    """`(num_rows, ngroups, buffer_len)` precomputed B·C products."""
    ring_plan: ReplaySSMDecodePlan


@dataclass(frozen=True, slots=True)
class TritonReplaySSMPlanner(ReplaySSMRingPlanner):
    """Plans each group's step from its Mamba metadata, whose decode rows'
    ring plan is in this kernel's metadata."""

    def plan_group(self, layer: Any, metadata: "BaseMambaAttentionMetadata") -> None:
        plan = None
        if metadata.num_decodes:
            assert isinstance(metadata.ssu_decode, TritonReplaySSMDecodeMetadata)
            plan = metadata.ssu_decode.ring_plan
        self.plan_rows(
            layer,
            metadata.state_indices_tensor_p if metadata.num_prefills else None,
            plan,
        )


class TritonReplaySSMKernel(MambaReplaySSMKernel):
    """Standard (non-speculative) decode. Its step lifecycle plans each step's
    ring positions on the GPU before the forward (`ReplaySSMRingPlanner`)."""

    backend = MambaBackendEnum.TRITON
    name = "Triton ReplaySSM"

    @classmethod
    def supports_platform(cls, platform: PlatformEnum) -> bool:
        return platform != PlatformEnum.CPU

    @classmethod
    def supports_stochastic_rounding(cls) -> bool:
        return True

    @classmethod
    def supports_pipeline_parallel(cls) -> bool:
        return True

    @classmethod
    def validate_kernel(cls, cfg: LinearAttnSelectorConfig) -> list[str]:
        return super().validate_kernel(cfg) + triton_stochastic_rounding_reasons(cfg)

    @classmethod
    def make_step_lifecycle(
        cls, layers_by_group: "Sequence[GroupLayers]"
    ) -> ReplaySSMRingPlanner:
        return TritonReplaySSMPlanner.from_groups(layers_by_group)

    @classmethod
    def allocate_buffers(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_spec: MambaSpec,
        max_cudagraph_decodes: int,
        device: torch.device,
    ) -> TritonReplaySSMBuffers:
        rows = max(max_cudagraph_decodes, vllm_config.scheduler_config.max_num_seqs)
        # The page holds (conv, ssm, x_cache, B_cache, dt_cache, trackers);
        # B_cache is (ngroups, ring_len, dstate).
        ngroups = kv_cache_spec.shapes[3][0]
        cache_config = vllm_config.cache_config
        return TritonReplaySSMBuffers(
            write_pos=torch.zeros((rows,), dtype=torch.int32, device=device),
            is_flush=torch.zeros((rows,), dtype=torch.int8, device=device),
            bc_pre=torch.empty(
                (rows, ngroups, cache_config.replayssm_buffer_len),
                dtype=torch.float32,
                device=device,
            ),
            align_block_size=(
                get_replayssm_align_block_size(cache_config, kv_cache_spec.block_size)
                if cache_config.enable_prefix_caching
                else 0
            ),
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
    ) -> TritonReplaySSMDecodeMetadata:
        assert isinstance(buffers, TritonReplaySSMBuffers)
        num_rows = state_indices.shape[0]
        # Padded rows have NULL_BLOCK_ID slots and are planned as no-ops.
        return TritonReplaySSMDecodeMetadata(
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            bc_pre=buffers.bc_pre[:num_rows],
            ring_plan=ReplaySSMDecodePlan(
                state_indices,
                buffers.write_pos[:num_rows],
                buffers.is_flush[:num_rows],
                seq_lens if buffers.align_block_size else None,
                buffers.align_block_size,
            ),
        )

    @staticmethod
    @cache
    def _fn():
        from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_output_only import (  # noqa: E501
            selective_state_update_replayssm_output_only,
        )

        return selective_state_update_replayssm_output_only

    @classmethod
    def forward(
        cls,
        layer: SSULayer,
        metadata: SSUDecodeMetadata,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        out: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> None:
        layer = cast(ReplaySSMLayer, layer)
        assert isinstance(metadata, TritonReplaySSMDecodeMetadata)
        plan = metadata.ring_plan
        x_cache, B_cache, dt_cache = layer.kv_cache[2:5]
        mamba_config = layer.mamba_config
        cls._fn()(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            dt_softplus=True,
            x_cache=x_cache,
            dt_cache=dt_cache,
            B_cache=B_cache,
            bc_pre=metadata.bc_pre,
            write_pos=plan.write_pos,
            is_flush=plan.is_flush,
            max_cache_len=layer.ssu_state.buffer_len,
            state_batch_indices=metadata.state_indices,
            out=out,
            enable_stochastic_rounding=mamba_config.enable_stochastic_rounding,
            cache_philox_rounds=mamba_config.stochastic_rounding_philox_rounds,
        )
