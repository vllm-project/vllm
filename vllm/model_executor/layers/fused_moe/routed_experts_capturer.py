# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from
# https://github.com/sgl-project/sglang/blob/bed301a5acaa9577c9aa706468bdf242f6a43051/python/sglang/srt/layers/moe/routed_experts_capturer.py

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_pcp_group, get_tp_group
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

logger = logging.getLogger(__name__)


@runtime_checkable
class RoutedExpertsCaptureSource(Protocol):
    layer_id: int
    capture_fn: Callable[[torch.Tensor], None] | None


@runtime_checkable
class RoutedExpertsRowRestorer(Protocol):
    def restore_routed_experts_rows(
        self, topk_ids: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        """Restore local token-ordered logical IDs for all captured MoE layers.

        Binding selects the first provider. Read current metadata from `ctx`;
        do not depend on the provider's layer-specific state or modify input.
        Return a 2-D tensor with the input device, dtype and top-k width.
        Collectives must be rank-consistent and graph-replay safe.
        """
        ...


def _get_routed_experts_shape(vllm_config: VllmConfig) -> tuple[int, int, int]:
    model_config = vllm_config.model_config
    # One row per layer visit for models that run some decoder layers several
    # times per token (Inkling2 loop checkpoints).
    num_layers = (
        getattr(model_config.hf_text_config, "num_layer_visits", None)
        or model_config.get_total_num_hidden_layers()
    )
    num_experts = model_config.get_num_experts()
    num_experts_per_tok = model_config.get_num_experts_per_tok()
    if num_layers <= 0 or num_experts <= 0 or num_experts_per_tok <= 0:
        raise ValueError(
            "Routed-experts capture requires positive layer, expert, and "
            "experts-per-token counts, got "
            f"{num_layers=}, {num_experts=}, {num_experts_per_tok=}."
        )
    return num_layers, num_experts, num_experts_per_tok


def _routed_experts_dtype_name(num_experts: int) -> str:
    return "uint8" if num_experts <= 256 else "uint16"


def get_routed_experts_bytes_per_token(vllm_config: VllmConfig) -> int:
    num_layers, num_experts, num_experts_per_tok = _get_routed_experts_shape(
        vllm_config
    )
    itemsize = getattr(torch, _routed_experts_dtype_name(num_experts)).itemsize
    return num_layers * num_experts_per_tok * itemsize


class RoutedExpertsCapturer:
    """Worker-side capturer for routed experts, lives on GPU.

    Layer-level hooks call `capture` inside the forward pass. Routing
    rows owned by this DP rank are written into a preallocated device buffer.

    The device buffer uses `int32`. Stable snapshots use the narrowest dtype
    that can represent every logical expert ID.

    Invariants:
        - One instance per worker; shape is fixed at init and covers the
          worst-case step (`max_num_batched_tokens` tokens).
        - Every routed layer overwrites the current step's token rows.
        - Under PCP, layers write this PCP rank's padded rows and
          `restore_pcp_rows` maps them to the global batch after the forward.
    """

    def __init__(
        self,
        max_num_batched_tokens: int,
        vllm_config: VllmConfig,
    ) -> None:
        num_layers, num_experts, num_experts_per_tok = _get_routed_experts_shape(
            vllm_config
        )
        self.shape_per_token = (num_layers, num_experts_per_tok)
        self.output_dtype_name = _routed_experts_dtype_name(num_experts)
        self.output_dtype = getattr(torch, self.output_dtype_name)
        logger.info(
            "RoutedExpertsCapturer: allocating buffer with "
            "max_tokens=%d, num_layers=%d, num_experts_per_tok=%d "
            "(hf_config.model_type=%s)",
            max_num_batched_tokens,
            num_layers,
            num_experts_per_tok,
            vllm_config.model_config.hf_text_config.model_type,
        )
        self.device_buffer = torch.zeros(
            (max_num_batched_tokens, *self.shape_per_token),
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.restore_rows: Callable[[torch.Tensor, ForwardContext], torch.Tensor] = (
            self._restore_local_topk_ids
        )
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        self.pcp_uses_sequence_parallel_moe = (
            self.pcp_size > 1 and vllm_config.parallel_config.use_sequence_parallel_moe
        )

    def capture(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        *,
        sequence_parallel_ep_gathered: bool | None = None,
    ) -> None:
        if not 0 <= layer_id < self.device_buffer.shape[1]:
            raise IndexError(
                f"routed-experts layer {layer_id} exceeds capture buffer "
                f"layer count {self.device_buffer.shape[1]}"
            )

        ctx = get_forward_context()
        if sequence_parallel_ep_gathered is not None:
            local_topk_ids = self._restore_sequence_parallel_pcp_rank_topk_ids(
                topk_ids, ctx, sequence_parallel_ep_gathered
            )
        elif self.pcp_size > 1:
            local_topk_ids = self._restore_pcp_rank_topk_ids(topk_ids, ctx)
        else:
            local_topk_ids = self.restore_rows(topk_ids, ctx)
        offset = dbo_current_ubatch_token_offset()
        self.device_buffer[offset : offset + len(local_topk_ids), layer_id] = (
            local_topk_ids
        )

    def _restore_pcp_rank_topk_ids(
        self, topk_ids: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        """Return this PCP rank's `N` padded rows.

        Routers see either these rows (EP all2all kernels) or the `N` padded
        rows of every PCP rank in rank-major order. With DP > 1 the gather may
        span the DP ranks too, DP-major and PCP-minor. The slice depends only
        on the padded sizes, so CUDA graph replays write the same rows.
        """
        num_rows = topk_ids.shape[0]
        dp_metadata = ctx.dp_metadata
        if dp_metadata is None:
            assert ctx.batch_descriptor is not None
            num_local_tokens = num_tokens_all_dp = ctx.batch_descriptor.num_tokens
            dp_start = 0
        else:
            num_tokens_dp = dp_metadata.num_tokens_across_dp_cpu
            num_local_tokens = int(num_tokens_dp[self.dp_rank].item())
            num_tokens_all_dp = int(num_tokens_dp.sum().item())
            dp_start = int(num_tokens_dp[: self.dp_rank].sum().item())

        if num_rows == num_local_tokens:
            return topk_ids
        if num_rows == self.pcp_size * num_local_tokens:
            start = self.pcp_rank * num_local_tokens
        elif num_rows == self.pcp_size * num_tokens_all_dp:
            start = (self.pcp_size * dp_start) + self.pcp_rank * num_local_tokens
        else:
            raise AssertionError(
                f"RoutedExpertsCapturer: unexpected PCP topk_ids batch dim "
                f"{num_rows} (local_tokens={num_local_tokens}, "
                f"pcp_size={self.pcp_size}, dp_rank={self.dp_rank})"
            )
        return topk_ids[start : start + num_local_tokens]

    def _restore_sequence_parallel_pcp_rank_topk_ids(
        self, topk_ids: torch.Tensor, ctx: ForwardContext, gathered_across_ep: bool
    ) -> torch.Tensor:
        """Recover this PCP rank's rows before the per-step PCP gather."""
        dp_metadata = ctx.dp_metadata
        assert dp_metadata is not None, "Sequence-parallel PCP needs DP metadata"
        num_tokens_dp = dp_metadata.num_tokens_across_dp_cpu
        num_local_tokens = int(num_tokens_dp[self.dp_rank].item())
        num_rows = topk_ids.shape[0]
        if gathered_across_ep:
            shard_sizes = dp_metadata.local_sizes
            expected_shards = len(num_tokens_dp) * self.pcp_size * self.tp_size
            assert (
                shard_sizes is not None
                and len(shard_sizes) == expected_shards
                and num_rows == sum(shard_sizes)
            ), (
                "Unexpected EP-gathered routing rows for sequence-parallel PCP: "
                f"{num_rows=}, {expected_shards=}, {shard_sizes=}."
            )
            # EP orders TP shards within each PCP rank, in DP-major order.
            first_shard = (self.dp_rank * self.pcp_size + self.pcp_rank) * self.tp_size
            start = sum(shard_sizes[:first_shard])
            return topk_ids[start : start + num_local_tokens]

        shard_n = (num_local_tokens + self.tp_size - 1) // self.tp_size
        assert num_rows == shard_n, (
            "Unexpected TP-sharded routing rows for sequence-parallel PCP: "
            f"{num_rows=}, expected {shard_n}."
        )
        if shard_n == 0:
            return topk_ids
        gathered = get_tp_group().all_gather(topk_ids.contiguous(), dim=0)
        return gathered[:num_local_tokens]

    def restore_pcp_rows(self, pcp_manager: PCPManager, write: bool) -> None:
        """Map the step's PCP rank rows to global batch order, written to
        `device_buffer` if `write`.

        Every rank of the output PCP group calls this after the forward,
        outside CUDA graphs. One all-gather covers every layer.
        """
        num_local_tokens = pcp_manager.num_gathered_tokens // self.pcp_size
        gathered = get_pcp_group().all_gather(
            self.device_buffer[:num_local_tokens], dim=0
        )
        if write:
            rows = pcp_manager.restore_gathered(gathered)
            self.device_buffer[: len(rows)] = rows

    def _restore_local_topk_ids(
        self, topk_ids: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        """Restore this DP rank's token rows, trimming trailing SP padding.

        Layout priority: cross-DP batch, local batch, gathered DP/TP shards,
        then a local TP shard. Gathered rows are DP-major/TP-minor; preserve
        this priority when layout sizes coincide. PCP is unsupported.

        Without DP metadata, use the pre-SP batch descriptor. Unknown counts
        pass through; known counts must match a full, sharded or padded batch.
        A full local batch avoids gathering, including zero/one-token batches
        where only the publishing TP0 rank needs the real rows.
        """
        n = topk_ids.shape[0]
        dp_metadata = ctx.dp_metadata
        if dp_metadata is None:
            if ctx.batch_descriptor is None:
                return topk_ids
            num_local_tokens = ctx.batch_descriptor.num_tokens
        else:
            num_tokens_dp = dp_metadata.num_tokens_across_dp_cpu
            num_local_tokens = int(num_tokens_dp[self.dp_rank].item())
            if n == int(num_tokens_dp.sum().item()):
                end = int(num_tokens_dp[: self.dp_rank + 1].sum().item())
                return topk_ids[end - num_local_tokens : end]

        if n == num_local_tokens:
            return topk_ids

        if dp_metadata is not None:
            shard_sizes = dp_metadata.local_sizes
            if shard_sizes is not None and n == sum(shard_sizes):
                num_dp_ranks = len(num_tokens_dp)
                if len(shard_sizes) % num_dp_ranks != 0:
                    raise ValueError(
                        "RoutedExpertsCapturer: gathered shard count "
                        f"{len(shard_sizes)} is not divisible by DP rank count "
                        f"{num_dp_ranks}"
                    )
                shards_per_dp_rank = len(shard_sizes) // num_dp_ranks
                first_shard = self.dp_rank * shards_per_dp_rank
                start = sum(shard_sizes[:first_shard])
                return topk_ids[start : start + num_local_tokens]

        shard_n = (num_local_tokens + self.tp_size - 1) // self.tp_size
        if n == shard_n:
            return get_tp_group().all_gather(topk_ids.contiguous(), dim=0)[
                :num_local_tokens
            ]
        if dp_metadata is None and n == shard_n * self.tp_size:
            return topk_ids[:num_local_tokens]

        raise AssertionError(
            f"RoutedExpertsCapturer: unexpected topk_ids batch dim {n} "
            f"(local_tokens={num_local_tokens}, "
            f"dp_rank={self.dp_rank}, tp_size={self.tp_size})"
        )

    def snapshot_routing_data(self, num_tokens: int) -> torch.Tensor:
        """Return a stable snapshot of the current routing data."""
        return self.device_buffer[:num_tokens].to(self.output_dtype)


class RoutedExpertsSink:
    """Layer-owned buffer and callback for the expert ids a monolithic kernel
    routes to; it outlives kernel rebuilds on weight reload."""

    def __init__(
        self, moe_config: FusedMoEConfig, capture_fn: Callable[[torch.Tensor], None]
    ) -> None:
        # Sized for per-rank batches gathered across the EP group, or else
        # across the DP and PCP ranks.
        group_size = (
            moe_config.ep_size
            if moe_config.use_ep
            else moe_config.dp_size * moe_config.pcp_size
        )
        self.buffer = torch.empty(
            (moe_config.max_num_tokens * group_size, moe_config.experts_per_token),
            dtype=torch.int16,
            device=moe_config.device,
        )
        self.capture_fn = capture_fn


def bind_routed_experts_capturer(
    model: torch.nn.Module,
    capturer: RoutedExpertsCapturer,
) -> None:
    """Attach capture callbacks to the target model's MoE routers."""
    from vllm.model_executor.layers.fused_moe.layer import MoERunner
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

    num_bound = 0
    restorer_bound = False
    for module in model.modules():
        if not isinstance(module, (MoERunner, RoutedExpertsCaptureSource)):
            continue
        if not restorer_bound and isinstance(module, RoutedExpertsRowRestorer):
            if capturer.pcp_size > 1:
                raise ValueError(
                    "Routed-experts row restorers do not support prefill "
                    "context parallelism."
                )
            capturer.restore_rows = module.restore_routed_experts_rows
            restorer_bound = True
        if isinstance(module, RoutedExpertsCaptureSource):
            if capturer.pcp_uses_sequence_parallel_moe:
                raise ValueError(
                    "Direct routed-experts capture sources do not support prefill "
                    "context parallelism with sequence-parallel MoE."
                )
            module.capture_fn = partial(capturer.capture, module.layer_id)
            num_bound += 1
            continue
        capture_fn: Callable[[torch.Tensor], None]
        if (
            capturer.pcp_uses_sequence_parallel_moe
            and module.moe_config.is_sequence_parallel
        ):

            def capture_sp_rows(
                topk_ids: torch.Tensor, layer: MoERunner = module
            ) -> None:
                capturer.capture(
                    layer.layer_id,
                    topk_ids,
                    sequence_parallel_ep_gathered=layer.routing_rows_are_ep_gathered,
                )

            capture_fn = capture_sp_rows
        else:
            capture_fn = partial(capturer.capture, module.layer_id)
        quant_method = module._quant_method
        if quant_method.is_monolithic:
            moe_kernel = getattr(quant_method, "moe_kernel", None)
            impl = getattr(moe_kernel, "impl", None)
            fused_experts = getattr(impl, "fused_experts", None)
            if not (
                isinstance(fused_experts, FusedMoEExpertsMonolithic)
                and fused_experts.supports_routing_replay_capture()
            ):
                raise ValueError(
                    "Routed-experts capture is not supported with monolithic "
                    f"MoE kernel {type(fused_experts).__name__}."
                )
            module.routed_experts.routing_sink = RoutedExpertsSink(
                fused_experts.moe_config, capture_fn
            )
            num_bound += 1
        elif isinstance(module.router, BaseRouter):
            module.router.set_capture_fn(capture_fn)
            num_bound += 1
        else:
            raise ValueError(
                "Routed-experts capture is not supported with router "
                f"{type(module.router).__name__}."
            )

    if num_bound == 0:
        raise ValueError("No supported MoE router found for routed-experts capture.")
