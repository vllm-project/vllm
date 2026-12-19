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
        - One instance per worker; shape is fixed at init, or by
          `set_capture_layers` before the first step, and covers the
          worst-case step (`max_num_batched_tokens` tokens).
        - Every routed layer overwrites the current step's token rows.
        - Under PCP, layers write this PCP rank's padded rows and
          `restore_pcp_rows` maps them to the global batch after the forward.
    """

    # Layer id -> row on the layer axis; `None` indexes rows by layer id.
    layer_slots: dict[int, int] | None = None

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

    def set_capture_layers(self, layer_ids: list[int]) -> None:
        """Keep one row per bound layer visit, in layer-visit order."""
        layers = sorted(set(layer_ids))
        if len(layers) != len(layer_ids):
            raise ValueError(
                "compact_layers needs one routed-experts capture per layer "
                f"visit, got layer ids {sorted(layer_ids)}"
            )
        self.layer_slots = {layer: slot for slot, layer in enumerate(layers)}
        self.shape_per_token = (len(layers), self.shape_per_token[1])
        self.device_buffer = self.device_buffer.new_zeros(
            (self.device_buffer.shape[0], *self.shape_per_token)
        )
        logger.info("RoutedExpertsCapturer: capturing layer visits %s", layers)

    def capture(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        slots = self.layer_slots
        slot = layer_id if slots is None else slots.get(layer_id, -1)
        if not 0 <= slot < self.device_buffer.shape[1]:
            raise IndexError(
                f"routed-experts layer {layer_id} exceeds capture buffer "
                f"layer count {self.device_buffer.shape[1]}"
            )

        local_topk_ids = self.restore_rows(topk_ids, get_forward_context())
        offset = dbo_current_ubatch_token_offset()
        self.device_buffer[offset : offset + len(local_topk_ids), slot] = local_topk_ids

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
        """Restore this DP/PCP rank's token rows, trimming trailing SP padding.

        Layout priority: cross-DP(/PCP) batch, local batch, PCP-gathered batch,
        gathered DP/PCP/TP shards, then a local TP shard. Gathered rows are
        DP-major, PCP-middle, TP-minor; preserve this priority when layout sizes
        coincide.

        Without DP metadata, use the pre-SP batch descriptor. Unknown counts
        pass through when PCP is disabled; known counts must match a full,
        sharded or padded batch. A full local batch avoids gathering, including
        zero/one-token batches where only the publishing TP0 rank needs the
        real rows.
        """
        n = topk_ids.shape[0]
        pcp_size = self.pcp_size
        pcp_rank = self.pcp_rank if pcp_size > 1 else 0
        dp_metadata = ctx.dp_metadata
        if dp_metadata is None:
            if ctx.batch_descriptor is None:
                assert pcp_size == 1, (
                    "RoutedExpertsCapturer: PCP capture requires "
                    "batch_descriptor when dp_metadata is None"
                )
                return topk_ids
            num_local_tokens = ctx.batch_descriptor.num_tokens
        else:
            num_tokens_dp = dp_metadata.num_tokens_across_dp_cpu
            num_local_tokens = int(num_tokens_dp[self.dp_rank].item())
            if n == pcp_size * int(num_tokens_dp.sum().item()):
                dp_start = int(num_tokens_dp[: self.dp_rank].sum().item())
                start = pcp_size * dp_start + pcp_rank * num_local_tokens
                return topk_ids[start : start + num_local_tokens]

        if n == num_local_tokens:
            return topk_ids

        if pcp_size > 1 and n == pcp_size * num_local_tokens:
            start = pcp_rank * num_local_tokens
            return topk_ids[start : start + num_local_tokens]

        if dp_metadata is not None:
            shard_sizes = dp_metadata.local_sizes
            if shard_sizes is not None and n == sum(shard_sizes):
                num_ranks = len(num_tokens_dp) * pcp_size
                if len(shard_sizes) % num_ranks != 0:
                    rank_label = (
                        "DP/PCP rank count" if pcp_size > 1 else "DP rank count"
                    )
                    raise ValueError(
                        "RoutedExpertsCapturer: gathered shard count "
                        f"{len(shard_sizes)} is not divisible by {rank_label} "
                        f"{num_ranks}"
                    )
                shards_per_rank = len(shard_sizes) // num_ranks
                rank = self.dp_rank * pcp_size + pcp_rank
                first_shard = rank * shards_per_rank
                start = sum(shard_sizes[:first_shard])
                return topk_ids[start : start + num_local_tokens]

        shard_n = (num_local_tokens + self.tp_size - 1) // self.tp_size
        if n == shard_n:
            return get_tp_group().all_gather(topk_ids.contiguous(), dim=0)[
                :num_local_tokens
            ]
        if dp_metadata is None and n == shard_n * self.tp_size * pcp_size:
            start = pcp_rank * shard_n * self.tp_size
            return topk_ids[start : start + num_local_tokens]

        raise AssertionError(
            f"RoutedExpertsCapturer: unexpected topk_ids batch dim {n} "
            f"(local_tokens={num_local_tokens}, dp_rank={self.dp_rank}, "
            f"pcp_size={pcp_size}, tp_size={self.tp_size})"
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
) -> list[int]:
    """Attach capture callbacks to the target model's MoE routers and return
    their layer ids."""
    from vllm.model_executor.layers.fused_moe.layer import MoERunner
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

    layer_ids: list[int] = []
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
            module.capture_fn = partial(capturer.capture, module.layer_id)
            layer_ids.append(module.layer_id)
            continue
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
        elif isinstance(module.router, BaseRouter):
            module.router.set_capture_fn(capture_fn)
        else:
            raise ValueError(
                "Routed-experts capture is not supported with router "
                f"{type(module.router).__name__}."
            )
        layer_ids.append(module.layer_id)

    if not layer_ids:
        raise ValueError("No supported MoE router found for routed-experts capture.")
    return layer_ids
