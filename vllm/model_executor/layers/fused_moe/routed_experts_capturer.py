# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from
# https://github.com/sgl-project/sglang/blob/bed301a5acaa9577c9aa706468bdf242f6a43051/python/sglang/srt/layers/moe/routed_experts_capturer.py

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import Protocol, runtime_checkable

import torch

from vllm.config import VllmConfig
from vllm.distributed.aux_output_connector.routed_experts_codec import EliasFanoFormat
from vllm.distributed.parallel_state import get_tp_group
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.routed_experts_encoder import (
    RoutedExpertsRowEncoder,
)
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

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


def _elias_fano_format(vllm_config: VllmConfig) -> EliasFanoFormat | None:
    aux_output_config = getattr(vllm_config, "aux_output_config", None)
    if getattr(aux_output_config, "routed_experts_encoding", "ids") != "elias_fano":
        return None
    model_config = vllm_config.model_config
    return EliasFanoFormat.create(
        model_config.get_num_experts(), model_config.get_num_experts_per_tok()
    )


def get_routed_experts_bytes_per_token(vllm_config: VllmConfig) -> int:
    num_layers, num_experts, num_experts_per_tok = _get_routed_experts_shape(
        vllm_config
    )
    if (fmt := _elias_fano_format(vllm_config)) is not None:
        # An upper bound: records cover only the MoE layers the worker binds.
        return fmt.record_bytes(num_layers)
    itemsize = getattr(torch, _routed_experts_dtype_name(num_experts)).itemsize
    return num_layers * num_experts_per_tok * itemsize


class RoutedExpertsCapturer:
    """Worker-side capturer for routed experts, lives on GPU.

    Layer-level hooks call `capture` inside the forward pass. Routing
    rows owned by this DP rank are written into a preallocated device buffer.

    The device buffer uses `int32`. Stable snapshots use the narrowest dtype
    that can represent every logical expert ID.

    With the `elias_fano` encoding, each capture writes its layer's rows
    straight into a `uint8` buffer of one record per token, over the MoE
    layers only, and a snapshot is a copy of it.

    Invariants:
        - One instance per worker; shape covers the worst-case step
          (`max_num_batched_tokens` tokens), fixed once the binder reports the
          captured layers (`set_capture_layers`).
        - Every routed layer overwrites the current step's token rows.
    """

    ef_format: EliasFanoFormat | None = None

    def __init__(
        self,
        max_num_batched_tokens: int,
        vllm_config: VllmConfig,
    ) -> None:
        num_layers, num_experts, num_experts_per_tok = _get_routed_experts_shape(
            vllm_config
        )
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.restore_rows: Callable[[torch.Tensor, ForwardContext], torch.Tensor] = (
            self._restore_local_topk_ids
        )
        self._max_num_batched_tokens = max_num_batched_tokens
        self._num_layers = num_layers
        # Elias-Fano: byte offset of each captured layer's row in a record.
        self._row_offsets: dict[int, int] = {}
        self.ef_format = _elias_fano_format(vllm_config)
        if self.ef_format is not None:
            self.output_dtype_name = "uint8"
            self.output_dtype = torch.uint8
            # Sized for the MoE layers once the binder reports them.
            self.shape_per_token: tuple[int, ...] = (
                self.ef_format.record_bytes(num_layers),
            )
            self.device_buffer = torch.empty(
                (0, *self.shape_per_token),
                dtype=torch.uint8,
                device=current_platform.device_type,
            )
            return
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

    def set_capture_layers(self, layer_ids: list[int]) -> None:
        """Size the Elias-Fano record for the layers the binder hooked: one row
        per distinct layer, in hidden-layer order. No-op for the `ids`
        encoding, whose buffer covers every hidden layer."""
        fmt = self.ef_format
        if fmt is None:
            return
        layers = sorted(set(layer_ids))
        if not layers or layers[0] < 0 or layers[-1] >= self._num_layers:
            raise ValueError(
                f"Routed-experts capture layers {layers} are not hidden layers "
                f"in [0, {self._num_layers})."
            )
        self._row_offsets = {
            layer: slot * fmt.row_bytes for slot, layer in enumerate(layers)
        }
        self.shape_per_token = (fmt.record_bytes(len(layers)),)
        self.device_buffer = torch.zeros(
            (self._max_num_batched_tokens, *self.shape_per_token),
            dtype=torch.uint8,
            device=current_platform.device_type,
        )
        self._encode_rows = RoutedExpertsRowEncoder(fmt, self.device_buffer.device)
        logger.info(
            "RoutedExpertsCapturer: Elias-Fano records of %d bytes per token "
            "(%d MoE layers of %d hidden, %d experts, top-%d, %d bytes per "
            "layer); buffer of %d tokens.",
            self.shape_per_token[0],
            len(layers),
            self._num_layers,
            fmt.num_experts,
            fmt.topk,
            fmt.row_bytes,
            self._max_num_batched_tokens,
        )

    def capture(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        if self.ef_format is not None:
            self._capture_elias_fano(layer_id, topk_ids)
            return
        if not 0 <= layer_id < self.device_buffer.shape[1]:
            raise IndexError(
                f"routed-experts layer {layer_id} exceeds capture buffer "
                f"layer count {self.device_buffer.shape[1]}"
            )

        ctx = get_forward_context()
        local_topk_ids = self.restore_rows(topk_ids, ctx)
        offset = dbo_current_ubatch_token_offset()
        self.device_buffer[offset : offset + len(local_topk_ids), layer_id] = (
            local_topk_ids
        )

    def _capture_elias_fano(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        fmt = self.ef_format
        assert fmt is not None
        row_offset = self._row_offsets.get(layer_id)
        if row_offset is None:
            raise IndexError(
                f"routed-experts layer {layer_id} is not a captured MoE layer "
                f"{list(self._row_offsets)}"
            )
        local_topk_ids = self.restore_rows(topk_ids, get_forward_context())
        offset = dbo_current_ubatch_token_offset()
        rows = self.device_buffer[
            offset : offset + len(local_topk_ids),
            row_offset : row_offset + fmt.row_bytes,
        ]
        self._encode_rows(local_topk_ids, rows)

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
        if self.ef_format is not None:
            return self.device_buffer[:num_tokens].clone()
        return self.device_buffer[:num_tokens].to(self.output_dtype)


class RoutedExpertsSink:
    """Layer-owned buffer and callback for the expert ids a monolithic kernel
    routes to; it outlives kernel rebuilds on weight reload."""

    def __init__(
        self, moe_config: FusedMoEConfig, capture_fn: Callable[[torch.Tensor], None]
    ) -> None:
        # Sized for per-rank batches gathered across the DP or EP group.
        group_size = moe_config.ep_size if moe_config.use_ep else moe_config.dp_size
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
    layer_ids: set[int] = set()
    for module in model.modules():
        if not isinstance(module, (MoERunner, RoutedExpertsCaptureSource)):
            continue
        if not restorer_bound and isinstance(module, RoutedExpertsRowRestorer):
            capturer.restore_rows = module.restore_routed_experts_rows
            restorer_bound = True
        layer_ids.add(module.layer_id)
        if isinstance(module, RoutedExpertsCaptureSource):
            module.capture_fn = partial(capturer.capture, module.layer_id)
            num_bound += 1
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
    set_capture_layers = getattr(capturer, "set_capture_layers", None)
    if set_capture_layers is not None:
        set_capture_layers(sorted(layer_ids))
