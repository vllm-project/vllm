# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm MoE implementation for Muse Spark checkpoints."""

import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace

import torch
import torch.distributed as dist

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
    aiter_triton_kernel_w4a4_moe_forward,
    shuffle_w4a4_moe_weights,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterExperts,
    AiterFp8ChannelExperts,
    AiterMxfp4Experts,
    rocm_aiter_fused_experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
)
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
from vllm.model_executor.layers.quantization.quark.quark_moe import (
    QuarkOCP_MX_MoEMethod,
    QuarkW8A8Fp8MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    _ACTIVATION_QUANT_KEY_MAP,
    _WEIGHT_QUANT_KEY_MAP,
    OCP_MX_BLOCK_SIZE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    kMxfp4Dynamic,
    kMxfp4Static,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.muse_spark.amd.ops.column_sharded_finalize import (
    column_sharded_finalize,
    route_sum_squares,
)
from vllm.models.muse_spark.amd.ops.fused_norm_expand import take_expanded
from vllm.models.muse_spark.amd.staged_moe import (
    ColumnShardedDownWeights,
    ColumnShardedRoutes,
    all_gather_columns,
    column_sharded_down_supported,
    staged_fused_moe,
    staged_moe_supported,
)
from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm
from vllm.models.muse_spark.common.moe import (
    MuseSparkConsolidatedRoutedExperts,
    MuseSparkRouter,
    needs_pre_norm_all_reduce,
)

logger = init_logger(__name__)

_FINALIZE_CHUNK_ELEMS = 32 * 1024 * 1024
# Below this, one custom all-reduce beats the two-RCCL-kernel RS + AG pair.
_TOKEN_SHARDED_MIN_TOKENS = 256
# Under TP, batches up to this size keep the repeated input: with 256 experts
# the extra sorting and quantization cost more than the smaller input saves.
_STAGED_TP_MIN_TOKENS = 65
# Below this, the column-sharded down projection's gathers and narrower GEMM
# cost more than the per-route reduce-scatter they replace.
_COLUMN_SHARDED_MIN_TOKENS = 1024
# Set while the model's residual stream is token-sharded across the TP ranks.
_token_sharded_output = False


@contextmanager
def token_sharded_moe_output() -> Generator[None]:
    """Make the TP finalize write only current rank's rows of a token-sharded stream.

    Rank `r` keeps rows `[r * R, (r + 1) * R)` with `R = ceil(T / tp)`, the
    rows its reduce-scatter receives; the other rows of the output are left
    unwritten.
    """
    global _token_sharded_output
    previous, _token_sharded_output = _token_sharded_output, True
    try:
        yield
    finally:
        _token_sharded_output = previous


def _validate_tp_post_norm_deployment(
    moe_config: FusedMoEConfig, precision: str
) -> None:
    parallel_config = moe_config.moe_parallel_config
    if parallel_config.dp_size != 1 or parallel_config.pcp_size != 1:
        raise NotImplementedError(
            f"Muse Spark {precision} on ROCm currently requires DP1 and PCP1."
        )
    if parallel_config.is_sequence_parallel:
        raise NotImplementedError(
            f"Muse Spark {precision} on ROCm does not support sequence-parallel MoE."
        )
    if moe_config.is_lora_enabled:
        raise NotImplementedError(
            f"Muse Spark {precision} on ROCm does not support MoE LoRA."
        )
    if moe_config.skip_final_all_reduce and parallel_config.tp_size > 1:
        raise NotImplementedError(
            f"Muse Spark {precision} performs the TP reduction before its post-expert "
            "norm and cannot return an unreduced MoE output."
        )


def validate_bf16_deployment(moe_config: FusedMoEConfig) -> None:
    """Reject deployments whose BF16 finalization is not implemented."""
    _validate_tp_post_norm_deployment(moe_config, "BF16")
    # An MXFP4 backend (e.g. aiter_triton_mxfp4_mxfp4 on gfx1250) only selects
    # the quantized layers' kernels; the BF16 layers stay on Triton.
    if (
        moe_config.moe_backend not in ("auto", "triton")
        and "mxfp4" not in moe_config.moe_backend
    ):
        raise NotImplementedError(
            "Muse Spark BF16 on ROCm requires the Triton MoE backend; got "
            f"{moe_config.moe_backend!r}."
        )


def validate_mxfp4_deployment(moe_config: FusedMoEConfig) -> None:
    """Reject deployments whose MXFP4 finalization is not implemented."""
    _validate_tp_post_norm_deployment(moe_config, "MXFP4")
    if moe_config.moe_parallel_config.enable_eplb:
        raise NotImplementedError("Muse Spark MXFP4 on ROCm does not support EPLB.")


def validate_fp8_deployment(moe_config: FusedMoEConfig) -> None:
    """Reject deployments whose FP8 finalization is not implemented."""
    _validate_tp_post_norm_deployment(moe_config, "FP8")
    if moe_config.moe_backend not in ("triton", "aiter"):
        raise NotImplementedError(
            "Muse Spark FP8 on ROCm requires the Triton or AITER MoE backend; got "
            f"{moe_config.moe_backend!r}."
        )


@dataclass
class MuseSparkUnquantizedMoEQuantConfig(FusedMoEQuantConfig):
    post_expert_norm_fn: Callable[..., torch.Tensor] | None = None


@dataclass
class MuseSparkQuarkFp8MoEQuantConfig(FusedMoEQuantConfig):
    post_expert_norm_fn: Callable[..., torch.Tensor] | None = None


@dataclass
class MuseSparkQuarkOCPMXMoEQuantConfig(FusedMoEQuantConfig):
    post_expert_norm_fn: Callable[..., torch.Tensor] | None = None


def _fused_post_expert_norm(
    post_expert_norm_fn: Callable[..., torch.Tensor],
) -> MuseSparkRMSNorm | None:
    """The norm behind `post_expert_norm_fn` when the fused finalize kernels
    can apply it, else None."""
    norm = getattr(post_expert_norm_fn, "__self__", None)
    if isinstance(norm, MuseSparkRMSNorm) and norm.variance_size_override is None:
        return norm
    return None


class MuseSparkTopKWeightAndReduce(mk.TopKWeightAndReduce):
    """Apply MuseSpark's per-route norm before router weighting and reduction."""

    def __init__(
        self,
        post_expert_norm_fn: Callable[..., torch.Tensor],
        *,
        pre_norm_all_reduce: bool,
        take_route_output: Callable[[], torch.Tensor | ColumnShardedRoutes | None]
        | None = None,
        take_route_expert_map: Callable[[], torch.Tensor | None] | None = None,
    ) -> None:
        self.post_expert_norm_fn = post_expert_norm_fn
        self.pre_norm_all_reduce = pre_norm_all_reduce
        self.take_route_output = take_route_output
        self.take_route_expert_map = take_route_expert_map
        self.reduce_dtype = (
            torch.bfloat16
            if envs.VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE == "bf16"
            else torch.float32
        )
        self.rs_min_tokens = _TOKEN_SHARDED_MIN_TOKENS
        self.fused_norm = _fused_post_expert_norm(post_expert_norm_fn)

    @staticmethod
    def _chunk_size(top_k: int, hidden_dim: int) -> int:
        elems_per_token = max(top_k * hidden_dim, 1)
        return max(1, _FINALIZE_CHUNK_ELEMS // elems_per_token)

    def apply(
        self,
        output: torch.Tensor | None,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor:
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "Muse Spark requires router weights after the post-expert norm."
            )

        expert_map = (
            self.take_route_expert_map()
            if self.take_route_expert_map is not None
            else None
        )
        if self.take_route_output is not None:
            route_output = self.take_route_output()
            if isinstance(route_output, ColumnShardedRoutes):
                return self._column_sharded_finalize(
                    route_output.routes, topk_weights, output
                )
            if route_output is not None:
                fused_expert_output = route_output
        num_tokens, top_k = topk_ids.shape
        hidden_dim = fused_expert_output.shape[-1]
        routed = fused_expert_output.view(num_tokens, top_k, hidden_dim)

        if output is None:
            output = torch.empty(
                (num_tokens, hidden_dim),
                dtype=routed.dtype,
                device=routed.device,
            )
        if output.shape != (num_tokens, hidden_dim):
            raise ValueError(
                "Muse Spark MoE output has shape "
                f"{tuple(output.shape)}, expected {(num_tokens, hidden_dim)}."
            )
        if expert_map is not None and (
            self.pre_norm_all_reduce or self.fused_norm is None
        ):
            # Only the fused finalize masks unwritten non-local routes itself.
            routed.masked_fill_((expert_map[topk_ids.long()] < 0).unsqueeze(-1), 0)
            expert_map = None

        if _token_sharded_output and self.pre_norm_all_reduce:
            if self.fused_norm is None or routed.dtype != self.reduce_dtype:
                raise NotImplementedError(
                    "A token-sharded Muse Spark stream needs the fused post-expert "
                    "norm and VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE=bf16."
                )
            self._token_sharded_finalize(
                routed,
                topk_weights,
                output,
                get_tensor_model_parallel_world_size(),
                gather=False,
            )
            return output

        token_sharded = (
            self.pre_norm_all_reduce
            and self.fused_norm is not None
            and (tp_size := get_tensor_model_parallel_world_size()) > 1
        )
        chunk_size = max_padded_tokens = self._chunk_size(top_k, hidden_dim)
        if token_sharded and routed.dtype == self.reduce_dtype:
            # The chunks only bound the reduce-dtype copy of ``routed``; with no
            # copy, one reduce-scatter and all-gather beat one pair per chunk.
            chunk_size = max(num_tokens, 1)
        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            tail = start
            if token_sharded and end - start >= self.rs_min_tokens:
                tail = end
                if end - start > max_padded_tokens:
                    # Padding copies the whole chunk; past one default chunk
                    # the few tokens beyond a TP multiple take the all-reduce.
                    tail -= (end - start) % tp_size
                self._token_sharded_finalize(
                    routed[start:tail].to(self.reduce_dtype),
                    topk_weights[start:tail],
                    output[start:tail],
                    tp_size,
                )
                if tail == end:
                    continue
            rows = routed[tail:end]
            if self.pre_norm_all_reduce:
                rows = tensor_model_parallel_all_reduce(rows.to(self.reduce_dtype))

            if self.fused_norm is not None:
                fused_post_expert_finalize(
                    rows,
                    self.fused_norm.weight if self.fused_norm.has_weight else None,
                    topk_weights[tail:end],
                    self.fused_norm.variance_epsilon,
                    self.fused_norm.fused_gain_center,
                    self.fused_norm.applies_weight_before_norm,
                    output[tail:end],
                    topk_ids=None if expert_map is None else topk_ids[tail:end],
                    expert_map=expert_map,
                )
                continue
            normalized = self.post_expert_norm_fn(rows, out_dtype=torch.float32)
            normalized.mul_(topk_weights[tail:end].float().unsqueeze(-1))
            output[tail:end].copy_(normalized.sum(dim=1).to(output.dtype))

        return output

    def _column_sharded_finalize(
        self,
        routes: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        """Finalize routes held as column shards `[T, top_k, H / tp]` (see
        `staged_moe`): all-reduce each route's sum of squares,
        normalize and weight-sum the local columns, then all-gather them."""
        norm = self.fused_norm
        assert norm is not None
        num_tokens, _, cols = routes.shape
        tp_size = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
        weight = (
            norm.weight[rank * cols : (rank + 1) * cols] if norm.has_weight else None
        )
        sum_squares = route_sum_squares(
            routes, weight, norm.fused_gain_center, norm.applies_weight_before_norm
        )
        sum_squares = tensor_model_parallel_all_reduce(sum_squares)
        if output is None:
            output = routes.new_empty((num_tokens, cols * tp_size))
        local = routes.new_empty((num_tokens, cols), dtype=output.dtype)
        column_sharded_finalize(
            routes,
            weight,
            topk_weights,
            sum_squares,
            cols * tp_size,
            norm.variance_epsilon,
            norm.fused_gain_center,
            norm.applies_weight_before_norm,
            local,
        )
        if output.is_contiguous():
            return all_gather_columns(local, out=output)
        return output.copy_(all_gather_columns(local))

    def _token_sharded_finalize(
        self,
        rows: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        tp_size: int,
        gather: bool = True,
    ) -> None:
        """Reduce-scatter `rows` by token, finalize the current rank's tokens, and
        all-gather them into `out`. Without `gather`, only current rank's rows
        are written to `out`."""
        num_tokens, top_k, hidden_dim = rows.shape
        pad = (-num_tokens) % tp_size
        if pad:
            rows = torch.cat([rows, rows.new_zeros((pad, top_k, hidden_dim))])
            topk_weights = torch.cat(
                [topk_weights, topk_weights.new_zeros((pad, top_k))]
            )
        local = tensor_model_parallel_reduce_scatter(rows, dim=0)
        per_rank = local.shape[0]
        rank = get_tensor_model_parallel_rank()
        tw_local = topk_weights[rank * per_rank : (rank + 1) * per_rank]
        owned = max(0, min(per_rank, num_tokens - rank * per_rank))
        gather_in_place = gather and not pad and out.is_contiguous()
        if gather_in_place or (not gather and owned == per_rank):
            out_local = out[rank * per_rank : (rank + 1) * per_rank]
        else:
            out_local = torch.empty(
                (per_rank, hidden_dim), dtype=out.dtype, device=out.device
            )
        norm = self.fused_norm
        assert norm is not None
        fused_post_expert_finalize(
            local,
            norm.weight if norm.has_weight else None,
            tw_local,
            norm.variance_epsilon,
            norm.fused_gain_center,
            norm.applies_weight_before_norm,
            out_local,
        )
        if not gather:
            if owned != per_rank:
                out[rank * per_rank : rank * per_rank + owned].copy_(out_local[:owned])
            return
        if gather_in_place:
            dist.all_gather_into_tensor(
                out, out_local, group=get_tp_group().device_group
            )
            return
        gathered = tensor_model_parallel_all_gather(out_local, dim=0)
        out.copy_(gathered[:num_tokens])


class _RouteOutputHandoff:
    """Hand the experts' per-route buffer to the finalize instead of copying it."""

    _route_output: torch.Tensor | ColumnShardedRoutes | None = None
    _route_expert_map: torch.Tensor | None = None

    def _park_route_output(
        self,
        route_output: torch.Tensor | ColumnShardedRoutes,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        self._route_output = route_output
        self._route_expert_map = expert_map

    def _take_route_output(self) -> torch.Tensor | ColumnShardedRoutes | None:
        route_output, self._route_output = self._route_output, None
        return route_output

    def _take_route_expert_map(self) -> torch.Tensor | None:
        expert_map, self._route_expert_map = self._route_expert_map, None
        return expert_map


class MuseSparkTritonExperts(_RouteOutputHandoff, TritonExperts):
    """Triton experts that expose unweighted GEMM2 output per route."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config, quant_config)
        if not isinstance(
            quant_config,
            (MuseSparkUnquantizedMoEQuantConfig, MuseSparkQuarkFp8MoEQuantConfig),
        ):
            raise TypeError(
                "MuseSparkTritonExperts requires a MuseSpark Triton quant config."
            )
        if quant_config.post_expert_norm_fn is None:
            raise ValueError("Muse Spark post-expert norm is not configured.")

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        workspace13, workspace2, _ = super().workspace_shapes(
            M,
            N,
            K,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )
        return workspace13, workspace2, (M, topk, K)

    def _apply_router_weight_in_gemm2(self, apply_router_weight_on_input: bool) -> bool:
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "Muse Spark requires router weights after the post-expert norm."
            )
        return False

    def _finalize_expert_output(
        self,
        expert_output: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        # Under EP the GEMM skips non-local routes, leaving their rows unwritten.
        self._park_route_output(expert_output, expert_map)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        quant_config = self.quant_config
        assert isinstance(
            quant_config,
            (MuseSparkUnquantizedMoEQuantConfig, MuseSparkQuarkFp8MoEQuantConfig),
        )
        assert quant_config.post_expert_norm_fn is not None
        return MuseSparkTopKWeightAndReduce(
            quant_config.post_expert_norm_fn,
            pre_norm_all_reduce=self.moe_config.moe_parallel_config.tp_size > 1,
            take_route_output=self._take_route_output,
            take_route_expert_map=self._take_route_expert_map,
        )


class MuseSparkUnquantizedFusedMoE(UnquantizedFusedMoEMethod):
    """BF16 MoE method pinned to the MuseSpark-aware Triton experts."""

    def __init__(self, moe: FusedMoEConfig) -> None:
        validate_bf16_deployment(moe)
        # Triton-only: skip the generic constructor's backend oracle.
        FusedMoEMethodBase.__init__(self, moe)
        self.unquantized_backend = UnquantizedMoeBackend.TRITON
        self.experts_cls = MuseSparkTritonExperts

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig:
        base_config = super().get_fused_moe_quant_config(layer)
        post_expert_norm_fn = getattr(layer, "post_expert_norm_fn", None)
        if post_expert_norm_fn is None:
            raise RuntimeError("Muse Spark post-expert norm is not configured.")
        return MuseSparkUnquantizedMoEQuantConfig(
            **{
                f.name: getattr(base_config, f.name)
                for f in fields(FusedMoEQuantConfig)
                if f.init
            },
            post_expert_norm_fn=post_expert_norm_fn,
        )


# Unit route weights of MuseSparkAiterRouteExperts by (width, device), shared
# across instances and kept for the process lifetime.
_UNIT_WEIGHTS_BUFS: dict[tuple[int, torch.device], list[torch.Tensor]] = {}


class MuseSparkAiterRouteExperts(_RouteOutputHandoff, AiterExperts):
    """AITER experts that return one unweighted output per selected route."""

    _MUSE_QUANT_CONFIG: (
        type[MuseSparkQuarkOCPMXMoEQuantConfig] | type[MuseSparkQuarkFp8MoEQuantConfig]
    )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config, quant_config)
        if not isinstance(quant_config, self._MUSE_QUANT_CONFIG):
            raise TypeError(
                f"{type(self).__name__} requires {self._MUSE_QUANT_CONFIG.__name__}."
            )
        if quant_config.post_expert_norm_fn is None:
            raise ValueError("Muse Spark post-expert norm is not configured.")

    def uses_staged_moe(self, num_tokens: int) -> bool:
        """Whether a batch of `num_tokens` takes one input row per token
        instead of one per route. Only `MuseSparkAiterMxfp4Experts` does."""
        return False

    def _apply_staged(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        """Run a batch for which `uses_staged_moe` holds and park its routes."""
        raise NotImplementedError

    def _unit_weights(
        self, num_routes: int, width: int, device: torch.device
    ) -> torch.Tensor:
        """A `[num_routes, width]` fp32 ones view of a shared, grow-only cache.

        Captured CUDA graphs keep reading the buffer they were captured with,
        and a weight reload rebuilds the experts, so no buffer is ever freed.
        """
        bufs = _UNIT_WEIGHTS_BUFS.setdefault((width, device), [])
        if not bufs or bufs[-1].shape[0] < num_routes:
            bufs.append(
                torch.ones(
                    (max(num_routes, 1), width), dtype=torch.float32, device=device
                )
            )
        return bufs[-1][:num_routes]

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        workspace13, workspace2, _ = super().workspace_shapes(
            M,
            N,
            K,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )
        return workspace13, workspace2, (M, topk, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "Muse Spark requires router weights after the post-expert norm."
            )

        num_tokens, top_k = topk_ids.shape
        hidden_dim = hidden_states.shape[-1]
        expected_output_shape = (num_tokens, top_k, hidden_dim)
        if output.shape != expected_output_shape:
            raise ValueError(
                "Muse Spark AITER output has shape "
                f"{tuple(output.shape)}, expected {expected_output_shape}."
            )

        from .decode_moe import prequant_routes_experts
        from .ulysses_sp import expand_rows, take_prequant

        # One pre-quantized row per token (Ulysses FP4 gather), or None.
        prequant = take_prequant(hidden_states)
        if (
            prequant is None
            and a1q_scale is None
            and expert_tokens_meta is None
            and self.uses_staged_moe(num_tokens)
        ):
            self._apply_staged(output, hidden_states, w1, w2, topk_ids, expert_map)
            return

        if prequant is not None:
            a1, a1_scale = prequant
            if expert_map is not None:
                routes = prequant_routes_experts(
                    a1, a1_scale, topk_ids, w1, w2, self.quant_config, expert_map
                )
                if routes is not None:
                    self._park_route_output(*routes)
                    return
            expanded_hidden_states = expand_rows(a1.view(torch.uint8), top_k).view(
                a1.dtype
            )
            a1q_scale = expand_rows(a1_scale.view(torch.uint8), top_k).view(
                a1_scale.dtype
            )
        else:
            expanded_hidden_states = take_expanded(hidden_states, top_k)
        if expanded_hidden_states is None:
            expanded_hidden_states = (
                hidden_states[:, None, :]
                .expand(num_tokens, top_k, hidden_dim)
                .reshape(num_tokens * top_k, hidden_dim)
                .contiguous()
            )
        # Only the shape of topk_ids is read after the experts.
        num_routes = num_tokens * top_k
        flat_topk_ids = topk_ids.view(num_routes, 1)
        if expert_map is not None:
            # AITER's EP convention: one extra route per row on the always-masked
            # last expert_mask slot; its tuned-config lookup subtracts it.
            masked_slot = flat_topk_ids.new_full(
                (num_routes, 1), expert_map.shape[0] - 1
            )
            flat_topk_ids = torch.cat((flat_topk_ids, masked_slot), dim=1)
        unit_topk_weights = self._unit_weights(
            num_routes, flat_topk_ids.shape[1], topk_ids.device
        )

        if expert_tokens_meta is not None:
            num_local_tokens = expert_tokens_meta.expert_num_tokens
        else:
            num_local_tokens = None

        route_output = rocm_aiter_fused_experts(
            hidden_states=expanded_hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=unit_topk_weights,
            topk_ids=flat_topk_ids,
            activation=activation,
            expert_mask=expert_map,
            quant_config=self.quant_config,
            quant_type=self._AITER_QUANT_TYPE,
            moe_config=self.moe_config,
            a1q_scale=a1q_scale,
            num_local_tokens=num_local_tokens,
            output_dtype=output.dtype,
            moe_sorting_dispatch_policy=rocm_aiter_ops.get_moe_dispatch_policy(),
            apply_router_weight_on_input=False,
            **self._extra_fused_moe_kwargs(),
        )
        self._park_route_output(route_output.view_as(output))

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        quant_config = self.quant_config
        assert isinstance(quant_config, self._MUSE_QUANT_CONFIG)
        assert quant_config.post_expert_norm_fn is not None
        return MuseSparkTopKWeightAndReduce(
            quant_config.post_expert_norm_fn,
            pre_norm_all_reduce=self.moe_config.moe_parallel_config.tp_size > 1,
            take_route_output=self._take_route_output,
            take_route_expert_map=self._take_route_expert_map,
        )


class MuseSparkAiterMxfp4Experts(MuseSparkAiterRouteExperts, AiterMxfp4Experts):
    """AITER MXFP4 experts that return one unweighted output per route.

    Batch sizes for which `uses_staged_moe` holds take one input row
    per token and run on the native `[T, top_k]` routes; the others take the
    input repeated `top_k` times, with one top-1 route per row.
    """

    _MUSE_QUANT_CONFIG = MuseSparkQuarkOCPMXMoEQuantConfig

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config, quant_config)
        self._column_sharded_down: ColumnShardedDownWeights | None = None
        self._weights: tuple[torch.Tensor, torch.Tensor] | None = None
        self._expert_map: torch.Tensor | None = None
        self._staged_cache: dict[int, bool] = {}

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        column_shard = getattr(layer, "w2_column_shard", None)
        if column_shard is not None:
            del layer.w2_column_shard
        moe = self.moe_config
        padded = (
            moe.hidden_dim != moe.hidden_dim_unpadded
            or moe.intermediate_size_per_partition
            != moe.intermediate_size_per_partition_unpadded
            or bool(moe.intermediate_pad)
        )
        if (
            padded
            or moe.activation != MoEActivation.SILU
            or moe.in_dtype != torch.bfloat16
        ):
            return
        self._weights = (layer.w13_weight, layer.w2_weight)
        if moe.moe_parallel_config.use_ep:
            # The canonical -1/local-slot map; apply() receives AITER's mask.
            self._expert_map = layer._expert_map
        quant_config = self.quant_config
        assert isinstance(quant_config, MuseSparkQuarkOCPMXMoEQuantConfig)
        assert quant_config.post_expert_norm_fn is not None
        # The column-sharded finalize has only the fused norm kernels.
        if _fused_post_expert_norm(quant_config.post_expert_norm_fn) is not None:
            self._column_sharded_down = column_shard

    def uses_staged_moe(self, num_tokens: int) -> bool:
        """Whether a batch of `num_tokens` runs on the native routes through
        AITER's two-stage API, so the pre-expert norm writes one row per token
        instead of one per route."""
        if self._weights is None or num_tokens == 0:
            return False
        cached = self._staged_cache.get(num_tokens)
        if cached is None:
            use_ep = self._expert_map is not None
            cached = (
                use_ep or num_tokens >= _STAGED_TP_MIN_TOKENS
            ) and staged_moe_supported(
                num_tokens,
                self.moe_config.experts_per_token,
                *self._weights,
                is_ep=use_ep,
            )
            self._staged_cache[num_tokens] = cached
        return cached

    def _apply_staged(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        num_tokens, top_k = topk_ids.shape
        quant_config = self.quant_config
        assert quant_config.w1_scale is not None
        assert quant_config.w2_scale is not None
        column_weights = self._column_sharded_down
        if (
            num_tokens < _COLUMN_SHARDED_MIN_TOKENS
            or torch.cuda.is_current_stream_capturing()
            or not output.is_contiguous()
        ):
            column_weights = None
        route_output = staged_fused_moe(
            hidden_states.contiguous(),
            w1,
            w2,
            topk_ids.to(torch.int32),
            self._unit_weights(num_tokens, top_k, topk_ids.device),
            quant_config.w1_scale,
            quant_config.w2_scale,
            output,
            expert_mask=expert_map,
            moe_sorting_dispatch_policy=rocm_aiter_ops.get_moe_dispatch_policy(),
            column_weights=column_weights,
        )
        self._park_route_output(route_output, self._expert_map)


class MuseSparkAiterFp8Experts(MuseSparkAiterRouteExperts, AiterFp8ChannelExperts):
    """AITER per-token FP8 experts that return one unweighted output per route."""

    _MUSE_QUANT_CONFIG = MuseSparkQuarkFp8MoEQuantConfig


class MuseSparkAiterW4A4Experts(MuseSparkAiterMxfp4Experts):
    """gfx1250 AITER Triton/Gluon W4A4 experts, one unweighted output per route.

    Each route is its own row routed with top-1 one-hot logits, so the kernel's
    gate weight is 1.0 and its scatter is a permutation, not a reduction.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config, quant_config)
        # The kernel clamps gate/up at 7.0 when no limit is set; MuseSpark1x
        # experts are unclamped SiLU, and a limit <= 0 disables the clamp.
        if quant_config.gemm1_clamp_limit is None:
            quant_config = replace(quant_config, gemm1_clamp_limit=0.0)
        self._kernel_quant_config = quant_config
        # Set by process_weights_after_loading once the weights are shuffled.
        self.preshuffle_weights = False

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Same WMMA 16x16 preshuffle as AiterW4A4ExpertsMonolithic
        self.preshuffle_weights = True
        shuffle_w4a4_moe_weights(layer)

    @staticmethod
    def _supports_current_device() -> bool:
        if not rocm_aiter_ops.is_enabled():
            return False
        from vllm.platforms.rocm import on_gfx1250

        return on_gfx1250()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp4Dynamic)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "MuseSpark1x requires router weights after the post-expert norm."
            )
        if expert_map is not None:
            raise NotImplementedError(
                "MuseSpark1x MXFP4 on gfx1250 does not support expert "
                "parallelism yet; drop --enable-expert-parallel."
            )

        num_tokens, top_k = topk_ids.shape
        hidden_dim = hidden_states.shape[-1]
        expected_output_shape = (num_tokens, top_k, hidden_dim)
        if output.shape != expected_output_shape:
            raise ValueError(
                "MuseSpark1x AITER output has shape "
                f"{tuple(output.shape)}, expected {expected_output_shape}."
            )

        expanded_hidden_states = take_expanded(hidden_states, top_k)
        if expanded_hidden_states is None:
            expanded_hidden_states = (
                hidden_states[:, None, :]
                .expand(num_tokens, top_k, hidden_dim)
                .reshape(num_tokens * top_k, hidden_dim)
                .contiguous()
            )
        num_routes = num_tokens * top_k
        one_hot_logits = torch.zeros(
            (num_routes, global_num_experts),
            dtype=torch.bfloat16,
            device=topk_ids.device,
        )
        one_hot_logits.scatter_(1, topk_ids.reshape(num_routes, 1).long(), 1.0)

        moe_config = self.moe_config
        assert moe_config.intermediate_size_per_partition_unpadded is not None
        assert moe_config.hidden_dim_unpadded is not None
        route_output = aiter_triton_kernel_w4a4_moe_forward(
            hidden_states=expanded_hidden_states,
            w1=w1,
            w2=w2,
            gating_output=one_hot_logits,
            topk=1,
            renormalize=True,
            activation=activation,
            quant_config=self._kernel_quant_config,
            apply_router_weight_on_input=False,
            global_num_experts=global_num_experts,
            preshuffle_weights=self.preshuffle_weights,
            unpadded_N_w1=moe_config.intermediate_size_per_partition_unpadded * 2,
            unpadded_K_w1=moe_config.hidden_dim_unpadded,
            unpadded_N_w2=moe_config.hidden_dim_unpadded,
            unpadded_K_w2=moe_config.intermediate_size_per_partition_unpadded,
        )
        self._park_route_output(route_output.view_as(output))


class MuseSparkQuarkW8A8Fp8FusedMoE(QuarkW8A8Fp8MoEMethod):
    """Quark W8A8 FP8 method using route-preserving Triton or AITER experts."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        weight_quant_key: QuantKey,
        activation_quant_key: QuantKey | None,
    ) -> None:
        validate_fp8_deployment(moe)
        super().__init__(moe, weight_quant_key, activation_quant_key)
        if self.fp8_backend is Fp8MoeBackend.TRITON:
            self.experts_cls = MuseSparkTritonExperts
        elif self.experts_cls is AiterFp8ChannelExperts:
            self.experts_cls = MuseSparkAiterFp8Experts
        else:
            raise NotImplementedError(
                "Muse Spark FP8 on ROCm requires the Triton FP8 MoE backend, or "
                "the AITER backend with per-channel weight and per-token "
                f"activation scales; got {self.fp8_backend.value}."
            )

    @property
    def supports_eplb(self) -> bool:
        # Per-expert weights and scales are moved; shared scales are left alone.
        return True

    @property
    def mega_moe_ptpc(self) -> bool:
        """Whether MegaMoEGfx942's `a8w8_ptpc` can read these experts in place:
        AITER's shuffled per-channel weights, dynamic per-token activations."""
        return (
            self.experts_cls is MuseSparkAiterFp8Experts
            and self.weight_qscheme == "per_channel"
            and self.act_quant_group_shape == GroupShape.PER_TOKEN
            and not self.static_input_scales
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        super().process_weights_after_loading(layer)
        if getattr(self.moe, "mega_moe", False) and self.mega_moe_ptpc:
            from vllm.models.muse_spark.amd import mega_moe

            layer.mega_moe_weights = mega_moe.ptpc_mega_weights(layer)

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> MuseSparkQuarkFp8MoEQuantConfig:
        base_config = super().get_fused_moe_quant_config(layer)
        post_expert_norm_fn = getattr(layer, "post_expert_norm_fn", None)
        if post_expert_norm_fn is None:
            raise RuntimeError("Muse Spark post-expert norm is not configured.")
        return MuseSparkQuarkFp8MoEQuantConfig(
            **{
                f.name: getattr(base_config, f.name)
                for f in fields(FusedMoEQuantConfig)
                if f.init
            },
            post_expert_norm_fn=post_expert_norm_fn,
        )


class MuseSparkQuarkOCPMXFusedMoE(QuarkOCP_MX_MoEMethod):
    """Quark W4A4 method using route-preserving stock AITER experts."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        weight_quant_key: QuantKey,
        activation_quant_key: QuantKey | None,
    ) -> None:
        validate_mxfp4_deployment(moe)
        super().__init__(moe, weight_quant_key, activation_quant_key)
        if self.ocp_mx_scheme != "w_mxfp4_a_mxfp4":
            raise NotImplementedError(
                "Muse Spark MXFP4 on ROCm requires Quark OCP W4A4 with "
                f"dynamic MXFP4 activations; got {self.ocp_mx_scheme!r}."
            )
        if self.mxfp4_backend is Mxfp4MoeBackend.AITER_MXFP4_MXFP4:
            self.experts_cls = MuseSparkAiterMxfp4Experts
        elif self.mxfp4_backend is Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4:
            self.experts_cls = MuseSparkAiterW4A4Experts
        else:
            raise NotImplementedError(
                "MuseSpark1x MXFP4 on ROCm requires the AITER_MXFP4_MXFP4 "
                "(gfx950) or AITER_TRITON_MXFP4_MXFP4 (gfx1250) backend; got "
                f"{self.mxfp4_backend.value}."
            )

    def uses_staged_moe(self, num_tokens: int) -> bool:
        """See `MuseSparkAiterMxfp4Experts.uses_staged_moe`."""
        experts = getattr(self.moe_kernel, "fused_experts", None)
        return isinstance(experts, MuseSparkAiterMxfp4Experts) and (
            experts.uses_staged_moe(num_tokens)
        )

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> MuseSparkQuarkOCPMXMoEQuantConfig:
        base_config = super().get_fused_moe_quant_config(layer)
        if base_config is None:
            raise RuntimeError("Muse Spark MXFP4 quant config is not initialized.")
        post_expert_norm_fn = getattr(layer, "post_expert_norm_fn", None)
        if post_expert_norm_fn is None:
            raise RuntimeError("Muse Spark post-expert norm is not configured.")
        return MuseSparkQuarkOCPMXMoEQuantConfig(
            **{
                f.name: getattr(base_config, f.name)
                for f in fields(FusedMoEQuantConfig)
                if f.init
            },
            post_expert_norm_fn=post_expert_norm_fn,
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        from vllm.models.muse_spark.amd import mega_moe

        gate_up_scale = None
        if getattr(self.moe, "mega_moe", False):
            gate_up_scale = mega_moe.shuffle_mega_gate_up_scale(layer)
        if self.experts_cls is MuseSparkAiterMxfp4Experts and (
            column_sharded_down_supported(layer.moe_config)
        ):
            # From the checkpoint layout, before the AITER shuffle below; the
            # experts take it over when the kernel is built. The gfx1250
            # experts override that step and would leave it unused.
            weights = ColumnShardedDownWeights.from_checkpoint(
                layer.w2_weight.data, layer.w2_weight_scale.data
            )
            layer.w2_column_shard = weights
            logger.info_once(
                "MuseSpark column-sharded MoE down projection: %.2f GiB of "
                "extra w2 per MXFP4 layer on each rank, used for batches of "
                ">= %d tokens.",
                (weights.w2.nbytes + weights.w2_scale.nbytes) / 2**30,
                _COLUMN_SHARDED_MIN_TOKENS,
            )
        super().process_weights_after_loading(layer)
        if gate_up_scale is not None:
            layer.mega_moe_weights = mega_moe.mega_weights(layer, gate_up_scale)


def _quantize_experts_to_mxfp4(
    weight: torch.Tensor, experts_per_chunk: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Round `[experts, rows, cols]` weights to packed OCP MXFP4."""
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    num_experts, rows, cols = weight.shape
    packed = torch.empty(
        (num_experts, rows, cols // 2), dtype=torch.uint8, device=weight.device
    )
    scales = torch.empty(
        (num_experts, rows, cols // OCP_MX_BLOCK_SIZE),
        dtype=torch.uint8,
        device=weight.device,
    )
    for start in range(0, num_experts, experts_per_chunk):
        chunk = weight[start : start + experts_per_chunk]
        chunk_packed, chunk_scales = dynamic_mxfp4_quant(chunk.reshape(-1, cols))
        packed[start : start + chunk.shape[0]] = chunk_packed.view(
            chunk.shape[0], rows, -1
        )
        scales[start : start + chunk.shape[0]] = chunk_scales.view(torch.uint8).view(
            chunk.shape[0], rows, -1
        )[..., : cols // OCP_MX_BLOCK_SIZE]
    return packed, scales


class MuseSparkOnlineMXFP4FusedMoE(MuseSparkQuarkOCPMXFusedMoE):
    """Unquantized routed experts rounded to OCP MXFP4 (W4A4) after loading."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        online_config: OnlineQuantizationConfig | None = None,
    ) -> None:
        super().__init__(
            moe, _WEIGHT_QUANT_KEY_MAP["mxfp4"], _ACTIVATION_QUANT_KEY_MAP["mxfp4"]
        )
        # Accumulates the rounding time into the online quantization summary.
        self.online_config = online_config

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        for name, shape in (
            (
                "w13_weight",
                (
                    num_experts,
                    self.moe.w13_num_shards * intermediate_size_per_partition,
                    hidden_size,
                ),
            ),
            ("w2_weight", (num_experts, hidden_size, intermediate_size_per_partition)),
        ):
            param = torch.nn.Parameter(
                torch.empty(shape, dtype=params_dtype), requires_grad=False
            )
            layer.register_parameter(name, param)
            set_weight_attrs(param, extra_weight_attrs)
        layer.w13_bias, layer.w2_bias = None, None
        layer.w13_input_scale, layer.w2_input_scale = None, None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        start = time.perf_counter()
        for name in ("w13_weight", "w2_weight"):
            packed, scales = _quantize_experts_to_mxfp4(getattr(layer, name).data)
            delattr(layer, name)
            layer.register_parameter(
                name, torch.nn.Parameter(packed, requires_grad=False)
            )
            layer.register_parameter(
                f"{name}_scale", torch.nn.Parameter(scales, requires_grad=False)
            )
        torch.accelerator.empty_cache()
        if self.online_config is not None:
            self.online_config.online_quantization_time += time.perf_counter() - start
        super().process_weights_after_loading(layer)


def _online_mxfp4_applies(prefix: str) -> bool:
    """Whether this layer's unquantized experts are rounded to MXFP4 on load.

    The first and last decoder layers stay BF16, as in the Quark MXFP4 export.
    """
    if envs.VLLM_ROCM_MUSE_MOE_ONLINE_QUANT != "mxfp4":
        return False
    num_layers = get_current_vllm_config().model_config.hf_text_config.num_hidden_layers
    return extract_layer_index(prefix) not in (0, num_layers - 1)


_QUARK_EXPERT_PROJECTIONS = {
    "gate_proj": ("w13_weight", "w1"),
    "up_proj": ("w13_weight", "w3"),
    "down_proj": ("w2_weight", "w2"),
}


def _quark_expert_weight_slot(name: str) -> tuple[str, str, int] | None:
    parts = name.split(".")
    if len(parts) != 3 or not parts[0].isdigit():
        return None
    projection = _QUARK_EXPERT_PROJECTIONS.get(parts[1])
    if projection is None or parts[2] not in ("weight", "weight_scale"):
        return None
    param_name, shard_id = projection
    if parts[2] == "weight_scale":
        param_name += "_scale"
    return param_name, shard_id, int(parts[0])


class MuseSparkRoutedExperts(MuseSparkConsolidatedRoutedExperts):
    """MuseSpark routed experts using ROCm BF16, FP8, or MXFP4 methods."""

    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        if quant_config is not None and not isinstance(
            quant_config, (QuarkConfig, OnlineQuantizationConfig)
        ):
            raise NotImplementedError(
                "Muse Spark on ROCm supports BF16 (optionally with online "
                "quantization), Quark FP8, or Quark OCP-MXFP4 checkpoints; got "
                f"{quant_config.get_name()!r}."
            )
        online_config = (
            quant_config
            if isinstance(quant_config, OnlineQuantizationConfig)
            else getattr(quant_config, "online_quantization_config", None)
        )
        if online_config is not None and (
            resolved := online_config.resolve_quant_method_cls(type(self), prefix)
        ):
            return self._online_quant_method(
                prefix, quant_config, online_config, resolved, moe_config
            )
        if not isinstance(quant_config, QuarkConfig):
            # A BF16 checkpoint.
            if _online_mxfp4_applies(prefix):
                return MuseSparkOnlineMXFP4FusedMoE(moe_config)
            return MuseSparkUnquantizedFusedMoE(moe_config)

        # Quark's excluded layers (0 and 61): skip building the generic
        # unquantized method, whose oracle rejects MXFP4-only backends.
        _, _, method_cls = quant_config.get_quant_method_target(prefix, type(self))
        if method_cls is UnquantizedFusedMoEMethod:
            return MuseSparkUnquantizedFusedMoE(moe_config)
        quant_method = quant_config.get_quant_method(self, prefix)
        if isinstance(quant_method, UnquantizedFusedMoEMethod):
            return MuseSparkUnquantizedFusedMoE(moe_config)
        if isinstance(quant_method, QuarkW8A8Fp8MoEMethod):
            return MuseSparkQuarkW8A8Fp8FusedMoE(
                moe_config,
                quant_method.weight_quant_key,
                quant_method.activation_quant_key,
            )
        if not isinstance(quant_method, QuarkOCP_MX_MoEMethod):
            raise NotImplementedError(
                "Muse Spark on ROCm requires Quark W8A8 FP8 or OCP-MXFP4 for routed "
                f"experts; got {type(quant_method).__name__}."
            )
        return MuseSparkQuarkOCPMXFusedMoE(
            moe_config,
            quant_method.weight_quant_key,
            quant_method.activation_quant_key,
        )

    def _online_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        online_config: OnlineQuantizationConfig,
        resolved: tuple,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        """Map an online quantization target on these experts to a Muse method.

        Muse normalizes each route's output before the top-k sum, which the
        generic online MoE methods skip, so only W4A4 MXFP4 on BF16 experts is
        supported: it runs as the Muse AITER experts.
        """
        source, quant_key_str, target_pattern, spec, _ = resolved
        if isinstance(quant_config, QuarkConfig) and (
            quant_config.get_quant_method_target(prefix, type(self))[2]
            is not UnquantizedFusedMoEMethod
        ):
            raise NotImplementedError(
                "Muse Spark on ROCm cannot re-quantize the checkpoint's "
                f"quantized routed experts ({prefix}); online quantization "
                "may only target the BF16 experts."
            )
        if spec.weight != kMxfp4Static or spec.activation != kMxfp4Dynamic:
            raise NotImplementedError(
                "Muse Spark on ROCm supports only the W4A4 'mxfp4' online "
                f"quantization for routed experts; got {quant_key_str} for {prefix}."
            )
        online_config.quantized_layers[prefix] = (
            source.value,
            quant_key_str,
            target_pattern,
        )
        return MuseSparkOnlineMXFP4FusedMoE(moe_config, online_config)

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        if isinstance(
            self.quant_method, MuseSparkOnlineMXFP4FusedMoE
        ) or not isinstance(
            self.quant_method,
            (MuseSparkQuarkW8A8Fp8FusedMoE, MuseSparkQuarkOCPMXFusedMoE),
        ):
            # Quark's unquantized layers (0 and 61) store per-expert tensors.
            consolidated: list[tuple[str, torch.Tensor]] = []
            per_expert: list[tuple[str, torch.Tensor]] = []
            for name, tensor in weights:
                if _quark_expert_weight_slot(name) is None:
                    consolidated.append((name, tensor))
                else:
                    per_expert.append((name, tensor))
            if consolidated:
                yield from super().load_weights(consolidated)
            if per_expert:
                yield from RoutedExperts.load_weights(self, per_expert)
            return

        yield from RoutedExperts.load_weights(self, weights)


class MuseMoERunner(MoERunner):
    """MoE runner whose custom reducer owns the TP reduction."""

    def __init__(
        self,
        *args,
        post_expert_norm: torch.nn.Module,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(self.routed_experts, MuseSparkRoutedExperts):
            raise TypeError(
                "MuseMoERunner requires routed_experts_cls=MuseSparkRoutedExperts."
            )
        self.routed_experts.post_expert_norm_fn = post_expert_norm.forward

    @property
    def _fused_output_is_reduced(self) -> bool:
        return needs_pre_norm_all_reduce(self.moe_config)


__all__ = [
    "MuseMoERunner",
    "MuseSparkRouter",
    "MuseSparkAiterFp8Experts",
    "MuseSparkAiterMxfp4Experts",
    "MuseSparkAiterRouteExperts",
    "MuseSparkQuarkFp8MoEQuantConfig",
    "MuseSparkQuarkOCPMXFusedMoE",
    "MuseSparkQuarkW8A8Fp8FusedMoE",
    "MuseSparkRoutedExperts",
    "MuseSparkTopKWeightAndReduce",
    "MuseSparkTritonExperts",
    "validate_bf16_deployment",
    "validate_fp8_deployment",
    "token_sharded_moe_output",
    "validate_mxfp4_deployment",
]
