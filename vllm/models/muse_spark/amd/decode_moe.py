# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark decode-size MoE layer on native routes (ROCm gfx950, EP AITER MXFP4).

The AITER MoE path repeats each token's pre-expert-normed row once per route and
runs the experts on `T * top_k` rows. Here a call of at most `MAX_TOKENS` tokens
runs the whole layer on the layer's own weights:

* router logits and pooler, then one prep kernel: router split-K reduce, sigmoid
  top-k routing and the pre-expert RMSNorm, one row per token;
* the experts on the `[T, top_k]` routes: up to `compact_moe.MAX_TOKENS` tokens,
  the compact MXFP4 expert kernels (with the layer's expert replicas, if any:
  `expert_replicas`); above, moe_sorting, the stage-1 MXFP4 quant
  of the T rows into sorted layout (both in one Triton launch up to
  `SORT_QUANT_MAX_TOKENS` tokens), AITER's FlyDSL stages with a per-slot stage 2;
* the fused post-expert finalize, masking the routes of other ranks' experts;
* the layer's reduction (all-reduce, or reduce-scatter on a token-sharded step)
  and the unpooler. At TP4 and TP8 the finalize, the all-reduce and the
  per-token FP8 quantization of the unpooler's input run as one kernel
  (`fused_allreduce`).

Anything else runs the layer as before; the paths share every tensor at the
layer boundary. Every rank takes the same path: the conditions read only the
layer's configuration and the step's token count.

The same experts also take Ulysses prefill's pre-quantized MXFP4 rows
(`prequant_routes_experts`).
"""

import functools
import inspect
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm

from . import fp8_dense
from .muse_moe_runner import MuseSparkAiterMxfp4Experts, MuseSparkQuarkOCPMXFusedMoE
from .ops import fused_allreduce
from .ops.compact_moe import compact_moe_experts, supports_compact_moe
from .ops.decode_moe import (
    decode_moe_prep,
    sort_quant,
    supports_decode_moe_prep,
    supports_sort_quant,
)

if TYPE_CHECKING:
    from .expert_replicas import LayerExpertReplicas
    from .model import MuseSparkMoE, TokenShard

logger = init_logger(__name__)

# Largest MoE call (tokens) that takes this path.
MAX_TOKENS = 2048


class StageKernels(NamedTuple):
    """The AITER FlyDSL expert stages of one `[T, top_k]` routes shape."""

    stage1: str
    stage2: dict[str, Any]
    block_m: int


@functools.cache
def _aiter_kernels_available() -> bool:
    try:
        from aiter.fused_moe import (  # noqa: F401
            _flydsl_stage1_wrapper,
            get_2stage_cfgs,
            moe_sorting,
        )
        from aiter.ops.flydsl import moe_kernels  # noqa: F401
        from aiter.ops.quant import (  # noqa: F401
            fused_dynamic_mx_quant_moe_sort_hip,
        )
    except ImportError:
        logger.warning_once(
            "Muse Spark decode MoE needs a newer AITER; using the per-route path."
        )
        return False
    return True


@functools.cache
def _prequant_kernels_available() -> bool:
    try:
        from aiter.ops.quant import mxfp4_moe_sort_fwd  # noqa: F401
    except ImportError:
        logger.warning_once(
            "Muse Spark pre-quantized MoE rows need a newer AITER; expanding them."
        )
        return False
    return _aiter_kernels_available()


class MuseSparkDecodeMoE:
    """One MuseSparkMoE layer's decode path (`create`: None when the layer's
    configuration does not support it)."""

    @classmethod
    def create(cls, moe: "MuseSparkMoE") -> "MuseSparkDecodeMoE | None":
        from .model import _supports_router_bf16x3_device as on_gfx950

        routed = moe.experts.routed_experts
        parallel = routed.moe_config.moe_parallel_config
        pre_norm, post_norm = moe.pre_expert_norm, moe.post_expert_norm
        if not (
            on_gfx950()
            and not moe.is_sequence_parallel
            and moe.pooler is not None
            and moe.unpooler is not None
            and pre_norm is not None
            and pre_norm.variance_size_override is None
            and isinstance(post_norm, MuseSparkRMSNorm)
            and post_norm.variance_size_override is None
            and moe.moe_router.router_score_normalization == "sigmoid"
            and isinstance(routed.quant_method, MuseSparkQuarkOCPMXFusedMoE)
            and parallel.use_ep
            and parallel.tp_size == 1
            and supports_decode_moe_prep(moe.num_experts, moe.top_k)
            and _aiter_kernels_available()
        ):
            return None
        logger.info_once(
            "Muse Spark decode MoE on native routes enabled up to %d tokens.",
            MAX_TOKENS,
        )
        return cls(
            fuses_allreduce=routed.moe_config.hidden_dim
            == fused_allreduce.FINALIZE_HIDDEN
            and moe.top_k == fused_allreduce.TOP_K
            and post_norm.has_weight
            and post_norm.applies_weight_before_norm
        )

    def __init__(self, fuses_allreduce: bool = False) -> None:
        # Whether the finalize kernel of `fused_allreduce` fits the layer.
        self.fuses_allreduce = fuses_allreduce

    def kernels(self, moe: "MuseSparkMoE", num_tokens: int) -> StageKernels | None:
        """The expert stages of a call of `num_tokens` tokens (the whole step's,
        on a token-sharded step), or None when the call takes the per-route
        path."""
        if not 0 < num_tokens <= MAX_TOKENS:
            return None
        routed = moe.experts.routed_experts
        kernel = routed.quant_method.moe_kernel
        if kernel is None or not isinstance(
            kernel.fused_experts, MuseSparkAiterMxfp4Experts
        ):
            return None
        local, inter2 = routed.w13_weight.shape[:2]
        return _stage_kernels(
            num_tokens, moe.top_k, local, routed.moe_config.hidden_dim, inter2 // 2
        )

    def __call__(
        self,
        moe: "MuseSparkMoE",
        hidden_states: torch.Tensor,
        kernels: StageKernels,
        shard: "TokenShard | None" = None,
        fp8_act: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """`fp8_act`: the per-token FP8 rows and scales of `hidden_states` for an
        FP8 pooler."""
        router, pooler, unpooler = moe.moe_router, moe.pooler, moe.unpooler
        norm, post_norm = moe.pre_expert_norm, moe.post_expert_norm
        assert pooler is not None and unpooler is not None
        assert norm is not None and post_norm is not None
        pooled = moe.pool_projection(hidden_states, fp8_act)
        if shard is not None:
            router_logits = shard.gather(moe._router_logits(hidden_states))
            pooled = shard.gather(pooled)
        else:
            router_logits = moe._router_logits(hidden_states, reduce_splits=False)
        topk_weights, topk_ids, normed = decode_moe_prep(
            router_logits.contiguous(),
            router.expert_bias,
            router.top_k,
            router.route_scale,
            router.router_output_multiplier,
            router.router_score_division_eps,
            pooled.contiguous(),
            norm.weight if norm.has_weight else None,
            norm.variance_epsilon,
            norm.fused_gain_center,
            norm.applies_weight_before_norm and norm.has_weight,
        )
        if router.capture_fn is not None:
            router.capture_fn(topk_ids)

        routed = moe.experts.routed_experts
        expert_mask, local_index = routed.expert_map, routed._expert_map
        assert expert_mask is not None and local_index is not None
        fused = None
        if shard is None and self.fuses_allreduce:
            fused = fused_allreduce.get()
        if fused is not None and fused.applies(normed.shape[0]):
            # With replicas, the finalize masks with the step's local index.
            routes, local_index = local_routes(
                normed,
                topk_ids,
                routed.w13_weight,
                routed.w2_weight,
                routed.quant_method.moe_kernel.fused_experts.quant_config,
                expert_mask,
                local_index,
                kernels,
                moe.expert_replicas,
            )
            # An unpooler kernel that takes per-token FP8 rows gets them from the
            # fused kernel instead of quantizing the bf16 sum itself.
            quant = fp8_dense.takes_fp8_input(unpooler)
            out, q, q_scale = fused.finalize(
                routes,
                post_norm.weight,
                topk_weights,
                topk_ids,
                local_index,
                post_norm.variance_epsilon,
                post_norm.fused_gain_center,
                quant=quant,
                prefetch=fp8_dense.triton_gemm_weight(unpooler) if quant else None,
            )
            logger.info_once(
                "Muse Spark decode MoE: finalize and all-reduce fused%s.",
                " with the unpooler's FP8 input" if quant else "",
            )
            if quant:
                return fp8_dense.linear_fp8_input(unpooler, q, q_scale, normed.dtype)
            return unpooler(out)[0]
        out = native_routes_moe(
            normed,
            topk_weights,
            topk_ids,
            routed.w13_weight,
            routed.w2_weight,
            routed.quant_method.moe_kernel.fused_experts.quant_config,
            expert_mask,
            local_index,
            kernels,
            post_norm,
            moe.expert_replicas,
        )
        if shard is not None:
            out = shard.reduce_scatter(out)
        else:
            out = tensor_model_parallel_all_reduce(out)
        return unpooler(out)[0]


def _stage_kernels(
    num_tokens: int, top_k: int, local_experts: int, hidden: int, inter: int
) -> StageKernels | None:
    """The expert stages AITER picks for `[T, top_k]` routes when this path
    can launch them, else None."""
    from aiter.fused_moe import get_padded_M

    return _stage_kernels_for(
        get_padded_M(num_tokens), top_k, local_experts, hidden, inter
    )


@functools.cache
def _stage_kernels_for(
    padded_tokens: int, top_k: int, local_experts: int, hidden: int, inter: int
) -> StageKernels | None:
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import get_2stage_cfgs
    from aiter.ops.flydsl.moe_common import GateMode

    try:
        metadata = get_2stage_cfgs(
            token=padded_tokens,
            model_dim=hidden,
            inter_dim=inter,
            expert=local_experts,
            topk=top_k,
            dtype=torch.bfloat16,
            q_dtype_a=dtypes.fp4x2,
            q_dtype_w=dtypes.fp4x2,
            q_type=QuantType.per_1x32,
            use_g1u1=True,
            activation=ActivationType.Silu,
            doweight_stage1=False,
            hidden_pad=0,
            intermediate_pad=0,
            is_shuffled=True,
            gate_mode=GateMode.SEPARATED,
            is_ep=True,
            opus_weights_shuffled=True,
            # Stage 1 reads rows quantized here, with their scales: rules out
            # configs that quantize their own bf16 input.
            has_activation_scales=True,
            input_dtype=dtypes.fp4x2,
        )
    except TypeError:
        metadata = None
    kernels = None if metadata is None else _flydsl_stage_kernels(metadata)
    if kernels is None:
        logger.warning_once(
            "Muse Spark decode MoE cannot launch AITER's expert stages for "
            "[%d, %d] routes; those calls use the per-route path.",
            padded_tokens,
            top_k,
        )
    return kernels


def _flydsl_stage_kernels(metadata: Any) -> StageKernels | None:
    """The stages of AITER's MoE `metadata` when both are FlyDSL MXFP4 kernels
    with a bf16 stage-1 output and the installed AITER takes the arguments
    `_native_routes_experts` passes, else None."""
    from aiter.fused_moe import _flydsl_stage1_wrapper
    from aiter.ops.flydsl import moe_kernels as fly

    kn1 = getattr(metadata.stage1, "keywords", {}).get("kernelName", "")
    kn2 = getattr(metadata.stage2, "keywords", {}).get("kernelName", "")
    # A fused-quant stage 1 returns quantized rows and scales, not bf16 rows.
    if (
        getattr(metadata, "fuse_quant", "")
        or not kn1.startswith("flydsl_moe1_afp4_wfp4_bf16")
        or not kn2.startswith("flydsl_moe2_afp4_wfp4_bf16")
    ):
        return None
    p = fly.get_flydsl_kernel_params(kn2)
    stage2 = dict(
        tile_m=p["tile_m"],
        tile_n=p["tile_n"],
        tile_k=p["tile_k"],
        a_dtype=p["a_dtype"],
        b_dtype=p["b_dtype"],
        out_dtype=p["out_dtype"],
        mode=p.get("mode", "atomic"),
        sort_block_m=p.get("sort_block_m", 0),
        waves_per_eu=p.get("waves_per_eu", None),
        use_async_copy=p.get("use_async_copy", False),
        cu_num_mul=p.get("cu_num_mul", 1),
        b_nt=p.get("b_nt", 0),
        persist=p.get("persist", None),
        xcd_swizzle=p.get("xcd_swizzle", 0),
        return_per_slot=True,
    )
    try:
        inspect.signature(_flydsl_stage1_wrapper).bind_partial(
            kernelName=kn1, w1_scale=None, a1_scale=None
        )
        inspect.signature(fly.flydsl_moe_stage2).bind_partial(
            w2_scale=None, a2_scale=None, **stage2
        )
    except TypeError:
        return None
    return StageKernels(kn1, stage2, int(metadata.block_m))


def native_routes_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
    expert_mask: torch.Tensor,
    local_index: torch.Tensor,
    kernels: StageKernels,
    post_expert_norm: MuseSparkRMSNorm,
    replicas: "LayerExpertReplicas | None" = None,
) -> torch.Tensor:
    """This rank's finalized MoE output `[T, H]` for the T normed bf16 rows
    (unreduced across ranks; `local_index`: the `[E]` global-to-local expert
    map, -1 for other ranks' experts)."""
    routes, local_index = local_routes(
        hidden_states,
        topk_ids,
        w1,
        w2,
        quant_config,
        expert_mask,
        local_index,
        kernels,
        replicas,
    )
    norm = post_expert_norm
    out = torch.empty(
        (routes.shape[0], routes.shape[-1]), dtype=routes.dtype, device=routes.device
    )
    fused_post_expert_finalize(
        routes,
        norm.weight if norm.has_weight else None,
        topk_weights,
        norm.variance_epsilon,
        norm.fused_gain_center,
        norm.applies_weight_before_norm,
        out,
        topk_ids=topk_ids,
        expert_map=local_index,
    )
    return out


def local_routes(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
    expert_mask: torch.Tensor,
    local_index: torch.Tensor,
    kernels: StageKernels,
    replicas: "LayerExpertReplicas | None" = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-(token, slot) expert outputs `[T, top_k, H]` this rank computes
    for the T normed bf16 rows, and the `[E]` local index of the experts it
    computed them for (-1: another rank's), which the finalize masks with. With
    `replicas`, compact-expert calls move replicated experts' routes between
    their owners and copies; the returned index is then the step's."""
    w1_scale, w2_scale = quant_config.w1_scale, quant_config.w2_scale
    if replicas is not None and supports_compact_moe(
        hidden_states, topk_ids, w1, w2, w1_scale, w2_scale
    ):
        logger.info_once("Muse Spark decode MoE: compact MXFP4 experts with replicas.")
        routes = compact_moe_experts(
            hidden_states,
            topk_ids,
            replicas.step_index,
            *replicas.storages,
            replicas=replicas.table,
            padding=get_moe_padding_mask(hidden_states.shape[0]),
        )
        return routes, replicas.step_index
    routes = _native_routes_experts(
        hidden_states,
        topk_ids,
        w1,
        w2,
        w1_scale,
        w2_scale,
        expert_mask,
        local_index,
        kernels,
    )
    return routes, local_index


def _prequant_stage_kernels(
    num_tokens: int, top_k: int, w1: torch.Tensor, hidden: int
) -> StageKernels | None:
    """The expert stages `prequant_routes_experts` launches for `[T, top_k]`
    routes on the experts `w1`, or None when it declines them."""
    if not _prequant_kernels_available():
        return None
    return _stage_kernels(num_tokens, top_k, w1.shape[0], hidden, w1.shape[1] // 2)


def prequant_split_replicas(
    replicas: "LayerExpertReplicas",
    num_tokens: int,
    top_k: int,
    w1: torch.Tensor,
    hidden: int,
    expert_mask: torch.Tensor | None,
) -> "LayerExpertReplicas | None":
    """`replicas` when a pre-quantized call of `[num_tokens, top_k]` routes on
    the experts `w1` takes `prequant_routes_experts`, which runs the copies;
    None when the call falls back to the owners."""
    if expert_mask is None:
        return None
    if _prequant_stage_kernels(num_tokens, top_k, w1, hidden) is None:
        return None
    return replicas


def prequant_routes_experts(
    a1: torch.Tensor,
    a1_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
    expert_mask: torch.Tensor,
    replicas: "LayerExpertReplicas | None" = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """This rank's unweighted per-(token, slot) expert outputs `[T, top_k, H]` of T
    pre-quantized MXFP4 rows (`a1`, token order; E8M0 scales `a1_scale`), and the
    `[E]` local expert index for the finalize. None when AITER lacks the kernels or
    picks others for these routes.

    With `replicas`, `topk_ids` holds routes split over the copies
    (`ops.prefill_replicas.split_routes`), which run on the `[local + R]`
    storages with the extended mask and local index."""
    num_tokens, top_k = topk_ids.shape
    kernels = _prequant_stage_kernels(num_tokens, top_k, w1, a1.shape[1] * 2)
    if kernels is None:
        return None
    logger.info_once(
        "Muse Spark MoE on native routes for pre-quantized rows active (%s; "
        "block_m %d).",
        kernels.stage1,
        kernels.block_m,
    )
    weights = (w1, w2, quant_config.w1_scale, quant_config.w2_scale)
    if replicas is None:
        # AITER's 0/1 `[E + 1]` EP mask as the `[E]` local expert index (-1:
        # other ranks' experts).
        mask = expert_mask[:-1].to(torch.int32)
        local_index = torch.where(mask > 0, mask.cumsum(0, dtype=torch.int32) - 1, -1)
    else:
        # The stages are picked for the own experts' count (above).
        weights = replicas.storages
        expert_mask, local_index = replicas.mask, replicas.local_index
        assert expert_mask is not None and local_index is not None
    routes = _native_routes_experts(
        a1,
        topk_ids,
        *weights,
        expert_mask,
        local_index,
        kernels,
        prequant_scale=a1_scale,
    )
    return routes, local_index


def native_routes_token_counts(moe: "MuseSparkMoE", first: int, last: int) -> list[int]:
    """`stage_kernel_token_counts` of `moe`'s native-routes experts; empty when the
    layer's experts do not take native routes."""
    routed = moe.experts.routed_experts
    if not (
        isinstance(routed.quant_method, MuseSparkQuarkOCPMXFusedMoE)
        and routed.moe_config.moe_parallel_config.use_ep
        and _aiter_kernels_available()
    ):
        return []
    kernel = routed.quant_method.moe_kernel
    if kernel is None or not isinstance(
        kernel.fused_experts, MuseSparkAiterMxfp4Experts
    ):
        return []
    local, inter2 = routed.w13_weight.shape[:2]
    return stage_kernel_token_counts(
        first, last, moe.top_k, local, routed.moe_config.hidden_dim, inter2 // 2
    )


def stage_kernel_token_counts(
    first: int, last: int, top_k: int, local_experts: int, hidden: int, inter: int
) -> list[int]:
    """One token count in `[first, last]` per distinct set of expert stages that
    calls of `first..last` tokens launch: the largest count of each padded-token
    bucket AITER picks the stages by."""
    from aiter.fused_moe import get_padded_M

    largest: dict[str, int] = {}
    num_tokens = first
    while num_tokens <= last:
        padded = max(get_padded_M(num_tokens), num_tokens)
        kernels = _stage_kernels_for(padded, top_k, local_experts, hidden, inter)
        if kernels is not None:
            largest[repr(kernels)] = min(padded, last)
        num_tokens = padded + 1
    return sorted(set(largest.values()))


def _native_routes_experts(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    expert_mask: torch.Tensor,
    local_index: torch.Tensor,
    kernels: StageKernels,
    prequant_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unweighted per-(token, slot) MXFP4 expert outputs `[T, top_k, H]` of the T
    bf16 rows `hidden_states`, or with `prequant_scale` of the T MXFP4 rows
    `hidden_states` (token order, E8M0 scales `prequant_scale`).

    The FlyDSL stage kernels and quant rule of AITER's fused_moe on the routes'
    repeated rows, on the `[T, top_k]` routes: one moe_sorting; the stage-1 quant
    writes each token's row once per local route in sorted layout; stage 1 writes
    rows only for the local routes; stage 2 writes per-slot rows
    (`return_per_slot`). Rows of other ranks' routes are left unwritten. Up to
    `SORT_QUANT_MAX_TOKENS` tokens, `sort_quant` does the sorting and that quant
    in one launch.

    Bf16 rows of calls that `supports_compact_moe` accepts take `compact_moe_experts`
    instead, with the same quant rules and output. They are still gated on
    `kernels`: `MuseSparkDecodeMoE.kernels` sends a call to the per-route path
    when AITER has no launchable FlyDSL stages for its shape.
    """
    from aiter.fused_moe import _flydsl_stage1_wrapper, moe_sorting
    from aiter.ops.flydsl import moe_kernels as fly
    from aiter.ops.quant import fused_dynamic_mx_quant_moe_sort_hip

    num_tokens, top_k = topk_ids.shape
    hidden = hidden_states.shape[1] * (1 if prequant_scale is None else 2)
    inter = w1.shape[1] // 2
    if prequant_scale is None and supports_compact_moe(
        hidden_states, topk_ids, w1, w2, w1_scale, w2_scale
    ):
        logger.info_once("Muse Spark decode MoE: compact MXFP4 experts.")
        return compact_moe_experts(
            hidden_states, topk_ids, local_index, w1, w2, w1_scale, w2_scale
        )
    block_m = kernels.block_m
    e8m0, fp4x2 = torch.float8_e8m0fnu, torch.float4_e2m1fn_x2
    device = hidden_states.device

    def _sorted_scales(sorted_ids: torch.Tensor, cols: int) -> torch.Tensor:
        rows = (sorted_ids.shape[0] + 31) // 32 * 32
        return torch.empty((rows, (cols // 32 + 7) // 8 * 8), dtype=e8m0, device=device)

    if prequant_scale is None and supports_sort_quant(
        num_tokens, hidden, top_k, block_m
    ):
        a1, a1_scale, sorted_ids, sorted_eids, num_valid = sort_quant(
            hidden_states,
            topk_ids,
            local_index,
            w1.shape[0],
            expert_mask.numel(),
            block_m,
        )
    else:
        unused_weights = torch.empty(
            (num_tokens, top_k), dtype=torch.float32, device=device
        )
        sorted_ids, _, sorted_eids, num_valid, _ = moe_sorting(
            topk_ids,
            unused_weights,
            expert_mask.numel(),
            hidden,
            torch.bfloat16,
            block_m,
            expert_mask,
            None,
            rocm_aiter_ops.get_moe_dispatch_policy(),
            accumulate=False,
        )[:5]
        if prequant_scale is not None:
            from aiter.ops.quant import mxfp4_moe_sort_fwd

            a1 = hidden_states.view(fp4x2)
            a1_scale = mxfp4_moe_sort_fwd(
                prequant_scale.view(e8m0),
                sorted_ids=sorted_ids,
                num_valid_ids=num_valid,
                token_num=num_tokens,
                cols=hidden,
            )
        else:
            a1 = torch.empty((num_tokens, hidden // 2), dtype=fp4x2, device=device)
            a1_scale = _sorted_scales(sorted_ids, hidden)
            fused_dynamic_mx_quant_moe_sort_hip(
                a1,
                a1_scale,
                hidden_states,
                sorted_ids,
                num_valid,
                num_tokens,
                block_m,
                num_tokens * top_k,
            )
    a2_bf16 = _flydsl_stage1_wrapper(
        a1,
        w1,
        w2,
        sorted_ids,
        sorted_eids,
        num_valid,
        None,
        top_k,
        kernelName=kernels.stage1,
        w1_scale=w1_scale.view(e8m0),
        a1_scale=a1_scale,
    )
    a2 = torch.empty((num_tokens * top_k, inter // 2), dtype=fp4x2, device=device)
    a2_scale = _sorted_scales(sorted_ids, inter)
    fused_dynamic_mx_quant_moe_sort_hip(
        a2,
        a2_scale,
        a2_bf16.view(num_tokens * top_k, inter),
        sorted_ids,
        num_valid,
        num_tokens,
        block_m,
        num_tokens * top_k,
    )
    del a2_bf16
    out = fly.flydsl_moe_stage2(
        a2.view(num_tokens, top_k, -1),
        w2,
        sorted_ids,
        sorted_eids,
        num_valid,
        None,
        top_k,
        w2_scale=w2_scale.view(e8m0),
        a2_scale=a2_scale,
        **kernels.stage2,
    )
    return out.view(num_tokens, top_k, hidden)
