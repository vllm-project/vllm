# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from enum import IntEnum
from functools import cache, lru_cache, partial
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.device_communicators.fp8_combine import (
    GROUP_SIZE,
    column_combine_stream,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static32,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
)

if TYPE_CHECKING:
    from aiter import ActivationType

    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = init_logger(__name__)


_FP8_WEIGHT_KEYS = (kFp8Static128BlockSym, kFp8StaticTensorSym, kFp8StaticChannelSym)


class AiterQuantType(IntEnum):
    """Mirror of `aiter.QuantType`, usable without importing AITER."""

    NO = 0  # a16w16
    PER_TENSOR = 1  # w8a8 (per_Tensor)
    PER_TOKEN = 2  # w8a8/w8a4 (per_Token)
    BLOCK_1X32 = 3  # fp4x2
    BLOCK_1X128 = 4  # block quantized w8a8 (per_1x128)
    BLOCK_128x128 = 5  # block quantized w8a8 (per_128x128)


aiter_topK_meta_data: tuple[torch.Tensor, torch.Tensor] | None = None
# Trailing shared-expert columns of the meta buffers that mark, under EP, which
# rank computes each row's shared experts (0 without EP).
aiter_topK_ep_shared_cols: int = 0


@lru_cache(maxsize=1)
def init_aiter_topK_meta_data(
    n_routed_experts: int,
    n_shared_experts: int,
    top_k: int,
    tp_rank: int,
    tp_size: int,
    shared_experts_score: float = 1.0,
    max_num_tokens: int = 32768,
    is_EP: bool = False,
):
    global aiter_topK_meta_data, aiter_topK_ep_shared_cols
    fake_expertid = n_routed_experts + n_shared_experts

    # all layers reuse same buffer
    # This extra element when EP is enabled is used as a sentinel
    # to mask out shared expert processing for tokens not owned by
    # the current EP rank. This is necessary to avoid double-processing
    # of shared experts.
    total_topk_ids = torch.empty(
        (max_num_tokens, top_k + n_shared_experts + is_EP),
        dtype=torch.int32,
        device="cuda",
    )
    ns_topk_ids, s_topk_ids = total_topk_ids.split(
        [top_k, n_shared_experts + is_EP], dim=1
    )
    shared_expert_ids = [n_routed_experts + i for i in range(n_shared_experts + is_EP)]
    if is_EP:
        s_topk_ids_list = [
            [fake_expertid] * (n_shared_experts + is_EP)
        ] * max_num_tokens
        for i in range(tp_rank, max_num_tokens, tp_size):
            s_topk_ids_list[i] = shared_expert_ids
    else:
        s_topk_ids_list = [
            list(range(n_routed_experts, fake_expertid))
        ] * max_num_tokens
    s_topk_ids[:] = torch.tensor(s_topk_ids_list, dtype=torch.int32, device="cuda")

    total_topk_weights = torch.empty(
        (max_num_tokens, top_k + n_shared_experts + is_EP),
        dtype=torch.float32,
        device="cuda",
    )
    ns_topk_weights, s_topk_weights = total_topk_weights.split(
        [top_k, n_shared_experts + is_EP], dim=1
    )
    s_topk_weights.fill_(shared_experts_score)
    assert aiter_topK_meta_data is None, "AITER topK meta data is already initialized"
    aiter_topK_meta_data = (total_topk_weights, total_topk_ids)
    aiter_topK_ep_shared_cols = n_shared_experts + 1 if is_EP else 0


def localize_fused_shared_expert_ids(topk_ids: torch.Tensor) -> torch.Tensor:
    """Re-mark which dispatched rows this EP rank computes the shared experts
    for.

    Under EP the meta buffer gives the real shared-expert ids to one rank per
    row (`row % ep_size`) and a masked sentinel to the others. A dispatch that
    all-gathers the combined `topk_ids` brings each source rank's marking of its
    own rows instead, so a gathered token's shared experts would run on every
    rank or on none. Overwrite those columns with this rank's marking of the
    gathered rows.
    """
    cols = aiter_topK_ep_shared_cols
    if aiter_topK_meta_data is None or cols == 0:
        return topk_ids
    meta_ids = aiter_topK_meta_data[1]
    if topk_ids.dim() != 2 or topk_ids.shape[1] != meta_ids.shape[1]:
        return topk_ids
    rows = topk_ids.shape[0]
    assert rows <= meta_ids.shape[0], (
        f"AITER topK meta data supports {meta_ids.shape[0]} rows, "
        f"but the dispatch gathered {rows}."
    )
    topk_ids[:, -cols:] = meta_ids[:rows, -cols:]
    return topk_ids


def inject_shared_expert_weights(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    topk: int,
    num_fused_shared_experts: int,
    shared_expert_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge routed topk results with the shared expert buffer and inject
    dynamic per-token shared expert gate values for AITER fusion.

    For routers that already return the combined buffer (e.g. GroupedTopKRouter
    via rocm_aiter_grouped_topk), only the dynamic weight injection is needed.
    For routers that return only routed slots (e.g. FusedTopKRouter), this also
    copies the routed results into the pre-allocated combined buffer.
    """
    if num_fused_shared_experts == 0:
        return topk_weights, topk_ids

    assert aiter_topK_meta_data is not None, (
        "aiter_topK_meta_data is not initialized but "
        "num_fused_shared_experts > 0. Ensure init_aiter_topK_meta_data "
        "is called before routing."
    )

    total_topk_weights, total_topk_ids = aiter_topK_meta_data
    token = topk_weights.shape[0]

    assert total_topk_weights.shape[0] >= token, (
        f"AITER topK meta data supports {total_topk_weights.shape[0]} "
        f"tokens, but got {token} tokens."
    )

    total_topk_weights_slice = total_topk_weights[:token]
    total_topk_ids_slice = total_topk_ids[:token]

    if topk_weights.shape[1] == topk:
        total_topk_weights_slice[:, :topk] = topk_weights
        total_topk_ids_slice[:, :topk] = topk_ids
        topk_weights = total_topk_weights_slice
        topk_ids = total_topk_ids_slice

    if shared_expert_weights is not None:
        topk_weights[:, topk : topk + num_fused_shared_experts] = shared_expert_weights[
            :token
        ]

    return topk_weights, topk_ids


def rocm_aiter_grouped_topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int = 0,
    topk_group: int = 0,
    scoring_func: str = "softmax",
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    num_fused_shared_experts: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    token = hidden_states.shape[0]
    device = hidden_states.device
    if (
        rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
        and num_fused_shared_experts > 0
    ):
        assert aiter_topK_meta_data is not None, (
            "AITER topK meta data is not initialized. "
            "Please ensure that init_aiter_topK_meta_data "
            "is called before this function."
        )
        total_topk_weights, total_topk_ids = aiter_topK_meta_data
        assert total_topk_weights.shape[0] >= token, (
            f"AITER topK meta data support {total_topk_weights.shape[0]} "
            f"tokens which is determined by max_num_batched_tokens, "
            f"but got {token} tokens now."
        )
        total_topk_weights = total_topk_weights[:token]
        total_topk_ids = total_topk_ids[:token]
        topk_weights, _ = total_topk_weights.split(
            [topk, total_topk_weights.shape[1] - topk], dim=1
        )
        topk_ids, _ = total_topk_ids.split(
            [topk, total_topk_ids.shape[1] - topk], dim=1
        )
    else:
        topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
        topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)

    if e_score_correction_bias is not None:
        rocm_aiter_ops.biased_grouped_topk(
            gating_output,
            e_score_correction_bias,
            topk_weights,
            topk_ids,
            num_expert_group,
            topk_group,
            renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )
    else:
        assert scoring_func == "softmax" or scoring_func == "sigmoid"
        rocm_aiter_ops.grouped_topk(
            gating_output,
            topk_weights,
            topk_ids,
            num_expert_group,
            topk_group,
            renormalize,
            scoring_func,
            routed_scaling_factor=routed_scaling_factor,
        )

    if (
        rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
        and num_fused_shared_experts > 0
    ):
        return total_topk_weights, total_topk_ids
    return topk_weights, topk_ids


def aiter_moe_pads(
    hidden_pad: int,
    intermediate_pad: int,
    activation: MoEActivation,
    use_mxfp4_w4a4: bool,
    use_mxfp4_w4a16: bool,
    tp_size: int,
) -> tuple[int, int]:
    """Round the padding deltas to what AITER's MoE dispatch expects.

    SITU's A16W4 FlyDSL kernel pads per gate/up half, so its pads pass through
    unrounded. Otherwise the pads are rounded to AITER's CK/FlyDSL tile
    granularity, and at tp_size == 1 the intermediate pad is doubled for the
    fused gate/up weight. The W4A4 SiLU and W4A16 paths double it inside AITER,
    so it is passed undoubled; doubling it here as well masks live
    intermediate rows.

    Where AITER doubles it (v0.1.28.post1):
    - CK-Tile stage 1, aiter/fused_moe.py:
      `n_pad_zeros=intermediate_pad // 64 * 64 * (2 if use_g1u1 else 1)`.
    - FlyDSL stage 1 takes `inter_dim_pad` unchanged and doubles it in the
      kernel, aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:
      `inter_dim_pad_total = 2 * inter_dim_pad` is subtracted from the fused
      gate/up width. Stage 2 skips the padded K tail with the undoubled value
      (`pad_ku_skip_s2 = min(k_unroll, inter_dim_pad // K_per_ku_s2)`).
    So both stage 1 kernels expect the undoubled pad. Recheck these lines on an
    AITER bump.
    """
    if activation == MoEActivation.SITU:
        return hidden_pad, intermediate_pad
    double = (
        tp_size == 1
        and not use_mxfp4_w4a16
        and not (use_mxfp4_w4a4 and activation == MoEActivation.SILU)
    )
    return (
        hidden_pad // 128 * 128,
        intermediate_pad // 64 * 64 * (2 if double else 1),
    )


_AITER_ACTIVATION_NAMES = {
    MoEActivation.SILU: "silu",
    MoEActivation.GELU: "gelu",
    MoEActivation.SWIGLUOAI: "swiglu",
    MoEActivation.SWIGLUOAI_UNINTERLEAVE: "swiglu",
    MoEActivation.SITU: "situ",
    MoEActivation.RELU2_NO_MUL: "relu2",
}


def _resolve_aiter_activation(
    activation: MoEActivation,
) -> tuple["ActivationType", bool | None]:
    """Map a vLLM activation to AITER's activation_method, plus a gate/up
    interleave hint (only SWIGLUOAI_UNINTERLEAVE sets it)."""
    if activation not in _AITER_ACTIVATION_NAMES:
        raise ValueError(f"Unsupported activation: {activation}")
    activation_method = rocm_aiter_ops.get_aiter_activation_type(
        _AITER_ACTIVATION_NAMES[activation]
    )
    if activation_method is None:
        raise ValueError(f"AITER does not support activation: {activation}")
    activation_interleave = (
        False if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE else None
    )
    return activation_method, activation_interleave


def _assert_topk1_for_router_weight_on_input(topk_weights: torch.Tensor) -> None:
    assert topk_weights.dim() == 2, (
        "`topk_weights` should be in shape (num_tokens, topk)"
    )
    assert topk_weights.shape[-1] == 1, (
        "Only support topk=1 when `apply_router_weight_on_input` is True"
    )


def _write_moe_output(output: torch.Tensor, result: torch.Tensor) -> None:
    if result is output:
        return
    # avoid redundant copy when output is a view of the result
    if (
        output.shape == result.shape
        and output.dtype == result.dtype
        and output.device == result.device
        and output.is_contiguous()
        and result.is_contiguous()
        and output._base is None
    ):
        output.set_(result)
    else:
        output.copy_(result)


def derive_aiter_quant_type(quant_config: FusedMoEQuantConfig) -> AiterQuantType:
    """`AiterExperts._AITER_QUANT_TYPE` for callers that bypass the subclasses."""
    if quant_config.use_mxfp4_w4a4 or quant_config.use_mxfp4_w4a16:
        return AiterQuantType.BLOCK_1X32
    if quant_config.block_shape is not None and quant_config.use_fp8_w8a8:
        return AiterQuantType.BLOCK_128x128
    if quant_config.use_fp8_w8a8 and quant_config.per_out_ch_quant:
        return AiterQuantType.PER_TOKEN
    if quant_config.use_fp8_w8a8:
        return AiterQuantType.PER_TENSOR
    return AiterQuantType.NO


def mxfp4_w4a16_extra_kwargs(
    quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    use_mxfp8: bool = False,
) -> dict:
    """`AiterMxfp4Experts._extra_fused_moe_kwargs` for callers that bypass it."""
    if not quant_config.use_mxfp4_w4a16:
        return {}

    from aiter.ops.flydsl.moe_common import GateMode

    # Opt-in DeepSeek V4.1 a4w4 weights are shuffled SEPARATED at load time.
    if moe_config.use_mxfp4_w4a4_dsv4:
        from aiter import dtypes

        return {
            "gate_mode_override": GateMode.SEPARATED.value,
            "q_dtype_a": dtypes.fp4x2,
            "bias1": quant_config.w1_bias,
            "bias2": quant_config.w2_bias,
        }
    kwargs = {
        "gate_mode_override": GateMode.INTERLEAVE.value,
        "bias1": quant_config.w1_bias,
        "bias2": quant_config.w2_bias,
    }
    if moe_config.activation != MoEActivation.SITU and (
        use_mxfp8 or quant_config.deferred_activation_key == kMxfp8Dynamic
    ):
        kwargs["q_dtype_a"] = kMxfp8Dynamic.dtype
    return kwargs


def rocm_aiter_fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    moe_config: FusedMoEConfig,
    quant_type: AiterQuantType,
    activation: MoEActivation = MoEActivation.SILU,
    apply_router_weight_on_input: bool = False,
    expert_mask: torch.Tensor | None = None,
    quant_config: FusedMoEQuantConfig | None = None,
    a1q_scale: torch.Tensor | None = None,
    num_local_tokens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    moe_sorting_dispatch_policy: int = 0,
    gate_mode_override: str | None = None,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    q_dtype_a: torch.dtype | None = None,
    shared_w1: torch.Tensor | None = None,
    shared_w2: torch.Tensor | None = None,
    shared_w1_scale: torch.Tensor | None = None,
    shared_w2_scale: torch.Tensor | None = None,
    shared_expert_id: int = -1,
    stage2_override: Callable | None = None,
) -> torch.Tensor:
    """ROCm AITER fused MoE expert computation."""
    if quant_config is None:
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    activation_method, activation_interleave = _resolve_aiter_activation(activation)
    # All AITER Fused MoE kernels are expecting the following datatypes
    topk_weights = topk_weights.to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)

    if apply_router_weight_on_input:
        _assert_topk1_for_router_weight_on_input(topk_weights)

    # Compute padding on-the-fly for CK MXFP4 kernels
    hidden_pad = 0
    intermediate_pad = 0
    assert moe_config.hidden_dim_unpadded is not None
    assert moe_config.intermediate_size_per_partition_unpadded is not None
    hidden_size = hidden_states.shape[1]
    if hidden_states.dtype == torch.float4_e2m1fn_x2:
        # Pre-quantized MXFP4 from MoRI dispatch, packed two per byte.
        hidden_size *= 2
    hidden_pad = hidden_size - moe_config.hidden_dim_unpadded
    intermediate_pad = (
        (
            moe_config.intermediate_size_per_partition
            - moe_config.intermediate_size_per_partition_unpadded
        )
        if moe_config.intermediate_pad is None
        else moe_config.intermediate_pad
    )

    hidden_pad, intermediate_pad = aiter_moe_pads(
        hidden_pad,
        intermediate_pad,
        activation,
        quant_config.use_mxfp4_w4a4,
        quant_config.use_mxfp4_w4a16,
        moe_config.tp_size,
    )

    # AITER's bias-less W4A16 FlyDSL stage 1 leaves the padded intermediate
    # columns unwritten (ROCm/aiter#6598); the padded weights are zero, so
    # declare no pad there. SITU zeroes its own scratch on a non-zero pad.
    if (
        quant_config.use_mxfp4_w4a16
        and bias1 is None
        and activation != MoEActivation.SITU
    ):
        intermediate_pad = 0

    # AITER's stage1 GEMM needs gate_mode to match how weights were shuffled
    # at load time (oracle/mxfp4.py).
    from aiter.ops.flydsl.moe_common import GateMode

    gate_mode = ""
    if activation == MoEActivation.SITU:
        gate_mode = (
            GateMode.INTERLEAVE.value
            if rocm_aiter_ops.is_fused_moe_situv2_gate_up_interleaved()
            else GateMode.SEPARATED.value
        )
    elif activation == MoEActivation.RELU2_NO_MUL:
        gate_mode = GateMode.SEPARATED.value
    elif gate_mode_override is not None:
        gate_mode = gate_mode_override
    elif activation_interleave is not None:
        gate_mode = (
            GateMode.INTERLEAVE.value
            if activation_interleave
            else GateMode.SEPARATED.value
        )

    return rocm_aiter_ops.fused_moe(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        expert_mask=expert_mask,
        quant_method=quant_type.value,
        activation_method=activation_method,
        w1_scale=quant_config.w1_scale,
        w2_scale=quant_config.w2_scale,
        a1_scale=quant_config.a1_scale if a1q_scale is None else a1q_scale,
        a2_scale=quant_config.a2_scale,
        doweight_stage1=apply_router_weight_on_input,
        num_local_tokens=num_local_tokens,
        output_dtype=output_dtype,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
        gate_mode=gate_mode,
        bias1=bias1,
        bias2=bias2,
        moe_sorting_dispatch_policy=moe_sorting_dispatch_policy,
        swiglu_limit=(
            0.0 if moe_config.swiglu_limit is None else float(moe_config.swiglu_limit)
        ),
        beta=moe_config.activation_situ_beta,
        linear_beta=moe_config.activation_situ_linear_beta,
        shared_w1=shared_w1,
        shared_w2=shared_w2,
        shared_w1_scale=shared_w1_scale,
        shared_w2_scale=shared_w2_scale,
        shared_expert_id=shared_expert_id,
        q_dtype_a=q_dtype_a,
        stage2_override=stage2_override,
    )


def rearrange_column_blocks_(
    t: torch.Tensor, num_experts: int, num_blocks: int
) -> None:
    """Reorder the bytes of `t`, viewed as [num_experts, num_blocks, B], to
    [num_blocks, num_experts, B] in place, with one B-byte row of scratch."""
    rows = t.detach().view(torch.uint8).view(num_experts * num_blocks, -1)

    def source(row: int) -> int:
        """The row that moves to `row`: block `row // E` of expert `row % E`."""
        return (row % num_experts) * num_blocks + row // num_experts

    moved = [False] * rows.shape[0]
    scratch = torch.empty_like(rows[0])
    for start in range(rows.shape[0]):
        if moved[start] or source(start) == start:
            continue
        scratch.copy_(rows[start])
        row = start
        while (src := source(row)) != start:
            rows[row].copy_(rows[src])
            moved[row] = True
            row = src
        rows[row].copy_(scratch)
        moved[row] = True


def column_blocks(t: torch.Tensor, num_blocks: int) -> list[torch.Tensor]:
    """Views of the column blocks of a shuffled w2 [E, H, I / 2] or of its
    scale [E * H, S] after `rearrange_column_blocks_(t, E, num_blocks)`: block
    `i` holds the output columns `i * H / num_blocks:(i + 1) * H / num_blocks`
    of every expert, as AITER's shuffle lays out those columns of the
    unshuffled tensor."""
    if t.dim() == 3:
        shape = (t.shape[0], t.shape[1] // num_blocks, *t.shape[2:])
    else:
        shape = (t.shape[0] // num_blocks, *t.shape[1:])
    flat = t.view(torch.uint8).view(num_blocks, -1)
    blocks = [flat[i].view(t.dtype).view(shape) for i in range(num_blocks)]
    for name in ("is_shuffled", "inter_real"):
        if hasattr(t, name):
            for block in blocks:
                setattr(block, name, getattr(t, name))
    return blocks


@cache
def _takes_model_dim(func: Callable) -> bool:
    import inspect

    try:
        return "model_dim" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return True


def _checked_stage2_args(
    stage2_args: tuple, stage2_kwargs: dict, output: torch.Tensor
) -> tuple:
    """AITER's positional stage 2 arguments (a2, w1, w2, sorted_ids,
    sorted_expert_ids, num_valid_ids, moe_out, topk), if they are what
    `_gemm2_in_column_blocks` takes them for: AITER's `_stage2_override` is
    private and may change."""
    if not (
        len(stage2_args) == 8
        and isinstance(w2 := stage2_args[2], torch.Tensor)
        and w2.dim() == 3
        and w2.shape[1] == output.shape[1]
        and isinstance(moe_out := stage2_args[6], torch.Tensor)
        and moe_out.shape == output.shape
        and moe_out.is_contiguous()
        and stage2_kwargs.get("w2_scale") is not None
    ):
        got = [
            tuple(arg.shape) if isinstance(arg, torch.Tensor) else type(arg).__name__
            for arg in stage2_args
        ]
        raise RuntimeError(
            "GEMM2 by column blocks (VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS) "
            "does not support this AITER's _stage2_override: it expects (a2, w1, "
            f"w2 [E, {output.shape[1]}, *], sorted_ids, sorted_expert_ids, "
            f"num_valid_ids, moe_out {tuple(output.shape)}, topk) and a w2_scale, "
            f"got {got} and {sorted(stage2_kwargs)}."
        )
    return stage2_args


def _gemm2_in_column_blocks(
    ordinary_stage2: Callable,
    stage2_args: tuple,
    stage2_kwargs: dict,
    *,
    num_blocks: int,
    output: torch.Tensor,
    combine: mk.ColumnCombine | None,
    stream: torch.cuda.Stream | None,
) -> torch.Tensor:
    """AITER `_stage2_override` for w2 and its scale rearranged into column
    blocks: GEMM2 one column block at a time, each into its own contiguous
    [M, H / num_blocks] slice of AITER's output. Each block goes to `combine`,
    which combines it on `stream` while the next block is computed; without
    `combine` the blocks are copied into `output` [M, H]. Returns `output`."""
    a2, w1, w2, sorted_ids, sorted_expert_ids, num_valid_ids, moe_out, topk = (
        _checked_stage2_args(stage2_args, stage2_kwargs, output)
    )
    assert stage2_kwargs.get("bias2") is None
    num_rows, hidden = moe_out.shape
    width = hidden // num_blocks
    blocks = moe_out.view(num_blocks, num_rows, width)
    kwargs = dict(stage2_kwargs)
    # AITER may bind the full hidden size as `model_dim`.
    if "model_dim" in getattr(ordinary_stage2, "keywords", {}) or _takes_model_dim(
        getattr(ordinary_stage2, "func", ordinary_stage2)
    ):
        kwargs["model_dim"] = width
    w2_blocks = column_blocks(w2, num_blocks)
    scale_blocks = column_blocks(stage2_kwargs["w2_scale"], num_blocks)
    for i in range(num_blocks):
        kwargs["w2_scale"] = scale_blocks[i]
        ordinary_stage2(
            a2,
            w1,
            w2_blocks[i],
            sorted_ids,
            sorted_expert_ids,
            num_valid_ids,
            blocks[i],
            topk,
            **kwargs,
        )
        if combine is not None:
            assert stream is not None
            combine.add(i, blocks[i], stream)
    if combine is None:
        output.view(num_rows, num_blocks, width).copy_(blocks.transpose(0, 1))
    return output


class AiterExperts(mk.FusedMoEExpertsModular):
    consumes_expert_mask = True

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w13, w2 = rocm_aiter_ops.shuffle_weights(w13, w2)
        w13.is_shuffled = True
        w2.is_shuffled = True
        return w13, w2, w13_scale, w2_scale

    _AITER_QUANT_TYPE: AiterQuantType
    _SUPPORTS_ROUTER_WEIGHT_ON_INPUT = True

    def _extra_fused_moe_kwargs(self) -> dict:
        """Leaf-specific extra kwargs for `rocm_aiter_fused_experts`."""
        return {}

    def _stage2_override(self, output: torch.Tensor) -> Callable | None:
        """AITER `_stage2_override` for one `apply` into `output`, if any."""
        return None

    @property
    def expects_unquantized_inputs(self) -> bool:
        # When paired with MoRI, the prepare/finalize handles FP8 or MXFP4
        # quantization during dispatch to reduce network traffic,
        # so we should not defer input quantization.
        # Otherwise, AITER fused MoE kernels handle input quantization
        # internally via a single fused kernel.
        return not self.moe_config.use_mori_epv1_kernels

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        # Checked first and by weight scheme, so that every FP8 class of the
        # backend reports it and it is the reason shown for a rejected backend.
        if (
            weight_key in _FP8_WEIGHT_KEYS
            and moe_config.swiglu_limit is not None
            and moe_config.activation == MoEActivation.SILU
            and rocm_aiter_ops.is_fused_moe_enabled()
            and not rocm_aiter_ops.fused_moe_fp8_applies_swiglu_limit()
        ):
            logger.warning_once(
                "AITER FP8 MoE is not used: applying swiglu_limit=%s needs AITER "
                "v0.1.30 or newer (ROCm/aiter#7019).",
                moe_config.swiglu_limit,
            )
            return False, (
                "kernel does not support the SwiGLU clamp for FP8 before AITER "
                "v0.1.30 (ROCm/aiter#7019)"
            )
        is_supported, reason = super().is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not is_supported and not rocm_aiter_ops.is_fused_moe_enabled():
            reason = (
                f"{reason}. AITER MoE is not enabled — "
                "set VLLM_ROCM_USE_AITER=1 and VLLM_ROCM_USE_AITER_MOE=1 "
                "to enable it"
            )
        return is_supported, reason

    @staticmethod
    def _supports_current_device() -> bool:
        return rocm_aiter_ops.is_fused_moe_enabled()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in [
            MoEActivation.SILU,
            MoEActivation.GELU,
            MoEActivation.SITU,
            MoEActivation.SWIGLUOAI,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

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
        # Workspaces are managed internally by AITER.
        workspace1 = (0,)
        workspace2 = (0,)
        # MoRI dispatches MXFP4 activations packed two per byte, so K is
        # half the hidden size there.
        packed_fp4_input = (
            self.moe_config.use_mori_epv1_kernels and self.quant_config.use_mxfp4_w4a4
        )
        output = (M, K * 2 if packed_fp4_input else K)
        return (workspace1, workspace2, output)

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
    ):
        # TODO(rob): rocm_aiter_fused_experts uses self.quant_config's
        # a_scales for static quantization. Update this to fit better
        # with the interface once all quant integrations are complete.
        assert self._SUPPORTS_ROUTER_WEIGHT_ON_INPUT or not (
            apply_router_weight_on_input
        ), f"{type(self).__name__} does not support apply_router_weight_on_input"

        if expert_tokens_meta is not None:
            num_local_tokens = expert_tokens_meta.expert_num_tokens
        else:
            num_local_tokens = None

        result = rocm_aiter_fused_experts(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            expert_mask=expert_map,
            quant_config=self.quant_config,
            moe_config=self.moe_config,
            quant_type=self._AITER_QUANT_TYPE,
            a1q_scale=a1q_scale,
            num_local_tokens=num_local_tokens,
            output_dtype=output.dtype,
            moe_sorting_dispatch_policy=rocm_aiter_ops.get_moe_dispatch_policy(),
            stage2_override=self._stage2_override(output),
            **self._extra_fused_moe_kwargs(),
        )
        _write_moe_output(output, result)


class AiterUnquantizedExperts(AiterExperts):
    """Unquantized (bf16/fp16) weights and activations."""

    _AITER_QUANT_TYPE = AiterQuantType.NO

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        # Only AITER's bf16 a16wmix path applies the clamp; CK has no
        # clamped epilogue for unquantized fp16.
        if (
            moe_config.swiglu_limit is not None
            and moe_config.in_dtype != torch.bfloat16
        ):
            return False, "kernel supports the SwiGLU clamp only with bf16"
        # Off gfx950, AITER runs bf16 through CK, which rejects the clamp at
        # the first forward.
        from vllm.platforms.rocm import on_gfx950

        if moe_config.swiglu_limit is not None and not on_gfx950():
            return False, "kernel supports the SwiGLU clamp only on gfx950"
        return AiterExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [(None, None)]
        return (weight_key, activation_key) in SUPPORTED_W_A


class AiterFp8BlockExperts(AiterExperts):
    """128x128 block-quantized weight scale, 128-grouped dynamic
    activation scale."""

    _AITER_QUANT_TYPE = AiterQuantType.BLOCK_128x128
    _SUPPORTS_ROUTER_WEIGHT_ON_INPUT = False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [(kFp8Static128BlockSym, kFp8Dynamic128Sym)]
        return (weight_key, activation_key) in SUPPORTED_W_A


class AiterFp8TensorExperts(AiterExperts):
    """Per-tensor static weight scale, either per-tensor static or
    per-tensor dynamic activation scale."""

    _AITER_QUANT_TYPE = AiterQuantType.PER_TENSOR

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kFp8StaticTensorSym, kFp8StaticTensorSym),
            (kFp8StaticTensorSym, kFp8DynamicTensorSym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A


class AiterFp8ChannelExperts(AiterExperts):
    """Per-output-channel static weight scale, per-token dynamic
    activation scale."""

    _AITER_QUANT_TYPE = AiterQuantType.PER_TOKEN

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [(kFp8StaticChannelSym, kFp8DynamicTokenSym)]
        return (weight_key, activation_key) in SUPPORTED_W_A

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
    ):
        if not apply_router_weight_on_input:
            return super().apply(
                output=output,
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                a1q_scale=a1q_scale,
                a2_scale=a2_scale,
                workspace13=workspace13,
                workspace2=workspace2,
                expert_tokens_meta=expert_tokens_meta,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )

        # tkw1 applies topk_weights to FC1's output instead of FC2's.
        assert (
            expert_tokens_meta is None or expert_tokens_meta.expert_num_tokens is None
        ), "AITER tkw1 kernel does not support `num_local_tokens`"
        # tkw1 quantizes the activation itself, so a dispatch-side `a1q_scale`
        # would be silently dropped, unlike on the generic route.
        assert a1q_scale is None, (
            "AITER tkw1 kernel does not support pre-quantized activations"
        )
        _assert_topk1_for_router_weight_on_input(topk_weights)
        activation_method, _ = _resolve_aiter_activation(activation)
        result = rocm_aiter_ops.asm_moe_tkw1(
            hidden_states,
            w1,
            w2,
            topk_weights.to(torch.float32),
            topk_ids.to(torch.int32),
            fc1_scale=self.quant_config.w1_scale,
            fc2_scale=self.quant_config.w2_scale,
            fc1_smooth_scale=None,
            fc2_smooth_scale=None,
            a16=False,
            per_tensor_quant_scale=None,
            expert_mask=expert_map,
            activation_method=activation_method,
        )
        _write_moe_output(output, result)


class AiterMxfp4Experts(AiterExperts):
    """MXFP4 weights with AITER's default activation policy, or separated
    MXFP4 activations. gfx950-only (not gfx1250)."""

    _overlap_stream: torch.cuda.Stream | None = None

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        assert activation_key != kMxfp4Dynamic, (
            "W4A4 weights are converted by the gpt-oss converter"
        )
        # Initially introduced for DeepSeekV4
        num_experts = w13_weight.shape[0]

        if w13_bias is not None:
            w13_bias = w13_bias.data.to(torch.float32)
        if w2_bias is not None:
            w2_bias = w2_bias.data.to(torch.float32)

        if layer.moe_config.activation == MoEActivation.SITU:
            from aiter.utility.fp4_utils import e8m0_shuffle

            from vllm._aiter_ops import rocm_aiter_ops

            fp4_dtype = torch.float4_e2m1fn_x2
            e8m0_dtype = torch.float8_e8m0fnu
            guinterleave = rocm_aiter_ops.is_fused_moe_situv2_gate_up_interleaved()
            w13 = rocm_aiter_ops.shuffle_weight_a16w4(
                w13_weight.data.view(fp4_dtype), 16, guinterleave
            )
            w2 = rocm_aiter_ops.shuffle_weight_a16w4(
                w2_weight.data.view(fp4_dtype), 16, False
            )
            w13_scale_raw = w13_weight_scale.data.view(e8m0_dtype)
            w2_scale_raw = w2_weight_scale.data.view(e8m0_dtype)
            w13_scale = rocm_aiter_ops.shuffle_scale_a16w4(
                w13_scale_raw.view(-1, w13_scale_raw.shape[-1]),
                num_experts,
                guinterleave,
            )
            w2_scale = e8m0_shuffle(w2_scale_raw.view(-1, w2_scale_raw.shape[-1]))
            w13.is_shuffled = True
            w2.is_shuffled = True
            return (w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)

        if layer.moe_config.activation == MoEActivation.RELU2_NO_MUL:
            from vllm._aiter_ops import rocm_aiter_ops

            fp4_dtype = torch.float4_e2m1fn_x2
            e8m0_dtype = torch.float8_e8m0fnu
            w13 = rocm_aiter_ops.shuffle_weight_a16w4(
                w13_weight.data.view(fp4_dtype), 16, False
            )
            w2 = rocm_aiter_ops.shuffle_weight_a16w4(
                w2_weight.data.view(fp4_dtype), 16, False
            )
            w13_scale_raw = w13_weight_scale.data.view(e8m0_dtype)
            w2_scale_raw = w2_weight_scale.data.view(e8m0_dtype)
            w13_scale = rocm_aiter_ops.shuffle_scale_a16w4(
                w13_scale_raw.reshape(-1, w13_scale_raw.shape[-1]), num_experts, False
            )
            w2_scale = rocm_aiter_ops.shuffle_scale_a16w4(
                w2_scale_raw.reshape(-1, w2_scale_raw.shape[-1]), num_experts, False
            )
            w13.is_shuffled = True
            w2.is_shuffled = True
            return (w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)

        from aiter.ops.shuffle import shuffle_scale as _shuf_s
        from aiter.ops.shuffle import shuffle_weight as _shuf_w

        # DeepSeek V4.1 a4w4 uses ATOM's SEPARATED gate/up layout instead of
        # the default INTERLEAVE shuffle (INTERLEAVE + fp4x2 has no tuned
        # kernel and produces garbage output). Must match GateMode.SEPARATED
        # in rocm_aiter_moe.py.
        is_guinterleave = not layer.moe_config.use_mxfp4_w4a4_dsv4

        w13_weight = torch.nn.Parameter(
            _shuf_w(
                w13_weight.data.view(torch.float4_e2m1fn_x2),
                is_guinterleave=is_guinterleave,
                gate_up=True,
            ),
            requires_grad=False,
        )
        shuffled_w13_scale = _shuf_s(
            w13_weight_scale.reshape(-1, w13_weight_scale.shape[-1]),
            num_experts,
            is_guinterleave,
            True,
        )

        w2_weight = torch.nn.Parameter(
            _shuf_w(
                w2_weight.data.view(torch.float4_e2m1fn_x2),
                is_guinterleave=is_guinterleave,
                gate_up=False,
            ),
            requires_grad=False,
        )
        # use_gu_interleave
        shuffled_w2_scale = _shuf_s(
            w2_weight_scale.reshape(-1, w2_weight_scale.shape[-1]),
            num_experts,
            is_guinterleave,
            False,
        )

        w13_weight.is_shuffled = True
        w2_weight.is_shuffled = True
        # Fresh bytes. A reload keeps the parameter objects and their attributes
        # (`replace_parameter`), including a `gemm2_column_blocks` from before.
        w2_weight.gemm2_column_blocks = shuffled_w2_scale.gemm2_column_blocks = 0

        return (
            w13_weight,
            w2_weight,
            shuffled_w13_scale,
            shuffled_w2_scale,
            w13_bias,
            w2_bias,
        )

    _AITER_QUANT_TYPE = AiterQuantType.BLOCK_1X32

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        from vllm.platforms.rocm import on_gfx950, on_gfx1250

        SUPPORTED_W_A = [
            (kMxfp4Static, None),
            (kMxfp4Static, kMxfp4Dynamic),
        ]
        if (weight_key, activation_key) not in SUPPORTED_W_A:
            return False
        return on_gfx950() and not on_gfx1250()

    @staticmethod
    def _uses_fixed_mxfp8(moe_config: FusedMoEConfig) -> bool:
        """Whether this model defaults to MXFP8 activation."""
        if (
            moe_config.activation in (MoEActivation.SITU, MoEActivation.RELU2_NO_MUL)
            or moe_config.use_mxfp4_w4a4_dsv4
        ):
            return False
        vllm_config = get_current_vllm_config_or_none()
        model_config = vllm_config.model_config if vllm_config is not None else None
        hf_config = getattr(model_config, "hf_config", None)
        # GPT-OSS keeps the token-count heuristic, including with online MXFP4.
        return getattr(hf_config, "model_type", None) != "gpt_oss"

    @staticmethod
    def is_supported_config(
        cls,
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if moe_config.activation == MoEActivation.RELU2_NO_MUL and (
            rocm_aiter_ops.get_aiter_activation_type("relu2") is None
            or moe_config.in_dtype != torch.bfloat16
            or moe_config.has_bias
        ):
            return False, "kernel supports ReLU² only with bf16 activations, no bias"
        supported, reason = super().is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return supported, reason
        executed_key = cls.executed_activation_key(weight_key, activation_key)
        # This class also implements the distinct MXFP4-activation backend.
        if executed_key != kMxfp4Dynamic:
            fixed_mxfp8 = cls._uses_fixed_mxfp8(moe_config)
            if executed_key is None and fixed_mxfp8:
                return False, "interleaved MXFP4 MoE uses MXFP8 for this model"
            if executed_key == kMxfp8Dynamic and not fixed_mxfp8:
                return False, "this model or layout keeps its AITER activation policy"
        return True, None

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return AiterExperts._supports_activation(activation) or (
            activation == MoEActivation.RELU2_NO_MUL
        )

    def _extra_fused_moe_kwargs(self) -> dict:
        return mxfp4_w4a16_extra_kwargs(self.quant_config, self.moe_config)

    def _gemm2_column_blocks_unsupported(
        self, w2: torch.Tensor, w2_scale: torch.Tensor | None, num_blocks: int
    ) -> str | None:
        moe_config = self.moe_config
        parallel_config = moe_config.moe_parallel_config
        if not moe_config.use_mxfp4_w4a4_dsv4 or (
            moe_config.activation == MoEActivation.SITU
        ):
            return "only DeepSeek-V4.1 a4w4 experts are supported"
        if (
            parallel_config.dp_size == 1
            or parallel_config.use_ep
            or moe_config.is_lora_enabled
            or moe_config.is_fused_shared_expert_requested
            or self.quant_config.w2_bias is not None
        ):
            return (
                "needs data parallelism without expert parallelism, LoRA, "
                "fused shared experts or w2 bias"
            )
        if not envs.VLLM_MOE_AG_RS_FP8_COMBINE or envs.VLLM_BATCH_INVARIANT:
            return "needs VLLM_MOE_AG_RS_FP8_COMBINE=1"
        num_experts, hidden = w2.shape[:2]
        if (
            w2_scale is None
            or not (w2.is_contiguous() and w2_scale.is_contiguous())
            or hidden != moe_config.hidden_dim_unpadded
            or hidden % (num_blocks * GROUP_SIZE) != 0
            or w2_scale.dim() != 2
            or w2_scale.shape[0] != num_experts * hidden
            # AITER's shuffle_scale pads the scale rows to a multiple of 256.
            or num_experts * (hidden // num_blocks) % 256 != 0
        ):
            return (
                f"w2 {tuple(w2.shape)} with scale "
                f"{None if w2_scale is None else tuple(w2_scale.shape)} does not "
                f"split into {num_blocks} blocks"
            )
        if not rocm_aiter_ops.fused_moe_supports_stage2_override():
            return "needs an AITER whose _fused_moe_impl takes _stage2_override"
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Rearrange w2 and its scale into column blocks for
        `_gemm2_in_column_blocks` (VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS)
        and mark both with `gemm2_column_blocks`; marked tensors are not
        rearranged again. The layer then computes GEMM2 by column blocks on
        every call."""
        num_blocks = envs.VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS
        w2, w2_scale = layer.w2_weight, self.quant_config.w2_scale
        rearranged = getattr(w2, "gemm2_column_blocks", 0)
        scale_rearranged = getattr(w2_scale, "gemm2_column_blocks", 0)
        assert rearranged == scale_rearranged and rearranged in (0, num_blocks), (
            f"w2 and its scale are already rearranged into {rearranged} and "
            f"{scale_rearranged} column blocks, but "
            f"VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS={num_blocks}."
        )
        if not num_blocks:
            return
        if not rearranged:
            reason = self._gemm2_column_blocks_unsupported(w2, w2_scale, num_blocks)
            if reason is not None:
                # Expected for layers of other models, e.g. a draft model's.
                log_once = (
                    logger.warning_once
                    if self.moe_config.use_mxfp4_w4a4_dsv4
                    else logger.info_once
                )
                log_once(
                    "VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=%d is not used for "
                    "an MoE layer: %s.",
                    num_blocks,
                    reason,
                )
                return
            assert w2_scale is not None
            rearrange_column_blocks_(w2, w2.shape[0], num_blocks)
            rearrange_column_blocks_(w2_scale, w2.shape[0], num_blocks)
            w2.gemm2_column_blocks = w2_scale.gemm2_column_blocks = num_blocks
        self.gemm2_column_blocks = num_blocks
        self._overlap_stream = column_combine_stream(w2.device)
        logger.info_once(
            "AITER MoE computes GEMM2 in %d column blocks and FP8-combines "
            "each block as soon as it is computed.",
            num_blocks,
        )

    def _stage2_override(self, output: torch.Tensor) -> Callable | None:
        if not self.gemm2_column_blocks:
            return None
        return partial(
            _gemm2_in_column_blocks,
            num_blocks=self.gemm2_column_blocks,
            output=output,
            combine=self.column_combine,
            stream=self._overlap_stream,
        )


class AiterMxfp4Mxfp8Experts(AiterMxfp4Experts):
    """Interleaved MXFP4 weights with MXFP8 activations from AITER or MoRI."""

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> QuantKey | None:
        # The oracle still ranks this variant as it did the legacy backend.
        return kMxfp8Dynamic if activation_key is None else activation_key

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (
            activation_key == kMxfp8Dynamic
            and AiterMxfp4Experts._supports_quant_scheme(weight_key, None)
        )

    def _extra_fused_moe_kwargs(self) -> dict:
        return mxfp4_w4a16_extra_kwargs(
            self.quant_config, self.moe_config, use_mxfp8=True
        )


@lru_cache(maxsize=1)
def _a16wi4_honours_activation() -> bool:
    """Whether this AITER build's a16wi4 stage 1 takes the activation, rather
    than always computing SiLU."""
    import inspect

    try:
        from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import flydsl_a16w4_gemm1
    except ImportError:
        return False
    return "act" in inspect.signature(flydsl_a16w4_gemm1).parameters


class AiterInt4Experts(AiterExperts):
    """Symmetric int4 weights with one bf16 scale per 32 input channels and
    unquantized activations, on the gfx942 FlyDSL a16wi4 kernels. Weights are
    in the layout of `int_wna16._process_weights_aiter`."""

    _AITER_QUANT_TYPE = AiterQuantType.BLOCK_1X32
    # The a16wi4 stage 1 ignores doweight_stage1, and stage 2 then scales by
    # an uninitialized weight buffer.
    _SUPPORTS_ROUTER_WEIGHT_ON_INPUT = False

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms.rocm import on_gfx942

        return rocm_aiter_ops.is_fused_moe_enabled() and on_gfx942()

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        if activation == MoEActivation.SITU:
            # The weights are shuffled with gate and up separated.
            return (
                _a16wi4_honours_activation()
                and not rocm_aiter_ops.is_fused_moe_situv2_gate_up_interleaved()
            )
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kInt4Static32, None)
