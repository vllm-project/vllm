# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
from math import prod
from typing import TYPE_CHECKING

import regex as re
import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.config_utils import (
    is_shared_expert_quant_fse_compatible,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.int8_utils import (
    per_token_group_quant_int8,
    per_token_quant_int8,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    quant_dequant_mxfp4,
    xpu_mxfp4_quantize,
)
from vllm.model_executor.layers.quantization.utils.mxfp6_utils import (
    quant_dequant_mxfp6,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
    xpu_mxfp8_quantize,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    nvfp4_per_token_quant_dequant,
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    per_tensor_dequantize,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import (
    nvfp4_block_scale_interleave as block_scale_interleave,
)
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
    from vllm.model_executor.layers.quantization import QuantizationConfig

logger = init_logger(__name__)


# Matches any layer-qualified module path (e.g.
# ``model.layers.5.mlp.shared_expert`` or
# ``model.language_model.model.layers.5.mlp.shared_expert``) so skip reasons
# are reported once per cause instead of once per layer.
_LAYER_MODULE_PATH_RE = re.compile(r"(?:[\w]+\.)*(?:layers|mtp)\.\d+\.[\w.]*")


def _normalize_skip_reason(reason: str) -> str:
    return _LAYER_MODULE_PATH_RE.sub("<shared_expert>", reason)


def resolve_layer_fused_shared_expert(
    quant_config: "QuantizationConfig | None",
    prefix: str,
    shared_expert_name: str = "shared_experts",
    moe_backend: str | None = None,
    disable_under_ep: bool = False,
) -> bool:
    """Resolve whether AITER fused shared-expert execution is enabled.

    Args:
        quant_config: Model quantization configuration.
        prefix: MoE module prefix.
        shared_expert_name: Shared-expert module name under `prefix`.
        moe_backend: MoE backend that runs the fused shared expert.
        disable_under_ep: Whether this model family does not support FSE under
            expert parallelism. Kept as an explicit call-site policy instead of
            branching on model type here.

    Returns:
        Whether AITER fused shared experts are enabled.

    Raises:
        ValueError: If requested shared-expert fusion is quantization-incompatible.

    """
    # NOTE: is_fusion_moe_shared_experts_enabled is decorated with @if_aiter_supported
    # that returns None if AITER is not available.
    fse_requested = bool(rocm_aiter_ops.is_fusion_moe_shared_experts_enabled())

    # TODO: should it be disabled for all models?
    skip_reason: str | None = None
    if fse_requested and disable_under_ep:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        parallel_config = (
            vllm_config.parallel_config if vllm_config is not None else None
        )
        if parallel_config is not None and parallel_config.enable_expert_parallel:
            fse_requested = False
            skip_reason = "expert parallelism is enabled"

    if fse_requested:
        fse_compatible, fse_reason = is_shared_expert_quant_fse_compatible(
            quant_config,
            f"{prefix}.experts",
            f"{prefix}.{shared_expert_name}",
            moe_backend=moe_backend,
        )
        if not fse_compatible:
            skip_reason = fse_reason or "unknown reason"
    else:
        fse_compatible = True
    is_fused_shared_expert_enabled = fse_requested and fse_compatible

    # In online shared_expert quantization is used, register it to
    # `online_quantization_config.quantized_layers` ahead of weight loading.
    if is_fused_shared_expert_enabled and quant_config is not None:
        online_quantization_config = quant_config.online_quantization_config
        if online_quantization_config is not None:
            from vllm.model_executor.layers.linear import (
                LinearBase,
                UnquantizedLinearMethod,
            )

            for projection_name in ("gate_up_proj", "down_proj"):
                projection_prefix = f"{prefix}.{shared_expert_name}.{projection_name}"
                quant_method_metadata = (
                    online_quantization_config.resolve_quant_method_cls(
                        LinearBase, projection_prefix
                    )
                )

                if quant_method_metadata is None:
                    continue

                source, quant_key_str, target_pattern, _, quant_method_cls = (
                    quant_method_metadata
                )

                if quant_method_cls in (None, UnquantizedLinearMethod):
                    continue

                online_quantization_config.quantized_layers[projection_prefix] = (
                    source.value,
                    quant_key_str,
                    target_pattern,
                )
    if skip_reason is not None:
        # Keep the full per-layer reason at debug level; the warning below is
        # deduplicated by cause so a long model logs it once.
        logger.debug("Skipping shared-expert fusion at %s: %s", prefix, skip_reason)
        logger.warning_once(
            "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS is enabled but "
            "cannot be enabled - skipping shared-expert fusion: %s.",
            _normalize_skip_reason(skip_reason),
        )
    return is_fused_shared_expert_enabled


@triton.jit
def _count_expert_num_tokens(
    topk_ids_ptr,
    expert_num_tokens_ptr,
    num_experts,
    topk_numel,
    expert_map,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    curr_expert = tl.program_id(0)

    offsets = tl.arange(0, BLOCK_SIZE)
    topk_ids_ptrs = topk_ids_ptr + offsets

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for x in range(tl.cdiv(topk_numel, BLOCK_SIZE)):
        mask = offsets < (topk_numel - x * BLOCK_SIZE)
        expert_ids = tl.load(topk_ids_ptrs, mask=mask, other=-1)
        if HAS_EXPERT_MAP:
            expert_map_ptrs = expert_map + expert_ids
            expert_map_mask = expert_ids >= 0
            expert_ids = tl.load(expert_map_ptrs, mask=expert_map_mask, other=-1)

        has_curr_expert = tl.where(expert_ids == curr_expert, 1, 0)
        acc = acc + has_curr_expert
        topk_ids_ptrs += BLOCK_SIZE

    if curr_expert < num_experts:
        tl.store(expert_num_tokens_ptr + curr_expert, tl.sum(acc))


_COUNT_HIST_MIN_NUMEL = 8192


@triton.jit
def _count_expert_num_tokens_hist(
    topk_ids_ptr,
    expert_num_tokens_ptr,
    num_experts,
    topk_numel,
    expert_map,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < topk_numel
    expert_ids = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1).to(tl.int32)
    if HAS_EXPERT_MAP:
        expert_ids = tl.load(
            expert_map + expert_ids, mask=expert_ids >= 0, other=-1
        ).to(tl.int32)

    valid = (expert_ids >= 0) & (expert_ids < num_experts)
    expert_ids = tl.where(valid, expert_ids, NUM_BINS - 1)
    counts = tl.histogram(expert_ids, NUM_BINS)
    bins = tl.arange(0, NUM_BINS)
    tl.atomic_add(
        expert_num_tokens_ptr + bins,
        counts.to(tl.int32),
        mask=(bins < num_experts) & (counts > 0),
        sem="relaxed",
    )


def count_expert_num_tokens(
    topk_ids: torch.Tensor, num_local_experts: int, expert_map: torch.Tensor | None
) -> torch.Tensor:
    """Count the number to tokens assigned to each expert.

    Args:
        topk_ids (torch.Tensor): Tensor mapping each token to its list of experts.
        num_local_experts (int): Number of experts in this rank.
        expert_map (Optional[torch.Tensor]):  A tensor mapping expert indices
            from the global expert space to the local expert space of the expert
            parallel shard.

    Returns:
    A tensor of size num_local_experts, where tensor[i] holds the number
    of tokens assigned to the ith expert.

    """
    assert topk_ids.dtype.is_signed, "The kernel uses -1 to represent invalid topk_ids"
    topk_numel = topk_ids.numel()
    if topk_numel >= _COUNT_HIST_MIN_NUMEL:
        expert_num_tokens = torch.zeros(
            (num_local_experts,), device=topk_ids.device, dtype=torch.int32
        )
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(topk_numel, BLOCK_SIZE),)
        _count_expert_num_tokens_hist[grid](
            topk_ids,
            expert_num_tokens,
            num_local_experts,
            topk_numel,
            expert_map,
            HAS_EXPERT_MAP=expert_map is not None,
            BLOCK_SIZE=BLOCK_SIZE,
            NUM_BINS=triton.next_power_of_2(num_local_experts + 1),
            num_warps=8,
        )
        return expert_num_tokens

    expert_num_tokens = torch.empty(
        (num_local_experts), device=topk_ids.device, dtype=torch.int32
    )

    grid = num_local_experts
    BLOCK_SIZE = min(topk_numel, 1024)
    BLOCK_SIZE = triton.next_power_of_2(BLOCK_SIZE)

    _count_expert_num_tokens[(grid,)](
        topk_ids,
        expert_num_tokens,
        num_local_experts,
        topk_numel,
        expert_map,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return expert_num_tokens


@triton.jit
def _remap_topk_to_local_kernel(
    topk_ids_ptr,  # [n] global expert IDs (-1 = invalid)
    expert_map_ptr,  # [num_experts] global->local (-1 for non-local)
    out_ptr,  # [n] local expert IDs (-1 for invalid/non-local)
    n_elements,
    BLOCK: tl.constexpr,
    OUT_INT32: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    tid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    # Gather expert_map[tid] for valid (tid >= 0); clamp the index so invalid
    # rows don't read OOB, then select -1 for them. Matches
    # torch.where(tid >= 0, expert_map[clamp(tid, 0)], -1) -- preserving -1 (a
    # plain expert_map[-1] would wrap to a valid local id and misroute).
    valid = tid >= 0
    idx = tl.where(valid, tid, 0)
    local = tl.load(expert_map_ptr + idx, mask=mask, other=-1)
    if OUT_INT32:
        out = tl.where(valid, local, -1)
    else:
        out = tl.where(valid, local.to(tl.int64), -1)
    tl.store(out_ptr + offs, out, mask=mask)


def remap_topk_to_local(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Map global expert ids to local ids; non-local or invalid routes become -1.

    Replaces `torch.where(topk_ids >= 0, expert_map[topk_ids.clamp(min=0)], -1)`
    with one kernel. Returns a NEW tensor -- the caller keeps the original
    `topk_ids` as `global_topk_ids`, so this must not write in place.

    Args:
        topk_ids: Global expert ids; -1 marks invalid slots. Must be contiguous;
            the Triton kernel indexes by flat `numel()` offsets.
        expert_map: Global-to-local mapping; -1 marks non-local experts.
        out_dtype: Output dtype, `torch.int32` or `torch.int64`.

    Returns:
        Remapped local expert ids with the same shape as `topk_ids`.

    """
    if out_dtype not in (torch.int32, torch.int64):
        raise ValueError(f"out_dtype must be int32 or int64, got {out_dtype}")
    assert topk_ids.is_contiguous()
    out = torch.empty(topk_ids.shape, dtype=out_dtype, device=topk_ids.device)
    n = topk_ids.numel()
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _remap_topk_to_local_kernel[grid](
        topk_ids,
        expert_map,
        out,
        n,
        BLOCK=BLOCK,
        OUT_INT32=out_dtype == torch.int32,
    )
    return out


def _resize_cache(x: torch.Tensor, v: tuple[int, ...]) -> torch.Tensor:
    """Shrink the given tensor and apply the given view to it.  This is
    used to resize the intermediate fused_moe caches.
    """
    assert prod(v) <= x.numel(), (
        f"{v} ({prod(v)}) <= {x.shape} ({x.numel()})"
    )  # CUDAGRAPH unfriendly?
    return x.flatten()[: prod(v)].view(*v)


def _nvfp4_quantize(
    A: torch.Tensor,
    A_scale: torch.Tensor | None,
    is_sf_swizzled_layout: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return ops.scaled_fp4_quant(A, A_scale, is_sf_swizzled_layout=is_sf_swizzled_layout)


def _fp8_quantize(
    A: torch.Tensor,
    A_scale: torch.Tensor | None,
    per_act_token: bool,
    block_shape: list[int] | None = None,
    is_scale_transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform fp8 quantization on the inputs.  If a block_shape
    is provided, the output will be blocked.
    """
    if block_shape is None:
        # TODO(luka): use QuantFP8 custom op
        #  https://github.com/vllm-project/vllm/issues/20711
        A, A_scale = ops.scaled_fp8_quant(
            A, A_scale, use_per_token_if_dynamic=per_act_token
        )
    else:
        assert not per_act_token
        assert len(block_shape) == 2
        _, block_k = block_shape[0], block_shape[1]
        A, A_scale = per_token_group_quant_fp8(
            A, block_k, column_major_scales=is_scale_transposed
        )
        assert cdiv(A.size(-1), block_k) == A_scale.size(-1)

    return A, A_scale


def _int8_quantize(
    A: torch.Tensor,
    A_scale: torch.Tensor | None,
    per_act_token: bool,
    block_shape: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform int8 quantization on the inputs.  If a block_shape
    is provided, the output will be blocked.
    """
    # If weights are per-channel (per_channel_quant=True), then
    # activations apply per-token quantization. Otherwise, assume
    # activation tensor-wise fp8/int8 quantization, dynamic or static
    if block_shape is None:
        if per_act_token:
            A, A_scale = per_token_quant_int8(A)
        elif A_scale is not None:
            # Static per-tensor: use the optimized CUDA kernel
            A, A_scale, _ = ops.scaled_int8_quant(A, scale=A_scale)
        elif A_scale is None:
            # Dynamic per-tensor: compute scale then quantize via kernel
            A_scale = torch.clamp(A.abs().max() / 127.0, min=1e-10)
            A, A_scale, _ = ops.scaled_int8_quant(A, scale=A_scale)
    else:
        assert not per_act_token
        assert len(block_shape) == 2
        _, block_k = block_shape[0], block_shape[1]
        A, A_scale = per_token_group_quant_int8(A, block_k)
        assert cdiv(A.size(-1), block_k) == A_scale.size(-1)

    return A, A_scale


def _mxfp4_quantize(
    A: torch.Tensor,
    A_scale: torch.Tensor | None,
    per_act_token_quant: bool,
    block_shape: list[int] | None = None,
) -> tuple[torch.Tensor, None]:
    if current_platform.is_xpu():
        return xpu_mxfp4_quantize(A)
    assert block_shape is None
    # TODO: native mxfp4 is currently not integrated in vllm,
    # so simulating even on devices supporting this data type natively.
    # Once integrated, `current_platform.supports_mx()` should be used to
    # control quantize+dequantize, or simply quantize here down to mxfp4.
    A = quant_dequant_mxfp4(A)

    return A, None


def _fp8_quantize_dequantize(
    A: torch.Tensor,
    A_scale: torch.Tensor,
):
    qA, qA_scale = ops.scaled_fp8_quant(A, A_scale, use_per_token_if_dynamic=False)
    A = per_tensor_dequantize(qA, qA_scale).to(A.dtype)

    return A, None


def _mxfp8_e4m3_quantize(
    A: torch.Tensor,
    A_scale: torch.Tensor | None,
    per_act_token_quant: bool,
    block_shape: list[int] | None = None,
    is_sf_swizzled_layout: bool = False,
    mx_alignment: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if current_platform.is_xpu():
        return xpu_mxfp8_quantize(A)
    assert A_scale is None
    assert not per_act_token_quant
    assert block_shape is None or block_shape == [1, 32]
    return mxfp8_e4m3_quantize(A, is_sf_swizzled_layout, mx_alignment)


def _mxfp6_e3m2_quantize(
    A: torch.Tensor,
    A_scale: torch.Tensor | None,
    per_act_token_quant: bool,
    block_shape: list[int] | None = None,
) -> tuple[torch.Tensor, None]:
    assert block_shape is None

    # TODO: native mxfp6 is currently not integrated in vllm,
    # so simulating even on devices supporting this data type natively.
    # Eventually, there should be a check based on
    # `current_platform.supports_mx()` here.
    A = quant_dequant_mxfp6(A, quant_dtype="fp6_e3m2")

    return A, None


def _mxfp6_e2m3_quantize(
    A: torch.Tensor,
    A_scale: torch.Tensor | None,
    per_act_token_quant: bool,
    block_shape: list[int] | None = None,
) -> tuple[torch.Tensor, None]:
    assert block_shape is None

    # TODO: native mxfp6 is currently not integrated in vllm,
    # so simulating even on devices supporting this data type natively.
    # Eventually, there should be a check based on
    # `current_platform.supports_mx()` here.
    A = quant_dequant_mxfp6(A, quant_dtype="fp6_e2m3")

    return A, None


@triton.jit
def _masked_amax_scale_kernel(
    x_ptr,
    valid_ptr,
    bound_ptr,
    out_ptr,
    num_rows,
    num_cols,
    stride_row,
    stride_col,
    rows_per_expert,
    scale_max,
    eps,
    HAS_MASK: tl.constexpr,
    HAS_EXPERT_BOUND: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rows_valid = rows < num_rows
    if HAS_MASK:
        rows_valid = rows_valid & tl.load(
            valid_ptr + rows, mask=rows_valid, other=0
        ).to(tl.int1)
    elif HAS_EXPERT_BOUND:
        # Batched dispatch buffers are [expert, max_tokens, K]; only the
        # leading `expert_num_tokens[e]` rows of each expert hold tokens.
        expert = rows // rows_per_expert
        bound = tl.load(bound_ptr + expert, mask=rows_valid, other=0)
        rows_valid = rows_valid & ((rows % rows_per_expert) < bound)
    else:
        # Padding always trails the valid rows, so a device-side row count is
        # enough and saves materializing a mask.
        rows_valid = rows_valid & (rows < tl.load(bound_ptr))
    amax = 0.0
    for col_start in range(0, num_cols, BLOCK_K):
        cols = col_start + tl.arange(0, BLOCK_K)
        mask = rows_valid[:, None] & (cols[None, :] < num_cols)
        vals = tl.load(
            x_ptr + rows[:, None] * stride_row + cols[None, :] * stride_col,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.max(tl.abs(vals), axis=1), axis=0))
    tl.atomic_max(out_ptr, tl.maximum(amax / scale_max, eps))


def masked_amax_scale(
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    *,
    row_valid: torch.Tensor | None = None,
    num_valid: torch.Tensor | None = None,
    expert_num_tokens: torch.Tensor | None = None,
    rows_per_expert: int | None = None,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Per-tensor activation quant scale that skips rows without a route.

    `PaddedStandard` buffers carry rows that hold no route (`topk_ids == -1`)
    and whose contents are uninitialized, so a tensor-wide absmax would be
    poisoned by them. Batched dispatch buffers have the same problem per
    expert: rows past `expert_num_tokens[e]` hold stale tokens. Those rows
    are dropped from the reduction instead; their quantized values are never
    consumed by an expert GEMM.

    Exactly one of `row_valid`, `num_valid` and `expert_num_tokens`
    selects the valid rows.

    Args:
        x: 2D activations to reduce.
        quant_dtype: Target quantization dtype (`torch.int8` or a float8).
        row_valid: Boolean flags, one per row of `x`. Use when the valid rows
            are not a prefix.
        num_valid: 1-element device tensor holding the number of leading valid
            rows. Cheaper than `row_valid` when padding trails the rows.
        expert_num_tokens: Device tensor of received token counts, one per
            expert, for a buffer laid out as `[expert, rows_per_expert, K]`.
        rows_per_expert: Row stride between experts, i.e. the worst-case
            per-expert capacity of the buffer.
        eps: Lower bound on the returned scale, matching the dynamic kernels.

    """
    assert x.dim() == 2, f"expected 2D activations, got {x.shape}"
    assert sum(m is not None for m in (row_valid, num_valid, expert_num_tokens)) == 1, (
        "pass exactly one of row_valid / num_valid / expert_num_tokens"
    )
    assert (expert_num_tokens is None) == (rows_per_expert is None), (
        "rows_per_expert is only valid together with expert_num_tokens"
    )
    out = torch.zeros((1,), dtype=torch.float32, device=x.device)
    if row_valid is not None:
        assert row_valid.shape == (x.size(0),), (
            f"expected {x.size(0)} row flags, got {tuple(row_valid.shape)}"
        )
        row_valid = row_valid.contiguous()
        bound = out
    elif num_valid is not None:
        assert num_valid.numel() == 1, f"expected 1 row count, got {num_valid}"
        bound = num_valid
    else:
        assert expert_num_tokens is not None and rows_per_expert is not None
        assert rows_per_expert > 0, "expected a positive rows_per_expert"
        assert x.size(0) % rows_per_expert == 0, (
            f"{x.size(0)} rows is not a multiple of {rows_per_expert}"
        )
        assert expert_num_tokens.numel() == x.size(0) // rows_per_expert, (
            f"expected {x.size(0) // rows_per_expert} expert counts, "
            f"got {expert_num_tokens.numel()}"
        )
        bound = expert_num_tokens
    scale_max = (
        127.0 if quant_dtype == torch.int8 else float(torch.finfo(quant_dtype).max)
    )
    block_m, block_k = 32, 128
    _masked_amax_scale_kernel[(triton.cdiv(x.size(0), block_m),)](
        x,
        # The pointers of the inactive constexpr branches are never
        # dereferenced, so `out` doubles as a dummy.
        out if row_valid is None else row_valid,
        bound,
        out,
        x.size(0),
        x.size(1),
        x.stride(0),
        x.stride(1),
        rows_per_expert or 0,
        scale_max,
        eps,
        HAS_MASK=row_valid is not None,
        HAS_EXPERT_BOUND=expert_num_tokens is not None,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
    )
    return out


def moe_kernel_quantize_input(
    A: torch.Tensor,
    A_scale: torch.Tensor | None,
    quant_dtype: None | torch.dtype | str,
    per_act_token_quant: bool,
    block_shape: list[int] | None = None,
    is_scale_swizzled: bool = True,
    is_scale_transposed: bool = False,
    quantization_emulation: bool = False,
    mx_alignment: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if quant_dtype == current_platform.fp8_dtype():
        if quantization_emulation:
            return _fp8_quantize_dequantize(A, A_scale)
        else:
            return _fp8_quantize(
                A, A_scale, per_act_token_quant, block_shape, is_scale_transposed
            )
    elif quant_dtype == torch.int8:
        if quantization_emulation:
            raise NotImplementedError(
                "moe_kernel_quantize_input does not support quant_dtype=torch.int8"
                " MOE quantization emulation. Please open an issue."
            )
        return _int8_quantize(A, A_scale, per_act_token_quant, block_shape)
    elif quant_dtype == "nvfp4":
        if not quantization_emulation:
            return _nvfp4_quantize(A, A_scale, is_sf_swizzled_layout=is_scale_swizzled)
        if per_act_token_quant:
            # Derive a fresh global scale for each row instead of using A_scale.
            return nvfp4_per_token_quant_dequant(A), None
        assert A_scale is not None
        return ref_nvfp4_quant_dequant(A, A_scale, block_size=16), None
    elif quant_dtype == "mxfp4":
        if not current_platform.is_xpu() and not quantization_emulation:
            raise NotImplementedError(
                "moe_kernel_quantize_input should not be used for native"
                " quant_dtype='mxfp4' MOE. Please open an issue."
            )
        return _mxfp4_quantize(A, A_scale, per_act_token_quant, block_shape)
    elif quant_dtype == "mxfp8":
        # TODO: `quant_dtype == "mxfp8"` is ambiguous,
        # should be fp8_e4m3. OCP MX also defines `fp8_e5m2`.
        if not current_platform.is_xpu() and quantization_emulation:
            raise NotImplementedError(
                "moe_kernel_quantize_input does not support quant_dtype='mxfp8' MOE "
                "quantization emulation. Please open an issue."
            )
        # Non-swizzled (M, K/32) uint8 UE8M0 scales; deepgemm_moe_permute packs
        # them for DeepGEMM, TRTLLM takes them as-is.
        return _mxfp8_e4m3_quantize(
            A,
            A_scale,
            per_act_token_quant,
            block_shape,
            is_sf_swizzled_layout=is_scale_swizzled,
            mx_alignment=mx_alignment,
        )
    elif quant_dtype == "mxfp6_e3m2":
        if not quantization_emulation:
            raise NotImplementedError(
                "moe_kernel_quantize_input should not be used for native "
                " quant_dtype='mxfp6_e3m2'MOE. Please open an issue."
            )

        return _mxfp6_e3m2_quantize(A, A_scale, per_act_token_quant, block_shape)
    elif quant_dtype == "mxfp6_e2m3":
        if not quantization_emulation:
            raise NotImplementedError(
                "moe_kernel_quantize_input should not be used for native"
                " quant_dtype='mxfp6_e2m3' MOE. Please open an issue."
            )

        return _mxfp6_e2m3_quantize(A, A_scale, per_act_token_quant, block_shape)
    else:
        return A, A_scale


# Quant dtypes whose activation scales use the swizzled 128x4 layout when the
# kernel declares is_scale_swizzled=True. Must cover every quant_dtype branch in
# moe_kernel_quantize_input that honors is_scale_swizzled.
_SWIZZLED_SCALE_DTYPES = ("nvfp4", "mxfp8")


def restore_dispatched_scale_layout(
    a1q_scale: torch.Tensor | None,
    quant_dtype: None | torch.dtype | str,
    is_scale_swizzled: bool,
) -> torch.Tensor | None:
    """Swizzle activation scales after an a2a dispatch, if the kernel
    expects it.

    Dispatch paths quantize with is_scale_swizzled=False, since the swizzled
    layout is padded and would not line up row-for-row with the hidden states
    in the a2a. For kernels that expect swizzled scales, convert the
    dispatched row-major scales to the swizzled 128x4 layout here; otherwise
    return the scales unchanged.
    """
    if (
        a1q_scale is None
        or not is_scale_swizzled
        or quant_dtype not in _SWIZZLED_SCALE_DTYPES
    ):
        return a1q_scale
    if a1q_scale.element_size() == 1:
        a1q_scale = a1q_scale.view(torch.uint8)
    # despite its name, this is flashinfer's generic block_scale_interleave
    # and handles mxfp8 scale vectors as well
    return block_scale_interleave(a1q_scale)


def normalize_scales_shape(scales: torch.Tensor | None) -> torch.Tensor | None:
    if scales is not None:
        if scales.numel() == 1:
            scales = scales.view(1, 1)
        else:
            scales = scales.view(-1, scales.size(-1))
    return scales


def normalize_batched_scales_shape(
    scales: torch.Tensor | None,
    num_experts: int,
) -> torch.Tensor | None:
    if scales is not None and scales.ndim < 3:
        if scales.numel() == 1:
            scales = scales.view(1)
            scales = torch.repeat_interleave(scales, num_experts, dim=0).view(
                num_experts, 1, 1
            )
        else:
            scales = scales.view(num_experts, -1, scales.size(-1))

    return scales


def fi_moe_largest_bucket(moe_config: "FusedMoEConfig") -> int:
    """Estimate FlashInfer's MoE autotuning maximum token count.

    All DP ranks may contribute `max_num_tokens` to one invocation.
    Keep FlashInfer's default moe `tune_max_num_tokens=8192`
    floor to avoid over-underestimation.
    DeepEP, SP, or PCP may make this underestimate, however overestimation
    may be dangerous, increasing tuning- cost and memory use.

    NOTE: The DP factor applies even when EP is disabled:
    > Without `--enable-expert-parallel`, MoE layers would use tensor parallelism.

    For a detailed explanation, see: `docs/serving/data_parallel_deployment.md`
    """
    dp_size = moe_config.elastic_ep_max_dp_size or moe_config.dp_size
    return max(moe_config.max_num_tokens * dp_size, 8192)


@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def _swiglu_limit_torch(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    swiglu_limit: float = 0.0,
) -> None:
    d = input.shape[1] // 2
    gate = input[:, :d]
    up = input[:, d:]

    if swiglu_limit > 0:
        gate = torch.clamp(gate, max=swiglu_limit)
        up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)

    output.copy_(F.silu(gate) * up)


@triton.jit
def _swiglu_limit_pad_aware_kernel(
    input_ptr,  # [num_tokens, 2 * hidden_size]
    output_ptr,  # [num_tokens, hidden_size]
    topk_ids_ptr,  # [num_tokens, num_topk]
    expert_map_ptr,  # global -> local expert id, or -1 if non-local
    hidden_size,
    input_row_stride,
    num_tokens,
    swiglu_limit,
    HAS_LIMIT: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Persistent over rows: each CTA owns one column tile and processes a
    # strided set of token assignments.
    pid = tl.program_id(0)
    row_stride = tl.num_programs(0)
    column_tile = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = column_tile < hidden_size

    for row in tl.range(pid, num_tokens, row_stride):
        expert_id = tl.load(topk_ids_ptr + row)
        should_compute = expert_id != -1
        if HAS_EXPERT_MAP:
            local_expert_id = tl.load(
                expert_map_ptr + expert_id,
                mask=expert_id >= 0,
                other=-1,
            )
            should_compute = should_compute & (local_expert_id != -1)

        if should_compute:
            gate_offsets = row.to(tl.int64) * input_row_stride + column_tile
            up_offsets = gate_offsets + hidden_size

            gate = tl.load(input_ptr + gate_offsets, mask=mask, other=0.0).to(
                tl.float32
            )

            up = tl.load(input_ptr + up_offsets, mask=mask, other=0.0).to(tl.float32)

            if HAS_LIMIT:
                gate = tl.minimum(gate, swiglu_limit)
                up = tl.maximum(up, -swiglu_limit)
                up = tl.minimum(up, swiglu_limit)

            silu_gate = gate / (1.0 + tl.exp(-gate))
            result = silu_gate * up
            tl.store(
                output_ptr + row.to(tl.int64) * hidden_size + column_tile,
                result.to(output_ptr.dtype.element_ty),
                mask=mask,
            )


def _swiglu_limit_pad_aware(
    output: torch.Tensor,
    input: torch.Tensor,
    topk_ids: torch.Tensor,
    swiglu_limit: float,
    expert_map: torch.Tensor | None = None,
) -> None:
    num_tokens, gate_up_size = input.shape
    hidden_size = gate_up_size // 2
    if num_tokens == 0:
        return

    BLOCK_SIZE = 1024
    grid = (min(num_tokens, 256), triton.cdiv(hidden_size, BLOCK_SIZE))
    _swiglu_limit_pad_aware_kernel[grid](
        input,
        output,
        topk_ids,
        expert_map,
        hidden_size,
        gate_up_size,
        num_tokens,
        swiglu_limit,
        HAS_LIMIT=swiglu_limit > 0,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )


def swiglu_limit_func(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    swiglu_limit: float = 0.0,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> None:
    # The pad-aware Triton kernel skips unrouted token slots (topk_ids == -1)
    # and, when expert_map is given, slots routed to non-local experts, so it
    # requires topk_ids. Fall back to the torch implementation otherwise.
    if topk_ids is not None:
        _swiglu_limit_pad_aware(output, input, topk_ids, swiglu_limit, expert_map)
    elif current_platform.is_cuda():
        torch.ops._C.silu_and_mul_with_clamp(output, input, swiglu_limit, 1.0, 0.0)
    else:
        _swiglu_limit_torch(output, input, swiglu_limit)


@functools.lru_cache
def enable_swap_ab(BLOCK_SIZE_M: int, BLOCK_SIZE_N: int) -> bool:
    return (
        current_platform.is_device_capability(90)
        and BLOCK_SIZE_M < 64
        and BLOCK_SIZE_N >= 64
    )


def moe_use_td_hw_supported() -> bool:
    """Whether the current device can run the TD (gather) path of
    `fused_moe_kernel` (ignores the `VLLM_TRITON_USE_TD` override).

    The A-load uses `tensor_descriptor.gather`, which lowers to the PTX
    `tile::gather4` instruction. That instruction is part of the
    `tcgen05`/Tensor Memory (TMEM) family introduced with Blackwell and has
    no Hopper (sm90) equivalent -- ptxas rejects it there ("Feature
    '.tile::gather4 ...' requires .target sm_100 or higher"). Unlike
    `scatter4`, `gather4` is supported across the whole sm100+ range
    including consumer Blackwell (sm120/sm121): see triton-lang/triton#8498,
    which enables `gather4` on sm120/sm121 while leaving `scatter4`
    unsupported there. So this gates on a blanket `has_device_capability(100)`
    rather than the sm100 *family* check used for the scatter store path.
    """
    if current_platform.is_xpu():
        return True
    if current_platform.is_cuda():
        return current_platform.has_device_capability(100)
    return False


def resolve_moe_use_td() -> bool:
    """Tri-state resolver for `VLLM_TRITON_USE_TD`.

    Unset auto-selects the TD path on XPU only, mirroring the attention
    dispatcher in `triton_attn.py`. `1`/`0` force it on/off regardless
    of hardware; forcing `1` where it cannot compile (see
    `moe_use_td_hw_supported`) fails at ptxas. Blackwell CUDA (sm100+) can
    compile it but is opt-in only, pending validation. The WNA16 launcher
    (`invoke_fused_moe_wna16_triton_kernel`) additionally requires
    `moe_use_td_hw_supported()` and falls back to the pointer path for
    shapes and configs its TD path does not cover.
    """
    override = envs.VLLM_TRITON_USE_TD
    if override is None:
        return current_platform.is_xpu()
    return override


_warned_moe_use_td_ineffective = False


def warn_if_moe_use_td_ineffective(
    active_backend: str, is_quantized: bool = False
) -> None:
    """One-shot warning when `VLLM_TRITON_USE_TD` is set but ignored.

    Fires when the user set the env explicitly and either (a) the active
    MoE backend is not the fused Triton kernel, or (b) `fused_moe_kernel`
    is launched with quantized weights, for which it ignores the flag.
    Grouped `int4_w4a16` weights use `fused_moe_kernel_gptq_awq` instead,
    which has its own TD path and does not call this.
    """
    global _warned_moe_use_td_ineffective
    if _warned_moe_use_td_ineffective:
        return
    if envs.VLLM_TRITON_USE_TD is None:
        return
    is_triton = active_backend.upper() == "TRITON"
    if is_triton and not is_quantized:
        return
    if not is_triton:
        reason = (
            f"the active MoE backend is {active_backend!r}; pass "
            "`--moe-backend triton` to enable the tensor-descriptor path"
        )
    else:
        reason = "fused_moe_kernel ignores it for quantized weights"
    logger.warning(
        "VLLM_TRITON_USE_TD is set to %s but %s.",
        envs.VLLM_TRITON_USE_TD,
        reason,
    )
    _warned_moe_use_td_ineffective = True
