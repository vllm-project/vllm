# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Micro-block packed MXFP4 W4A16 MoE Triton kernels for ROCm gfx942 (CDNA3).

vLLM's default MXFP4 Triton layout stores weights as column-major `[E, K/2, N]`
with packed-K contiguous (stride 1) and N columns `K/2` bytes apart. During
memory-bound decode (`block_m == 16`), each CTA reads `(BLOCK_K/2, BLOCK_N)` as
`BLOCK_N` short strided runs, underutilizing HBM bandwidth on MI300X/MI325X.

This module repacks eligible gfx942 weights at load time (pure byte permutation,
no requantization) into CTA-tile micro-blocks:

    W: [E, N / PACK_N, (K/2) / PACK_KP, PACK_N, PACK_KP]   (PACK_N=128, PACK_KP=16)

so each 32-K decode step loads a single contiguous 2 KB tile directly into the
MFMA operand layout, folding the per-32-K E8M0 scale into the FP32 accumulator
(`SCALE_ACC`) instead of paying a shared-memory scale-layout conversion inside
the K loop. For large-K GEMM1 (`K > 1024`), scales are paired across the two
unrolled K steps per iteration (`[E, N / PACK_N, split_k * pairs, PACK_N, 2]`),
while a contiguous dense copy of the GEMM1 scales is retained for prefill
(`block_m != 16`), which keeps stock prefill arithmetic with packed weight
addressing.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEQuantConfig,
    )

pid_grid: Any
_swiglu: Any
try:
    from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid
    from aiter.ops.triton._triton_kernels.moe.activations import _swiglu
except ImportError:
    pid_grid = None
    _swiglu = None

logger = init_logger(__name__)

PACK_N = 128
PACK_KP = 16
DECODE_SPLIT_K_LARGE_K = 2


def is_packed_mxfp4_weight(w: torch.Tensor) -> bool:
    """Return True if `w` is a contiguous 5-D micro-block packed weight."""
    return (
        w.dim() == 5
        and w.dtype == torch.uint8
        and w.stride(4) == 1
        and w.stride(3) == w.shape[4]
        and w.stride(2) == w.shape[3] * w.shape[4]
        and w.stride(1) == w.shape[2] * w.stride(2)
        and w.stride(0) == w.shape[1] * w.stride(1)
    )


def pack_fp4_microblocks(
    w: torch.Tensor,
    pack_n: int = PACK_N,
    pack_kp: int = PACK_KP,
) -> torch.Tensor:
    """Repack column-major `[E, K/2, N]` uint8 FP4 weights into contiguous
    `[E, N // pack_n, (K/2) // pack_kp, pack_n, pack_kp]` micro-blocks.

    FP4 nibbles are byte-permuted only and never requantized.
    """
    e, kp, n = w.shape
    if not (
        w.dtype == torch.uint8
        and w.stride(1) == 1
        and w.stride(2) == kp
        and w.stride(0) == kp * n
    ):
        raise ValueError(
            "pack_fp4_microblocks expects column-major uint8 [E, K/2, N], "
            f"got shape={tuple(w.shape)}, stride={tuple(w.stride())}, dtype={w.dtype}"
        )
    if kp % pack_kp != 0 or n % pack_n != 0:
        raise ValueError(
            f"Weight shape {(e, kp, n)} not divisible by "
            f"(pack_kp={pack_kp}, pack_n={pack_n})"
        )
    ks, ns = kp // pack_kp, n // pack_n
    x = w.permute(0, 2, 1).contiguous().view(e, ns, pack_n, ks, pack_kp)
    return x.permute(0, 1, 3, 2, 4).contiguous()


def pack_scales_pairs(
    scales: torch.Tensor,
    split_k: int = DECODE_SPLIT_K_LARGE_K,
    pack_n: int = PACK_N,
) -> torch.Tensor:
    """Repack dense `[E, K/32, N_real]` E8M0 scales into paired unroll-2 layout
    `[E, N_real // pack_n, split_k * pairs, pack_n, 2]`.

    Axis order is
    `(expert, n_block, pid_k * pairs + pair_idx, n_in_block, step_in_pair)`
    where step `j` in `{0, 1}` of pair `p` for slice `pk` holds original K-scale
    block `pk + split_k * (2 * p + j)`.
    """
    e, ks, n = scales.shape
    if scales.dtype != torch.uint8:
        raise ValueError(f"pack_scales_pairs expects uint8, got {scales.dtype}")
    if n % pack_n != 0 or ks % (2 * split_k) != 0:
        raise ValueError(
            f"Scale shape {(e, ks, n)} incompatible with "
            f"pack_n={pack_n}, split_k={split_k}"
        )
    ns = n // pack_n
    pairs = ks // (2 * split_k)
    return (
        scales.contiguous()
        .view(e, pairs, 2, split_k, ns, pack_n)
        .permute(0, 4, 3, 1, 5, 2)
        .contiguous()
        .view(e, ns, split_k * pairs, pack_n, 2)
    )


def can_pack_gfx942_a16w4(
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    unpadded_n_w1: int,
    unpadded_k_w1: int,
    unpadded_n_w2: int,
    unpadded_k_w2: int,
) -> bool:
    """Return True if the layer's MXFP4 weight and scale shapes satisfy all
    invariants of the gfx942 micro-block packed W4A16 decode/prefill kernels."""
    tensors = (w1, s1, w2, s2)
    if any(t.dtype != torch.uint8 or t.dim() != 3 for t in tensors):
        return False

    e1, kp1, n1_pad = w1.shape
    e2, kp2, n2_pad = w2.shape
    if e1 != e2 or e1 <= 0:
        return False

    # Column-major [E, K/2, N] storage contract from _swizzle_mxfp4 on gfx942.
    if not (
        w1.stride(1) == 1
        and w1.stride(2) == kp1
        and w1.stride(0) == kp1 * n1_pad
        and w2.stride(1) == 1
        and w2.stride(2) == kp2
        and w2.stride(0) == kp2 * n2_pad
    ):
        return False

    k1_pad = kp1 * 2
    k2_pad = kp2 * 2
    if k1_pad % 32 != 0 or k2_pad % 32 != 0:
        return False
    if tuple(s1.shape) != (e1, k1_pad // 32, n1_pad) or tuple(s2.shape) != (
        e2,
        k2_pad // 32,
        n2_pad,
    ):
        return False

    if kp1 % PACK_KP != 0 or n1_pad % PACK_N != 0:
        return False
    if kp2 % PACK_KP != 0 or n2_pad % PACK_N != 0:
        return False

    # GEMM1 decode uses BLOCK_N=128, BLOCK_K=32, SPLIT_K=2, UNROLL2=True with
    # paired scales over unpadded_n_w1.
    if not (0 < unpadded_n_w1 <= n1_pad and unpadded_n_w1 % PACK_N == 0):
        return False
    if not (
        unpadded_k_w1 == k1_pad
        and unpadded_k_w1 > 1024
        and unpadded_k_w1 % (32 * 2 * DECODE_SPLIT_K_LARGE_K) == 0
    ):
        return False

    # GEMM2 decode uses SCALE_ACC with BLOCK_K=32 (split_k=1 when K<=1024,
    # split_k=2 when K>1024) and requires EVEN_K over unpadded_k_w2.
    if not (0 < unpadded_n_w2 <= n2_pad):
        return False
    if not (0 < unpadded_k_w2 <= k2_pad and unpadded_k_w2 % 32 == 0):
        return False
    return not (
        unpadded_k_w2 > 1024 and unpadded_k_w2 % (32 * DECODE_SPLIT_K_LARGE_K) != 0
    )


def prepare_packed_mxfp4_layer(
    layer: torch.nn.Module,
    moe_config: FusedMoEConfig,
    quant_config: FusedMoEQuantConfig,
    model_type: str | None = None,
) -> torch.Tensor | None:
    """Repack a gfx942 DeepSeek-V4.1 TP4 AiterW4A16ExpertsMonolithic layer in
    place if eligible.

    Returns the contiguous dense `[E, K1/32, N1_pad]` GEMM1 scale tensor needed
    for prefill (`block_m != 16`), or `None` if the layer stays on the stock
    unpacked layout.
    """
    from vllm.model_executor.layers.fused_moe.config import (
        _AITER_MOE_A4W4_DSV4_VALIDATED_MODEL_TYPES,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        store_params_in_triton,
        triton_weight,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        get_aiter_mx_scale_swizzle,
        weight_mx_scale,
    )
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return None
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 3:
        return None
    if model_type not in _AITER_MOE_A4W4_DSV4_VALIDATED_MODEL_TYPES:
        return None
    if (
        moe_config.moe_parallel_config.tp_size != 4
        or moe_config.moe_parallel_config.ep_size != 1
        or moe_config.num_experts != 384
        or moe_config.num_local_experts != 384
        or moe_config.experts_per_token != 6
        or moe_config.hidden_dim_unpadded != 5120
        or moe_config.intermediate_size_per_partition_unpadded != 576
    ):
        return None
    if get_aiter_mx_scale_swizzle() is not None:
        return None
    if quant_config.w1_precision is None or quant_config.w2_precision is None:
        return None

    w1_holder = triton_weight(layer, "w13_weight")
    s1_holder = weight_mx_scale(quant_config.w1_precision)
    w2_holder = triton_weight(layer, "w2_weight")
    s2_holder = weight_mx_scale(quant_config.w2_precision)

    holders = (w1_holder, s1_holder, w2_holder, s2_holder)
    if any(not hasattr(h, "storage") for h in holders):
        return None

    w1 = w1_holder.storage.data
    s1 = s1_holder.storage.data
    w2 = w2_holder.storage.data
    s2 = s2_holder.storage.data

    unpadded_n_w1 = moe_config.intermediate_size_per_partition_unpadded * 2
    unpadded_k_w1 = moe_config.hidden_dim_unpadded
    unpadded_n_w2 = moe_config.hidden_dim_unpadded
    unpadded_k_w2 = moe_config.intermediate_size_per_partition_unpadded

    if not can_pack_gfx942_a16w4(
        w1,
        s1,
        w2,
        s2,
        unpadded_n_w1=unpadded_n_w1,
        unpadded_k_w1=unpadded_k_w1,
        unpadded_n_w2=unpadded_n_w2,
        unpadded_k_w2=unpadded_k_w2,
    ):
        return None

    dense_s1 = s1.contiguous().clone()
    w1_packed = pack_fp4_microblocks(w1, PACK_N, PACK_KP)
    s1_paired = pack_scales_pairs(
        s1[:, :, :unpadded_n_w1].contiguous(),
        split_k=DECODE_SPLIT_K_LARGE_K,
        pack_n=PACK_N,
    )
    w2_packed = pack_fp4_microblocks(w2, PACK_N, PACK_KP)
    s2_dense = s2.contiguous()

    # Replace backing storage in place and mirror into the layer's nn.Parameters
    # via store_params_in_triton so the unpacked weight copy is freed promptly.
    for holder, data in zip(
        (w1_holder, s1_holder, w2_holder, s2_holder),
        (w1_packed, s1_paired, w2_packed, s2_dense),
        strict=True,
    ):
        holder.storage.data = data
    store_params_in_triton(
        layer,
        w13_weight=w1_holder,
        w13_weight_scale=s1_holder,
        w2_weight=w2_holder,
        w2_weight_scale=s2_holder,
    )
    logger.info_once(
        "Enabled gfx942 micro-block packed MXFP4 W4A16 MoE weights "
        "(experts=%d, w1=%s, w2=%s)",
        w1_packed.shape[0],
        tuple(w1_packed.shape),
        tuple(w2_packed.shape),
    )
    return dense_s1


@functools.lru_cache(maxsize=1)
def _supports_llvm_fn_attrs() -> bool:
    """Return True if the installed ROCm Triton compiler accepts `llvm_fn_attrs`."""
    try:
        from triton.backends.amd.compiler import HIPOptions

        fields = getattr(HIPOptions, "__dataclass_fields__", {})
        return "llvm_fn_attrs" in fields or hasattr(HIPOptions, "llvm_fn_attrs")
    except Exception:
        return False


def _can_overflow_int32(tensor: torch.Tensor) -> bool:
    max_int32 = (1 << 31) - 1
    offset = 0
    for i in range(tensor.ndim):
        offset += (tensor.shape[i] - 1) * tensor.stride(i)
    return offset > max_int32


def _should_upcast_indices(*tensors: torch.Tensor | None) -> bool:
    return any(t is not None and _can_overflow_int32(t) for t in tensors)


def _allocate_output(
    m: int,
    n: int,
    out_dtype: torch.dtype,
    reduction_n_matmul: int,
    reduction_n_reduction: int,
    routing_data: Any,
    scatter_indx: torch.Tensor | None,
    split_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if routing_data.n_expts_act == 1 or scatter_indx is None:
        y_rows = m
    else:
        y_rows = scatter_indx.shape[0] // routing_data.n_expts_act
    matmul_shape = (split_k, m, n // reduction_n_matmul)
    final_shape = (y_rows, n // reduction_n_matmul // reduction_n_reduction)
    # Keep split-k partials in fp32 so bf16 stores do not round before summing.
    matmul_output = torch.empty(
        matmul_shape,
        device=device,
        dtype=torch.float32 if split_k > 1 else out_dtype,
    )
    if scatter_indx is not None or split_k > 1:
        final_output = torch.empty(final_shape, device=device, dtype=out_dtype)
    else:
        final_output = None
    return matmul_output, final_output


def _get_packed_kernel_config(
    m: int,
    n: int,
    k: int,
    routing_data: Any,
) -> dict[str, Any]:
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from aiter.ops.triton.utils.device_info import get_num_xcds
    from aiter.ops.triton.utils.moe_config_utils import get_moe_dispatch

    block_m = routing_data.block_m
    group_m = 4
    xcd_swizzle = get_num_xcds()
    arch = get_arch()

    if block_m == 16:
        # Decode micro-block tiles: BLOCK_K=32 matches one 32-K MXFP4 scale
        # block (PACK_KP=16 bytes) so SCALE_ACC folds E8M0 scales directly into
        # the FP32 accumulator without an in-loop LDS scale reshuffle.
        block_n = PACK_N
        block_k = 32
        num_stages = 2
        w_cache_modifier = ".cs"
        if k > 1024:
            num_warps = 4
            split_k = DECODE_SPLIT_K_LARGE_K
            llvm_fn_attrs = "amdgpu-sched-strategy=iterative-ilp,amdgpu-memory-bound"
        else:
            num_warps = 1
            split_k = 1
            llvm_fn_attrs = ""
            grid_m = routing_data.n_blocks(m, block_m)
            grid_n = triton.cdiv(n, block_n)
            grid = grid_m * grid_n * split_k
            while block_n >= 64 and grid < 256:
                block_n //= 2
                grid_m = routing_data.n_blocks(m, block_m)
                grid_n = triton.cdiv(n, block_n)
                grid = grid_m * grid_n * split_k
        return {
            "block_m": block_m,
            "block_n": block_n,
            "block_k": block_k,
            "num_warps": num_warps,
            "num_stages": num_stages,
            "group_m": group_m,
            "xcd_swizzle": xcd_swizzle,
            "w_cache_modifier": w_cache_modifier,
            "split_k": split_k,
            "waves_per_eu": 0,
            "matrix_instr_nonkdim": 16,
            "kpack": 2 if arch == "gfx942" else 1,
            "llvm_fn_attrs": llvm_fn_attrs,
        }

    # Prefill (`block_m != 16`): retain AITER's tuned/default prefill tiling.
    w_cache_modifier = ".cg" if block_m <= 32 else None
    key = f"bm{block_m}_n{n}_k{k}"
    tuned = get_moe_dispatch("A16W4", arch, "triton").get(key)
    if tuned is not None:
        return {
            "block_m": block_m,
            "block_n": tuned["BLOCK_SIZE_N"],
            "block_k": tuned["BLOCK_SIZE_K"],
            "num_warps": tuned["num_warps"],
            "num_stages": tuned["num_stages"],
            "group_m": group_m,
            "xcd_swizzle": xcd_swizzle,
            "w_cache_modifier": w_cache_modifier,
            "split_k": 1,
            "waves_per_eu": tuned.get("waves_per_eu", 0),
            "matrix_instr_nonkdim": tuned.get("matrix_instr_nonkdim", 16),
            "kpack": tuned.get("kpack", 1),
            "llvm_fn_attrs": "",
        }

    if block_m == 32:
        if n <= 1024:
            block_n = 128
            num_warps = 4
        elif n <= 4096:
            block_n = 256
            num_warps = 8
        else:
            block_n = 512
            num_warps = 8
    else:
        block_n = 512
        num_warps = 8

    return {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": 256,
        "num_warps": num_warps,
        "num_stages": 1,
        "group_m": group_m,
        "xcd_swizzle": xcd_swizzle,
        "w_cache_modifier": w_cache_modifier,
        "split_k": 1,
        "waves_per_eu": 0,
        "matrix_instr_nonkdim": 16,
        "kpack": (4 if block_m <= 32 else 1) if arch == "gfx942" else 1,
        "llvm_fn_attrs": "",
    }


@triton.jit
def _xcd_swizzle(pid, domain_size, XCD_SWIZZLE: tl.constexpr):
    pids_per_group = domain_size // XCD_SWIZZLE
    extra_pid_groups = domain_size % XCD_SWIZZLE
    group = pid % XCD_SWIZZLE
    local_pid = pid // XCD_SWIZZLE
    return group * pids_per_group + min(group, extra_pid_groups) + local_pid


@triton.jit
def _packed_moe_gemm_a16w4_decode(
    Y,
    stride_y_k,
    stride_y_m,
    stride_y_n,
    X,
    stride_x_m: tl.constexpr,
    stride_x_k: tl.constexpr,
    W,
    stride_w_e,
    stride_w_n_blk: tl.constexpr,
    stride_w_k_blk: tl.constexpr,
    WMxScale,
    stride_w_mx_e,
    B,
    stride_b_e,
    Gammas,
    N: tl.constexpr,
    K: tl.constexpr,
    GatherIndx,
    ExptHist,
    ExptOffs,
    ExptOffsSum,
    ExptData,
    ExpertMap,
    grid_m,
    grid_n,
    APPLY_SWIGLU: tl.constexpr,
    alpha,
    limit,
    ACTIVATION_REDUCTION_N: tl.constexpr,
    SWIGLU_ADD_RESIDUAL: tl.constexpr,
    N_EXPTS_ACT: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    XCD_SWIZZLE: tl.constexpr,
    SPLIT_K: tl.constexpr,
    W_CACHE_MODIFIER: tl.constexpr,
    PACK_N: tl.constexpr,
    PACK_KP: tl.constexpr,
    SCALE_STRIDE_K: tl.constexpr,
    UNROLL2: tl.constexpr,
    PACK_SCALES: tl.constexpr,
    KS_PAIRS: tl.constexpr,
    UPCAST_INDICES: tl.constexpr,
):
    tl.assume(stride_y_k >= 0)
    tl.assume(stride_y_m >= 0)
    tl.assume(stride_y_n >= 0)
    tl.assume(stride_x_m >= 0)
    tl.assume(stride_x_k >= 0)
    tl.assume(stride_w_e >= 0)
    tl.assume(stride_w_n_blk >= 0)
    tl.assume(stride_w_k_blk >= 0)
    tl.assume(stride_w_mx_e >= 0)
    if B is not None:
        tl.assume(stride_b_e >= 0)
    tl.assume(grid_m >= 0)
    tl.assume(grid_n >= 0)

    MX_PACK_DIVISOR: tl.constexpr = 32
    tl.static_assert(W.dtype.element_ty == tl.uint8, "mx_weight_ptr must be uint8")
    tl.static_assert(
        WMxScale.dtype.element_ty == tl.uint8, "mx_scale_ptr must be uint8"
    )
    tl.static_assert(BLOCK_K == MX_PACK_DIVISOR, "SCALE_ACC decode requires BLOCK_K=32")
    tl.static_assert((BLOCK_K // 2) % PACK_KP == 0)

    OUT_BLOCK_N: tl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    yN = N // ACTIVATION_REDUCTION_N

    pid = tl.program_id(0)
    if ExptOffsSum is not None and XCD_SWIZZLE > 1:
        padding_m = grid_m - tl.load(ExptOffsSum)
    else:
        padding_m: tl.constexpr = 0

    index_type: tl.constexpr = tl.int64 if UPCAST_INDICES else tl.int32

    unpadded_m = grid_m - padding_m
    tl.assume(unpadded_m >= 0)
    total_actual_tiles = unpadded_m * grid_n * SPLIT_K
    if padding_m > 0 and pid >= total_actual_tiles:
        return

    pid_emnk = pid
    if XCD_SWIZZLE != 1:
        pid_emnk = _xcd_swizzle(pid_emnk, total_actual_tiles, XCD_SWIZZLE)
    pid_mnk = pid_emnk % (unpadded_m * grid_n * SPLIT_K)
    pid_k = pid_mnk % SPLIT_K
    pid_mn = pid_mnk // SPLIT_K
    pid_m, pid_n = pid_grid(pid_mn, unpadded_m, grid_n, GROUP_M)
    if SPLIT_K > 1:
        Y += pid_k.to(index_type) * stride_y_k

    expt_data = tl.load(ExptData + pid_m)
    if expt_data == -1:
        return
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = tl.load(ExptHist + expt_id)
    start_m = tl.load(ExptOffs + expt_id)
    if HAS_EXPERT_MAP:
        w_expt_id = tl.load(ExpertMap + expt_id)
        if w_expt_id < 0:
            return
    else:
        w_expt_id = expt_id
    expt_id, block_id = expt_id.to(index_type), block_id.to(index_type)
    w_expt_id = w_expt_id.to(index_type)
    start_m = start_m.to(index_type)
    pid_n, pid_k = pid_n.to(index_type), pid_k.to(index_type)

    # X pointers: mask wrapped decode rows past this expert's live count M.
    offs_x_m = BLOCK_M * block_id + tl.arange(0, BLOCK_M)
    mask_x_m = offs_x_m < M
    offs_x_m = tl.max_contiguous(tl.multiple_of(offs_x_m % M, BLOCK_M), BLOCK_M)
    if GatherIndx is None:
        X += start_m * stride_x_m
    else:
        GatherIndx += start_m
        offs_x_m = tl.load(GatherIndx + offs_x_m) // N_EXPTS_ACT
    offs_x_k = BLOCK_K * pid_k + tl.arange(0, BLOCK_K)
    XPtrs = (
        X
        + offs_x_m.to(index_type)[:, None] * stride_x_m
        + offs_x_k.to(index_type)[None, :] * stride_x_k
    )

    PACKED_BLOCK_K_W: tl.constexpr = BLOCK_K // 2
    SCALE_BLOCK_N: tl.constexpr = BLOCK_N

    WMxScale += w_expt_id * stride_w_mx_e
    offs_w_n_scale = (pid_n * SCALE_BLOCK_N + tl.arange(0, SCALE_BLOCK_N)) % N
    offs_w_n_scale = tl.max_contiguous(
        tl.multiple_of(offs_w_n_scale, SCALE_BLOCK_N), SCALE_BLOCK_N
    )
    offs_w_k_scale = pid_k + tl.arange(0, 1)
    WSAccPtrs = (
        WMxScale
        + offs_w_n_scale.to(index_type)[:, None]
        + offs_w_k_scale.to(index_type)[None, :] * SCALE_STRIDE_K
    )

    # Packed weight micro-block addressing: [E, N/PACK_N, Kp/PACK_KP, PACK_N, PACK_KP].
    offs_w_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_w_n = tl.max_contiguous(tl.multiple_of(offs_w_n % N, BLOCK_N), BLOCK_N)
    offs_w_k = PACKED_BLOCK_K_W * pid_k + tl.arange(0, PACKED_BLOCK_K_W)
    W += w_expt_id * stride_w_e
    WPtrs = W + (
        (offs_w_n // PACK_N).to(index_type)[None, :] * stride_w_n_blk
        + (offs_w_k // PACK_KP).to(index_type)[:, None] * stride_w_k_blk
        + (offs_w_n % PACK_N).to(index_type)[None, :] * PACK_KP
        + (offs_w_k % PACK_KP).to(index_type)[:, None]
    )

    num_k_iter = tl.cdiv(K, BLOCK_K * SPLIT_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Fold the per-32-K E8M0 scale into the FP32 accumulator while passing a
    # constant 2^0 scale (127) to tl.dot_scaled, avoiding the in-loop LDS
    # scale-layout reshuffle and CTA barrier on CDNA3.
    ones_s = tl.full((SCALE_BLOCK_N, 1), 127, tl.uint8)
    k_step_w_blk: tl.constexpr = (PACKED_BLOCK_K_W * SPLIT_K) // PACK_KP

    if UNROLL2:
        XPtrs1 = XPtrs + (BLOCK_K * SPLIT_K) * stride_x_k
        WPtrs1 = WPtrs + k_step_w_blk * stride_w_k_blk
        if PACK_SCALES:
            WSAccPtrs2 = (
                WMxScale
                + (pid_n * (SPLIT_K * KS_PAIRS) + pid_k * KS_PAIRS).to(index_type)
                * (SCALE_BLOCK_N * 2)
                + tl.arange(0, SCALE_BLOCK_N).to(index_type)[:, None] * 2
                + tl.arange(0, 2).to(index_type)[None, :]
            )
            for _ in range(num_k_iter // 2):
                x0 = tl.load(XPtrs, mask=mask_x_m[:, None], other=0.0)
                x1 = tl.load(XPtrs1, mask=mask_x_m[:, None], other=0.0)
                w0 = tl.load(WPtrs, cache_modifier=W_CACHE_MODIFIER)
                w1 = tl.load(WPtrs1, cache_modifier=W_CACHE_MODIFIER)
                sc0, sc1 = tl.split(tl.load(WSAccPtrs2))
                p0 = tl.dot_scaled(x0, None, "bf16", w0, ones_s, "e2m1", fast_math=True)
                p1 = tl.dot_scaled(x1, None, "bf16", w1, ones_s, "e2m1", fast_math=True)
                s0 = (sc0.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
                s1 = (sc1.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
                acc += p0 * tl.reshape(s0, (SCALE_BLOCK_N,))[None, :]
                acc += p1 * tl.reshape(s1, (SCALE_BLOCK_N,))[None, :]
                XPtrs += 2 * (BLOCK_K * SPLIT_K) * stride_x_k
                XPtrs1 += 2 * (BLOCK_K * SPLIT_K) * stride_x_k
                WPtrs += 2 * k_step_w_blk * stride_w_k_blk
                WPtrs1 += 2 * k_step_w_blk * stride_w_k_blk
                WSAccPtrs2 += SCALE_BLOCK_N * 2
        else:
            WSAccPtrs1 = WSAccPtrs + SPLIT_K * SCALE_STRIDE_K
            for _ in range(num_k_iter // 2):
                x0 = tl.load(XPtrs, mask=mask_x_m[:, None], other=0.0)
                x1 = tl.load(XPtrs1, mask=mask_x_m[:, None], other=0.0)
                w0 = tl.load(WPtrs, cache_modifier=W_CACHE_MODIFIER)
                w1 = tl.load(WPtrs1, cache_modifier=W_CACHE_MODIFIER)
                sc0 = tl.load(WSAccPtrs)
                sc1 = tl.load(WSAccPtrs1)
                p0 = tl.dot_scaled(x0, None, "bf16", w0, ones_s, "e2m1", fast_math=True)
                p1 = tl.dot_scaled(x1, None, "bf16", w1, ones_s, "e2m1", fast_math=True)
                s0 = (sc0.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
                s1 = (sc1.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
                acc += p0 * tl.reshape(s0, (SCALE_BLOCK_N,))[None, :]
                acc += p1 * tl.reshape(s1, (SCALE_BLOCK_N,))[None, :]
                XPtrs += 2 * (BLOCK_K * SPLIT_K) * stride_x_k
                XPtrs1 += 2 * (BLOCK_K * SPLIT_K) * stride_x_k
                WPtrs += 2 * k_step_w_blk * stride_w_k_blk
                WPtrs1 += 2 * k_step_w_blk * stride_w_k_blk
                WSAccPtrs += 2 * SPLIT_K * SCALE_STRIDE_K
                WSAccPtrs1 += 2 * SPLIT_K * SCALE_STRIDE_K
            if num_k_iter % 2 == 1:
                x = tl.load(XPtrs, mask=mask_x_m[:, None], other=0.0)
                w = tl.load(WPtrs, cache_modifier=W_CACHE_MODIFIER)
                sc = tl.load(WSAccPtrs)
                p = tl.dot_scaled(x, None, "bf16", w, ones_s, "e2m1", fast_math=True)
                s = (sc.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
                acc += p * tl.reshape(s, (SCALE_BLOCK_N,))[None, :]
    else:
        for _ in range(num_k_iter):
            x = tl.load(XPtrs, mask=mask_x_m[:, None], other=0.0)
            w = tl.load(WPtrs, cache_modifier=W_CACHE_MODIFIER)
            sc = tl.load(WSAccPtrs)
            p = tl.dot_scaled(x, None, "bf16", w, ones_s, "e2m1", fast_math=True)
            s = (sc.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
            acc += p * tl.reshape(s, (SCALE_BLOCK_N,))[None, :]
            XPtrs += (BLOCK_K * SPLIT_K) * stride_x_k
            WPtrs += k_step_w_blk * stride_w_k_blk
            WSAccPtrs += SPLIT_K * SCALE_STRIDE_K

    offs_m = BLOCK_M * block_id + tl.arange(0, BLOCK_M)
    offs_y_n = BLOCK_N * pid_n + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_y_n < N
    if B is not None:
        BPtrs = B + w_expt_id * stride_b_e + offs_y_n
        if pid_k == 0:
            bias = tl.load(BPtrs, mask=mask_n, other=0, cache_modifier=W_CACHE_MODIFIER)
        else:
            bias = tl.full([BLOCK_N], 0, dtype=tl.float32)
        acc = acc + bias[None, :]
    if APPLY_SWIGLU and SPLIT_K == 1:
        out = _swiglu(acc, alpha, limit, ADD_RESIDUAL=SWIGLU_ADD_RESIDUAL)
        tl.static_assert(
            out.shape[1] == OUT_BLOCK_N,
            "Activation output width mismatch",
        )
        offs_y_n = OUT_BLOCK_N * pid_n + tl.arange(0, OUT_BLOCK_N)
        mask_n = offs_y_n < yN
    else:
        tl.static_assert(
            ACTIVATION_REDUCTION_N == 1,
            "Activation reduction must be 1 when activation is not fused",
        )
        out = acc
    if Gammas is not None:
        gammas = tl.load(Gammas + start_m + offs_m, mask=mask_m, other=0.0)
        out *= gammas[:, None]

    Y += start_m * stride_y_m
    YPtrs = (
        Y
        + offs_m.to(index_type)[:, None] * stride_y_m
        + offs_y_n.to(index_type)[None, :] * stride_y_n
    )
    tl.store(YPtrs, out, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _packed_moe_gemm_a16w4_prefill(
    Y,
    stride_y_k,
    stride_y_m,
    stride_y_n,
    X,
    stride_x_m,
    stride_x_k,
    W,
    stride_w_e,
    stride_w_n_blk,
    stride_w_k_blk,
    WMxScale,
    stride_w_mx_e,
    stride_w_mx_k,
    stride_w_mx_n,
    B,
    stride_b_e,
    Gammas,
    N,
    K,
    GatherIndx,
    ExptHist,
    ExptOffs,
    ExptOffsSum,
    ExptData,
    ExpertMap,
    grid_m,
    grid_n,
    APPLY_SWIGLU: tl.constexpr,
    alpha,
    limit,
    ACTIVATION_REDUCTION_N: tl.constexpr,
    SWIGLU_ADD_RESIDUAL: tl.constexpr,
    N_EXPTS_ACT: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    XCD_SWIZZLE: tl.constexpr,
    EVEN_K: tl.constexpr,
    MASK_K_LIMIT: tl.constexpr,
    SPLIT_K: tl.constexpr,
    W_CACHE_MODIFIER: tl.constexpr,
    PACK_N: tl.constexpr,
    PACK_KP: tl.constexpr,
    UPCAST_INDICES: tl.constexpr,
):
    tl.assume(stride_y_k >= 0)
    tl.assume(stride_y_m >= 0)
    tl.assume(stride_y_n >= 0)
    tl.assume(stride_x_m >= 0)
    tl.assume(stride_x_k >= 0)
    tl.assume(stride_w_e >= 0)
    tl.assume(stride_w_n_blk >= 0)
    tl.assume(stride_w_k_blk >= 0)
    tl.assume(stride_w_mx_e >= 0)
    tl.assume(stride_w_mx_k >= 0)
    tl.assume(stride_w_mx_n >= 0)
    if B is not None:
        tl.assume(stride_b_e >= 0)
    tl.assume(grid_m >= 0)
    tl.assume(grid_n >= 0)

    MX_PACK_DIVISOR: tl.constexpr = 32
    tl.static_assert(W.dtype.element_ty == tl.uint8, "mx_weight_ptr must be uint8")
    tl.static_assert(
        WMxScale.dtype.element_ty == tl.uint8, "mx_scale_ptr must be uint8"
    )
    tl.static_assert(BLOCK_K % MX_PACK_DIVISOR == 0, "BLOCK_K must be a multiple of 32")
    tl.static_assert((BLOCK_K // 2) % PACK_KP == 0)

    OUT_BLOCK_N: tl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    yN = N // ACTIVATION_REDUCTION_N

    pid = tl.program_id(0)
    if ExptOffsSum is not None and XCD_SWIZZLE > 1:
        padding_m = grid_m - tl.load(ExptOffsSum)
    else:
        padding_m: tl.constexpr = 0

    index_type: tl.constexpr = tl.int64 if UPCAST_INDICES else tl.int32

    unpadded_m = grid_m - padding_m
    tl.assume(unpadded_m >= 0)
    total_actual_tiles = unpadded_m * grid_n * SPLIT_K
    if padding_m > 0 and pid >= total_actual_tiles:
        return

    pid_emnk = pid
    if XCD_SWIZZLE != 1:
        pid_emnk = _xcd_swizzle(pid_emnk, total_actual_tiles, XCD_SWIZZLE)
    pid_mnk = pid_emnk % (unpadded_m * grid_n * SPLIT_K)
    pid_k = pid_mnk % SPLIT_K
    pid_mn = pid_mnk // SPLIT_K
    pid_m, pid_n = pid_grid(pid_mn, unpadded_m, grid_n, GROUP_M)
    if SPLIT_K > 1:
        Y += pid_k.to(index_type) * stride_y_k

    expt_data = tl.load(ExptData + pid_m)
    if expt_data == -1:
        return
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = tl.load(ExptHist + expt_id)
    start_m = tl.load(ExptOffs + expt_id)
    if HAS_EXPERT_MAP:
        w_expt_id = tl.load(ExpertMap + expt_id)
        if w_expt_id < 0:
            return
    else:
        w_expt_id = expt_id
    expt_id, block_id = expt_id.to(index_type), block_id.to(index_type)
    w_expt_id = w_expt_id.to(index_type)
    start_m = start_m.to(index_type)
    pid_n, pid_k = pid_n.to(index_type), pid_k.to(index_type)

    offs_x_m = BLOCK_M * block_id + tl.arange(0, BLOCK_M)
    offs_x_m = tl.max_contiguous(tl.multiple_of(offs_x_m % M, BLOCK_M), BLOCK_M)
    if GatherIndx is None:
        X += start_m * stride_x_m
    else:
        GatherIndx += start_m
        offs_x_m = tl.load(GatherIndx + offs_x_m) // N_EXPTS_ACT
    offs_x_k = BLOCK_K * pid_k + tl.arange(0, BLOCK_K)
    XPtrs = (
        X
        + offs_x_m.to(index_type)[:, None] * stride_x_m
        + offs_x_k.to(index_type)[None, :] * stride_x_k
    )

    PACKED_BLOCK_K_W: tl.constexpr = BLOCK_K // 2
    MX_SCALE_BLOCK_K: tl.constexpr = BLOCK_K // MX_PACK_DIVISOR

    WMxScale += w_expt_id * stride_w_mx_e
    offs_w_n_scale = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_w_n_scale = tl.max_contiguous(tl.multiple_of(offs_w_n_scale, BLOCK_N), BLOCK_N)
    offs_w_k_scale = MX_SCALE_BLOCK_K * pid_k + tl.arange(0, MX_SCALE_BLOCK_K)
    WMxScalePtrs = (
        WMxScale
        + offs_w_k_scale.to(index_type)[None, :] * stride_w_mx_k
        + offs_w_n_scale.to(index_type)[:, None] * stride_w_mx_n
    )

    offs_w_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_w_n = tl.max_contiguous(tl.multiple_of(offs_w_n % N, BLOCK_N), BLOCK_N)
    offs_w_k = PACKED_BLOCK_K_W * pid_k + tl.arange(0, PACKED_BLOCK_K_W)
    W += w_expt_id * stride_w_e
    WPtrs = W + (
        (offs_w_n // PACK_N).to(index_type)[None, :] * stride_w_n_blk
        + (offs_w_k // PACK_KP).to(index_type)[:, None] * stride_w_k_blk
        + (offs_w_n % PACK_N).to(index_type)[None, :] * PACK_KP
        + (offs_w_k % PACK_KP).to(index_type)[:, None]
    )

    num_k_iter = tl.cdiv(K, BLOCK_K * SPLIT_K)
    if not EVEN_K:
        num_k_iter -= 1

    k_step_w_blk: tl.constexpr = (PACKED_BLOCK_K_W * SPLIT_K) // PACK_KP
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(num_k_iter):
        x = tl.load(XPtrs)
        w = tl.load(WPtrs, cache_modifier=W_CACHE_MODIFIER)
        w_scales = tl.load(WMxScalePtrs)
        acc = tl.dot_scaled(
            x, None, "bf16", w, w_scales, "e2m1", acc=acc, fast_math=True
        )
        WMxScalePtrs += (MX_SCALE_BLOCK_K * SPLIT_K) * stride_w_mx_k
        XPtrs += (BLOCK_K * SPLIT_K) * stride_x_k
        WPtrs += k_step_w_blk * stride_w_k_blk

    if not EVEN_K:
        mask_x_k = offs_x_k < MASK_K_LIMIT
        mask_w_k = offs_w_k < (MASK_K_LIMIT // 2)
        mask_w_k_scale = offs_w_k_scale * MX_PACK_DIVISOR < MASK_K_LIMIT
        x = tl.load(XPtrs, mask=mask_x_k[None, :], other=0.0)
        w = tl.load(
            WPtrs, mask=mask_w_k[:, None], other=0, cache_modifier=W_CACHE_MODIFIER
        )
        w_scales = tl.load(WMxScalePtrs, mask=mask_w_k_scale[None, :])
        acc = tl.dot_scaled(
            x, None, "bf16", w, w_scales, "e2m1", acc=acc, fast_math=True
        )

    offs_m = BLOCK_M * block_id + tl.arange(0, BLOCK_M)
    offs_y_n = BLOCK_N * pid_n + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_y_n < N
    if B is not None:
        BPtrs = B + w_expt_id * stride_b_e + offs_y_n
        if pid_k == 0:
            bias = tl.load(BPtrs, mask=mask_n, other=0, cache_modifier=W_CACHE_MODIFIER)
        else:
            bias = tl.full([BLOCK_N], 0, dtype=tl.float32)
        acc = acc + bias[None, :]
    if APPLY_SWIGLU and SPLIT_K == 1:
        out = _swiglu(acc, alpha, limit, ADD_RESIDUAL=SWIGLU_ADD_RESIDUAL)
        tl.static_assert(
            out.shape[1] == OUT_BLOCK_N,
            "Activation output width mismatch",
        )
        offs_y_n = OUT_BLOCK_N * pid_n + tl.arange(0, OUT_BLOCK_N)
        mask_n = offs_y_n < yN
    else:
        tl.static_assert(
            ACTIVATION_REDUCTION_N == 1,
            "Activation reduction must be 1 when activation is not fused",
        )
        out = acc
    if Gammas is not None:
        gammas = tl.load(Gammas + start_m + offs_m, mask=mask_m, other=0.0)
        out *= gammas[:, None]

    Y += start_m * stride_y_m
    YPtrs = (
        Y
        + offs_m.to(index_type)[:, None] * stride_y_m
        + offs_y_n.to(index_type)[None, :] * stride_y_n
    )
    tl.store(YPtrs, out, mask=mask_m[:, None] & mask_n[None, :])


def packed_moe_gemm_a16w4(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None,
    routing_data: Any,
    gather_indx: torch.Tensor | None = None,
    scatter_indx: torch.Tensor | None = None,
    gammas: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    apply_swiglu: bool = False,
    alpha: float = 1.0,
    limit: float | None = 1.0,
    swiglu_add_residual: bool = True,
    unpadded_N: int | None = None,
    unpadded_K: int | None = None,
    expert_map: torch.Tensor | None = None,
    gate_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch micro-block packed MXFP4 W4A16 MoE GEMM on gfx942."""
    from aiter.ops.triton.moe.reduce import reduce_grouped

    assert is_packed_mxfp4_weight(w), (
        f"packed_moe_gemm_a16w4 requires 5-D micro-block packed weights, got {w.shape}"
    )
    pack_n = w.shape[3]
    pack_kp = w.shape[4]

    M = x.shape[-2] if gather_indx is None else gather_indx.shape[0]
    K = x.shape[-1]
    N = w.shape[1] * pack_n
    block_m = routing_data.block_m
    if unpadded_N and block_m == 16:
        N = unpadded_N
    if unpadded_K and block_m == 16:
        K = unpadded_K

    config = _get_packed_kernel_config(M, N, K, routing_data)
    assert (config["block_k"] // 2) % pack_kp == 0, (
        "Packed weight layout requires BLOCK_K / 2 divisible by PACK_KP"
    )

    if apply_swiglu and config["split_k"] > 1:
        apply_swiglu_matmul = False
        reduction_n_matmul = 1
        apply_swiglu_reduction = True
        reduction_n_reduction = 2
    elif apply_swiglu:
        apply_swiglu_matmul = True
        reduction_n_matmul = 2
        apply_swiglu_reduction = False
        reduction_n_reduction = 1
    else:
        apply_swiglu_matmul = False
        reduction_n_matmul = 1
        apply_swiglu_reduction = False
        reduction_n_reduction = 1

    y, y_final = _allocate_output(
        M,
        N,
        out_dtype,
        reduction_n_matmul,
        reduction_n_reduction,
        routing_data,
        scatter_indx,
        config["split_k"],
        x.device,
    )
    if expert_map is not None:
        assert gate_valid is not None, (
            "expert_map (EP) requires gate_valid so the combine skips non-local gates"
        )
        assert (
            expert_map.is_contiguous()
            and expert_map.dtype == torch.int32
            and expert_map.device == x.device
            and expert_map.numel() == routing_data.n_expts_tot
        ), "expert_map must be a contiguous int32 [n_expts_tot] tensor on x.device"

    stride_bias = None if bias is None else bias.stride(0)
    expt_data = routing_data.expt_data
    expt_hist = None if expt_data is None else expt_data.hist
    expt_hist_sum = None if expt_data is None else expt_data.token_offs_pad[-1]
    expt_token_offs_raw = None if expt_data is None else expt_data.token_offs_raw
    expt_block_pid_map = None if expt_data is None else expt_data.block_pid_map

    grid_m = routing_data.n_blocks(M, config["block_m"])
    grid_n = triton.cdiv(N, config["block_n"])
    grid = grid_m * grid_n * config["split_k"]

    extra_kwargs: dict[str, Any] = {}
    if config["llvm_fn_attrs"] and _supports_llvm_fn_attrs():
        extra_kwargs["llvm_fn_attrs"] = config["llvm_fn_attrs"]

    if block_m == 16:
        assert K % (config["block_k"] * config["split_k"]) == 0, (
            f"Packed decode kernel requires K={K} divisible by "
            f"block_k*split_k={config['block_k'] * config['split_k']}"
        )
        scale_paired = w_scales.dim() == 5
        unroll2 = K > 1024
        if scale_paired:
            assert unroll2, "Paired scales require unroll2 (K > 1024)"
            assert (K // 32) % (config["split_k"] * 2) == 0
            ks_pairs = (K // 32) // config["split_k"] // 2
            scale_stride_k = 0
        else:
            assert w_scales.dim() == 3 and w_scales.stride(2) == 1
            ks_pairs = 0
            scale_stride_k = w_scales.stride(1)

        _packed_moe_gemm_a16w4_decode[(grid,)](
            y,
            y.stride(0),
            y.stride(1),
            y.stride(2),
            x,
            x.stride(0),
            x.stride(1),
            w,
            w.stride(0),
            w.stride(1),
            w.stride(2),
            w_scales,
            w_scales.stride(0),
            bias,
            stride_bias,
            gammas,
            N,
            K,
            gather_indx,
            expt_hist,
            expt_token_offs_raw,
            expt_hist_sum,
            expt_block_pid_map,
            expert_map,
            grid_m,
            grid_n,
            apply_swiglu_matmul,
            alpha,
            limit,
            reduction_n_matmul,
            swiglu_add_residual,
            routing_data.n_expts_act,
            expert_map is not None,
            config["block_m"],
            config["block_n"],
            config["block_k"],
            config["group_m"],
            XCD_SWIZZLE=config["xcd_swizzle"],
            SPLIT_K=config["split_k"],
            W_CACHE_MODIFIER=config["w_cache_modifier"],
            PACK_N=pack_n,
            PACK_KP=pack_kp,
            SCALE_STRIDE_K=scale_stride_k,
            UNROLL2=unroll2,
            PACK_SCALES=scale_paired,
            KS_PAIRS=ks_pairs,
            UPCAST_INDICES=_should_upcast_indices(x, w, y),
            num_warps=config["num_warps"],
            num_stages=config["num_stages"],
            waves_per_eu=config["waves_per_eu"],
            matrix_instr_nonkdim=config["matrix_instr_nonkdim"],
            kpack=config["kpack"],
            **extra_kwargs,
        )
    else:
        assert w_scales.dim() == 3, (
            f"Packed prefill kernel requires dense 3-D scales, got {w_scales.shape}"
        )
        _packed_moe_gemm_a16w4_prefill[(grid,)](
            y,
            y.stride(0),
            y.stride(1),
            y.stride(2),
            x,
            x.stride(0),
            x.stride(1),
            w,
            w.stride(0),
            w.stride(1),
            w.stride(2),
            w_scales,
            w_scales.stride(0),
            w_scales.stride(1),
            w_scales.stride(2),
            bias,
            stride_bias,
            gammas,
            N,
            K,
            gather_indx,
            expt_hist,
            expt_token_offs_raw,
            expt_hist_sum,
            expt_block_pid_map,
            expert_map,
            grid_m,
            grid_n,
            apply_swiglu_matmul,
            alpha,
            limit,
            reduction_n_matmul,
            swiglu_add_residual,
            routing_data.n_expts_act,
            expert_map is not None,
            config["block_m"],
            config["block_n"],
            config["block_k"],
            config["group_m"],
            XCD_SWIZZLE=config["xcd_swizzle"],
            EVEN_K=K % config["block_k"] == 0,
            MASK_K_LIMIT=K % config["block_k"],
            SPLIT_K=config["split_k"],
            W_CACHE_MODIFIER=config["w_cache_modifier"],
            PACK_N=pack_n,
            PACK_KP=pack_kp,
            UPCAST_INDICES=_should_upcast_indices(x, w, y),
            num_warps=config["num_warps"],
            num_stages=config["num_stages"],
            waves_per_eu=config["waves_per_eu"],
            matrix_instr_nonkdim=config["matrix_instr_nonkdim"],
            kpack=config["kpack"],
        )

    group_indx = (
        None
        if scatter_indx is None
        else scatter_indx.view(-1, routing_data.n_expts_act)
    )
    group_valid = (
        None
        if (gate_valid is None or scatter_indx is None)
        else gate_valid.view(-1, routing_data.n_expts_act)
    )
    return reduce_grouped(
        y,
        group_indx,
        y_final,
        apply_swiglu_reduction,
        alpha,
        limit,
        reduction_n_reduction,
        out_dtype=out_dtype,
        swiglu_add_residual=swiglu_add_residual,
        indx_valid=group_valid,
    )
