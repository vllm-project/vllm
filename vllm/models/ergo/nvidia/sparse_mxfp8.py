# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's low-batch routed-expert decode path.

Enabled with `VLLM_ERGO_SPARSE_DECODE_MAX_TOKENS=<n>` (default 0): steps of at
most `n` tokens inside `ErgoHybridMoEExperts` run one fused op that sorts the
(token, local expert) pairs by expert, applies an expert-major MXFP8 GEMM1 over
the original W1 rows, compacts the ReLU^2 activation's zero rows out of each
pair, applies only those rows of W1's MXFP4 W_down, and fuses the per-expert
output RMSNorm into the top-k combine.

The checkpoint stores W_down packed along K; the sparse down projection reads
it packed along D, so the weights are transposed and re-quantized once as they
load, in the Triton kernel below (no FP32 intermediate).

W1 is not copied: the loader leaves it swizzled for TRT-LLM, so the GEMM1 reads
natural output row `i` at swizzled row `_sparse_w1_perm_inv[i]`, and its
natural-order scale bytes come from a small `[E, K, H / 32]` copy.
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# W_down K-packed -> D-packed MXFP4 requantization
# ---------------------------------------------------------------------------


@triton.jit
def _decode_e2m1_nibbles(code_u8):
    """Branchless OCP E2M1 (4-bit) -> FP32 decode."""
    c = code_u8.to(tl.int32)
    sign = (c & 0x8) != 0
    exponent = (c >> 1) & 0x3
    mantissa = c & 0x1

    shift = tl.maximum(exponent - 1, 0)
    pow2 = (1 << shift).to(tl.float32)
    magnitude = tl.where(
        exponent == 0,
        0.5 * mantissa.to(tl.float32),
        (2 + mantissa).to(tl.float32) * 0.5 * pow2,
    )
    return tl.where(sign, -magnitude, magnitude)


@triton.jit
def _ue8m0_to_fp32(u_u8):
    """Exact OCP UE8M0 -> FP32 power of two: 2^(u - 127)."""
    u32 = u_u8.to(tl.uint32)
    bits = tl.where(
        u32 == 0,
        tl.full(u32.shape, 0x00400000, tl.uint32),
        u32 << 23,
    )
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _quantize_e2m1_rtne(x):
    """Exact round-ties-to-even FP32 -> E2M1 code.

    The positive grid is {0, .5, 1, 1.5, 2, 3, 4, 6}; the even codes are
    {0, 1, 2, 4, 6}, so exact midpoints round down except 0.75, 1.75 and 3.5.
    """
    bits = x.to(tl.uint32, bitcast=True)
    sign_bit = (((bits >> 31) & 0x1) << 3).to(tl.uint8)
    ax = tl.abs(x)
    magnitude = (
        (ax > 0.25).to(tl.uint8)
        + (ax >= 0.75).to(tl.uint8)
        + (ax > 1.25).to(tl.uint8)
        + (ax >= 1.75).to(tl.uint8)
        + (ax > 2.50).to(tl.uint8)
        + (ax >= 3.50).to(tl.uint8)
        + (ax > 5.00).to(tl.uint8)
    )
    return sign_bit | magnitude


@triton.jit
def _transpose_requant_mxfp4_32x32_kernel(
    w_in_ptr,  # [E, D, K // 2]  uint8, packed along K
    s_in_ptr,  # [E, D, K // 32] uint8, UE8M0 along K
    w_out_ptr,  # [E, K, D // 2]  uint8, packed along D
    s_out_ptr,  # [E, K, D // 32] uint8, UE8M0 along D
    D: tl.constexpr,
    K: tl.constexpr,
):
    """One program per 32x32 weight tile of one expert."""
    pid_d = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    pid_e = tl.program_id(2).to(tl.int64)

    offs_32 = tl.arange(0, 32).to(tl.int64)
    offs_16 = tl.arange(0, 16).to(tl.int64)

    d_idx = pid_d * 32 + offs_32
    k_byte_idx = pid_k * 16 + offs_16

    w_in_stride_e = D * (K // 2)
    w_in_stride_d = K // 2
    s_in_stride_e = D * (K // 32)
    s_in_stride_d = K // 32

    packed_in = tl.load(
        w_in_ptr
        + pid_e * w_in_stride_e
        + d_idx[:, None] * w_in_stride_d
        + k_byte_idx[None, :]
    )
    u_in = tl.load(s_in_ptr + pid_e * s_in_stride_e + d_idx * s_in_stride_d + pid_k)

    scale_in = _ue8m0_to_fp32(u_in)[:, None]
    val_even = _decode_e2m1_nibbles(packed_in & 0x0F) * scale_in
    val_odd = _decode_e2m1_nibbles((packed_in >> 4) & 0x0F) * scale_in
    tile_dk = tl.reshape(tl.join(val_even, val_odd), (32, 32))
    tile_kd = tl.trans(tile_dk)

    amax = tl.max(tl.abs(tile_kd), axis=1)
    # Smallest power-of-two scale 2^(u - 127) that keeps every value <= 6.
    target = amax * (1.0 / 6.0)
    t_bits = target.to(tl.uint32, bitcast=True)
    t_exp = ((t_bits >> 23) & 0xFF).to(tl.int32)
    t_mant = t_bits & 0x7FFFFF
    u_raw = tl.where(t_mant != 0, t_exp + 1, t_exp)
    u_raw = tl.where(t_exp == 0, 0, u_raw)
    u_out = tl.minimum(tl.maximum(u_raw, 0), 254).to(tl.uint8)
    scale_out = _ue8m0_to_fp32(u_out)[:, None]

    normed_pairs = tl.reshape(tile_kd / scale_out, (32, 16, 2))
    y_even, y_odd = tl.split(normed_pairs)
    code_even = _quantize_e2m1_rtne(y_even).to(tl.int32)
    code_odd = _quantize_e2m1_rtne(y_odd).to(tl.int32)
    packed_out = ((code_even & 0xF) | ((code_odd & 0xF) << 4)).to(tl.uint8)

    k_idx = pid_k * 32 + offs_32
    d_byte_idx = pid_d * 16 + offs_16
    tl.store(
        w_out_ptr
        + pid_e * (K * (D // 2))
        + k_idx[:, None] * (D // 2)
        + d_byte_idx[None, :],
        packed_out,
    )
    tl.store(
        s_out_ptr + pid_e * (K * (D // 32)) + k_idx * (D // 32) + pid_d,
        u_out,
    )


def transpose_requant_ergo_w2_mxfp4(
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert Ergo's routed W_down from K-packed to D-packed MXFP4.

    `[E, D, K/2]` uint8 + `[E, D, K/32]` UE8M0 scales (packed along K) become
    `[E, K, D/2]` uint8 + `[E, K, D/32]` UE8M0 scales (packed along D).
    """
    assert w2_weight.is_cuda and w2_weight.ndim == 3
    w2_u8 = w2_weight.contiguous().view(torch.uint8)
    s2_u8 = w2_weight_scale.contiguous().view(torch.uint8)

    experts, hidden, half_inter = w2_u8.shape
    inter = half_inter * 2
    assert hidden % 32 == 0 and inter % 32 == 0
    assert s2_u8.shape == (experts, hidden, inter // 32)

    packed = torch.empty(
        (experts, inter, hidden // 2), dtype=torch.uint8, device=w2_u8.device
    )
    scales = torch.empty(
        (experts, inter, hidden // 32), dtype=torch.uint8, device=w2_u8.device
    )
    grid = (hidden // 32, inter // 32, experts)
    _transpose_requant_mxfp4_32x32_kernel[grid](
        w2_u8,
        s2_u8,
        packed,
        scales,
        D=hidden,
        K=inter,
        num_warps=4,
    )
    return packed, scales


# ---------------------------------------------------------------------------
# Weight prep and the fused decode op
# ---------------------------------------------------------------------------

# One workspace per process and device: layers run sequentially on the stream,
# so a single buffer is CUDA-graph safe and avoids per-layer allocations.
_WORKSPACES: dict[tuple, torch.Tensor] = {}


def _workspace_bytes(max_pairs: int, inter: int, hidden: int, experts: int) -> int:
    """Mirror of `ergo_sparse_moe_decode_workspace_bytes` in csrc/ergo."""
    sizes = (
        (experts + 1) * 4,
        max_pairs * 4,
        max_pairs * inter * 2,
        max_pairs * inter * 4,
        max_pairs * inter * 4,
        max_pairs * hidden * 4,
        max_pairs * 4,
        max_pairs * 4,
    )
    total = 0
    for size in sizes:
        total = (total + 255) & ~255
        total += size
    return total


def max_tokens() -> int:
    import vllm.envs as envs

    return envs.VLLM_ERGO_SPARSE_DECODE_MAX_TOKENS


def _workspace(experts, max_pairs: int) -> torch.Tensor:
    key = (
        experts.w13_weight.device.index,
        max_pairs,
        experts.intermediate_size,
        experts.hidden_size,
        experts.num_local_experts,
    )
    workspace = _WORKSPACES.get(key)
    if workspace is None:
        workspace = torch.empty(
            _workspace_bytes(
                max_pairs,
                experts.intermediate_size,
                experts.hidden_size,
                experts.num_local_experts,
            ),
            dtype=torch.uint8,
            device=experts.w13_weight.device,
        )
        _WORKSPACES[key] = workspace
    return workspace


def _set_buffer(module, name: str, tensor: torch.Tensor) -> None:
    if hasattr(module, name):
        getattr(module, name).copy_(tensor)
    else:
        module.register_buffer(name, tensor, persistent=False)


def process_weights(experts) -> bool:
    """Build the sparse-decode weights before the hybrid loader swizzles W.

    Returns whether the low-batch path can run. Called from
    `ErgoHybridMoEExperts.process_weights_after_loading` before any weight
    conversion reads the checkpoint layout.
    """
    if not hasattr(torch.ops._C, "ergo_sparse_moe_decode"):
        logger.warning_once(
            "ergo sparse decode: the kernels are not built for this platform."
        )
        return False
    if experts.w13_weight.is_meta:
        return False
    hidden = experts.hidden_size
    inter = experts.intermediate_size
    if (
        experts.activation.is_gated
        or experts.activation.name != "relu2"
        or hidden % 256 != 0
        or hidden % 32 != 0
    ):
        logger.warning_once(
            "ergo sparse decode: needs non-gated ReLU^2 experts and H %% 256 == 0."
        )
        return False
    w13 = experts.w13_weight.detach()
    w13_scale = experts.w13_weight_scale.detach()
    w2 = experts.w2_weight.detach()
    w2_scale = experts.w2_weight_scale.detach()
    if (
        w13.dtype not in (torch.int8, torch.uint8)
        or w13.ndim != 3
        or tuple(w13.shape[1:]) != (inter, hidden // 2)
        or tuple(w13_scale.shape[1:]) != (inter, hidden // 32)
        or tuple(w2.shape[1:]) != (hidden, inter // 2)
        or tuple(w2_scale.shape[1:]) != (hidden, inter // 32)
    ):
        logger.warning_once(
            "ergo sparse decode: routed experts are not in the expected MXFP4 "
            "checkpoint layout."
        )
        return False

    from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

    # Same permutation the TRT-LLM-format conversion applies to W1 rows.
    perm = get_w2_permute_indices_with_cache({}, w13[0].view(torch.uint8), 128).to(
        device=w13.device, dtype=torch.int64
    )
    rows = torch.arange(inter, device=w13.device, dtype=torch.int64)
    if (
        perm.ndim != 1
        or perm.numel() != inter
        or not torch.equal(perm.sort().values, rows)
    ):
        logger.warning_once(
            "ergo sparse decode: unexpected TRT-LLM W1 row permutation."
        )
        return False

    perm_inv = torch.argsort(perm).to(torch.int32).contiguous()
    _set_buffer(experts, "_sparse_w1_perm_inv", perm_inv)
    _set_buffer(experts, "_sparse_w1_scale", w13_scale.view(torch.uint8).clone())
    packed, scales = transpose_requant_ergo_w2_mxfp4(w2, w2_scale)
    _set_buffer(experts, "_sparse_w2_packed", packed)
    _set_buffer(experts, "_sparse_w2_scale", scales)
    experts._sparse_max_tokens = max_tokens()
    # One buffer shared by every layer (they run sequentially) and allocated
    # before the first capture so graphs never allocate it. Held as a plain
    # attribute so tracing sees a module constant.
    experts._sparse_workspace = _workspace(
        experts, experts._sparse_max_tokens * experts.top_k
    )
    return True


def _sparse_moe_decode_impl(
    out: torch.Tensor,
    xq: torch.Tensor,
    xs: torch.Tensor,
    local_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w1_perm_inv: torch.Tensor,
    w1_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    norm_weights: torch.Tensor,
    workspace: torch.Tensor,
    max_pairs: int,
    num_local_experts: int,
    topk: int,
    eps: float,
    round_routes: bool,
) -> None:
    torch.ops._C.ergo_sparse_moe_decode(
        out,
        xq,
        xs,
        local_ids,
        topk_weights,
        w1,
        w1_perm_inv,
        w1_scale,
        w_down,
        w_down_scale,
        norm_weights,
        workspace,
        max_pairs,
        num_local_experts,
        topk,
        eps,
        round_routes,
    )


def _sparse_moe_decode_fake(
    out: torch.Tensor,
    xq: torch.Tensor,
    xs: torch.Tensor,
    local_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w1_perm_inv: torch.Tensor,
    w1_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    norm_weights: torch.Tensor,
    workspace: torch.Tensor,
    max_pairs: int,
    num_local_experts: int,
    topk: int,
    eps: float,
    round_routes: bool,
) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_sparse_moe_decode",
    op_func=_sparse_moe_decode_impl,
    mutates_args=["out", "workspace"],
    fake_impl=_sparse_moe_decode_fake,
)


def forward(
    experts,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """This rank's routed-expert contribution to `hidden_states`, BF16."""
    tokens = hidden_states.shape[0]
    topk = topk_ids.shape[1]
    if topk != experts.top_k:
        raise ValueError(
            f"ergo sparse decode expects top_k={experts.top_k}, got {topk}."
        )

    local_ids = topk_ids.to(torch.int32) - experts.experts_start_idx
    local_ids = torch.where(
        (local_ids >= 0) & (local_ids < experts.num_local_experts),
        local_ids,
        -1,
    ).contiguous()

    xq, xs = mxfp8_e4m3_quantize(hidden_states.contiguous(), False, 0)
    out = torch.empty(
        (tokens, experts.hidden_size),
        dtype=torch.bfloat16,
        device=experts.w13_weight.device,
    )
    torch.ops.vllm.ergo_sparse_moe_decode(
        out,
        xq.view(torch.uint8),
        xs,
        local_ids,
        topk_weights.contiguous(),
        experts.w13_weight.view(torch.uint8),
        experts._sparse_w1_perm_inv,
        experts._sparse_w1_scale,
        experts._sparse_w2_packed,
        experts._sparse_w2_scale,
        experts.post_expert_norm_scale,
        experts._sparse_workspace,
        experts._sparse_max_tokens * experts.top_k,
        experts.num_local_experts,
        topk,
        float(experts.post_expert_norm_eps),
        True,
    )
    return out
