# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated activation fused with dynamic per-token FP8 quantization.

Replaces `silu_and_mul` or `gelu_tanh_and_mul` followed by
`scaled_fp8_quant(use_per_token_if_dynamic=True)` in the MoE experts when the second
GEMM takes per-token-quantized activations (for example PTPC-FP8). Under expert
parallelism the first GEMM only writes the rows whose expert is local. This kernel
reads the same `expert_map[topk_ids]` mask and skips the other rows instead of
activating and quantizing them. The second GEMM and the finalize never read those
rows.
"""

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# The scale floor of `dynamic_per_token_scaled_fp8_quant`, so the scales match the
# unfused path. Defined here so that changes to `QuantFP8` do not move this kernel.
_FP8_MIN_SCALING_FACTOR = 1.0 / (get_fp8_min_max()[1] * 512.0)


@triton.jit
def _silu_mul_token_quant_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    num_experts,
    H,
    stride_x,
    stride_q,
    fp8_max,
    min_scale,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
    GELU_TANH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_MASK:
        # Same rule as `moe_align_block_size`: ids outside [0, num_experts) are
        # dropped without reading `expert_map`.
        expert = tl.load(topk_ids_ptr + row)
        if (expert < 0) | (expert >= num_experts):
            return
        if tl.load(expert_map_ptr + expert) < 0:
            return
    offs = tl.arange(0, BLOCK)
    m = offs < H
    x_row = x_ptr + row * stride_x
    gate = tl.load(x_row + offs, mask=m, other=0.0).to(tl.float32)
    up = tl.load(x_row + H + offs, mask=m, other=0.0).to(tl.float32)
    # Round where `silu_and_mul` does, after the SiLU and after the product, so the
    # scales and FP8 values match the unfused path bit for bit in bf16. In fp16 an
    # FP8 value can differ by one step (`tl.sigmoid` takes a reciprocal where
    # `silu_and_mul` divides), and a product past the fp16 range saturates instead
    # of becoming inf.
    dt = x_ptr.dtype.element_ty
    if GELU_TANH:
        # 0.5 * x * (1 + tanh(z)) == x * sigmoid(2 * z). `gelu_tanh_and_mul` calls
        # tanhf, so the activation can differ from it in the last float32 bit and,
        # rarely, by one step after rounding.
        inner = 0.7978845608028654 * (gate + 0.044715 * (gate * gate * gate))
        activated = (gate * tl.sigmoid(2.0 * inner)).to(dt).to(tl.float32)
    else:
        activated = (gate * tl.sigmoid(gate)).to(dt).to(tl.float32)
    act = (activated * up).to(dt).to(tl.float32)
    amax = tl.max(tl.where(m, tl.abs(act), 0.0), axis=0)
    scale = tl.maximum(amax / fp8_max, min_scale)
    q = tl.clamp(act / scale, -fp8_max, fp8_max)
    tl.store(q_ptr + row * stride_q + offs, q.to(q_ptr.dtype.element_ty), mask=m)
    tl.store(scale_ptr + row, scale)


def silu_mul_token_quant(
    x: torch.Tensor,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    num_experts: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    gelu_tanh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SiLU-and-mul of `x` (`[rows, 2H]`, gate then up), quantized to FP8 per row.

    `gelu_tanh` applies the tanh-approximated GELU to the gate instead of SiLU.

    Returns the FP8 activation `[rows, H]` and float32 scales `[rows, 1]`. With
    `topk_ids` (`[rows]` once flattened) and `expert_map`, rows routed to a remote
    expert, or to an id outside `[0, num_experts)`, are skipped and their outputs are
    left untouched. `num_experts` defaults to `expert_map.numel()`. `out` optionally
    supplies the two output tensors.
    """
    assert x.dim() == 2 and x.stride(-1) == 1 and x.size(1) % 2 == 0
    rows, H = x.size(0), x.size(1) // 2
    _, fp8_max = get_fp8_min_max()
    if out is None:
        q = torch.empty((rows, H), dtype=current_platform.fp8_dtype(), device=x.device)
        scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    else:
        q, scale = out
        assert q.shape == (rows, H) and q.stride(-1) == 1
        assert q.dtype == current_platform.fp8_dtype()
        assert scale.shape == (rows, 1) and scale.dtype == torch.float32
        assert scale.is_contiguous()
    if rows == 0:
        return q, scale
    has_mask = False
    ids = emap = x
    if topk_ids is not None and expert_map is not None:
        has_mask = True
        ids, emap = topk_ids.reshape(-1), expert_map
        if num_experts is None:
            num_experts = expert_map.numel()
        assert num_experts <= expert_map.numel()
    _silu_mul_token_quant_kernel[(rows,)](
        x,
        q,
        scale,
        ids,
        emap,
        num_experts or 0,
        H,
        x.stride(0),
        q.stride(0),
        fp8_max,
        _FP8_MIN_SCALING_FACTOR,
        HAS_MASK=has_mask,
        BLOCK=triton.next_power_of_2(H),
        GELU_TANH=gelu_tanh,
        num_warps=4 if H <= 1024 else 8,
    )
    return q, scale
