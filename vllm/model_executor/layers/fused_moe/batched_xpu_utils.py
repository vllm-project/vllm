# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-only routing and valid-row activation for native batched XPU experts."""

import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _token_slots(
    ids,
    slots,
    counts,
    T: tl.constexpr,
    TOPK: tl.constexpr,
    IDS_STRIDE: tl.constexpr,
    IDS_K_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    K_BLOCK: tl.constexpr,
):
    expert = tl.program_id(0)
    token = tl.arange(0, BLOCK)
    k = tl.arange(0, K_BLOCK)
    prefix = 0
    for start in range(tl.cdiv(T, BLOCK)):
        rows = start * BLOCK + token
        selected = tl.load(
            ids + rows[:, None] * IDS_STRIDE + k[None, :] * IDS_K_STRIDE,
            (rows[:, None] < T) & (k[None, :] < TOPK),
            other=-1,
        )
        hit = tl.sum((selected == expert).to(tl.int32), axis=1) > 0
        offset = tl.cumsum(hit.to(tl.int32)) - 1 + prefix
        tl.store(
            slots + expert.to(tl.int64) * T + rows,
            tl.where(hit, offset, -1),
            rows < T,
        )
        prefix += tl.sum(hit.to(tl.int32))
    tl.store(counts + expert, prefix)


def batched_xpu_token_slots(
    topk_ids: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, topk = topk_ids.shape
    slots = torch.empty(
        (num_experts, tokens), device=topk_ids.device, dtype=torch.int32
    )
    counts = torch.empty(num_experts, device=topk_ids.device, dtype=torch.int32)
    _token_slots[(num_experts,)](
        topk_ids,
        slots,
        counts,
        tokens,
        topk,
        *topk_ids.stride(),
        min(256, triton.next_power_of_2(max(1, tokens))),
        triton.next_power_of_2(topk),
    )
    return slots, counts


@triton.jit
def _pack(
    input,
    output,
    ids,
    slots,
    T: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    INPUT_STRIDE: tl.constexpr,
    INPUT_K_STRIDE: tl.constexpr,
    IDS_STRIDE: tl.constexpr,
    IDS_K_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        input + token * INPUT_STRIDE + col * INPUT_K_STRIDE, col < K, other=0
    )
    for k in range(TOPK):
        expert = tl.load(ids + token * IDS_STRIDE + k * IDS_K_STRIDE)
        row = tl.load(slots + expert.to(tl.int64) * T + token, expert >= 0, other=-1)
        offset = (expert.to(tl.int64) * T + row) * K + col
        tl.store(output + offset, values, (expert >= 0) & (col < K))


def batched_xpu_pack(
    input: torch.Tensor, topk_ids: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, hidden = input.shape
    slots, counts = batched_xpu_token_slots(topk_ids, num_experts)
    output = torch.empty(
        (num_experts, tokens, hidden), device=input.device, dtype=input.dtype
    )
    if tokens:
        _pack[(tokens, triton.cdiv(hidden, 512))](
            input,
            output,
            topk_ids,
            slots,
            tokens,
            hidden,
            topk_ids.size(1),
            *input.stride(),
            *topk_ids.stride(),
            512,
        )
    return output, counts


@triton.jit
def _combine(
    input,
    output,
    ids,
    weights,
    slots,
    T: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    IDS_STRIDE: tl.constexpr,
    IDS_K_STRIDE: tl.constexpr,
    WEIGHT_STRIDE: tl.constexpr,
    WEIGHT_K_STRIDE: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    OUTPUT_K_STRIDE: tl.constexpr,
    APPLY_WEIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for k in range(TOPK):
        expert = tl.load(ids + token * IDS_STRIDE + k * IDS_K_STRIDE)
        row = tl.load(slots + expert.to(tl.int64) * T + token, expert >= 0, other=-1)
        value = tl.load(
            input + (expert.to(tl.int64) * T + row) * K + col,
            (expert >= 0) & (col < K),
            other=0,
        )
        if APPLY_WEIGHT:
            weight = tl.load(weights + token * WEIGHT_STRIDE + k * WEIGHT_K_STRIDE)
            # Match the native batched path's BF16/FP16 weighted products.
            weight = weight.to(value.dtype)
            value = (value.to(tl.float32) * weight.to(tl.float32)).to(value.dtype)
        total += value.to(tl.float32)
    tl.store(output + token * OUTPUT_STRIDE + col * OUTPUT_K_STRIDE, total, col < K)


def batched_xpu_combine(
    output: torch.Tensor,
    expert_output: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    apply_router_weight_on_input: bool,
) -> None:
    tokens, hidden = output.shape
    if tokens:
        slots, _ = batched_xpu_token_slots(topk_ids, expert_output.size(0))
        _combine[(tokens, triton.cdiv(hidden, 512))](
            expert_output,
            output,
            topk_ids,
            topk_weights,
            slots,
            tokens,
            hidden,
            topk_ids.size(1),
            *topk_ids.stride(),
            *topk_weights.stride(),
            *output.stride(),
            not apply_router_weight_on_input,
            512,
        )


@triton.jit
def _activation(
    input,
    output,
    counts,
    T: tl.constexpr,
    N: tl.constexpr,
    ACT: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS: tl.constexpr,
):
    expert = tl.program_id(0)
    count = tl.load(counts + expert).to(tl.int64)
    for block in range(tl.program_id(1), tl.cdiv(count * N, BLOCK), GROUPS):
        index = block * BLOCK + tl.arange(0, BLOCK)
        row, col = index // N, index % N
        base = (expert.to(tl.int64) * T + row) * 2 * N + col
        x = tl.load(input + base, row < count, other=0).to(tl.float32)
        y = tl.load(input + base + N, row < count, other=0).to(tl.float32)
        if ACT == "silu":
            activated = x / (1.0 + tl.exp(-x))
        elif ACT == "gelu":
            activated = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
        else:
            inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
            activated = 0.5 * x * (1.0 + tldevice.tanh(inner))
        # SYCL rounds the activation before multiplying by the up projection.
        activated = activated.to(output.dtype.element_ty).to(tl.float32)
        tl.store(
            output + (expert.to(tl.int64) * T + row) * N + col,
            activated * y,
            row < count,
        )


def batched_xpu_activation(
    output: torch.Tensor,
    input: torch.Tensor,
    counts: torch.Tensor,
    activation: MoEActivation,
) -> None:
    if activation not in (
        MoEActivation.SILU,
        MoEActivation.GELU,
        MoEActivation.GELU_TANH,
    ):
        raise ValueError(f"Unsupported native batched XPU activation: {activation}")
    experts, capacity, intermediate = output.shape
    if capacity:
        groups = min(32, triton.cdiv(capacity * intermediate, 512))
        _activation[(experts, groups)](
            input,
            output,
            counts,
            capacity,
            intermediate,
            activation.value,
            512,
            groups,
            enable_fp_fusion=False,
        )
