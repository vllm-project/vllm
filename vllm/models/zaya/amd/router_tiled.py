# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused ZAYA1 top-1 router tail for AMD (gfx942: 64 KiB of LDS). The same math
as `nvidia/router.py`'s `_router_tail_kernel`, but each R x R weight is streamed
in BLOCK_N-column chunks (R x BLOCK_N bf16 = 32 KiB at R=256, BLOCK_N=64), with
the activations staged through a per-program scratch row block between layers.
One launch per layer."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.jit
def _router_tail_tiled_kernel(
    hidden_ptr,
    states_ptr,
    states_scale_ptr,
    norm_ptr,
    fc1_w_ptr,
    fc1_b_ptr,
    fc2_w_ptr,
    fc2_b_ptr,
    out_w_ptr,
    bias_ptr,
    routing_ptr,
    router_hidden_ptr,
    scratch_ptr,
    num_tokens,
    eps,
    R: tl.constexpr,
    CLASSES: tl.constexpr,
    CLASSES_PAD: tl.constexpr,
    USE_EDA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mrow = m < num_tokens
    mask = mrow[:, None]
    r = tl.arange(0, R)
    c = tl.arange(0, CLASSES_PAD)
    nn = tl.arange(0, BLOCK_N)
    offs = m.to(tl.int64)[:, None] * R + r[None, :]
    x = tl.load(hidden_ptr + offs, mask=mask, other=0.0)
    dtype = x.dtype
    x = x.to(tl.float32)
    if USE_EDA:
        st = tl.load(states_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x += st * tl.load(states_scale_ptr + r).to(tl.float32)[None, :]
    tl.store(router_hidden_ptr + offs, x.to(dtype), mask=mask)
    inv = tl.rsqrt(tl.sum(x * x, 1) / R + eps)
    x = x * inv[:, None] * tl.load(norm_ptr + r).to(tl.float32)[None, :]
    xb = x.to(dtype)
    # Scratch rows of this program: [BLOCK_M, R] in dtype
    sc = scratch_ptr + (pid * BLOCK_M + tl.arange(0, BLOCK_M))[:, None].to(tl.int64) * R
    # fc1: h[:, n] = gelu(x @ W1[n, :]^T + b1[n]), W1 is nn.Linear [out, in]
    for n0 in tl.static_range(0, R, BLOCK_N):
        w = tl.load(
            fc1_w_ptr + r[:, None] + (n0 + nn)[None, :] * R
        )  # [R(in), BLOCK_N(out)]
        h = tl.dot(xb, w) + tl.load(fc1_b_ptr + n0 + nn).to(tl.float32)[None, :]
        tl.store(sc + (n0 + nn)[None, :], _gelu(h).to(dtype))
    tl.debug_barrier()
    hb = tl.load(sc + r[None, :])
    tl.debug_barrier()
    for n0 in tl.static_range(0, R, BLOCK_N):
        w = tl.load(fc2_w_ptr + r[:, None] + (n0 + nn)[None, :] * R)
        h = tl.dot(hb, w) + tl.load(fc2_b_ptr + n0 + nn).to(tl.float32)[None, :]
        tl.store(sc + (n0 + nn)[None, :], _gelu(h).to(dtype))
    tl.debug_barrier()
    hb = tl.load(sc + r[None, :])
    w_out = tl.load(
        out_w_ptr + r[:, None] + c[None, :] * R, mask=(c < CLASSES)[None, :], other=0.0
    )
    logits = tl.dot(hb, w_out)
    logits = tl.where((c < CLASSES)[None, :], logits, float("-inf"))
    e = tl.exp(logits - tl.max(logits, 1)[:, None])
    probs = e / tl.sum(e, 1)[:, None]
    biased = probs + tl.load(bias_ptr + c, mask=c < CLASSES, other=0.0)[None, :]
    biased = tl.where((c < CLASSES)[None, :], biased, float("-inf"))
    index = tl.minimum(tl.argmax(biased, 1), CLASSES - 1)
    weight = tl.sum(tl.where(c[None, :] == index[:, None], probs, 0.0), 1)
    skip = index == CLASSES - 1
    weight = tl.where(skip, 0.0, weight)
    index = tl.where(skip, 0, index)
    tl.store(routing_ptr + m, weight, mask=mrow)
    tl.store(
        routing_ptr + num_tokens + m,
        index.to(tl.int32).to(tl.float32, bitcast=True),
        mask=mrow,
    )


_SCRATCH: dict[tuple, torch.Tensor] = {}


def router_tail_tiled(
    hidden,
    router_states,
    router_states_scale,
    norm_weight,
    fc1_weight,
    fc1_bias,
    fc2_weight,
    fc2_bias,
    out_weight,
    balancing_biases,
    eps,
    routing,
    router_hidden,
    block_m=16,
    block_n=64,
):
    T, R = hidden.shape
    classes = balancing_biases.shape[0]
    grid = triton.cdiv(T, block_m)
    key = (hidden.device, hidden.dtype, R)
    need = grid * block_m * R
    buf = _SCRATCH.get(key)
    if buf is None or buf.numel() < need:
        buf = _SCRATCH[key] = torch.empty(
            max(need, 8192 * R), device=hidden.device, dtype=hidden.dtype
        )
    _router_tail_tiled_kernel[(grid,)](
        hidden,
        hidden if router_states is None else router_states,
        hidden if router_states_scale is None else router_states_scale,
        norm_weight,
        fc1_weight,
        fc1_bias,
        fc2_weight,
        fc2_bias,
        out_weight,
        balancing_biases,
        routing,
        router_hidden,
        buf,
        T,
        eps,
        R=R,
        CLASSES=classes,
        CLASSES_PAD=max(triton.next_power_of_2(classes), 16),
        USE_EDA=router_states is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=1,
    )
