# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 CPU ops (`vllm.models.inkling2.cpu`) against plain torch
references of the same math (the references of `test_core_ops.py`,
`test_attention.py` and `test_moe.py`). Pure torch: runs on any machine."""

import pytest
import torch

from vllm.models.inkling2.cpu import ops
from vllm.models.inkling2.cpu.experts import (
    dequant_mxfp8,
    dequant_nvfp4,
    interleaved_to_halves,
)

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


def _clip(x, threshold, eps=1e-6):
    norm = x.norm(dim=-1, keepdim=True)
    return x * (threshold / (norm + eps)).clamp(max=1.0)


@pytest.mark.parametrize("num_stack", [0, 1, 3])
@pytest.mark.parametrize("with_addend", [False, True])
@pytest.mark.parametrize("with_norm", [False, True])
def test_attn_res_matches_softmax_mix_then_norm(num_stack, with_addend, with_norm):
    torch.manual_seed(0)
    tokens, dim, num_q = 5, 256, 3
    stack = torch.randn(num_stack, tokens, dim).bfloat16()
    last = torch.randn(tokens, dim).bfloat16()
    addend = torch.randn(tokens, dim).bfloat16() if with_addend else None
    queries = torch.randn(num_q, dim) * dim**-0.5
    weight = torch.randn(num_q, dim).bfloat16() if with_norm else None

    values = torch.cat([stack, last[None]]).float()
    if addend is not None:
        values[-1] += addend.float()
    inv_rms = torch.rsqrt(values.square().mean(-1) + 1e-6)
    probs = torch.einsum("ntd,qd,nt->qtn", values, queries, inv_rms).softmax(-1)
    mix = torch.einsum("qtn,ntd->qtd", probs, values * inv_rms[..., None])
    if with_norm:
        ref = mix * torch.rsqrt(mix.square().mean(-1, keepdim=True) + 1e-6)
        ref = (ref * weight.float()[:, None]).bfloat16()
    else:
        ref = mix

    out = ops.attn_res(stack, last, addend, queries, weight, 1e-6, True)
    assert out.dtype == (torch.bfloat16 if with_norm else torch.float32)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-2)


def _dense_conv(x, weight, dyn):
    """Whole-sequence reference; static `weight` (C, W) oldest tap first,
    dynamic `weight` (W, C) newest first plus `dyn` (L, H, W)."""
    width = weight.shape[0] if dyn is not None else weight.shape[1]
    padded = torch.cat([x.new_zeros(width - 1, x.shape[1]), x]).float()
    acc = torch.zeros_like(x, dtype=torch.float32)
    for lag in range(width):
        value = padded[width - 1 - lag : width - 1 - lag + x.shape[0]]
        if dyn is None:
            w = weight[:, width - 1 - lag].float()
        else:
            head_dim = x.shape[1] // dyn.shape[1]
            w = weight[lag].float() + dyn[:, :, lag].float().repeat_interleave(
                head_dim, dim=1
            )
        acc += value * w
    scale = (width * (2 if dyn is not None else 1) + 1) ** -0.5
    return ((acc + x.float()) * scale).to(x.dtype)


# Tokens per request and step: chunked prefill, then decode.
STEPS = [[3, 7, 2, 9], [2, 6, 0, 0], [1, 1, 1, 1]]


@pytest.mark.parametrize("dynamic", [False, True])
def test_conv_chunked_matches_dense(dynamic):
    """Chunked prefill + decode over a paged, shuffled conv-state cache
    matches the convolution of each whole sequence."""
    torch.manual_seed(0)
    heads, width, block, taps = 2, 8, 4, 4
    channels, row = heads * width, 3 * width
    lengths = [sum(s[i] for s in STEPS) for i in range(4)]
    xs = [torch.randn(n, channels).bfloat16() for n in lengths]
    dyns = [torch.randn(n, heads, taps).bfloat16() for n in lengths]
    if dynamic:
        weight = torch.randn(taps, channels).bfloat16()
    else:
        weight = torch.randn(channels, taps).bfloat16()
    blocks_per_req = 8
    cache = torch.zeros(4 * blocks_per_req + 1, heads, block, row).bfloat16()
    table = (torch.randperm(4 * blocks_per_req) + 1).view(4, blocks_per_req).int()
    outs = [[] for _ in range(4)]
    done = [0] * 4
    for step in STEPS:
        reqs = [i for i in range(4) if step[i]]
        rows = [torch.arange(done[i], done[i] + step[i]) for i in reqs]
        x = torch.cat([xs[i][r] for i, r in zip(reqs, rows)])
        starts = torch.tensor([0, *[step[i] for i in reqs]]).cumsum(0)
        seq_idx = torch.repeat_interleave(
            torch.arange(len(reqs)), torch.tensor([step[i] for i in reqs])
        )
        positions = torch.cat(rows)
        slots = torch.cat(
            [
                table[i][r // block].long() * block + r % block
                for i, r in zip(reqs, rows)
            ]
        )
        kwargs = {}
        if dynamic:
            kwargs = dict(
                dyn_static=weight,
                dyn_delta=torch.cat([dyns[i][r] for i, r in zip(reqs, rows)]),
                head_dim=width,
            )
        else:
            kwargs = dict(static_weight=weight)
        y = ops.conv_taps(
            x, cache, positions, table[reqs], seq_idx.int(), slots,
            starts[seq_idx].int(), width, width, **kwargs,
        ).bfloat16()  # fmt: skip
        for j, i in enumerate(reqs):
            outs[i].append(y[starts[j] : starts[j + 1]])
            done[i] += step[i]
    for i in range(4):
        ref = _dense_conv(xs[i], weight, dyns[i] if dynamic else None)
        torch.testing.assert_close(torch.cat(outs[i]), ref, atol=0, rtol=0)


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_linear_k_groups_matches_fp32_matmul(with_bias, out_dtype):
    torch.manual_seed(0)
    x = torch.randn(5, 2304).bfloat16()
    weight = torch.randn(32, 2304).bfloat16()
    bias = torch.randn(32).bfloat16() if with_bias else None
    ref = x.double() @ weight.double().T
    if bias is not None:
        ref = ref + bias.double()
    out = ops.linear_k_groups(x, weight, out_dtype, bias)
    assert out.dtype == out_dtype
    torch.testing.assert_close(out, ref.to(out_dtype))


@pytest.mark.parametrize("with_tau", [False, True])
def test_l2_clip_rounds_before_tau(with_tau):
    torch.manual_seed(0)
    x = (torch.randn(9, 4, 32) * 8).bfloat16()
    scale = (torch.rand(4, 32) * 2).bfloat16()
    tau = 1 + torch.rand(9) if with_tau else None
    ref = _clip(x.float() * scale.float(), 22.6).bfloat16()
    if tau is not None:
        ref = (ref.float() * tau[:, None, None]).bfloat16()
    torch.testing.assert_close(ops.l2_clip(x, scale, 22.6, tau=tau), ref)


def _ref_attention(q, key_cache, value_cache, rel, seqs, block_table, scale, window):
    num_heads, num_kv_heads = q.shape[1], key_cache.shape[2]
    extent = rel.shape[-1]
    out = torch.empty(q.shape, dtype=torch.float32)
    lse = torch.empty(q.shape[:2], dtype=torch.float32)
    start = 0
    for i, (q_len, kv_len) in enumerate(seqs):
        k, v = (
            cache[block_table[i].long()]
            .flatten(0, 1)[:kv_len]
            .float()
            .repeat_interleave(num_heads // num_kv_heads, dim=1)
            for cache in (key_cache, value_cache)
        )
        qpos = torch.arange(kv_len - q_len, kv_len)
        dist = qpos[:, None] - torch.arange(kv_len)[None]
        r = rel[start : start + q_len].float().transpose(0, 1)
        idx = dist.clamp(0, extent - 1).expand(num_heads, -1, -1)
        bias = r.gather(2, idx).masked_fill(~((dist >= 0) & (dist < extent)), 0)
        qk = torch.einsum("qhd,khd->hqk", q[start : start + q_len].float(), k)
        scores = qk * scale + bias
        mask = dist < 0
        if window:
            mask |= dist > window - 1
        scores.masked_fill_(mask, float("-inf"))
        lse[start : start + q_len] = scores.logsumexp(-1).T
        out[start : start + q_len] = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)
        start += q_len
    return out, lse


@pytest.mark.parametrize("window", [0, 24])
@pytest.mark.parametrize("seqs", [[(1, 40)], [(17, 17), (1, 70), (5, 33)]])
def test_rel_attention_matches_reference(window, seqs):
    torch.manual_seed(0)
    heads, kv_heads, dim, extent, block = 6, 2, 32, 16, 8
    total_q = sum(q for q, _ in seqs)
    q = torch.randn(total_q, heads, dim).bfloat16()
    rel = torch.randn(total_q, heads, extent)
    blocks_per_seq = 16
    key_cache = torch.randn(len(seqs) * blocks_per_seq, block, kv_heads, dim).bfloat16()
    value_cache = torch.randn_like(key_cache)
    table = torch.randperm(len(seqs) * blocks_per_seq).view(len(seqs), -1).int()
    ref_out, ref_lse = _ref_attention(
        q, key_cache, value_cache, rel, seqs, table, dim**-0.5, window
    )
    start = 0
    for i, (q_len, kv_len) in enumerate(seqs):
        out, lse = ops.rel_attention(
            q[start : start + q_len], rel[start : start + q_len], key_cache,
            value_cache, table[i], kv_len, dim**-0.5, window, q_chunk=7,
        )  # fmt: skip
        torch.testing.assert_close(out, ref_out[start : start + q_len])
        torch.testing.assert_close(lse, ref_lse[start : start + q_len])
        start += q_len


def _torch_select_experts(logits, bias, topk, route_scale):
    ids = (logits.sigmoid() + bias).topk(topk, dim=-1).indices
    selected = torch.nn.functional.logsigmoid(logits.gather(1, ids))
    return selected.softmax(-1) * route_scale, ids


def test_moe_matches_reference():
    """BF16 experts on `[gate | up]` halves match the per-token reference on
    the checkpoint's interleaved rows."""
    torch.manual_seed(0)
    tokens, hidden, inter, experts, topk = 7, 64, 32, 16, 8
    x = torch.randn(tokens, hidden).bfloat16()
    gate_w = (torch.randn(experts, hidden) * 0.3).bfloat16()
    gate_b = torch.randn(experts) * 0.1
    w13 = (torch.randn(experts, 2 * inter, hidden) * 0.2).bfloat16()  # interleaved
    w2 = (torch.randn(experts, hidden, inter) * 0.2).bfloat16()

    ids, weights = ops.select_experts(x, gate_w, gate_b, topk, 8.0)
    ref_w, ref_ids = _torch_select_experts(
        x.float() @ gate_w.float().T, gate_b, topk, 8.0
    )
    torch.testing.assert_close(ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, ref_w)

    out = ops.moe_bf16(x, interleaved_to_halves(w13), w2, ids, weights, 4.0, 25.0)
    ref = torch.zeros(tokens, hidden, dtype=torch.float64)
    for t in range(tokens):
        for s in range(topk):
            e = ids[t, s].item()
            gate_up = (x[t : t + 1].double() @ w13[e].double().T).bfloat16().double()
            gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
            act = (
                4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
                * 25.0 * torch.tanh(up / 25.0) * weights[t, s]
            )  # fmt: skip
            ref[t] += (
                (act.bfloat16().double() @ w2[e].double().T).bfloat16()[0].double()
            )
    torch.testing.assert_close(
        out.float(), ref.bfloat16().float(), atol=2e-2, rtol=2e-2
    )


def test_expert_dequantization():
    torch.manual_seed(0)
    e, n, k = 3, 8, 64
    packed = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(e, n, k // 16) * 4 + 0.1).to(torch.float8_e4m3fn)
    amax, denominator = torch.rand(e) + 0.5, torch.tensor([2688.0])
    lut = torch.tensor(E2M1)
    vals = torch.stack([lut[(packed & 0xF).long()], lut[(packed >> 4).long()]], -1)
    ref = vals.flatten(-2) * scale.float().repeat_interleave(16, -1)
    ref = ref * (amax / denominator)[:, None, None]
    torch.testing.assert_close(dequant_nvfp4(packed, scale, amax, denominator), ref)

    w8 = torch.randn(e, n, k).to(torch.float8_e4m3fn)
    s8 = torch.randint(110, 140, (e, n, k // 32), dtype=torch.uint8)
    ref8 = w8.float() * torch.exp2(s8.float() - 127).repeat_interleave(32, -1)
    torch.testing.assert_close(dequant_mxfp8(w8, s8), ref8, atol=0, rtol=0)

    rows = torch.arange(2 * n).view(1, 2 * n, 1).expand(e, -1, 4)
    halves = interleaved_to_halves(rows)
    assert halves[0, :n, 0].tolist() == list(range(0, 2 * n, 2))
    assert halves[0, n:, 0].tolist() == list(range(1, 2 * n, 2))
