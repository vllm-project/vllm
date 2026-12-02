# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 DSpark draft components on XPU against torch ports of the
reference implementation (the tests of `tests/models/inkling2/test_dspark.py`
plus the draft's RoPE, SiLU and fused add + RMSNorm). The draft block
attention is tested in `test_attention.py`."""

import pytest
import torch

from tests.models.inkling2.xpu.utils import DEVICE, requires_xpu
from vllm.models.inkling2.configs import Inkling2DSparkConfig
from vllm.models.inkling2.xpu.dspark import (
    Inkling2MarkovHead,
    _RMSNorm,
    check_draft_kv_cache_dtype,
)
from vllm.models.inkling2.xpu.ops import dspark as dspark_ops
from vllm.models.inkling2.xpu.ops.dspark import (
    add_softcap,
    markov_gate,
    mix_rmsnorm,
    qk_norm_rope_,
    rope_,
    silu_and_mul,
)

pytestmark = requires_xpu


@pytest.mark.parametrize("rows,taps,width", [(1, 3, 128), (17, 8, 4608)])
@pytest.mark.parametrize("strided", [False, True])
def test_mix_rmsnorm_rounds_once(rows, taps, width, strided):
    g = torch.Generator().manual_seed(851)
    features = torch.randn(rows, taps, width * 2, generator=g).bfloat16().to(DEVICE)
    features = features[..., ::2] if strided else features[..., :width]
    alpha = torch.randn(taps, generator=g).softmax(-1).bfloat16().to(DEVICE)
    weight = (0.5 + torch.rand(width, generator=g)).bfloat16().to(DEVICE)
    mixed = (features.float() * alpha.float()[:, None]).sum(1)
    ref = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6)
    ref = (ref * weight.float()).bfloat16()
    out = mix_rmsnorm(features, alpha, weight, 1e-6)
    torch.testing.assert_close(out, ref, atol=0, rtol=1e-2)


def test_markov_head_fold_and_softcapped_logits(dist_init, default_vllm_config):
    """The rank-r latent goes through `hidden_out` and the LM head folded
    once in fp64; step logits are softcap(bf16(base + bias)); the recurrent
    gating rounds as the reference's torch ops."""
    g = torch.Generator().manual_seed(852)
    width, rank, vocab, cap = 128, 32, 256, 30.0

    def normal(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).bfloat16().to(DEVICE)

    config = Inkling2DSparkConfig(
        hidden_size=width, markov_rank=rank, padded_vocab_size=vocab, rms_norm_eps=1e-6
    )
    with torch.device(DEVICE):
        head = Inkling2MarkovHead(config).bfloat16()
    head.hidden_out.weight.data = normal(width, rank, scale=0.03)
    head.hidden_out.bias.data = normal(width, scale=0.03)
    lm_head = normal(vocab, width, scale=0.03)
    head.fold(lm_head)
    projection = lm_head.double() @ head.hidden_out.weight.double()
    assert torch.equal(head.fold_weight, projection.bfloat16())
    assert torch.equal(
        head.fold_bias, (lm_head.double() @ head.hidden_out.bias.double()).bfloat16()
    )
    # A refold after a weight update refills the same tensors (XPU graphs).
    pointers = head.fold_weight.data_ptr(), head.fold_bias.data_ptr()
    lm_head.copy_(normal(vocab, width, scale=0.03))
    head.fold(lm_head)
    assert (head.fold_weight.data_ptr(), head.fold_bias.data_ptr()) == pointers
    projection = lm_head.double() @ head.hidden_out.weight.double()
    assert torch.equal(head.fold_weight, projection.bfloat16())

    base, bias = normal(3, vocab, scale=20.0), normal(3, vocab)
    ref = ((base + bias).float() / cap).tanh().mul(cap).bfloat16()
    torch.testing.assert_close(add_softcap(base, bias, cap), ref, atol=0, rtol=1e-2)

    # The fused gating matches the reference's bf16 torch ops bitwise.
    raw = torch.randn(512, 3 * rank, generator=g).mul(4).to(DEVICE)
    state = normal(512, rank)
    gate_raw, cand_raw, out_raw = raw.bfloat16().chunk(3, dim=-1)
    gate = torch.sigmoid(gate_raw)
    new_state, latent = markov_gate(raw, state)
    assert torch.equal(new_state, gate * state + (1.0 - gate) * torch.tanh(cand_raw))
    assert torch.equal(latent, torch.tanh(out_raw))


def test_markov_head_step_matches_fp32_reference(dist_init, default_vllm_config):
    """`context` + `step`: the `[hidden, f_rnn]` and `[state, previous]`
    columns of `rnn_proj` in fp32 (the fp32-output GEMMs), then the gating
    and the folded TP-local bias."""
    g = torch.Generator().manual_seed(853)
    width, rank, vocab, reqs, steps = 128, 32, 256, 3, 7

    def normal(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).bfloat16().to(DEVICE)

    config = Inkling2DSparkConfig(
        hidden_size=width, markov_rank=rank, padded_vocab_size=vocab, rms_norm_eps=1e-6
    )
    with torch.device(DEVICE):
        head = Inkling2MarkovHead(config).bfloat16()
    head.markov_w1.weight.data = normal(vocab, rank)
    head.rnn_proj.weight.data = normal(3 * rank, 2 * rank + 2 * width, scale=0.05)
    head.rnn_proj.bias.data = normal(3 * rank, scale=0.05)
    head.hidden_out.weight.data = normal(width, rank, scale=0.03)
    head.hidden_out.bias.data = normal(width, scale=0.03)
    head.fold(normal(vocab, width, scale=0.03))
    head.rnn_bias = head.rnn_proj.bias.float()

    hidden, f_rnn = normal(reqs * steps, width), normal(reqs, width)
    context = head.context(hidden, f_rnn)
    assert context.shape == (steps, reqs, 3 * rank)
    assert context.dtype == torch.float32
    weight = head.rnn_proj.weight.float()
    inputs = torch.cat(
        [hidden.view(reqs, steps, width).transpose(0, 1), f_rnn.expand(steps, -1, -1)],
        dim=-1,
    ).float()
    ref = inputs @ weight[:, 2 * rank :].T + head.rnn_proj.bias.float()
    torch.testing.assert_close(context, ref, atol=1e-3, rtol=1e-3)

    state = normal(reqs, rank)
    prev = torch.tensor([3, 0, 255], device=DEVICE)
    new_state, bias = head.step(state, prev, context[0])
    step_in = torch.cat([state, head.markov_w1.weight[prev]], -1).float()
    raw = step_in @ weight[:, : 2 * rank].T + context[0]
    ref_state, latent = markov_gate(raw, state)
    torch.testing.assert_close(new_state, ref_state, atol=1e-2, rtol=1e-2)
    ref_bias = latent.float() @ head.fold_weight.float().T + head.fold_bias.float()
    assert bias.dtype == torch.bfloat16 and bias.shape == (reqs, vocab)
    torch.testing.assert_close(bias.float(), ref_bias, atol=2e-2, rtol=2e-2)


def _neox_rope(x, positions, cos_sin):
    half = x.shape[-1] // 2
    cos, sin = cos_sin[positions].float().chunk(2, -1)
    x1, x2 = x.float().chunk(2, -1)
    cos, sin = cos[:, None, :half], sin[:, None, :half]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


def _cos_sin(max_pos, dim):
    inv = 1.0 / (1e6 ** (torch.arange(0, dim, 2).float() / dim))
    freqs = torch.outer(torch.arange(max_pos).float(), inv)
    return torch.cat([freqs.cos(), freqs.sin()], -1).to(DEVICE)


@pytest.mark.parametrize("tokens", [1, 24])
def test_qk_norm_rope_matches_reference(tokens):
    """Per-head Q/K RMSNorm rounded to bf16, then neox RoPE, in place on
    the fused `qkv`; V is untouched."""
    g = torch.Generator().manual_seed(855)
    heads, kv_heads, dim = 8, 2, 128
    qkv = torch.randn(tokens, (heads + 2 * kv_heads) * dim, generator=g)
    qkv = qkv.bfloat16().to(DEVICE)
    positions = torch.randint(0, 4096, (tokens,), generator=g).to(DEVICE)
    q_w = (0.5 + torch.rand(dim, generator=g)).bfloat16().to(DEVICE)
    k_w = (0.5 + torch.rand(dim, generator=g)).bfloat16().to(DEVICE)
    cos_sin = _cos_sin(4096, dim)

    def norm(x, w):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w.float()

    q, k, v = qkv.split([heads * dim, kv_heads * dim, kv_heads * dim], -1)
    ref_q = _neox_rope(
        norm(q.view(tokens, heads, dim), q_w).bfloat16(), positions, cos_sin
    )
    ref_k = _neox_rope(
        norm(k.view(tokens, kv_heads, dim), k_w).bfloat16(), positions, cos_sin
    )
    ref_v = v.clone()
    qk_norm_rope_(qkv, positions, q_w, k_w, cos_sin, heads, kv_heads, 1e-6)
    q, k, v = qkv.split([heads * dim, kv_heads * dim, kv_heads * dim], -1)
    torch.testing.assert_close(
        q.view(tokens, heads, dim).float(), ref_q, atol=2e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        k.view(tokens, kv_heads, dim).float(), ref_k, atol=2e-2, rtol=1e-2
    )
    assert torch.equal(v, ref_v)


def test_rope_matches_reference():
    g = torch.Generator().manual_seed(856)
    x = torch.randn(37, 2, 128, generator=g).bfloat16().to(DEVICE)
    positions = torch.randint(0, 4096, (37,), generator=g).to(DEVICE)
    cos_sin = _cos_sin(4096, 128)
    ref = _neox_rope(x, positions, cos_sin)
    rope_(x, positions, cos_sin)
    torch.testing.assert_close(x.float(), ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("tokens,width", [(1, 512), (40, 3072)])
def test_silu_and_mul_rounds_once(tokens, width):
    g = torch.Generator().manual_seed(857)
    x = torch.randn(tokens, 2 * width, generator=g).mul(3).bfloat16().to(DEVICE)
    gate, up = x.float().chunk(2, -1)
    ref = (gate / (1 + torch.exp(-gate)) * up).bfloat16()
    torch.testing.assert_close(silu_and_mul(x), ref, atol=0, rtol=1e-2)


@pytest.mark.parametrize("rows", [8, 300])
def test_rms_norm_fused_add_matches_flashinfer_semantics(rows):
    """`_RMSNorm(x, residual)`: in place, `residual += x` (rounded once to
    bf16) and `x = norm(x + residual)` from the unrounded fp32 sum, as
    flashinfer's `fused_add_rmsnorm`; without a residual a plain RMSNorm."""
    g = torch.Generator().manual_seed(858)
    dim = 2304
    norm = _RMSNorm(dim, 1e-6).to(DEVICE, torch.bfloat16)
    norm.weight.copy_(0.5 + torch.rand(dim, generator=g))
    x = torch.randn(rows, dim, generator=g).bfloat16().to(DEVICE)
    residual = torch.randn(rows, dim, generator=g).bfloat16().to(DEVICE)
    exact = x.double() + residual.double()
    ref_res = exact.bfloat16()
    exact = exact * torch.rsqrt(exact.square().mean(-1, keepdim=True) + 1e-6)
    exact = (exact * norm.weight.double()).bfloat16()

    x_in, res_in = x.clone(), residual.clone()
    out = norm(x_in, res_in)
    assert out.data_ptr() == x_in.data_ptr()
    assert torch.equal(res_in, ref_res)
    torch.testing.assert_close(out, exact, atol=0, rtol=2**-7)

    plain = residual.double()
    plain = plain * torch.rsqrt(plain.square().mean(-1, keepdim=True) + 1e-6)
    plain = (plain * norm.weight.double()).bfloat16()
    torch.testing.assert_close(norm(residual), plain, atol=0, rtol=2**-7)


def test_dspark_kernels_reuse_jit_across_batches():
    """Draft batches of any request count (1, 3, 16, 17 blocks or rows)
    reuse the kernels compiled for the first: the launches vary only their
    grids with the batch."""
    device = torch.accelerator.current_device_index()
    kernels = (
        dspark_ops._mix_rmsnorm_kernel,
        dspark_ops._qk_norm_rope_kernel,
        dspark_ops._silu_and_mul_kernel,
        dspark_ops._add_softcap_kernel,
        dspark_ops._markov_gate_kernel,
    )
    caches = [kernel.device_caches[device][0] for kernel in kernels]
    for cache in caches:
        cache.clear()
    hidden, heads, kv_heads, dim, vocab, rank = 512, 8, 2, 128, 1024, 32
    cos_sin = _cos_sin(4096, dim)
    w = torch.ones(hidden, device=DEVICE).bfloat16()
    hw = torch.ones(dim, device=DEVICE).bfloat16()
    alpha = torch.full((2,), 0.5, device=DEVICE).bfloat16()
    logits = torch.randn(17, 7, vocab, device=DEVICE).bfloat16()

    added = []
    for rows in (16, 1, 3, 17):
        before = [len(cache) for cache in caches]
        features = torch.randn(rows, 2 * hidden, device=DEVICE).bfloat16()
        mix_rmsnorm(features.view(rows, 2, hidden), alpha, w, 1e-6)
        qkv = torch.randn(rows * 8, (heads + 2 * kv_heads) * dim, device=DEVICE)
        positions = torch.arange(rows * 8, device=DEVICE)
        qk_norm_rope_(qkv.bfloat16(), positions, hw, hw, cos_sin, heads, kv_heads, 1e-6)
        silu_and_mul(torch.randn(rows * 8, 1024, device=DEVICE).bfloat16())
        add_softcap(logits[:rows, rows % 7], logits[:rows, 0], 30.0)
        raw = torch.randn(rows, 3 * rank, device=DEVICE)
        markov_gate(raw, torch.zeros(rows, rank, device=DEVICE).bfloat16())
        added.append([len(cache) - n for cache, n in zip(caches, before)])

    assert added == [[1] * 5, [0] * 5, [0] * 5, [0] * 5], added


@pytest.mark.parametrize("dtype", ["fp8", "fp8_e4m3", "fp8_e5m2", "float16"])
def test_draft_kv_cache_dtype_other_than_bf16_is_rejected(dtype):
    """The draft attention is BF16 only, so another draft KV dtype fails at
    init with a message, not mid-forward."""
    with pytest.raises(NotImplementedError, match="draft KV cache in BF16"):
        check_draft_kv_cache_dtype(dtype)
