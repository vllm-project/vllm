# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU Triton kernels of Ergo (`vllm/models/ergo/xpu/ops`) against fp32
torch references at Ergo's shapes, and the descriptor path against the
pointer path."""

import pytest
import torch

from tests.models.ergo.xpu.utils import (
    DEVICE,
    EPS,
    HEAD_DIM,
    HIDDEN,
    NUM_HEADS,
    NUM_KV_HEADS,
    ROPE_THETA,
    ref_qk_norm_rope,
    ref_residual_norm,
    requires_xpu,
    residual_coefficients,
    rms_norm,
)

pytestmark = requires_xpu


def _cos_sin_cache(max_pos: int) -> torch.Tensor:
    """The fp32 (cos | sin) cache `get_rope` builds for Ergo's local layers."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    rope = get_rope(
        HEAD_DIM,
        max_position=max_pos,
        is_neox_style=False,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        dtype=torch.float32,
    )
    return rope.cos_sin_cache.to(DEVICE)


# TP 1 and TP 8 head counts per rank.
@pytest.mark.parametrize("heads", [(NUM_HEADS, NUM_KV_HEADS), (8, 1)])
@pytest.mark.parametrize("num_tokens", [1, 7, 16, 300])
@pytest.mark.parametrize("rope", [True, False])
@pytest.mark.parametrize("use_td", [True, False])
def test_qk_norm_rope(default_vllm_config, heads, num_tokens, rope, use_td):
    """In place on `qkv`: per-head fp32 RMSNorm with fp32 weights, then
    interleaved RoPE on the local layers (none on the global layers), one
    rounding to bf16; v untouched."""
    from vllm.models.ergo.xpu.ops.qk_norm_rope import qk_norm_rope

    hq, hkv = heads
    gen = torch.Generator().manual_seed(num_tokens * 7 + hq)
    width = (hq + 2 * hkv) * HEAD_DIM
    qkv = (torch.randn(num_tokens, width, generator=gen) * 3).bfloat16().to(DEVICE)
    q_w = (1 + 0.1 * torch.randn(HEAD_DIM, generator=gen)).to(DEVICE)
    k_w = (1 + 0.1 * torch.randn(HEAD_DIM, generator=gen)).to(DEVICE)
    max_pos = 4096
    positions = torch.randint(0, max_pos, (num_tokens,), generator=gen).to(DEVICE)
    cache = _cos_sin_cache(max_pos) if rope else None
    args = (positions, q_w, k_w, cache, EPS, hq, hkv, HEAD_DIM)

    ref = ref_qk_norm_rope(qkv, *args)
    out = qkv.clone()
    qk_norm_rope(out, *args, use_td=use_td)
    v0 = (hq + hkv) * HEAD_DIM
    assert torch.equal(out[:, v0:], qkv[:, v0:])
    # One bf16 rounding of an fp32 result: at most one bf16 ulp apart.
    torch.testing.assert_close(out.float(), ref.float(), rtol=2**-7, atol=1e-6)


def test_qk_norm_rope_custom_op_matches_launch(default_vllm_config):
    """The registered op (the model's path) takes the descriptor path on XPU
    and runs the same kernel."""
    from vllm.models.ergo.xpu.ops.platform import use_kernel_td
    from vllm.models.ergo.xpu.ops.qk_norm_rope import qk_norm_rope

    gen = torch.Generator().manual_seed(1)
    width = (NUM_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
    qkv = torch.randn(40, width, generator=gen).bfloat16().to(DEVICE)
    w = torch.randn(HEAD_DIM, generator=gen).to(DEVICE)
    positions = torch.arange(40, device=DEVICE)
    args = (positions, w, w, _cos_sin_cache(64), EPS, NUM_HEADS, NUM_KV_HEADS)
    assert use_kernel_td(qkv)
    a, b = qkv.clone(), qkv.clone()
    qk_norm_rope(a, *args, HEAD_DIM)
    qk_norm_rope(b, *args, HEAD_DIM, use_td=True)
    assert torch.equal(a, b)


def test_qk_norm_rope_td_path_uses_block_io():
    """The descriptor path compiles to descriptor loads and stores that the
    Intel backend marks for 2D block IO; the pointer path has neither."""
    from vllm.models.ergo.xpu.ops import qk_norm_rope as m

    hq, hkv, t = 8, 1, 64
    qkv = torch.randn(t, (hq + 2 * hkv) * HEAD_DIM, device=DEVICE).bfloat16()
    w = torch.ones(HEAD_DIM, device=DEVICE)
    pos = torch.arange(t, device=DEVICE)
    ttgir = {}
    for use_td in (True, False):
        compiled = m._qk_norm_rope_kernel[(t // m._BLOCK_T, hq + hkv)](
            qkv,
            qkv.stride(0),
            pos,
            w,
            w,
            qkv,
            0,
            t,
            EPS,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            HEAD_DIM=HEAD_DIM,
            APPLY_ROPE=False,
            USE_TD=use_td,
            BLOCK_T=m._BLOCK_T,
        )
        ttgir[use_td] = compiled.asm["ttgir"]
    assert "tt.descriptor_load" in ttgir[True] and "ttig.block_io" in ttgir[True]
    assert "tt.descriptor_load" not in ttgir[False]
    assert "ttig.block_io" not in ttgir[False]


@pytest.mark.parametrize("num_tokens", [1, 37, 512])
@pytest.mark.parametrize("with_shared", [True, False])
def test_residual_norm(num_tokens, with_shared):
    """The sublayer boundary at Ergo's hidden size: shared-expert add,
    post-norm, gated residual mix and the next projection's input norm."""
    from vllm.models.ergo.xpu.ops.norm import residual_norm

    gen = torch.Generator().manual_seed(num_tokens + with_shared)

    def rnd(*shape, std=1.0):
        return (torch.randn(shape, generator=gen) * std).to(DEVICE)

    branch = rnd(num_tokens, HIDDEN).bfloat16()
    residual = rnd(num_tokens, HIDDEN, std=4.0)
    post_w, next_w = 1 + 0.1 * rnd(HIDDEN), 1 + 0.1 * rnd(HIDDEN)
    branch_coef, residual_coef = residual_coefficients(rnd(HIDDEN))
    shared = rnd(num_tokens, HIDDEN).bfloat16() if with_shared else None
    shared_scale = 1 + 0.1 * rnd(HIDDEN) if with_shared else None
    args = (branch, residual, post_w, branch_coef, residual_coef, next_w, EPS)

    new_residual, next_input = residual_norm(
        *args, shared=shared, shared_scale=shared_scale
    )
    ref_residual, _ = ref_residual_norm(*args, shared=shared, shared_scale=shared_scale)
    assert new_residual.dtype == torch.float32 and next_input.dtype == torch.bfloat16
    bound = torch.full_like(ref_residual, 1e-5)
    if with_shared:
        # The kernel rounds the normalized shared term and the branch sum to
        # bf16; either may land one bf16 ulp (at most 2^-7 relative to that
        # term) from the reference's rounding. The post-norm and the branch
        # coefficient scale that error.
        assert shared is not None and shared_scale is not None
        sh = rms_norm(shared.float(), shared_scale, EPS)
        s = branch.float() + sh
        rstd = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + EPS)
        bound += 2**-7 * (sh.abs() + s.abs()) * rstd * post_w.abs() * branch_coef
    assert ((new_residual - ref_residual).abs() <= bound).all()
    # The next projection's input from the kernel's own residual: one bf16
    # rounding of an fp32 result.
    ref_next = rms_norm(new_residual, next_w, EPS)
    torch.testing.assert_close(
        next_input.float(), ref_next.bfloat16().float(), rtol=2**-7, atol=1e-6
    )


@pytest.mark.parametrize("num_tokens", [1, 9, 200])
def test_pack_routes(num_tokens):
    """`[K + 1, T, H]`: the permuted route rows (zero for `-1`), then the
    shared row; a pure gather, so exact."""
    from vllm.models.ergo.xpu.ops.moe import pack_routes

    top_k, hidden = 8, 1024
    gen = torch.Generator().manual_seed(num_tokens)
    rows = torch.randn(num_tokens * top_k, hidden, generator=gen).bfloat16()
    perm = torch.randperm(num_tokens * top_k, generator=gen).view(num_tokens, top_k)
    perm = perm.masked_fill(torch.rand(perm.shape, generator=gen) < 0.2, -1)
    shared = torch.randn(num_tokens, hidden, generator=gen).bfloat16()
    out = pack_routes(
        rows.to(DEVICE), perm.to(torch.int32).to(DEVICE), shared.to(DEVICE)
    ).cpu()
    ref = torch.zeros(top_k + 1, num_tokens, hidden, dtype=torch.bfloat16)
    for t in range(num_tokens):
        for k in range(top_k):
            if perm[t, k] >= 0:
                ref[k, t] = rows[perm[t, k]]
    ref[top_k] = shared
    assert torch.equal(out, ref)
