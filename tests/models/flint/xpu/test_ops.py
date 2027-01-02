# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint's XPU Triton kernels (`vllm/models/flint/xpu/ops`) against fp32 torch
references at Flint's shapes, including the tensor-parallel shards of the
dense MLP and the attention heads: RMSNorm, fused add-RMSNorm, SiLU-and-mul,
and the fused q/k RMSNorm + NeoX RoPE + paged KV-cache write."""

import pytest
import torch

from tests.models.flint.xpu.utils import (
    DEVICE,
    EPS,
    HEAD_DIM,
    HIDDEN,
    NUM_HEADS,
    NUM_KV_HEADS,
    ROPE_THETA,
    assert_bf16_ulp,
    assert_rope_close,
    ref_fused_add_rms_norm,
    ref_qk_norm_rope,
    ref_rms_norm,
    ref_silu_and_mul,
    requires_xpu,
    rope_cos_sin,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.flint.xpu.ops.norm import (
    fused_add_rms_norm,
    rms_norm,
    silu_and_mul,
)
from vllm.models.flint.xpu.ops.qk_norm_rope import qk_norm_rope_cache

pytestmark = requires_xpu

# Row-wise kernels: one token count. The q/k kernel tiles 16 tokens: 300 is
# several tiles and a partial one.
TOKENS = 7
QK_TOKENS = 300
# Dense MLP widths per TP rank: 6144 (TP1, a multiple of the 1024-column
# block), 1536 and 768 (TP4/TP8, masked tail).
SILU_WIDTHS = [6144, 1536, 768]


def _hard_rows(x: torch.Tensor) -> torch.Tensor:
    """`x` with an all-zero first row and a large-magnitude second row."""
    x[0] = 0
    x[1] *= 100
    return x


@pytest.mark.parametrize("hidden", [HIDDEN, 1000])
def test_rms_norm(hidden):
    """Flint's hidden size, and a width that is not a power of 2 (masked
    tail). The input starts one row into its storage and has a row stride
    wider than the row."""
    torch.manual_seed(0)
    x = torch.randn(TOKENS + 1, hidden + 64, device=DEVICE).bfloat16()
    x = _hard_rows(x[1:, :hidden])
    w = (1.0 + 0.1 * torch.randn(hidden, device=DEVICE)).bfloat16()
    assert_bf16_ulp(rms_norm(x, w, EPS), ref_rms_norm(x, w))


def test_fused_add_rms_norm():
    """In place: `residual` becomes `bf16(x + residual)` and `x` the norm of
    the unrounded sum."""
    torch.manual_seed(1)
    x = _hard_rows(torch.randn(TOKENS, HIDDEN, device=DEVICE).bfloat16())
    residual = (4.0 * torch.randn(TOKENS, HIDDEN, device=DEVICE)).bfloat16()
    residual[0] = 0
    w = (1.0 + 0.1 * torch.randn(HIDDEN, device=DEVICE)).bfloat16()
    ref_out, ref_res = ref_fused_add_rms_norm(x, residual, w)
    out, res = fused_add_rms_norm(x, residual, w, EPS)
    assert out.data_ptr() == x.data_ptr() and res.data_ptr() == residual.data_ptr()
    torch.testing.assert_close(res, ref_res, atol=0, rtol=0)
    assert_bf16_ulp(out, ref_out)


@pytest.mark.parametrize("width", SILU_WIDTHS)
def test_silu_and_mul(width):
    """TP shard widths, including those that are not a multiple of the
    1024-column block (1536, 768: the source kernel's assert)."""
    torch.manual_seed(2)
    x = (2.0 * torch.randn(TOKENS, 2 * width, device=DEVICE)).bfloat16()
    x = _hard_rows(x)
    assert_bf16_ulp(silu_and_mul(x), ref_silu_and_mul(x))


def _kv_cache(num_blocks, num_kv_heads, block_size):
    """A FLASH_ATTN cache `[blocks, kv_heads, block_size, 2 * D]` (NaN-filled)
    and its `[blocks, block_size, kv_heads, D]` k / v views."""
    cache = torch.full(
        (num_blocks, num_kv_heads, block_size, 2 * HEAD_DIM),
        float("nan"),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    k, v = cache.transpose(1, 2).split(HEAD_DIM, dim=-1)
    return cache, k, v


@pytest.mark.parametrize("tp", [1, 8])
@pytest.mark.parametrize("rope", [True, False])
def test_qk_norm_rope_cache(default_vllm_config, tp, rope):
    """q: per-head norm (+ RoPE); k: the same, also written back into `qkv`;
    v unchanged. k / v land in the cache at their slots; padding slots (-1),
    tokens past the end of `slot_mapping` (padded batches) and unused cache
    rows are untouched. The kernel reads the
    model's `get_rope` table and the reference a table built from the RoPE
    formula, so a wrong table layout fails too."""
    torch.manual_seed(3)
    tokens = QK_TOKENS
    hq = NUM_HEADS // tp
    hkv = max(1, NUM_KV_HEADS // tp)
    block_size = 64
    width = (hq + 2 * hkv) * HEAD_DIM
    qkv = (3.0 * torch.randn(tokens, width + 128, device=DEVICE)).bfloat16()
    qkv = qkv[:, :width]
    qkv_in = qkv.clone()
    positions = torch.randint(0, 4000, (tokens,), device=DEVICE)
    q_w = (1.0 + 0.1 * torch.randn(HEAD_DIM, device=DEVICE)).bfloat16()
    k_w = (1.0 + 0.1 * torch.randn(HEAD_DIM, device=DEVICE)).bfloat16()
    cos_sin = rope_cos_sin(4096).to(DEVICE) if rope else None
    rope_table = None
    if rope:
        rope_layer = get_rope(
            HEAD_DIM,
            max_position=4096,
            rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
            dtype=torch.float32,
        )
        assert rope_layer.is_neox_style and rope_layer.rotary_dim == HEAD_DIM
        rope_table = rope_layer.cos_sin_cache.to(DEVICE)
    num_blocks = (tokens + block_size - 1) // block_size + 2
    slots = torch.randperm(num_blocks * block_size, device=DEVICE)[: tokens - 3]
    slots[-1] = -1
    cache, k_cache, v_cache = _kv_cache(num_blocks, hkv, block_size)

    q = qk_norm_rope_cache(
        qkv, positions, q_w, k_w, EPS, rope_table, k_cache, v_cache, slots,
        hq, hkv, HEAD_DIM,
    )  # fmt: skip

    q_in, k_in, v_in = qkv_in.view(tokens, -1, HEAD_DIM).split([hq, hkv, hkv], 1)
    ref_q = ref_qk_norm_rope(q_in, q_w, positions, cos_sin)
    ref_k = ref_qk_norm_rope(k_in, k_w, positions, cos_sin)
    k_out = qkv.view(tokens, -1, HEAD_DIM)[:, hq : hq + hkv]
    pairs = (
        (q.view(tokens, hq, HEAD_DIM), ref_q, q_in, q_w),
        (k_out, ref_k, k_in, k_w),
    )
    for actual, expected, x_in, w in pairs:
        if rope:
            assert_rope_close(actual, expected, x_in, w)
        else:
            assert_bf16_ulp(actual, expected)
    torch.testing.assert_close(
        qkv.view(tokens, -1, HEAD_DIM)[:, hq + hkv :], v_in, atol=0, rtol=0
    )
    torch.testing.assert_close(
        qkv.view(tokens, -1, HEAD_DIM)[:, :hq], q_in, atol=0, rtol=0
    )

    real = slots >= 0
    s = slots[real]
    blocks, offs = s // block_size, s % block_size
    k_out, v_in = k_out[: len(slots)], v_in[: len(slots)]
    torch.testing.assert_close(k_cache[blocks, offs], k_out[real], atol=0, rtol=0)
    torch.testing.assert_close(v_cache[blocks, offs], v_in[real], atol=0, rtol=0)
    written = torch.zeros(num_blocks * block_size, dtype=torch.bool, device=DEVICE)
    written[s] = True
    untouched = cache.transpose(1, 2).reshape(num_blocks * block_size, -1)[~written]
    assert untouched.isnan().all()


def test_qk_norm_rope_without_cache():
    """Memory profiling runs the kernel before the cache exists: no write."""
    torch.manual_seed(4)
    qkv = torch.randn(5, (NUM_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM, device=DEVICE)
    qkv = qkv.bfloat16()
    w = torch.ones(HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    positions = torch.arange(5, device=DEVICE)
    qkv_in = qkv.clone()
    q = qk_norm_rope_cache(
        qkv, positions, w, w, EPS, None, None, None, None,
        NUM_HEADS, NUM_KV_HEADS, HEAD_DIM,
    )  # fmt: skip
    q_in = qkv_in.view(5, -1, HEAD_DIM)[:, :NUM_HEADS]
    assert_bf16_ulp(q.view(5, NUM_HEADS, HEAD_DIM), ref_rms_norm(q_in, w))
    # q and v stay as they were in `qkv` (only k is written back).
    unchanged = [slice(0, NUM_HEADS), slice(NUM_HEADS + NUM_KV_HEADS, None)]
    for heads in unchanged:
        torch.testing.assert_close(
            qkv.view(5, -1, HEAD_DIM)[:, heads],
            qkv_in.view(5, -1, HEAD_DIM)[:, heads],
            atol=0,
            rtol=0,
        )
