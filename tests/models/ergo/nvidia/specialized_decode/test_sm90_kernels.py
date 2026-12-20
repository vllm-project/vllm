# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 (Hopper / H200) Ergo specialized decode kernels vs reference ops."""

import types

import pytest
import torch

from vllm.models.ergo.nvidia.ops.sm90.moe_align import (
    sm90_moe_align_fast_enabled,
    try_sm90_moe_align_block_size,
)
from vllm.models.ergo.nvidia.ops.sm90.tp8_fastpath import (
    clear_direct_w2_out,
    clear_prequant_fp8,
    consume_direct_w2_out,
    consume_prequant_fp8,
    pack_routes_safe,
    set_direct_w2_out,
    set_prequant_fp8,
    tp8_direct_symm_out_enabled,
    tp8_fused_finalize_norm_enabled,
    tp8_prefill_rs_ag_enabled,
    tp8_shared_overlap_enabled,
    tp8_zerocopy_ar_enabled,
)
from vllm.models.ergo.nvidia.ops.sm90.tp8_mcast_finalize import (
    tp8_mcast_finalize_enabled,
    tp8_sym_fused_tail_enabled,
)
from vllm.platforms import current_platform

_NEEDS_SM90 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(90),
    reason="needs an SM90 (Hopper) GPU",
)


def _reference_global_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
) -> torch.Tensor:
    """Reference FP32 GQA decode attention for 4D [B, W, Hq, D] BF16-Q + FP8-KV."""
    batch, width, num_q_heads, head_dim = q.shape
    block_size = k_cache.shape[1]
    out = torch.empty_like(q)
    for b in range(batch):
        seq_len = int(seq_lens[b].item())
        n_blocks = (seq_len + block_size - 1) // block_size
        blk_ids = block_table[b, :n_blocks].long()
        k_seq = k_cache[blk_ids].reshape(-1, head_dim)[:seq_len].float() * k_scale
        v_seq = v_cache[blk_ids].reshape(-1, head_dim)[:seq_len].float() * v_scale
        for w in range(width):
            pos = seq_len - width + w
            k_w = k_seq[: pos + 1]
            v_w = v_seq[: pos + 1]
            q_w = q[b, w].float()
            scores = (q_w @ k_w.T) * scale
            probs = torch.softmax(scores, dim=-1)
            out[b, w] = (probs @ v_w).to(q.dtype)
    return out


def test_sm90_fastpaths_opt_in_disabled_by_default(monkeypatch: pytest.MonkeyPatch):
    """Ensure SM90 fast paths stay disabled when env knobs are unset."""
    for var in (
        "ERGO_TP8_FASTPATH",
        "ERGO_TP8_SHARED_OVERLAP",
        "ERGO_TP8_ZEROCOPY_AR",
        "ERGO_TP8_FUSED_FINALIZE_NORM",
        "ERGO_TP8_PREFILL_RS_AG",
        "ERGO_TP8_MCAST_FINALIZE",
        "ERGO_TP8_SYM_FUSED_TAIL",
        "ERGO_TP8_DIRECT_SYMM_OUT",
        "ERGO_SM90_MOE_ALIGN_FAST",
    ):
        monkeypatch.delenv(var, raising=False)

    assert not tp8_shared_overlap_enabled()
    assert not tp8_zerocopy_ar_enabled()
    assert not tp8_fused_finalize_norm_enabled()
    assert not tp8_prefill_rs_ag_enabled()
    assert not tp8_mcast_finalize_enabled()
    assert not tp8_sym_fused_tail_enabled()
    assert not tp8_direct_symm_out_enabled()
    assert not sm90_moe_align_fast_enabled()


def test_tp8_shared_overlap_respects_explicit_disable(
    monkeypatch: pytest.MonkeyPatch,
):
    """Explicit ERGO_TP8_SHARED_OVERLAP=0 overrides ERGO_TP8_FASTPATH=1."""
    monkeypatch.setenv("ERGO_TP8_FASTPATH", "1")
    monkeypatch.delenv("ERGO_TP8_SHARED_OVERLAP", raising=False)
    assert tp8_shared_overlap_enabled()

    monkeypatch.setenv("ERGO_TP8_SHARED_OVERLAP", "0")
    assert not tp8_shared_overlap_enabled()

    monkeypatch.setenv("ERGO_TP8_FASTPATH", "0")
    monkeypatch.setenv("ERGO_TP8_SHARED_OVERLAP", "1")
    assert tp8_shared_overlap_enabled()


def test_pack_routes_safe_masks_invalid_routes():
    """Route-major pack_routes_safe zeroes slots where topk_ids < 0."""
    torch.manual_seed(7)
    t, top_k, hidden = 9, 8, 64
    routed = torch.randn(t * top_k, hidden, dtype=torch.bfloat16)
    shared = torch.randn(t, hidden, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 256, (t, top_k), dtype=torch.int32)
    topk_ids[0, 3] = -1
    topk_ids[4, 7] = -1

    packed = pack_routes_safe(routed, None, shared, top_k, topk_ids)
    assert packed.shape == (top_k + 1, t, hidden)

    expected_routed = routed.view(t, top_k, hidden).clone()
    expected_routed[topk_ids < 0] = 0
    torch.testing.assert_close(packed[:top_k], expected_routed.transpose(0, 1))
    torch.testing.assert_close(packed[top_k], shared)


def test_direct_w2_out_handoff_lifecycle():
    """set/consume/clear_direct_w2_out enforces one-shot exact-shape handoff."""
    clear_direct_w2_out()
    buf = torch.empty(72, 64, dtype=torch.bfloat16)
    set_direct_w2_out(buf)

    # Shape mismatch must not consume the staged buffer.
    assert consume_direct_w2_out(36, 64, torch.bfloat16, buf.device) is None

    # Exact match consumes once; second consume returns None.
    got = consume_direct_w2_out(72, 64, torch.bfloat16, buf.device)
    assert got is buf
    assert consume_direct_w2_out(72, 64, torch.bfloat16, buf.device) is None


def test_prequant_fp8_handoff_lifecycle():
    """set/consume/clear_prequant_fp8 matches activation pointer and quant config."""
    clear_prequant_fp8()
    a1 = torch.randn(9, 256, dtype=torch.bfloat16)
    q_fp8 = torch.empty(9, 256, dtype=torch.float8_e4m3fn)
    scales = torch.ones(9, 2, dtype=torch.float32)
    qcfg = types.SimpleNamespace(
        quant_dtype=torch.float8_e4m3fn,
        per_act_token_quant=False,
        block_shape=(1, 128),
        is_scale_swizzled=False,
        is_scale_transposed=False,
        a1_scale=None,
        use_nvfp4_w4a4=False,
    )

    set_prequant_fp8(a1, q_fp8, scales)
    # Wrong activation tensor does not match.
    other = torch.randn_like(a1)
    assert consume_prequant_fp8(other, qcfg) is None

    # Exact activation consumes once.
    got = consume_prequant_fp8(a1, qcfg)
    assert got == (q_fp8, scales)
    assert consume_prequant_fp8(a1, qcfg) is None


@_NEEDS_SM90
@pytest.mark.parametrize(("batch", "width"), [(1, 1), (1, 9), (2, 9), (4, 9)])
def test_sm90_global_attention_v4_matches_reference(batch: int, width: int):
    """BF16-Q + FP8-KV SM90a split-KV global decode matches FP32 reference."""
    from vllm.models.ergo.nvidia.ops.sm90.global_attention import prepare, run_v4

    torch.manual_seed(0)
    dev = torch.device("cuda")
    prepare(dev)

    num_q_heads, num_kv_heads, head_dim = 8, 1, 128
    block_size = 64
    seq_len = 1024
    blocks_per_seq = (seq_len + block_size - 1) // block_size
    num_blocks = blocks_per_seq * batch

    q = torch.randn(
        batch, width, num_q_heads, head_dim, device=dev, dtype=torch.bfloat16
    )
    k_fp32 = (
        torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=dev) * 0.5
    )
    v_fp32 = (
        torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=dev) * 0.5
    )
    k_cache = k_fp32.to(torch.float8_e4m3fn)
    v_cache = v_fp32.to(torch.float8_e4m3fn)
    k_scale = 1.0
    v_scale = 1.0

    block_table = torch.arange(
        batch * blocks_per_seq, device=dev, dtype=torch.int32
    ).view(batch, blocks_per_seq)
    seq_lens = torch.full((batch,), seq_len, device=dev, dtype=torch.int32)
    scale = head_dim**-0.5

    ref = _reference_global_attention(
        q, k_cache, v_cache, block_table, seq_lens, scale, k_scale, v_scale
    )
    out = run_v4(q, k_cache, v_cache, block_table, seq_lens, scale, k_scale, v_scale)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@_NEEDS_SM90
@pytest.mark.parametrize("num_tokens", [9, 18, 36])
@pytest.mark.parametrize("block_size", [16, 32])
def test_sm90_moe_align_matches_stock(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int, block_size: int
):
    """Single-CTA SM90a MoE align+sort matches stock moe_align_block_size."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    monkeypatch.setenv("ERGO_SM90_MOE_ALIGN_FAST", "1")
    torch.manual_seed(42)
    dev = torch.device("cuda")
    num_experts, top_k = 256, 8
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, top_k), device=dev, dtype=torch.int32
    )

    ref_sorted, ref_experts, ref_padded = moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_size,
        num_experts=num_experts,
        ignore_invalid_experts=True,
    )
    fast = try_sm90_moe_align_block_size(
        topk_ids=topk_ids,
        block_size=block_size,
        num_experts=num_experts,
        ignore_invalid_experts=True,
    )
    assert fast is not None
    fast_sorted, fast_experts, fast_padded = fast[:3]

    assert int(fast_padded.item()) == int(ref_padded.item())
    n_pad = int(ref_padded.item())
    n_blocks = n_pad // block_size
    torch.testing.assert_close(fast_experts[:n_blocks], ref_experts[:n_blocks])
    torch.testing.assert_close(fast_sorted[:n_pad], ref_sorted[:n_pad])
