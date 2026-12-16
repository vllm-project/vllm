# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INT8 DSA indexer K cache (`indexer_kv_dtype="int8"`).

Same 132 B/token page layout as fp8 (128 int8 values + fp32 scale), int8
queries with the per-(token, head) scale folded into the head weights, and the
Triton MQA-logits kernels on INT8 tensor cores.
"""

import math

import pytest
import torch

from vllm.config import AttentionConfig, ModelConfig, VllmConfig
from vllm.models.deepseek_v32.common import kernels as dsv32_kernels
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.mla import indexer as indexer_mod
from vllm.v1.attention.ops.mqa_logits_triton import (
    fp8_mqa_logits_triton,
    fp8_paged_mqa_logits_triton,
)

requires_sm80 = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(80)),
    reason="int8 tl.dot needs CUDA SM 8.0+",
)
H, D, BLOCK_SIZE = 64, 128, 64


def _int8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference: symmetric int8, scale = max(amax, 1e-4) / 127, round half away."""
    x = x.float()
    scale = x.abs().amax(-1).clamp_min(1e-4) / 127.0
    y = x / scale.unsqueeze(-1)
    y = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-127, 127)
    return y.to(torch.int8), scale


def _ref_logits(q, w, k, k_scale):
    """k_scale[n] * sum_h w[m, h] * relu(q[m, h] . k[n]) in float64."""
    dot = torch.einsum("mhd,nd->mhn", q.double(), k.double()).clamp_min(0)
    return (dot * w.double().unsqueeze(-1)).sum(1) * k_scale.double().unsqueeze(0)


def _paged_cache(k_list, s_list, block_size=BLOCK_SIZE, seed=0):
    """VLLM indexer pages [block_size x D values][block_size x fp32 scale]."""
    nblk = [-(-k.shape[0] // block_size) for k in k_list]
    total = sum(nblk) + 2
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(seed))
    cache = torch.zeros(total, block_size, D + 4, dtype=torch.uint8, device="cuda")
    page = cache.view(total, -1)
    tables = torch.zeros(len(k_list), max(nblk), dtype=torch.int32, device="cuda")
    nxt = 0
    for b, (k, s) in enumerate(zip(k_list, s_list)):
        kb = k.contiguous().view(torch.uint8)
        sb = s.float().contiguous().view(torch.uint8).view(-1, 4)
        for j in range(nblk[b]):
            p = int(perm[nxt])
            nxt += 1
            tables[b, j] = p
            n = kb[j * block_size : (j + 1) * block_size].shape[0]
            page[p, : n * D] = kb[j * block_size : j * block_size + n].reshape(-1)
            page[p, block_size * D : block_size * D + n * 4] = sb[
                j * block_size : j * block_size + n
            ].reshape(-1)
    return cache, tables


# ---------------------------------------------------------------- config gate
DSA_MODEL = "deepseek-ai/DeepSeek-V3.2-Exp"


def _vllm_config(model: str, kv_dtype: str) -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(model, trust_remote_code=True),
        attention_config=AttentionConfig(indexer_kv_dtype=kv_dtype),
    )


@requires_sm80
@pytest.mark.parametrize("kv_dtype,uses_int8", [("auto", False), ("int8", True)])
def test_dsa_indexer_selects_int8_only_when_requested(kv_dtype, uses_int8):
    cfg = _vllm_config(DSA_MODEL, kv_dtype)
    assert indexer_mod.dsa_indexer_uses_int8(cfg) is uses_int8
    assert not indexer_mod.dsa_indexer_uses_fp4(cfg)


def test_int8_indexer_rejected_outside_dsa_models():
    # Other sparse indexers (e.g. DeepSeek-V4) resolve the dtype through the
    # fp4 helper, so both helpers must refuse int8.
    cfg = _vllm_config("Qwen/Qwen3-0.6B", "int8")
    for helper in (indexer_mod.dsa_indexer_uses_int8, indexer_mod.dsa_indexer_uses_fp4):
        with pytest.raises(ValueError, match="int8"):
            helper(cfg)


# ---------------------------------------------------------------- query quant
@requires_sm80
@pytest.mark.parametrize("index_rope_interleave", [False, True])
def test_fused_q_int8_index_query(index_rope_interleave):
    torch.manual_seed(5)
    dev = torch.device("cuda")
    T, NQ, ROPE, KVL, NI = 9, 16, 64, 512, 32
    positions = torch.arange(T, dtype=torch.int64, device=dev)
    q_pe = torch.randn(T, NQ, ROPE, dtype=torch.bfloat16, device=dev)
    ql_nope = torch.randn(T, NQ, KVL, dtype=torch.bfloat16, device=dev)
    q_scale = torch.ones(1, dtype=torch.float32, device=dev)
    half = ROPE // 2
    inv = 1.0 / (10000.0 ** (torch.arange(half, device=dev).float() / half))
    f = torch.outer(torch.arange(128, device=dev).float(), inv)
    cos_sin = torch.cat([f.cos(), f.sin()], -1)
    index_q = torch.randn(T, NI, D, dtype=torch.bfloat16, device=dev) * 3
    index_w = torch.randn(T, NI, dtype=torch.float32, device=dev)
    sm, hs = D**-0.5, NI**-0.5

    args = (positions, q_pe, cos_sin, index_q, cos_sin, ql_nope, q_scale, index_w)
    iq, iw, _ = dsv32_kernels.fused_q(
        *args,
        sm,
        hs,
        index_rope_interleave=index_rope_interleave,
        quantize_mqa=False,
        indexer_int8=True,
    )
    assert iq.dtype == torch.int8 and iq.shape == index_q.shape

    # Reference: RoPE as the fp8 path does (fp8 output dequantized), then int8.
    iq_fp8, iw_fp8, _ = dsv32_kernels.fused_q(
        *args,
        sm,
        hs,
        index_rope_interleave=index_rope_interleave,
        quantize_mqa=False,
        indexer_int8=False,
    )
    # Rebuild the roped fp32 query from the same RoPE code path: use the int8
    # result's own scale (weights ratio) and check reconstruction error.
    fp8_scale = iw_fp8 / (index_w * sm * hs)
    int8_scale = iw / (index_w * sm * hs)
    roped_from_fp8 = iq_fp8.float() * fp8_scale.unsqueeze(-1)
    deq_int8 = iq.float() * int8_scale.unsqueeze(-1)
    amax = roped_from_fp8.abs().amax(-1)
    # int8 scale is amax/127 of the roped query (fp8 reconstruction within 1/16)
    torch.testing.assert_close(int8_scale, amax / 127.0, rtol=7e-2, atol=1e-6)
    # int8 round-trip error <= half a step (+ fp8 reference noise)
    err = (deq_int8 - roped_from_fp8).abs() / int8_scale.unsqueeze(-1)
    assert err.max() < 0.5 + 127.0 / 16 + 1e-3
    assert iq.abs().max() <= 127 and (iq.abs().amax(-1) >= 120).all()


# ---------------------------------------------------------------- K cache write
@triton.jit
def _write_rows_kernel(
    k_ptr,
    slot_ptr,
    cache_ptr,
    cache_scale_ptr,
    block_size,
    block_stride,
    HEAD_DIM: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.arange(0, HEAD_DIM)
    vals = tl.load(k_ptr + t * HEAD_DIM + offs).to(tl.float32)
    slot = tl.load(slot_ptr + t).to(tl.int64)
    dsv32_kernels._fp8_quant_and_cache_write(
        vals,
        offs < HEAD_DIM,
        slot,
        cache_ptr,
        cache_scale_ptr,
        block_size,
        block_stride,
        offs,
        HEAD_DIM,
        False,
        1,
        HEAD_DIM,
        False,
        448.0,
        False,
        False,
        True,
    )


@requires_sm80
def test_int8_indexer_k_cache_write_layout():
    torch.manual_seed(2)
    num_blocks, T = 6, 200
    k = torch.randn(T, D, device="cuda") * torch.rand(T, 1, device="cuda") * 10
    slots = torch.randperm(num_blocks * BLOCK_SIZE, device="cuda")[:T].int()
    cache = torch.zeros(num_blocks, BLOCK_SIZE, D + 4, dtype=torch.uint8, device="cuda")
    _write_rows_kernel[(T,)](
        k,
        slots,
        cache.view(torch.int8),
        cache.view(torch.float32),
        BLOCK_SIZE,
        cache.stride(0),
        HEAD_DIM=D,
    )
    ref_q, ref_s = _int8_quant(k)
    page = cache.view(num_blocks, -1)
    blk, off = (slots // BLOCK_SIZE).long(), (slots % BLOCK_SIZE).long()
    vals = torch.stack(
        [page[b, o * D : (o + 1) * D] for b, o in zip(blk.tolist(), off.tolist())]
    ).view(torch.int8)
    scales = (
        torch.stack(
            [
                page[b, BLOCK_SIZE * D + 4 * o : BLOCK_SIZE * D + 4 * o + 4]
                for b, o in zip(blk.tolist(), off.tolist())
            ]
        )
        .view(torch.float32)
        .squeeze(-1)
    )
    torch.testing.assert_close(scales, ref_s, rtol=1e-6, atol=0)
    assert (vals.int() - ref_q.int()).abs().max() <= 1  # div_rn vs torch division


# ---------------------------------------------------------------- logits kernels
@requires_sm80
@pytest.mark.parametrize("M,N,start", [(1, 64, 63), (37, 300, 263), (256, 1024, 768)])
def test_int8_mqa_logits_matches_reference(M, N, start):
    torch.manual_seed(M + N)
    q8, qs = _int8_quant(torch.randn(M, H, D, device="cuda"))
    w = torch.randn(M, H, device="cuda") * qs
    k8, ks = _int8_quant(torch.randn(N, D, device="cuda"))
    cu_ks = torch.zeros(M, dtype=torch.int32, device="cuda")
    cu_ke = (start + torch.arange(M, device="cuda") + 1).clamp(max=N).int()
    # the gathered prefill workspace is fp8-typed; the kernel reinterprets it
    k_ws = k8.view(current_platform.fp8_dtype())
    out = fp8_mqa_logits_triton(q8, (k_ws, ks), w, cu_ks, cu_ke, N)
    ref = _ref_logits(q8, w, k8, ks)
    mask = torch.arange(N, device="cuda")[None, :] < (cu_ke - cu_ks)[:, None]
    err = (out[mask].double() - ref[mask]).abs().max() / ref[mask].abs().max()
    assert err < 1e-5


@requires_sm80
@pytest.mark.parametrize("next_n,ctx_2d", [(1, True), (1, False), (2, True)])
def test_int8_paged_mqa_logits_matches_reference(next_n, ctx_2d):
    torch.manual_seed(next_n * 7 + ctx_2d)
    lens = [1, 63, 64, 65, 500, 1100]
    B, max_len = len(lens), 1280
    k_list, s_list = zip(*[_int8_quant(torch.randn(L, D, device="cuda")) for L in lens])
    cache, tables = _paged_cache(list(k_list), list(s_list))
    q8, qs = _int8_quant(torch.randn(B, next_n, H, D, device="cuda"))
    w = torch.randn(B * next_n, H, device="cuda") * qs.reshape(B * next_n, H)
    L = torch.tensor(lens, dtype=torch.int32, device="cuda")
    eff = torch.stack([(L - (next_n - 1 - j)).clamp(min=0) for j in range(next_n)], 1)
    ctx = eff.contiguous() if ctx_2d else L
    out = fp8_paged_mqa_logits_triton(q8, cache, w, ctx, tables, max_len)
    qf = q8.reshape(B * next_n, H, D)
    for b in range(B):
        rows = slice(b * next_n, (b + 1) * next_n)
        ref = _ref_logits(qf[rows], w[rows], k_list[b], s_list[b])
        for j in range(next_n):
            n = int(eff[b, j])
            if n:
                o, r = out[b * next_n + j, :n].double(), ref[j, :n]
                assert ((o - r).abs().max() / r.abs().max()) < 1e-5


# ---------------------------------------------------------------- engine
@requires_sm80
def test_llm_serves_dsa_model_with_int8_indexer_cache(vllm_runner):
    """The engine accepts `indexer_kv_dtype="int8"` and decodes a prompt longer
    than the indexer top-k, so the int8 top-k selection runs on every step.
    Dummy weights keep this light; accuracy is covered by the kernel tests."""
    prompt = " ".join(f"item {i} is {i * 7 % 13}." for i in range(450))
    with vllm_runner(
        DSA_MODEL,
        attention_config={"indexer_kv_dtype": "int8"},
        load_format="dummy",
        hf_overrides={"num_hidden_layers": 2, "first_k_dense_replace": 2},
        max_model_len=4096,
        block_size=64,
        enforce_eager=True,
        trust_remote_code=True,
    ) as llm:
        assert len(llm.llm.get_tokenizer()(prompt).input_ids) > 2048
        [(tokens, _, logprobs)] = llm.generate_greedy_logprobs([prompt], 8, 1)
    assert len(tokens) == 8
    assert all(math.isfinite(next(iter(lp.values())).logprob) for lp in logprobs)
