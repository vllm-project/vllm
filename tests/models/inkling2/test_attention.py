# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the Inkling2 attention ops against fp32 references.

The attention reference uses scale-after-add relative bias::

    score(i, j, h) = (q[i, h] . k[j, h] + rel_bias(i, j, h) / scale) * scale
    rel_bias(i, j, h) = rel_logits[i, h, i - j] if 0 <= i - j < rel_extent else 0
"""

import pytest
import torch

from vllm.models.inkling.nvidia.ops.fa4_rel_attention import bucket_max_seqlen_q
from vllm.platforms import current_platform

_cap = current_platform.get_device_capability() if current_platform.is_cuda() else None
requires_sm80 = pytest.mark.skipif(
    _cap is None or _cap.major < 8,
    reason="Inkling2 attention requires Ampere or newer",
)
requires_native_e4m3 = pytest.mark.skipif(
    _cap is None or _cap.to_int() < 89,
    reason="Native E4M3 KV requires Ada, Hopper or Blackwell (SM89+)",
)

HEAD_DIM = 128
REL_EXTENT = 1024
SCENARIOS = {
    "prefill": [(1500, 1500), (37, 37), (300, 300)],
    "chunked_prefill": [(200, 1700), (64, 64), (513, 2100)],
    "decode": [(1, 1), (1, 900), (1, 3000), (1, 1025)],
}


def shear_rel_logits(rel_logits, seqs, tile, is_local):
    """Torch reference of the sheared layout `attention_prologue` writes.

    Token `i` of a request with `past` cached keys sits in a tile of
    `tile` query tokens whose key blocks end at `n_max`; column `c` holds
    key `c + (n_max - 10) * 128`, padded with -inf right of the diagonal and
    -inf (window) or 0 past the extent (also for keys before the sequence,
    which no kernel reads).
    """
    tokens, heads, extent = rel_logits.shape
    out = rel_logits.new_full((tokens + 128, heads, extent + 256), float("nan"))
    cols = torch.arange(extent + 256, device=rel_logits.device)
    start = 0
    for q_len, kv_len in seqs:
        idx = torch.arange(q_len, device=rel_logits.device)
        pos = kv_len - q_len + idx
        tile_end = ((idx // tile + 1) * tile).clamp(max=q_len)
        n_max = (kv_len - q_len + tile_end + 127) // 128
        dist = pos[:, None] - (cols[None] + (n_max[:, None] - 10) * 128)
        valid = (dist >= 0) & (dist < extent)
        rel = rel_logits[start : start + q_len]
        vals = rel.gather(2, dist.clamp(0, extent - 1)[:, None].expand(-1, heads, -1))
        pad = torch.where((dist < 0) | is_local, float("-inf"), 0.0).to(
            rel_logits.dtype
        )
        out[start : start + q_len] = torch.where(valid[:, None], vals, pad[:, None])
        start += q_len
    return out


def _ref_attention(
    q, key_cache, value_cache, rel_logits, seqs, block_table, scale, window_left
):
    num_heads = q.shape[1]
    num_kv_heads = key_cache.shape[2]
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
    start = 0
    for i, (q_len, kv_len) in enumerate(seqs):
        blocks = block_table[i].long()
        k, v = (
            cache[blocks]
            .flatten(0, 1)[:kv_len]
            .float()
            .repeat_interleave(num_heads // num_kv_heads, dim=1)
            for cache in (key_cache, value_cache)
        )
        qpos = torch.arange(kv_len - q_len, kv_len, device=q.device)
        dist = qpos[:, None] - torch.arange(kv_len, device=q.device)[None]
        rel = rel_logits[start : start + q_len].float().transpose(0, 1)
        idx = dist.clamp(0, REL_EXTENT - 1).expand(num_heads, -1, -1)
        bias = rel.gather(2, idx).masked_fill(~((dist >= 0) & (dist < REL_EXTENT)), 0)
        qk = torch.einsum("qhd,khd->hqk", q[start : start + q_len].float(), k)
        scores = (qk + bias / scale) * scale
        mask = dist < 0
        if window_left is not None:
            mask |= dist > window_left
        scores.masked_fill_(mask, float("-inf"))
        lse[start : start + q_len] = scores.logsumexp(-1).T
        out[start : start + q_len] = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)
        start += q_len
    return out, lse


@requires_native_e4m3
def test_e4m3_kv_load_preserves_all_byte_values_and_masks():
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import _load_fp8_kv
    from vllm.triton_utils import tl, triton

    @triton.jit
    def load_values(source, output):
        rows = tl.arange(0, 2)
        values = _load_fp8_kv(source, rows * 512, rows == 0, tl.bfloat16, 256)
        indices = rows[:, None] * 256 + tl.arange(0, 256)[None, :]
        tl.store(output + indices, values)

    source = torch.arange(256, device="cuda").to(torch.uint8).view(torch.float8_e4m3fn)
    output = torch.empty(512, device="cuda", dtype=torch.bfloat16)
    load_values[(1,)](source, output)
    expected = torch.cat((source.bfloat16(), torch.zeros_like(output[256:])))
    nan = expected.isnan()
    assert torch.equal(output.isnan(), nan)
    # Compare bits as well as values, including the sign of zero.
    assert torch.equal(output[~nan].view(torch.int16), expected[~nan].view(torch.int16))


@requires_sm80
@pytest.mark.parametrize("cache_dtype", [torch.float16, torch.float8_e4m3fn])
@pytest.mark.parametrize("query_len,splits", [(37, 1), (1, 1), (1, 3), (8, 1), (8, 3)])
@pytest.mark.parametrize("window", [0, 1024])
@torch.inference_mode()
def test_portable_attention_dequantizes_kv_before_mma(
    cache_dtype, query_len, splits, window
):
    """Stored FP16/FP8 values match explicit BF16 dequantization in all phases."""
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import (
        MODE_OUT_LSE,
        MODE_PARTIAL,
        rel_attention,
    )

    if cache_dtype == torch.float8_e4m3fn and (_cap is None or _cap.to_int() < 89):
        pytest.skip("Native E4M3 KV requires SM89+")
    torch.manual_seed(42)
    heads, kv_heads, page, dim = 24, 8, 16, 128
    q = torch.randn(query_len, heads, dim, device="cuda").bfloat16()
    kv = torch.randn(80, page, kv_heads, 2 * dim, device="cuda").to(cache_dtype)
    table = torch.randperm(80, device="cuda").view(1, -1).int()
    lengths = torch.tensor([1200], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, query_len], device="cuda", dtype=torch.int32)
    rel = torch.randn(query_len, heads, 1024, device="cuda").bfloat16()
    sheared = shear_rel_logits(rel, [(query_len, 1200)], 128, bool(window))

    def run(cache):
        if splits == 1:
            out = torch.empty_like(q, dtype=torch.float32)
            lse = torch.empty(heads, query_len, device="cuda")
        else:
            out = torch.empty(splits, *q.shape, device="cuda")
            lse = torch.empty(splits, query_len, heads, device="cuda")
        k, v = cache.split(dim, dim=-1)
        rel_attention(
            q,
            k,
            v,
            out,
            lse,
            sheared,
            block_table=table,
            cache_seqlens=lengths,
            cu_seqlens_q=cu,
            max_query_len=query_len,
            softmax_scale=dim**-0.5,
            window=window,
            num_splits=splits,
            mode=MODE_OUT_LSE if splits == 1 else MODE_PARTIAL,
        )
        return out, lse

    actual = run(kv)
    expected = run(kv.bfloat16())
    for observed, reference in zip(actual, expected):
        torch.testing.assert_close(observed, reference, atol=0, rtol=0)


@requires_sm80
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,block_size,window_left,scenario",
    [
        (24, 8, 16, None, "prefill"),
        (24, 8, 128, REL_EXTENT - 1, "chunked_prefill"),
        (12, 2, 16, None, "prefill"),
        (48, 8, 16, None, "prefill"),
        (12, 2, 128, REL_EXTENT - 1, "prefill"),
        (12, 2, 128, None, "chunked_prefill"),
        (48, 8, 16, REL_EXTENT - 1, "chunked_prefill"),
        (48, 8, 128, None, "chunked_prefill"),
        (12, 2, 16, None, "decode"),
        (48, 8, 128, REL_EXTENT - 1, "decode"),
    ],
)
@pytest.mark.parametrize(
    "num_splits,use_scheduler", [(1, True), (8, True), (8, False), (32, False)]
)
@torch.inference_mode()
def test_inkling2_rel_attention(
    num_heads,
    num_kv_heads,
    block_size,
    window_left,
    scenario,
    num_splits,
    use_scheduler,
):
    from vllm.models.inkling2.nvidia.ops import use_sm100_kernels
    from vllm.models.inkling2.nvidia.ops.attention import (
        _INKLING2_FA4_REL_ATTENTION_KERNEL,
    )
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import (
        MODE_OUT_LSE,
        rel_attention,
    )

    sm100 = use_sm100_kernels()
    if not sm100 and (num_splits, use_scheduler) != (1, True):
        pytest.skip("the Hopper kernel does not split prefill")
    torch.manual_seed(0)
    device = "cuda"
    seqs = SCENARIOS[scenario]
    q_lens = [q_len for q_len, _ in seqs]
    num_tokens = sum(q_lens)
    max_blocks = -(-max(kv_len for _, kv_len in seqs) // block_size)
    num_blocks = len(seqs) * max_blocks + 1

    # Packed [blocks, kv_heads, block_size, 2 * D] cache split like
    # InklingAttention._split_kv_cache; q/k are L2-normalized as in the model.
    kv = torch.randn(num_blocks, block_size, num_kv_heads, 2 * HEAD_DIM, device=device)
    kv[..., :HEAD_DIM] = torch.nn.functional.normalize(kv[..., :HEAD_DIM], dim=-1) * 2
    kv = kv.bfloat16().transpose(1, 2)
    key_cache, value_cache = kv.transpose(1, 2).split(HEAD_DIM, dim=-1)
    block_table = (
        (torch.randperm(num_blocks - 1, device=device) + 1)[: len(seqs) * max_blocks]
        .view(len(seqs), max_blocks)
        .int()
    )
    q = torch.randn(num_tokens, num_heads, HEAD_DIM, device=device)
    q = (torch.nn.functional.normalize(q, dim=-1) * 3).bfloat16()
    rel_logits = torch.randn(
        num_tokens, num_heads, REL_EXTENT, device=device, dtype=torch.bfloat16
    )
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
    )
    seqused_k = torch.tensor(
        [kv_len for _, kv_len in seqs], dtype=torch.int32, device=device
    )
    scale = HEAD_DIM**-0.5
    rel_in = shear_rel_logits(rel_logits, seqs, 128, window_left is not None)
    out = torch.empty(q.shape, device=device)
    lse = torch.empty(q.shape[1::-1], device=device)

    if sm100:
        _INKLING2_FA4_REL_ATTENTION_KERNEL(
            q,
            key_cache,
            value_cache,
            block_table=block_table,
            cache_seqlens=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=bucket_max_seqlen_q(max(q_lens)),
            softmax_scale=scale,
            window_size=(-1, -1) if window_left is None else (window_left, 0),
            sheared_bias=rel_in,
            num_splits=num_splits,
            use_scheduler=use_scheduler,
            out=out,
            lse=lse,
        )
    else:
        rel_attention(
            q,
            key_cache,
            value_cache,
            out,
            lse,
            rel_in,
            block_table=block_table,
            cache_seqlens=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=max(q_lens),
            softmax_scale=scale,
            window=0 if window_left is None else window_left + 1,
            num_splits=1,
            mode=MODE_OUT_LSE,
        )
    lse = lse.t()

    ref_out, ref_lse = _ref_attention(
        q, key_cache, value_cache, rel_logits, seqs, block_table, scale, window_left
    )
    assert lse.shape == (num_tokens, num_heads) and lse.dtype == torch.float32
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=1e-5)


@requires_sm80
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,window_left",
    [
        (24, 8, None),
        (24, 8, REL_EXTENT - 1),
        (12, 2, None),
        (6, 1, REL_EXTENT - 1),
        (12, 2, REL_EXTENT - 1),
    ],
)
@pytest.mark.parametrize(
    "query_lens,kv_lens",
    [
        ([1], [5000]),
        ([1] * 4, [1, 200, 1025, 3000]),
        ([2, 1, 2], [2, 1500, 2100]),
        ([8, 8, 3], [8, 1500, 2100]),
    ],
)
@pytest.mark.parametrize(
    "block_size,num_splits", [(128, 1), (128, 9), (128, 64), (16, 9)]
)
@torch.inference_mode()
def test_inkling2_rel_decode_attention(
    num_heads, num_kv_heads, window_left, query_lens, kv_lens, block_size, num_splits
):
    """Decode and verify on the Gluon kernel match the reference, gate and
    sink included, with and without split-KV."""
    from vllm.models.inkling2.nvidia.ops.attention import rel_decode_attention

    torch.manual_seed(0)
    device = "cuda"
    seqs = list(zip(query_lens, kv_lens))
    num_tokens = sum(query_lens)
    max_blocks = -(-max(kv_lens) // block_size)
    num_blocks = len(seqs) * max_blocks + 1
    # The model's [blocks, block_size, kv_heads, (K | V)] cache layout.
    kv = torch.randn(num_blocks, block_size, num_kv_heads, 2 * HEAD_DIM, device=device)
    kv[..., :HEAD_DIM] = torch.nn.functional.normalize(kv[..., :HEAD_DIM], dim=-1) * 2
    key_cache, value_cache = kv.bfloat16().split(HEAD_DIM, dim=-1)
    block_table = (
        (torch.randperm(num_blocks - 1, device=device) + 1)
        .view(len(seqs), max_blocks)
        .int()
    )
    q = torch.randn(num_tokens, num_heads, HEAD_DIM, device=device)
    q = (torch.nn.functional.normalize(q, dim=-1) * 3).bfloat16()
    rel_logits = torch.randn(
        num_tokens, num_heads, REL_EXTENT, device=device, dtype=torch.bfloat16
    )
    width = num_heads * HEAD_DIM
    proj = torch.randn(num_tokens + 1, width + num_heads + 4, device=device).bfloat16()
    gate, sinks = proj[:, :width], proj[:, width : width + num_heads]
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    scale = HEAD_DIM**-0.5
    # One padding token, which must come out zero.
    q_in = torch.cat([q, q[:1]])
    rel_in = shear_rel_logits(rel_logits, seqs, 128, window_left is not None)
    out = torch.full_like(gate, float("nan"))
    rel_decode_attention(
        q_in,
        key_cache,
        value_cache,
        rel_in,
        gate,
        sinks,
        out,
        block_table=block_table,
        cache_seqlens=seqused_k,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max(query_lens),
        num_actual_tokens=num_tokens,
        softmax_scale=scale,
        is_local=window_left is not None,
        num_splits=num_splits,
    )

    ref_out, ref_lse = _ref_attention(
        q, key_cache, value_cache, rel_logits, seqs, block_table, scale, window_left
    )
    gate, sinks = gate[:num_tokens].float(), sinks[:num_tokens].float()
    expected = ref_out.view(num_tokens, -1) * torch.sigmoid(gate)
    expected *= torch.sigmoid(ref_lse - sinks).repeat_interleave(HEAD_DIM, dim=1)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out[:num_tokens].float(), expected, atol=1e-2, rtol=1e-2)
    assert (out[num_tokens:] == 0).all()


@requires_sm80
@pytest.mark.parametrize("is_local", [False, True])
@pytest.mark.parametrize("num_splits", [1, 9])
@torch.inference_mode()
def test_inkling2_decode_attention_after_prologue(is_local, num_splits):
    """Back to back under PDL (CUDA graph replay), the decode kernel loads
    cached keys while the prologue still writes the new ones: it must match a
    run with the two launches serialized."""
    from vllm.models.inkling2.nvidia.ops.attention import rel_decode_attention
    from vllm.models.inkling2.nvidia.ops.sconv import attention_prologue, shift_rel_proj

    torch.manual_seed(0)
    device = "cuda"
    heads, kv_heads, d_rel, page = 12, 2, 16, 128
    q_lens, kv_lens = [8, 1], [3000, 300]
    num_reqs, num_tokens = len(q_lens), sum(q_lens)
    max_blocks = -(-max(kv_lens) // page)
    req = torch.arange(num_reqs, device=device).repeat_interleave(
        torch.tensor(q_lens, device=device)
    )
    cu_seqlens_q = torch.tensor([0, *q_lens], device=device).cumsum(0).int()
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    pos = seq_lens[req] - cu_seqlens_q[1:][req] + torch.arange(num_tokens).to(device)
    kv = torch.randn(num_reqs * max_blocks + 1, page, kv_heads, 2 * HEAD_DIM)
    kv = kv.to(device, torch.bfloat16)
    key_cache, value_cache = kv.split(HEAD_DIM, dim=-1)
    block_table = (torch.randperm(kv.shape[0] - 1, device=device) + 1).int()
    block_table = block_table.view(num_reqs, max_blocks)
    kv_slots = block_table[req, pos // page].long() * page + pos % page
    # Paged short-conv state: 4 positions per block, distinct blocks per request.
    conv_blocks = max(kv_lens) // 4 + 1
    conv_cache = torch.randn(num_reqs * conv_blocks + 1, kv_heads, 4, 1024)
    conv_cache = conv_cache.to(device, torch.bfloat16)
    conv_table = torch.arange(1, num_reqs * conv_blocks + 1, device=device).int()
    conv_table = conv_table.view(num_reqs, conv_blocks)
    conv_slots = conv_table[req, pos // 4].long() * 4 + pos % 4
    width = heads * (2 * HEAD_DIM + d_rel + 1)
    proj = torch.randn(num_tokens, width, device=device).bfloat16()
    q = proj[:, : heads * HEAD_DIM].view(num_tokens, heads, HEAD_DIM)
    r = proj[:, heads * HEAD_DIM : heads * (HEAD_DIM + d_rel)]
    gate = proj[:, heads * (HEAD_DIM + d_rel) : -heads]
    k, v = gate[:, : kv_heads * HEAD_DIM], gate[:, -kv_heads * HEAD_DIM :]
    sinks = proj[:, -heads:]
    conv_weight = torch.randn(kv_heads * HEAD_DIM, 4, device=device).bfloat16()
    rel_proj = torch.randn(d_rel, REL_EXTENT, device=device).bfloat16()
    rel_proj = shift_rel_proj(rel_proj, is_local)
    clipped_q = torch.empty_like(q)
    rel = q.new_empty(num_tokens + 128, heads, REL_EXTENT + 256)
    out = torch.empty(gate.shape, device=device, dtype=torch.bfloat16)
    kv_init, conv_init = kv.clone(), conv_cache.clone()

    def run():
        attention_prologue(
            q,
            r.view(num_tokens, heads, d_rel),
            k,
            v,
            q.new_ones(heads, HEAD_DIM),
            q.new_ones(heads, d_rel),
            None,
            rel_proj,
            conv_weight,
            conv_weight,
            None,
            None,
            conv_cache,
            pos,
            conv_table,
            req.int(),
            conv_slots,
            cu_seqlens_q[req],
            key_cache,
            value_cache,
            kv_slots,
            clipped_q,
            rel,
            cu_seqlens_q,
            seq_lens,
            clip_threshold=22.6,
            rel_threshold=8.0,
            norm_eps=1e-6,
        )
        if sync:
            torch.accelerator.synchronize()
        rel_decode_attention(
            clipped_q,
            key_cache,
            value_cache,
            rel,
            gate,
            sinks,
            out,
            block_table=block_table,
            cache_seqlens=seq_lens,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=max(q_lens),
            num_actual_tokens=num_tokens,
            softmax_scale=HEAD_DIM**-0.5,
            is_local=is_local,
            num_splits=num_splits,
        )

    sync = True
    run()
    expected = out.clone()
    sync = False
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        kv.copy_(kv_init)
        conv_cache.copy_(conv_init)
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@pytest.mark.parametrize("num_tokens", [1, 300])
def test_gate_sink(num_tokens):
    from vllm.models.inkling2.nvidia.ops.attention import gate_sink

    torch.manual_seed(0)
    num_heads, head_dim = 12, 128
    width = num_heads * head_dim
    output = torch.randn(num_tokens, num_heads, head_dim, device="cuda")
    # gate and sinks are strided column slices of a fused projection.
    proj = torch.randn(num_tokens, width + num_heads + 4, device="cuda").bfloat16()
    gate, sinks = proj[:, :width], proj[:, width : width + num_heads]
    lse = (torch.randn(num_heads, num_tokens, device="cuda") * 5).t()

    actual = torch.empty(gate.shape, device=gate.device, dtype=torch.bfloat16)
    gate_sink(output, gate, lse, sinks, actual)

    scale = torch.sigmoid(lse - sinks.float()).repeat_interleave(head_dim, dim=1)
    expected = output.view(num_tokens, -1) * torch.sigmoid(gate.float()) * scale
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)


def _make_prefill_case(
    seqs, *, page_size=64, window=0, pad=0, strided=False, seed=17, packed_kv=False
):
    torch.manual_seed(seed)
    heads, kv_heads, dim = 6, 2, HEAD_DIM
    actual = sum(ql for ql, _ in seqs)
    total = actual + pad
    seqlens = [sl for _, sl in seqs]
    nbs = [(s + page_size - 1) // page_size for s in seqlens]
    max_blk = max(nbs)
    q = torch.randn(total, heads, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    if packed_kv:
        kv = (
            torch.randn(
                sum(nbs) + 2,
                kv_heads,
                page_size,
                2 * dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.2
        )
        kc, vc = kv.transpose(1, 2).split(dim, dim=-1)
    else:
        kv = None
        kc = (
            torch.randn(
                sum(nbs) + 2,
                page_size,
                kv_heads,
                dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.2
        )
        vc = torch.randn_like(kc) * 0.2
    g_extra, s_extra = (16, 4) if strided else (0, 0)
    gate = torch.randn(
        total, heads * dim + g_extra, device="cuda", dtype=torch.bfloat16
    )[:, : heads * dim]
    sinks = torch.randn(total, heads + s_extra, device="cuda", dtype=torch.bfloat16)[
        :, :heads
    ]
    raw_bias = (
        torch.randn(actual, heads, REL_EXTENT, device="cuda", dtype=torch.bfloat16)
        * 0.1
    )
    rel = shear_rel_logits(raw_bias, seqs, 128, window > 0)
    bt = torch.zeros(len(seqs), max_blk, device="cuda", dtype=torch.int32)
    nxt, cu = 0, [0]
    for r, ((ql, _), nb) in enumerate(zip(seqs, nbs)):
        bt[r, :nb] = torch.arange(nxt, nxt + nb, device="cuda", dtype=torch.int32)
        nxt += nb
        cu.append(cu[-1] + ql)
    return dict(
        q=q,
        kc=kc,
        vc=vc,
        kv=kv,
        gate=gate,
        sinks=sinks,
        raw_bias=raw_bias,
        rel=rel,
        bt=bt,
        seqlens=torch.tensor(seqlens, device="cuda", dtype=torch.int32),
        cu=torch.tensor(cu, device="cuda", dtype=torch.int32),
        actual=actual,
        total=total,
        max_q=max(ql for ql, _ in seqs),
    )


def _gated_ref(q, kc, vc, raw_bias, seqs, bt, gate, sinks, window=0):
    ref_o, ref_lse = _ref_attention(
        q,
        kc,
        vc,
        raw_bias,
        seqs,
        bt,
        HEAD_DIM**-0.5,
        window - 1 if window > 0 else None,
    )
    return (
        ref_o.reshape(q.shape[0], -1)
        * torch.sigmoid(gate.float())
        * torch.sigmoid(ref_lse - sinks.float()).repeat_interleave(HEAD_DIM, dim=-1)
    ).to(torch.bfloat16)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
def test_plan_triton_prefill_splits(monkeypatch):
    import vllm.envs as envs
    from vllm.models.inkling2.nvidia.ops.attention import plan_triton_prefill_splits
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import sm80_launch_config

    monkeypatch.setattr(
        "vllm.models.inkling2.nvidia.ops.attention.num_compute_units", lambda: 108
    )
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    assert plan_triton_prefill_splits(True, 128, 128, 65536, 1, 24, 8, 128) == 1
    assert plan_triton_prefill_splits(False, 128, 128, 1024, 1, 24, 8, 128) == 1
    assert plan_triton_prefill_splits(False, 128, 0, 65536, 1, 24, 8, 128) == 1
    assert plan_triton_prefill_splits(False, 512, 512, 65536, 1, 24, 8, 128) == 1
    assert plan_triton_prefill_splits(False, 128, 128, 65536, 1, 24, 8, 128) in (
        4,
        8,
        16,
    )
    for group in (1, 3, 64, 128):
        assert sm80_launch_config(128, group, 0, 2)[0] >= group
    g128 = plan_triton_prefill_splits(False, 16, 16, 65536, 1, 128, 1, 128)
    assert g128 >= 2 and (g128 & (g128 - 1)) == 0
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert plan_triton_prefill_splits(False, 128, 128, 65536, 1, 24, 8, 128) == 1


@requires_sm80
@pytest.mark.parametrize("window", [0, 1024])
@pytest.mark.parametrize("num_splits", [1, 4, 16])
@pytest.mark.parametrize("page_size", [16, 64])
@torch.inference_mode()
def test_rel_prefill_attention_matches_reference(window, num_splits, page_size):
    from vllm.models.inkling2.nvidia.ops.attention import rel_prefill_attention

    seqs = [(135, 2235), (37, 37)]
    c = _make_prefill_case(
        seqs, page_size=page_size, window=window, pad=11, strided=True
    )
    out = torch.full(
        (c["total"], 6 * HEAD_DIM), 7.0, device="cuda", dtype=torch.bfloat16
    )
    rel_prefill_attention(
        c["q"],
        c["kc"],
        c["vc"],
        c["rel"],
        c["gate"],
        c["sinks"],
        out,
        block_table=c["bt"],
        cache_seqlens=c["seqlens"],
        cu_seqlens_q=c["cu"],
        max_query_len=c["max_q"],
        num_actual_tokens=c["actual"],
        softmax_scale=HEAD_DIM**-0.5,
        window=window,
        num_splits=num_splits,
    )
    a = c["actual"]
    ref = _gated_ref(
        c["q"][:a],
        c["kc"],
        c["vc"],
        c["raw_bias"],
        seqs,
        c["bt"],
        c["gate"][:a],
        c["sinks"][:a],
        window,
    )
    torch.testing.assert_close(out[:a], ref, atol=1e-2, rtol=1e-2)
    assert (out[a:] == 0).all()


@requires_sm80
@torch.inference_mode()
def test_rel_prefill_attention_cudagraph_and_edge_cases():
    from vllm.models.inkling2.nvidia.ops.attention import rel_prefill_attention

    c = _make_prefill_case([(8, 264)], seed=23)
    kw = dict(
        block_table=c["bt"],
        cache_seqlens=c["seqlens"],
        cu_seqlens_q=c["cu"],
        max_query_len=c["max_q"],
        softmax_scale=HEAD_DIM**-0.5,
        window=0,
    )
    args = (c["q"], c["kc"], c["vc"], c["rel"], c["gate"], c["sinks"])
    z_out = torch.full((8, 6 * HEAD_DIM), 5.0, device="cuda", dtype=torch.bfloat16)
    rel_prefill_attention(*args, z_out, num_actual_tokens=0, num_splits=1, **kw)
    assert (z_out == 0).all()
    for splits in (1, 4):
        out_cg, out_eager = torch.empty_like(z_out), torch.empty_like(z_out)
        rel_prefill_attention(
            *args, out_cg, num_actual_tokens=8, num_splits=splits, **kw
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            rel_prefill_attention(
                *args, out_cg, num_actual_tokens=8, num_splits=splits, **kw
            )
        c["q"].normal_(0.0, 0.2)
        c["kc"].normal_(0.0, 0.2)
        g.replay()
        rel_prefill_attention(
            *args, out_eager, num_actual_tokens=8, num_splits=splits, **kw
        )
        torch.testing.assert_close(out_cg, out_eager, atol=0, rtol=0)
    out_inf = torch.full_like(z_out, 3.0)
    rel_prefill_attention(
        c["q"],
        c["kc"],
        c["vc"],
        torch.full_like(c["rel"], float("-inf")),
        c["gate"],
        c["sinks"],
        out_inf,
        num_actual_tokens=8,
        num_splits=4,
        **kw,
    )
    assert (out_inf == 0).all()


@requires_sm80
@torch.inference_mode()
def test_triton_prefill_attention_mixed_decode_and_prefill(tmp_path, dist_init):
    import json

    import numpy as np

    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
    from vllm.models.inkling2.configs import Inkling2ModelConfig
    from vllm.models.inkling2.nvidia.attention import (
        Inkling2Attention,
        Inkling2AttentionMetadata,
    )

    seqs = [(1, 100), (40, 300)]
    c = _make_prefill_case(seqs, pad=5, seed=31, packed_kv=True)
    text_cfg = dict(
        torch_dtype="bfloat16",
        hidden_size=512,
        num_hidden_layers=1,
        local_layer_ids=[],
        sliding_window_size=128,
        vocab_size=1024,
        unpadded_vocab_size=1000,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
        rel_extent=REL_EXTENT,
        n_routed_experts=16,
        num_experts_per_tok=8,
        intermediate_size=256,
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                architectures=["Inkling2ForConditionalGeneration"],
                model_type="inkling2",
                eos_token_id=1,
                text_config=text_cfg,
            )
        )
    )
    vllm_cfg = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
    )
    cfg = Inkling2ModelConfig(**text_cfg)
    with set_current_vllm_config(vllm_cfg), torch.device("cuda"):
        conv_state = InklingConvState(
            num_kv_heads=2,
            head_dim=HEAD_DIM,
            hidden_size=cfg.hidden_size,
            kernel_size=cfg.sconv_kernel_size,
            prefix="test_mixed.conv_state",
        )
        attn = Inkling2Attention(
            cfg, is_local=False, conv_state=conv_state, prefix="test_mixed.attn"
        )
    md = Inkling2AttentionMetadata(
        num_actual_tokens=c["actual"],
        max_query_len=512,
        query_start_loc=c["cu"],
        max_seq_len=300,
        seq_lens=c["seqlens"],
        block_table=c["bt"],
        slot_mapping=torch.zeros(c["total"], device="cuda", dtype=torch.int64),
        num_decode_reqs=1,
        num_prefill_reqs=1,
        num_decode_tokens=1,
        num_prefill_tokens=40,
        seq_lens_cpu=np.array([100, 300], dtype=np.int32),
        query_lens_cpu=np.array([1, 40], dtype=np.int64),
    )
    out = torch.full(
        (c["total"], 6 * HEAD_DIM), 9.0, device="cuda", dtype=torch.bfloat16
    )
    attn._triton_prefill_attention(
        md, c["kv"], c["q"][1:], c["rel"][1:], c["gate"][1:], c["sinks"][1:], out[1:], 1
    )
    a = c["actual"]
    ref = _gated_ref(
        c["q"][1:a],
        c["kc"],
        c["vc"],
        c["raw_bias"][1:],
        [(40, 300)],
        c["bt"][1:],
        c["gate"][1:a],
        c["sinks"][1:a],
    )
    torch.testing.assert_close(out[1:a], ref, atol=1e-2, rtol=1e-2)
    assert (out[a:] == 0).all()
