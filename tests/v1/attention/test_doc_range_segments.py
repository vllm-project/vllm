# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare document-range attention with a dense causal-or-same-block mask."""

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import build_doc_range_segments


def _metadata(ranges, q_lens, seq_lens, block_table) -> CommonAttentionMetadata:
    device = block_table.device
    qsl = torch.tensor(np.concatenate([[0], np.cumsum(q_lens)]), dtype=torch.int32)
    seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=qsl.to(device),
        query_start_loc_cpu=qsl,
        seq_lens=seq_lens_cpu.to(device),
        num_reqs=len(q_lens),
        num_actual_tokens=int(qsl[-1]),
        max_query_len=max(q_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=block_table,
        slot_mapping=torch.empty(0, dtype=torch.int64, device=device),
        seq_lens_cpu_upper_bound=seq_lens_cpu,
        mm_req_doc_ranges=ranges,
    )


@pytest.mark.parametrize(
    "ranges,q_lens,seq_lens,expected",
    [
        # A decode, a PrefixLM prefill, an empty row and a causal prefill.
        (
            {1: [(0, 6), (7, 9)]},
            [1, 10, 0, 5],
            [30, 10, 0, 12],
            ([0, 1, 8, 11, 16], [0, 1, 1, 3], [30, 7, 10, 12], [0, 0, 0, 1], 30),
        ),
        # 4 cached tokens: queries are positions [4, 10).
        ({0: [(0, 6), (7, 9)]}, [6], [10], ([0, 3, 6], [0, 0], [7, 10], False, 10)),
        # A step that ends at the prefix.
        ({0: [(0, 6), (7, 9)]}, [7], [7], ([0, 7], [0], [7], False, 7)),
        # Queries past the last block are causal; a row past all of its
        # blocks is one causal segment.
        (
            {0: [(0, 6), (7, 9)], 1: [(0, 3)]},
            [5, 2],
            [13, 8],
            ([0, 2, 5, 7], [0, 0, 1], [10, 13, 8], [0, 1, 1], 13),
        ),
        # No blocks in the step.
        ({}, [1, 5], [30, 12], None),
    ],
    ids=["mixed_batch", "cache_hit", "ends_at_prefix", "past_blocks", "no_blocks"],
)
def test_split(ranges, q_lens, seq_lens, expected):
    block_table = torch.arange(len(q_lens), dtype=torch.int32)[:, None]
    seg = build_doc_range_segments(_metadata(ranges, q_lens, seq_lens, block_table))
    if expected is None:
        assert seg is None
        return
    assert seg is not None
    q_starts, reqs, k_lens, causal, max_seq_len = expected
    assert seg.query_start_loc.tolist() == q_starts
    assert seg.block_table_tensor[:, 0].tolist() == reqs
    assert seg.seq_lens.tolist() == k_lens
    assert torch.as_tensor(seg.causal).tolist() == causal
    assert seg.max_query_len == max(np.diff(q_starts))
    assert seg.max_seq_len == max_seq_len


def test_no_ranges_without_cpu_bound():
    common = _metadata({0: []}, [1], [1], torch.tensor([[0]], dtype=torch.int32))
    assert (
        build_doc_range_segments(common.replace(seq_lens_cpu_upper_bound=None)) is None
    )


def test_unordered_ranges_with_gap_and_int64_offsets():
    table = torch.tensor([[0]], dtype=torch.int32)
    common = _metadata({0: [(5, 6), (0, 2)]}, [7], [7], table)
    seg = build_doc_range_segments(
        common.replace(query_start_loc_cpu=common.query_start_loc_cpu.long())
    )
    assert seg is not None
    torch.testing.assert_close(seg.seq_lens, torch.tensor([3, 5, 7], dtype=torch.int32))
    assert seg.query_start_loc.tolist() == [0, 3, 5, 7]
    assert torch.as_tensor(seg.causal).tolist() == [0, 1, 0]


def _reference(q, k, v, q_pos, ranges, scale):
    kp = torch.arange(k.shape[0], device=q.device)
    mask = kp[None, :] <= q_pos[:, None]
    for s, t in ranges:
        qi = (q_pos >= s) & (q_pos <= t)
        ki = (kp >= s) & (kp <= t)
        mask |= qi[:, None] & ki[None, :]
    group = q.shape[1] // k.shape[1]
    kf = k.float().repeat_interleave(group, dim=1)
    vf = v.float().repeat_interleave(group, dim=1)
    s_ = torch.einsum("qhd,khd->hqk", q.float(), kf) * scale
    s_ = s_.masked_fill(~mask[None], float("-inf"))
    return torch.einsum("hqk,khd->qhd", s_.softmax(-1), vf)


def _fa4(q, k_cache, v_cache, seg, scale):
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    dynamic = seg.causal if isinstance(seg.causal, torch.Tensor) else None
    out = torch.empty_like(q)
    flash_attn_varlen_func(
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        cu_seqlens_q=seg.query_start_loc,
        max_seqlen_q=seg.max_query_len,
        seqused_k=seg.seq_lens,
        max_seqlen_k=seg.max_seq_len,
        softmax_scale=scale,
        causal=dynamic is not None or seg.causal is True,
        block_table=seg.block_table_tensor,
        dynamic_causal=dynamic,
        fa_version=4,
    )
    return out


def _trtllm(q, k_cache, v_cache, seg, scale):
    from flashinfer.prefill import trtllm_batch_context_with_kv_cache

    page = k_cache.shape[1]
    cum_pages = torch.zeros(
        seg.seq_lens.shape[0] + 1, dtype=torch.int32, device=q.device
    )
    torch.cumsum((seg.seq_lens + page - 1) // page, dim=0, out=cum_pages[1:])
    workspace = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=q.device)
    # HND: (pages, kv heads, page, head dim).
    kv_cache = tuple(c.transpose(1, 2).contiguous() for c in (k_cache, v_cache))

    def run(causal: bool) -> torch.Tensor:
        return trtllm_batch_context_with_kv_cache(
            query=q,
            kv_cache=kv_cache,
            workspace_buffer=workspace,
            block_tables=seg.block_table_tensor,
            seq_lens=seg.seq_lens,
            max_q_len=seg.max_query_len,
            max_kv_len=seg.max_seq_len,
            bmm1_scale=scale,
            bmm2_scale=1.0,
            batch_size=seg.seq_lens.shape[0],
            cum_seq_lens_q=seg.query_start_loc,
            cum_seq_lens_kv=cum_pages,
            causal=causal,
        )

    if not isinstance(seg.causal, torch.Tensor):
        return run(seg.causal)
    q_seg = seg.query_start_loc[1:] - seg.query_start_loc[:-1]
    token_causal = torch.repeat_interleave(seg.causal.bool(), q_seg)
    return torch.where(token_causal[:, None, None], run(True), run(False))


def _triton(q, k_cache, v_cache, seg, scale):
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    out = torch.empty_like(q)
    unified_attention(
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        cu_seqlens_q=seg.query_start_loc,
        max_seqlen_q=seg.max_query_len,
        seqused_k=seg.seq_lens,
        max_seqlen_k=seg.max_seq_len,
        softmax_scale=scale,
        causal=seg.causal,
        window_size=(-1, -1),
        block_table=seg.block_table_tensor,
        softcap=0.0,
        q_descale=None,
        k_descale=1.0,
        v_descale=1.0,
    )
    return out


# (sequence length, query length, inclusive blocks)
REQS = [
    (700, 700, [(0, 499), (500, 699)]),
    (900, 500, [(0, 599), (600, 899)]),
    (333, 1, []),
    (257, 257, []),
    (400, 400, [(0, 399), (400, 599)]),
]


@pytest.mark.parametrize("ranged_only", [False, True])
@pytest.mark.parametrize("backend", ["triton", "fa4_or_trtllm"])
def test_segments_match_reference(backend, ranged_only):
    cuda = current_platform.is_cuda()
    if cuda and backend == "triton":
        attention = _triton
    elif cuda and current_platform.is_device_capability_family(90):
        attention = _fa4
    elif cuda and current_platform.is_device_capability_family(100):
        attention = _trtllm
    else:
        pytest.skip("doc range segments run on CUDA (Triton), SM90 and SM100")
    torch.manual_seed(0)
    dev = "cuda"
    page, num_heads, num_kv_heads, head_dim = 64, 8, 2, 512
    reqs = [r for r in REQS if r[2] or not ranged_only]
    pages = [(s + page - 1) // page for s, _, _ in reqs]
    num_pages = sum(pages) + 4
    shape = (num_pages, page, num_kv_heads, head_dim)
    k_cache = torch.randn(shape, device=dev, dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    block_table = torch.zeros(len(reqs), max(pages), dtype=torch.int32, device=dev)
    perm = torch.randperm(num_pages, device=dev).to(torch.int32)
    nxt = 0
    for i, n in enumerate(pages):
        block_table[i, :n] = perm[nxt : nxt + n]
        nxt += n
    ranges = {i: r for i, (_, _, r) in enumerate(reqs) if r}
    metadata = _metadata(
        ranges, [ql for _, ql, _ in reqs], [s for s, _, _ in reqs], block_table
    )
    qsl = metadata.query_start_loc_cpu
    q = torch.randn(int(qsl[-1]), num_heads, head_dim, device=dev).bfloat16()
    seg = build_doc_range_segments(metadata)
    assert seg is not None
    if ranged_only:
        assert seg.causal is False
    else:
        assert isinstance(seg.causal, torch.Tensor)
    scale = head_dim**-0.5
    out = attention(q, k_cache, v_cache, seg, scale)
    for i, (s, ql, r) in enumerate(reqs):
        blocks = block_table[i, : pages[i]].long()
        k = k_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:s]
        v = v_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:s]
        q_pos = torch.arange(s - ql, s, device=dev)
        ref = _reference(q[qsl[i] : qsl[i + 1]], k, v, q_pos, r, scale)
        torch.testing.assert_close(
            out[qsl[i] : qsl[i + 1]].float(), ref, atol=2e-2, rtol=2e-2
        )
