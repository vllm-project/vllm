# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCM_AITER_UNIFIED_ATTN on gfx942 at head size >= 512: a mixed batch runs
its decode rows (1, or 1 + K tokens with speculative decoding) and its prefill
rows as two unified_attention calls, so the decode rows take AITER's split-KV
3d kernel instead of the 2d one."""

import itertools
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.v1.attention.backends import rocm_aiter_unified_attn as m  # noqa: E402


def _common(q_lens):
    qsl = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
    return SimpleNamespace(
        max_query_len=max(q_lens),
        num_reqs=len(q_lens),
        num_actual_tokens=int(qsl[-1]),
        query_start_loc_cpu=qsl,
    )


@pytest.mark.parametrize(
    "q_lens,threshold,split_mixed,expect",
    [
        ([1, 1, 1, 300], 1, True, (3, 3, 1)),
        ([6, 6, 1, 6, 2048], 6, True, (4, 19, 6)),
        ([6, 6, 7], 6, True, (2, 12, 6)),  # one past the threshold: a prefill
        ([6, 7], 6, True, (1, 6, 6)),
        # a prefill first: no decode rows, one call
        ([2048, 6, 6, 6], 6, True, (0, 0, 0)),
        # decode rows after the first prefill go with the prefill call
        ([6, 6, 300, 6, 1], 6, True, (2, 12, 6)),
        # short extends (2-5 new tokens) and a fresh 4-token prompt are decodes
        ([6, 6, 3, 5, 2, 4096], 6, True, (5, 22, 6)),
        ([6, 6, 4, 900], 6, True, (3, 16, 6)),
        ([6, 6, 6], 6, True, (0, 0, 0)),  # decode-only: one call
        ([500, 300], 6, True, (0, 0, 0)),  # prefill-only: one call
        ([1, 1, 1, 300], 1, False, (0, 0, 0)),  # not gfx942 / head < 512
    ],
)
def test_builder_records_the_decode_rows(
    q_lens, threshold, split_mixed, expect, monkeypatch
):
    common = _common(q_lens)
    builder = object.__new__(m.RocmAiterUnifiedAttentionMetadataBuilder)
    builder.decode_threshold = threshold
    builder.split_mixed = split_mixed
    monkeypatch.setattr(
        m.RocmAttentionMetadataBuilder,
        "build",
        lambda self, *a, **k: m.RocmAttentionMetadata(
            num_actual_tokens=common.num_actual_tokens,
            max_query_len=common.max_query_len,
            query_start_loc=None,
            max_seq_len=0,
            seq_lens=None,
            block_table=None,
            slot_mapping=None,
        ),
    )
    md = builder.build(0, common)
    assert (md.num_decodes, md.num_decode_tokens, md.max_decode_query_len) == expect


def test_draft_decode_update_never_splits():
    """Draft decode steps reuse the first draft step's metadata in place; they
    run one token per sequence, so a split recorded there is cleared."""
    builder = object.__new__(m.RocmAiterUnifiedAttentionMetadataBuilder)
    md = m.RocmAiterUnifiedAttentionMetadata(
        num_actual_tokens=305,
        max_query_len=300,
        query_start_loc=None,
        max_seq_len=0,
        seq_lens=None,
        block_table=None,
        slot_mapping=None,
        num_decodes=5,
        num_decode_tokens=5,
        max_decode_query_len=1,
    )
    builder.update_draft_decode_metadata(md)
    assert (md.num_decodes, md.num_decode_tokens, md.max_decode_query_len) == (
        0,
        0,
        0,
    )


SPLIT_CASES = [
    ([1] * 7 + [300], [9000 + 700 * i for i in range(7)] + [12000]),
    ([6] * 5 + [1, 6] + [2048], [5000 * (i + 1) for i in range(7)] + [40000]),
    ([6, 6] + [17, 2500], [64, 70000, 20000, 33000]),  # two prefill rows
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("q_lens,s_lens", SPLIT_CASES)
def test_split_forward_matches_one_call(q_lens, s_lens):
    """The forward's two calls against one unified_attention call over the
    batch, at Gemma 4's global layer shape (32 query heads, 4 KV heads, head
    size 512, FP8 KV cache)."""
    pytest.importorskip("aiter")
    from aiter.ops.triton.unified_attention import unified_attention

    nq, nkv, d, bs = 32, 4, 512, 64
    fp8 = current_platform.fp8_dtype()
    g = torch.Generator(device="cuda").manual_seed(2)
    nblk = sum((s + bs - 1) // bs for s in s_lens) + 1
    kv_cache = torch.randn(nblk, nkv, bs, 2 * d, device="cuda", generator=g).to(fp8)
    nt = sum(q_lens)
    query = torch.randn(nt, nq, d, device="cuda", generator=g).to(fp8)
    qsl = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
    bt = torch.zeros(len(s_lens), max(s_lens) // bs + 1, dtype=torch.int32)
    off = 0
    for i, s in enumerate(s_lens):
        b = (s + bs - 1) // bs
        bt[i, :b] = torch.arange(off, off + b, dtype=torch.int32)
        off += b
    threshold = max(q for q in q_lens if q <= 6)
    nd = next(i for i, q in enumerate(q_lens) if q > threshold)

    impl = object.__new__(m.RocmAiterUnifiedAttentionImpl)
    impl.attn_type = m.AttentionType.DECODER
    impl.head_size = d
    impl.scale = d**-0.5
    impl.kv_cache_dtype = "fp8"
    impl.fp8_dtype = fp8
    impl.sinks = None
    impl.alibi_slopes = None
    impl.sliding_window = (-1, -1)
    impl.logits_soft_cap = 0
    impl._shuffle_kv_layout = impl._use_shuffle_kv = False
    calls = []

    def record(**kw):
        calls.append(kw["max_seqlen_q"])
        return unified_attention(**kw)

    impl.unified_attention = record
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    layer = SimpleNamespace(_q_scale=one, _k_scale=one, _v_scale=one)
    outs = []
    for num_decodes in (0, nd):
        md = m.RocmAiterUnifiedAttentionMetadata(
            num_actual_tokens=nt,
            max_query_len=max(q_lens),
            query_start_loc=qsl.cuda(),
            max_seq_len=max(s_lens),
            seq_lens=torch.tensor(s_lens, dtype=torch.int32, device="cuda"),
            block_table=bt.cuda(),
            slot_mapping=None,
            num_decodes=num_decodes,
            num_decode_tokens=int(qsl[num_decodes]),
            max_decode_query_len=threshold if num_decodes else 0,
        )
        out = torch.zeros(nt, nq, d, dtype=torch.bfloat16, device="cuda")
        impl.forward(layer, query, None, None, kv_cache, md, out)
        outs.append(out)
    assert calls == [max(q_lens), threshold, max(q_lens)]
    assert not torch.isnan(outs[1]).any()
    # the decode rows' split-KV partials and the 2d kernel's single pass round
    # differently (FP8 P, bf16 output): a few elements differ by ~3 bf16 ulps
    torch.testing.assert_close(outs[1].float(), outs[0].float(), atol=3e-2, rtol=1e-2)
