# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ops/fp4_indexer_logits against AITER's pa_mqa_logits_fp4_rowgroup: the same
fp32 scores bit for bit and the same top-k, at the Kimi-K3.1 decode shapes."""

import itertools

import pytest
import torch
from vllm.platforms import current_platform

if not current_platform.is_rocm() or not torch.cuda.is_available():
    pytest.skip("ROCm GPU required", allow_module_level=True)
pytest.importorskip("flydsl")
if "gfx95" not in torch.cuda.get_device_properties(0).gcnArchName:
    pytest.skip("gfx950 MFMA required", allow_module_level=True)

from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (  # noqa: E402
    flydsl_pa_mqa_logits_fp4_rowgroup,
    make_fp4_mqa_plan,
)

from vllm.models.kimi_k3.amd.ops import fp4_indexer  # noqa: E402
from vllm.models.kimi_k3.amd.ops.fp4_indexer import (  # noqa: E402
    cache_views,
    quantize_queries,
    store_keys,
)
from vllm.models.kimi_k3.amd.ops.fp4_indexer_logits import (  # noqa: E402
    fp4_indexer_logits,
    supported,
)

HEADS, PAGE, WIDTH_PAGES = 32, 64, 16400
# the merged cache's block row (MLA pages beside the index pages) and a
# contiguous one
STRIDES = (4352, 46336)


def _case(seed, ctxs, qlens, stride, quantized_keys, pad_rows=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = torch.device("cuda")
    pages = [-(-c // PAGE) for c in ctxs]
    pool = sum(pages) + 8
    raw = torch.zeros(pool * stride, dtype=torch.uint8, device=dev)
    cache = raw.as_strided((pool, 64, 68), (stride, 68, 1))
    perm = torch.randperm(pool, device=dev, generator=gen).to(torch.int32)
    bt = torch.zeros((len(ctxs), WIDTH_PAGES), dtype=torch.int32, device=dev)
    at = 0
    for s, n in enumerate(pages):
        bt[s, :n] = perm[at : at + n]
        at += n
    if quantized_keys:
        for s, c in enumerate(ctxs):
            keys = torch.randn((c, 128), device=dev, generator=gen).to(torch.bfloat16)
            pos = torch.arange(c, device=dev)
            slots = (bt[s, pos // PAGE].long() * PAGE + pos % PAGE).contiguous()
            store_keys(keys, cache, slots)
    else:
        raw.copy_(
            torch.randint(0, 256, raw.shape, device=dev, generator=gen).to(torch.uint8)
        )
        scales = raw.as_strided((pool, 256), (stride, 1), 4096)
        scales.copy_(
            torch.randint(118, 131, scales.shape, device=dev, generator=gen).to(
                torch.uint8
            )
        )
    rows = sum(qlens)
    q = torch.randn((rows + pad_rows, HEADS, 128), device=dev, generator=gen)
    q_payload, q_scales = quantize_queries(q.to(torch.bfloat16))
    weights = torch.randn((rows + pad_rows, HEADS), device=dev, generator=gen) * 0.05
    starts = torch.tensor([0, *itertools.accumulate(qlens)], dtype=torch.int32)
    ends = []
    for c, n in zip(ctxs, qlens):
        ends += [c - n + 1 + i for i in range(n)]
    ends += [0] * pad_rows
    return dict(
        cache=cache,
        bt=bt,
        q_payload=q_payload,
        q_scales=q_scales,
        weights=weights,
        starts=starts.to(dev),
        ends=torch.tensor(ends, dtype=torch.int32, device=dev),
        max_qlen=max(qlens),
    )


def _aiter(c):
    payload, scales = cache_views(c["cache"])
    rows = c["q_payload"].shape[0]
    plan = make_fp4_mqa_plan(
        num_seqs=c["starts"].numel() - 1,
        max_qlen=c["max_qlen"],
        num_rows=rows,
        heads=HEADS,
        page_size=PAGE,
        max_seq_len=WIDTH_PAGES * PAGE,
    )
    out = torch.full((rows, WIDTH_PAGES * PAGE), float("nan"), device="cuda")
    return flydsl_pa_mqa_logits_fp4_rowgroup(
        plan,
        c["q_payload"],
        c["q_scales"],
        payload,
        scales,
        c["bt"],
        c["weights"],
        c["starts"],
        c["ends"],
        out=out,
    )


def _ours(c, **kw):
    payload, scales = cache_views(c["cache"])
    rows = c["q_payload"].shape[0]
    out = torch.full((rows, WIDTH_PAGES * PAGE), float("nan"), device="cuda")
    return fp4_indexer_logits(
        c["q_payload"],
        c["q_scales"],
        payload,
        scales,
        c["bt"],
        c["weights"],
        c["starts"],
        c["ends"],
        out,
        **kw,
    )


def _assert_same(c, ref, got, topk=2048):
    for r, end in enumerate(c["ends"].tolist()):
        a = ref[r, :end].view(torch.int32)
        b = got[r, :end].view(torch.int32)
        assert torch.equal(a, b), f"row {r}: {(a != b).sum().item()} of {end} differ"
        if end > topk:
            ia = torch.topk(ref[r, :end], topk).indices.sort().values
            ib = torch.topk(got[r, :end], topk).indices.sort().values
            assert torch.equal(ia, ib), f"row {r}: top-{topk} differs"


@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize(
    "ctxs,qlens",
    [
        ((131072,), (8,)),
        ((131072, 131072), (8, 8)),
        ((32768, 70017), (8, 8)),
        ((300,), (8,)),
        ((5000, 64, 9000), (8, 1, 5)),
    ],
)
def test_bit_equal_to_aiter(ctxs, qlens, stride):
    c = _case(0, ctxs, qlens, stride, quantized_keys=True)
    _assert_same(c, _aiter(c), _ours(c))


@pytest.mark.parametrize(
    "kw",
    [
        dict(rows=4),
        dict(rows=2, ctas=1024),
        dict(rows=2, depth=3, pipe=False),
        dict(rows=2, packed=True),
        dict(rows=1, waves=8),
    ],
)
def test_variants_bit_equal(kw):
    c = _case(1, (65536, 40000), (8, 8), STRIDES[1], quantized_keys=False)
    _assert_same(c, _aiter(c), _ours(c, **kw))


def test_graph_padding_rows():
    # rows past the last request (graph padding) have bound 0: never written
    c = _case(2, (20000, 20000), (8, 8), STRIDES[0], quantized_keys=True, pad_rows=4)
    got = _ours(c)
    _assert_same(c, _aiter(c), got)
    assert torch.isnan(got[16:, :64]).all()


def test_score_paged_route(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode import levers

    c = _case(3, (50000,), (8,), STRIDES[1], quantized_keys=True)
    q = torch.zeros((8, HEADS, 128), dtype=torch.bfloat16, device="cuda")

    def score():
        return fp4_indexer.score_paged(
            q,
            c["cache"],
            c["weights"],
            c["bt"],
            c["starts"],
            c["ends"],
            8,
            (c["q_payload"], c["q_scales"]),
        )

    monkeypatch.setattr(levers, "_active", False)
    ref = score()
    monkeypatch.setattr(levers, "_active", True)
    monkeypatch.setenv("VLLM_K3_INDEXER_LOGITS", "1")
    assert supported(HEADS, 1, 8, 8)
    _assert_same(c, ref, score())


@pytest.mark.parametrize("ctx", [2051, 300663, 471509])
def test_tp8_query_shards_preserve_causal_logits(ctx):
    """A rank's single row must respect its own end, even across a page."""
    from vllm.models.kimi_k3.amd.dsa import _score_shard

    c = _case(23, (ctx,), (8,), STRIDES[1], quantized_keys=True)
    rows = [
        _score_shard(
            c["q_payload"],
            c["q_scales"],
            c["cache"],
            c["weights"],
            c["bt"],
            c["starts"],
            c["ends"],
            rank,
        )
        for rank in range(8)
    ]
    _assert_same(c, _ours(c), torch.cat(rows))


@pytest.mark.parametrize("length", [0, 65, 2047, 2048, 300663])
def test_sampled_selection_overwrites_short_rows(length):
    """The direct TP gather uses a fresh, uninitialized local index row."""
    from aiter.ops.topk import top_k_per_row_prefill_sampled

    from vllm.models.kimi_k3.amd.dsa import _sampled_buffers, _sampled_serves

    width, k = 1048576, 2048
    logits = torch.arange(width, device="cuda", dtype=torch.float32)[None]
    indices = torch.full((1, k), -777, device="cuda", dtype=torch.int32)
    ends = torch.tensor([length], device="cuda", dtype=torch.int32)
    assert _sampled_serves(1, width, k, logits.get_device())
    starts, scratch = _sampled_buffers(logits.device, 1, width, k)
    top_k_per_row_prefill_sampled(
        logits, starts, ends, indices, None, 1, width, 1, k, workspace=scratch
    )
    expected = torch.arange(length - k, length, device="cuda", dtype=torch.int32)
    assert torch.equal(indices[0].sort().values, expected.clamp_min(-1))
