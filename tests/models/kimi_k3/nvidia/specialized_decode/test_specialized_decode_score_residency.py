# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_SCO: the DCP scorer's tile residency schedule (IndexerScore.kernel_sco) on
MXFP4 keys writes the stock scorer's logits scratch byte for byte, at DCP16 x 8
rows and DCP8 x 5 / 6 rows, from no tile to more tiles than CTAs (the stock
ranges again), with partial last tiles and two requests, with and without the
scorer's key prefetch (K31_S22SP)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="the specialized decode kernels need SM100/SM103",
)

UNIT, TILE = 64, 128  # keys per indexer page / per scorer tile
MAX_MODEL_LEN = 600_000
LOCAL_TOPK = {8: 384, 16: 192}  # the merge's candidates per rank
SENTINEL = 0x5A5A  # BF16 bits of about 2^53, far above any logit of these inputs


def local_len(context, rank, world):
    """A rank's keys of a context (interleave 1)."""
    return max(0, (context - rank + world - 1) // world)


def tiles_context(tiles, world):
    """A context whose last verify row holds `tiles` tiles on rank 0, the last
    one half full (none for 0)."""
    return world * (TILE * (tiles - 1) + UNIT) if tiles else 0


# name: (DCP world, verify rows per request, contexts or ("tiles", n) /
# ("sms", k) for one request of n / SM count + k tiles, rank)
CASES = {
    "dcp16_none": (16, 8, ("tiles", 0), 0),
    "dcp16_one": (16, 8, [7], 0),
    "dcp16_two": (16, 8, ("tiles", 2), 3),
    "dcp16_32k": (16, 8, [32768], 5),
    "dcp16_131k": (16, 8, [131072], 15),
    "dcp16_sms": (16, 8, ("sms", 0), 0),
    "dcp16_sms_plus_one": (16, 8, ("sms", 1), 0),
    "dcp16_330k": (16, 8, [330000], 7),
    "dcp16_two_requests": (16, 8, [131072, 32768], 0),
    "dcp8_q5_100k": (8, 5, [100000], 3),
    "dcp8_q5_sms": (8, 5, ("sms", 0), 0),
    "dcp8_q5_sms_plus_one": (8, 5, ("sms", 1), 7),
    "dcp8_q6_100k": (8, 6, [100000], 7),
    "dcp8_q6_600k": (8, 6, [600000], 0),
    "dcp8_two_requests": (8, 5, [100000, 4], 0),
}


def case_inputs(world, q, contexts, rank, seed):
    """Random MXFP4 keys (E2M1 codes, UE8M0 scales) under a random block table,
    each row's local key count, the MXFP4 query rows and BF16 head weights."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.index import (
        FP4_ENTRY,
        fp4_query_views,
    )

    gen = torch.Generator(device="cuda").manual_seed(seed)
    ends = [
        local_len(max(0, c - (q - 1) + j), rank, world)
        for c in contexts
        for j in range(q)
    ]
    rows = len(ends)
    need = [
        max(1, -(-max(ends[r * q : (r + 1) * q]) // UNIT)) for r in range(len(contexts))
    ]
    blocks = sum(need) + 3
    kv = torch.empty(blocks, UNIT, FP4_ENTRY, dtype=torch.uint8, device="cuda")
    page = kv.view(blocks, UNIT * FP4_ENTRY)  # [64 x 64 B E2M1 | 64 x 4 UE8M0]
    page[:, : UNIT * 64] = torch.randint(
        0, 256, (blocks, UNIT * 64), device="cuda", generator=gen
    ).to(torch.uint8)
    page[:, UNIT * 64 :] = torch.randint(
        118, 127, (blocks, UNIT * 4), device="cuda", generator=gen
    ).to(torch.uint8)
    perm = torch.randperm(blocks, device="cuda", generator=gen).int()
    pages = -(-local_len(MAX_MODEL_LEN, 0, world) // UNIT)
    table = torch.zeros(len(contexts), pages, dtype=torch.int32, device="cuda")
    used = 0
    for r, n in enumerate(need):
        table[r, :n] = perm[used : used + n]
        used += n
    q_rows = torch.zeros(rows, 32, 128, dtype=torch.uint8, device="cuda")
    packed, scales = fp4_query_views(q_rows, rows)
    packed.copy_(
        torch.randint(0, 256, packed.shape, device="cuda", generator=gen).to(
            torch.uint8
        )
    )
    exps = torch.randint(120, 130, (rows, 32, 4), device="cuda", generator=gen)
    scales.copy_(exps.to(torch.uint8).view(torch.int32).view(rows, 32))
    weights = (torch.randn(rows, 32, device="cuda", generator=gen) * 0.05).bfloat16()
    ends_t = torch.tensor(ends, dtype=torch.int32, device="cuda")
    decode = SimpleNamespace(seq_lens=ends_t.view(rows, 1), block_table=table)
    return SimpleNamespace(
        kv=kv, decode=decode, ends=ends_t, q_rows=q_rows, weights=weights, rows=rows
    )


@pytest.fixture
def indexer_module():
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import indexer

    indexer.compile_indexer.cache_clear()
    yield indexer
    indexer.compile_indexer.cache_clear()  # no kernel of a patched switch stays


def scorer(module, monkeypatch, kv, world, rows, q, sco, prefetch):
    """A DCP FusedIndexer whose scorer is compiled with the given switches."""
    monkeypatch.setattr(module, "SCO", sco)
    monkeypatch.setattr(module, "S22_SCORE_PREFETCH", prefetch)
    module.compile_indexer.cache_clear()
    stub = SimpleNamespace(
        k_cache=SimpleNamespace(kv_cache=kv),
        topk_tokens=2048,
        max_model_len=MAX_MODEL_LEN,
        dcp_world_size=world,
    )
    fused = module.FusedIndexer(
        stub, [(rows, q)], torch.device("cuda"), rows, local_topk=LOCAL_TOPK[world]
    )
    sco_kernel = module.IndexerScore(rows, q, fused.ctas, 0, fused.pitch, fp4=True)
    assert sco_kernel.sco == sco
    return fused


def scratch_after_score(fused, x, q):
    """The logits scratch of the step's rows after one scorer launch (pre-filled
    with SENTINEL, so stray and missing stores show too)."""
    fused.logits.fill_(SENTINEL)
    fused.score(x.q_rows, x.weights, x.decode, x.rows, q)
    torch.accelerator.synchronize()
    return fused.logits[: x.rows * fused.pitch].clone()


@pytest.mark.parametrize("prefetch", [True, False])
@pytest.mark.parametrize("case", list(CASES))
def test_score_residency_matches_stock(case, prefetch, indexer_module, monkeypatch):
    world, q, contexts, rank = CASES[case]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if isinstance(contexts, tuple):
        kind, n = contexts
        contexts = [tiles_context(n if kind == "tiles" else sms + n, world)]
    x = case_inputs(world, q, contexts, rank, seed=len(case) * 101 + rank)
    tiles = sum(-(-int(x.ends[r * q + q - 1]) // TILE) for r in range(len(contexts)))
    if case.endswith("sms"):
        assert tiles == sms, (case, tiles)
    if case.endswith("plus_one"):
        assert tiles == sms + 1, (case, tiles)

    stock = scorer(indexer_module, monkeypatch, x.kv, world, x.rows, q, False, prefetch)
    want = scratch_after_score(stock, x, q)
    # Every key before its row's end is written, nothing else.
    assert int((want != SENTINEL).sum()) == int(x.ends.sum()), case

    sco = scorer(indexer_module, monkeypatch, x.kv, world, x.rows, q, True, prefetch)
    for _ in range(2):
        got = scratch_after_score(sco, x, q)
        assert torch.equal(got, want), (case, int((got != want).sum()))
