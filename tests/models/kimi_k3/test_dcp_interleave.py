# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the DCP interleave index math (`dcp_interleave`) and of when the
configured interleave is final: owner / local / global round trips, local and
longest-local lengths against `get_dcp_local_seq_lens`, the causal-prefix property
the spec verify rows rely on, the #63 merge-id map, and the build-time bound."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.nvidia import dcp_interleave as di

INTERLEAVES = (1, 64, 896, 1024, 4096)
WORLDS = (2, 4, 8, 16)


def _tokens(world: int, interleave: int) -> torch.Tensor:
    # Three full rounds plus a ragged tail, capped for CPU time.
    n = min(3 * world * interleave + interleave // 2 + 17, 1 << 18)
    return torch.arange(n, dtype=torch.int64)


@pytest.mark.parametrize("interleave", INTERLEAVES)
@pytest.mark.parametrize("world", WORLDS)
def test_owner_local_global_round_trip(world, interleave):
    t = _tokens(world, interleave)
    owner = di.owner_of(t, world, interleave)
    local = di.local_of(t, world, interleave)
    assert int(owner.min()) >= 0 and int(owner.max()) < world
    assert torch.equal(di.global_of(local, owner, world, interleave), t)
    # Each rank's tokens get the local positions 0, 1, 2, ... in global order.
    for r in range(world):
        mine = local[owner == r]
        assert torch.equal(mine, torch.arange(mine.numel()))
    # The definition, token by token.
    assert torch.equal(owner, (t // interleave) % world)
    expected = (t // (world * interleave)) * interleave + t % interleave
    assert torch.equal(local, expected)


@pytest.mark.parametrize("interleave", INTERLEAVES)
@pytest.mark.parametrize("world", WORLDS)
def test_local_len_counts_owned_prefix(world, interleave):
    t = _tokens(world, interleave)
    owner = di.owner_of(t, world, interleave)
    # Every prefix length up to the token count, sampled.
    gen = torch.Generator().manual_seed(world * interleave)
    sampled = torch.randint(0, t.numel() + 1, (512,), generator=gen)
    edges = torch.arange(0, 2 * interleave + 3)
    lengths = torch.unique(torch.cat([edges, sampled, torch.tensor([t.numel()])]))
    owned = [torch.nn.functional.pad((owner == r).long(), (1, 0)) for r in range(world)]
    # [W, n + 1]: each rank's tokens below each length
    counts = torch.stack([torch.cumsum(o, 0) for o in owned])
    for r in range(world):
        got = di.local_len(lengths, r, world, interleave)
        assert torch.equal(got, counts[r, lengths])
        for n in lengths[:64].tolist():
            assert di.local_len(n, r, world, interleave) == int(counts[r, n])


@pytest.mark.parametrize("interleave", INTERLEAVES)
@pytest.mark.parametrize("world", WORLDS)
def test_local_len_matches_stock(world, interleave):
    from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

    lengths = torch.randint(
        0, 1 << 20, (1024,), generator=torch.Generator().manual_seed(7)
    ).to(torch.int32)
    stock = get_dcp_local_seq_lens(lengths, world, None, interleave)  # [n, W]
    for r in range(world):
        assert torch.equal(di.local_len(lengths, r, world, interleave), stock[:, r])


@pytest.mark.parametrize("interleave", INTERLEAVES)
@pytest.mark.parametrize("world", WORLDS)
def test_verify_rows_causal_prefix(world, interleave):
    """A spec verify row at position p sees exactly the tokens < p + 1: on rank r
    these are the local positions below local_len(p + 1, r) (rank-local order is
    global order), the bound the indexer's per-row row_ends use."""
    t = _tokens(world, interleave)
    owner = di.owner_of(t, world, interleave)
    local = di.local_of(t, world, interleave)
    gen = torch.Generator().manual_seed(interleave + world)
    for p in torch.randint(0, t.numel(), (64,), generator=gen).tolist():
        for r in range(world):
            visible = (owner == r) & (t <= p)
            bound = di.local_len(p + 1, r, world, interleave)
            assert torch.equal(visible, (owner == r) & (local < bound))


@pytest.mark.parametrize("interleave", INTERLEAVES)
@pytest.mark.parametrize("world", WORLDS)
def test_local_max_len(world, interleave):
    for max_len in (1, interleave, world * interleave - 1, 131072, 262144, 1000003):
        most = max(di.local_len(max_len, r, world, interleave) for r in range(world))
        longest = di.local_max_len(max_len, world, interleave)
        # rank 0's share, rounded up to a whole chunk
        assert 0 <= longest - most < interleave
        assert longest < -(-max_len // world) + interleave
        # Every local position below it maps below max_len + W * I.
        top = longest - 1
        for r in range(world):
            assert di.global_of(top, r, world, interleave) < di.max_global_id(
                max_len, world, interleave
            )


@pytest.mark.parametrize("world", WORLDS)
def test_local_max_len_monotonic_along_divisors(world):
    chain = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    for max_len in (4097, 131072, 262143, 1 << 20):
        sizes = [di.local_max_len(max_len, world, i) for i in chain]
        assert sizes == sorted(sizes)
        top = di.local_max_len(max_len, world, 896)
        for i in (1, 7, 14, 28, 56, 64, 112, 128, 224, 448):  # divisors of 896
            assert 896 % i == 0
            assert di.local_max_len(max_len, world, i) <= top


@pytest.mark.parametrize("interleave", INTERLEAVES)
@pytest.mark.parametrize("world", WORLDS)
def test_merge_id_to_global(world, interleave):
    t = _tokens(world, interleave)
    owner = di.owner_of(t, world, interleave)
    local = di.local_of(t, world, interleave)
    mid = di.merge_id(local, owner, world)
    assert torch.equal(di.merge_id_to_global(mid, world, interleave), t)
    assert torch.unique(mid).numel() == mid.numel()
    if interleave == 1:  # the merge id is the global id at interleave 1
        assert torch.equal(mid, t)


def test_is_pow2():
    assert [i for i in INTERLEAVES if di.is_pow2(i)] == [1, 64, 1024, 4096]


# --- When the configured interleave is final ------------------------------------


class _KV:
    def __init__(self, connector: str = "", instance: bool = True):
        self.is_kv_transfer_instance = instance
        self._connector = connector

    def has_connector(self, name: str) -> bool:
        return name == self._connector


def _cfg(
    interleave=1,
    dcp=8,
    auto=True,
    kv=None,
    block=1024,
    dcp_interleave=1,
    spec=None,
    max_model_len=1 << 18,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            cp_kv_cache_interleave_size=interleave,
            dcp_kv_cache_interleave_size=dcp_interleave,
            decode_context_parallel_size=dcp,
            _allow_auto_resolve_cp_interleave_size=auto,
        ),
        kv_transfer_config=kv,
        cache_config=SimpleNamespace(block_size=block),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        speculative_config=spec,
    )


@pytest.mark.parametrize(
    ("cfg", "may_change", "stays_one", "bound"),
    [
        (_cfg(), False, True, 1),
        (_cfg(interleave=64, auto=False), False, False, 64),
        (_cfg(kv=_KV("NixlConnector")), False, True, 1),
        (_cfg(kv=_KV("NixlPullConnector")), True, False, 1024),
        (_cfg(kv=_KV("NixlPullConnector"), block=None), True, False, 1 << 18),
        (_cfg(kv=_KV("NixlPullConnector"), auto=False, interleave=64), False, False,
         64),
        (_cfg(kv=_KV("NixlPullConnector"), dcp=1), False, True, 1),
        (_cfg(kv=_KV("MoRIIOConnector")), True, False, 1024),
        (_cfg(kv=_KV("MoRIIOConnector"), spec=object()), False, True, 1),
        (_cfg(kv=_KV(), dcp_interleave=16), True, False, 1024),
    ],
)
def test_interleave_finality(cfg, may_change, stays_one, bound):
    assert di.interleave_may_change(cfg) is may_change
    assert di.interleave_stays_one(cfg) is stays_one
    assert di.bound(cfg) == bound
    # The bound sizes at least the final shard (the final interleave divides it).
    assert di.local_max_len_bound(cfg) >= di.local_max_len(
        cfg.model_config.max_model_len,
        cfg.parallel_config.decode_context_parallel_size,
        cfg.parallel_config.cp_kv_cache_interleave_size,
    )


def test_live_interleave_reads_at_use():
    parallel = SimpleNamespace(cp_kv_cache_interleave_size=1)
    live = di.LiveInterleave(parallel)
    assert int(live) == 1
    parallel.cp_kv_cache_interleave_size = 1024  # set_kv_cache_layout
    assert int(live) == 1024
    assert int(di.LiveInterleave(live)) == 1024
    assert int(di.LiveInterleave(64)) == 64


# --- The #63 merge's algorithm at any interleave (CPU reference) -----------------


def _local_topk(scores: torch.Tensor, n: int):
    """(scores, local positions) of the top-n under (score desc, position asc)."""
    order = sorted(range(scores.numel()), key=lambda l: (-float(scores[l]), l))[:n]
    pos = torch.tensor(order, dtype=torch.int64)
    return scores[pos], pos


def _select(cands: list[tuple[float, int]], k: int) -> list[tuple[float, int]]:
    """Top-k (score, merge id) under (score desc, merge id asc): the select's
    total order on its keys `(ord16 << gid_bits) | ~mid`."""
    return sorted(cands, key=lambda c: (-c[0], c[1]))[:k]


def merge_reference(scores, end, world, interleave, topk, local_topk):
    """The exact one-round merge (kernels.py docstring) in Python: each rank's
    local top-N as merge ids, the select, the saturation mask, the rescue of
    saturated rows; returns the selected global ids and the saturation mask."""
    sent = []
    for r in range(world):
        n_r = di.local_len(end, r, world, interleave)
        pos = torch.arange(n_r)
        mine = scores[di.global_of(pos, r, world, interleave)]
        s, l = _local_topk(mine, local_topk)
        sent.append([(float(a), int(di.merge_id(b, r, world))) for a, b in zip(s, l)])
    picked = _select([c for rank in sent for c in rank], topk)
    # The K-th selected key; when round 1 holds fewer than K candidates, the
    # lowest key (the kernel's tau16 = 0): every rank that sent N words may hold
    # more, so it is saturated (at most (K - 1) // N of them: their N words are
    # all selected, fewer than K).
    tau = picked[-1][0] if len(picked) == topk else float("-inf")
    mask = 0
    for r in range(world):
        if len(sent[r]) == local_topk and all(c[0] > tau for c in sent[r]):
            mask |= 1 << r
    if mask:
        assert bin(mask).count("1") <= (topk - 1) // local_topk  # rescue_slots
        cands = []
        for r in range(world):
            if mask >> r & 1:  # its local top-K, pushed
                n_r = di.local_len(end, r, world, interleave)
                pos = torch.arange(n_r)
                mine = scores[di.global_of(pos, r, world, interleave)]
                s, l = _local_topk(mine, topk)
                cands += [
                    (float(a), int(di.merge_id(b, r, world))) for a, b in zip(s, l)
                ]
            else:
                cands += [c for c in sent[r] if c[0] >= tau]
        picked = _select(cands, topk)
    mids = torch.tensor([c[1] for c in picked], dtype=torch.int64)
    return di.merge_id_to_global(mids, world, interleave), mask


@pytest.mark.parametrize("served_n", [False, True])
@pytest.mark.parametrize("interleave", INTERLEAVES)
@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("case", ["random", "ties", "skew"])
def test_merge_exact_any_interleave(world, interleave, case, served_n):
    """Exact (the selected scores are the top-K of the union) at any interleave,
    including the block-interleave skew where the most recent I tokens, one
    rank's chunk, outrank everything (that rank saturates; the rescue is exact).
    `served_n`: N as served at this interleave (`dcp_merge_local_topk(K, W, I)`),
    else N(1), which saturates more often."""
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import dcp_merge_local_topk

    topk = 256  # (scaled down from 2048 for CPU time)
    local_topk = (
        dcp_merge_local_topk(topk, world, interleave if served_n else 1)
        or topk // 2
    )
    gen = torch.Generator().manual_seed(world * 7919 + interleave)
    end = min(4 * world * interleave + 333, 12_000)
    if case == "ties":
        scores = torch.randint(0, 8, (end,), generator=gen).float()
    elif case == "random":
        scores = torch.randn(end, generator=gen).to(torch.bfloat16).float()
    else:  # (tie-free, so the saturation below is certain)
        scores = torch.randn(end, generator=gen, dtype=torch.float64)
    chunk = (end - 1) // interleave * interleave  # the newest chunk: one rank's
    if case == "skew":
        scores[chunk:] += 8.0
    ids, mask = merge_reference(scores, end, world, interleave, topk, local_topk)
    assert ids.unique().numel() == ids.numel()
    assert int(ids.min()) >= 0 and int(ids.max()) < end
    want = scores.topk(min(topk, end)).values
    assert torch.equal(scores[ids].sort(descending=True).values, want)
    if case == "skew" and end - chunk >= topk:
        # The whole top-K is on the newest chunk's rank: it saturates (with
        # every rank that sent N words when round 1 holds fewer than K).
        assert mask >> int(di.owner_of(end - 1, world, interleave)) & 1
