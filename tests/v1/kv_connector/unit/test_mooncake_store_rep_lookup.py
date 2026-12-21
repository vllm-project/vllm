# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Representative-key Mooncake lookups (``lookup_rep_keys``) return exactly the
full probe's hit, with one key per (hash unit, group class) probed.

The store is modelled as a key set. Each trial writes a random prefix (all
groups x rank namespaces), keeps Mamba states only at a few units, then breaks
the "siblings are written together" assumption in random ways (missing sibling
namespace or group, missing representative, holes). The inferred hit must equal
the full probe's hit in every trial, with and without the selective lease."""

import dataclasses
import hashlib
import random
import threading

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store import (
    worker as msw,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
    ChunkedTokenDatabase,
    KeyMetadata,
    MooncakeLookupResult,
    PoolKey,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.metrics import (
    MooncakeStoreConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.selective_lease import (  # noqa: E501
    SelectiveLookupLease,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
)

UNIT = 16
N_UNITS = 40


def _hashes(n: int, seed: int) -> list[BlockHash]:
    out, h = [], seed.to_bytes(8, "little")
    for i in range(n):
        h = hashlib.sha256(h + i.to_bytes(4, "little")).digest()
        out.append(BlockHash(h))
    return out


def _make_worker(*, dcp: int, fine_grained: bool, n_mla: int, n_mamba: int, rep: bool):
    w = object.__new__(msw.MooncakeStoreWorker)
    w._capacity_only = False
    w._selective_lease = None
    w._report_attn_hit = False
    w.block_size = 4 * UNIT
    w.hash_block_size = UNIT
    w.tp_size = 4
    w.dcp_size = dcp
    w.pcp_size = 1
    w.pp_size = 1
    w.tp_rank = 0
    w.num_kv_head = 2
    w.store_tp_size = None
    w._kv_connector_stats_lock = threading.Lock()
    w.kv_connector_stats = MooncakeStoreConnectorStats()
    groups = [
        KVCacheGroupSpec(
            [f"mla{i}"],
            MLAAttentionSpec(
                block_size=4 * UNIT, num_kv_heads=1, head_size=8, dtype=torch.uint8
            ),
        )
        for i in range(n_mla)
    ]
    groups.append(
        KVCacheGroupSpec(
            ["gqa"],
            FullAttentionSpec(
                block_size=UNIT, num_kv_heads=8, head_size=8, dtype=torch.uint8
            ),
        )
    )
    groups += [
        KVCacheGroupSpec(
            [f"kda{i}"],
            MambaSpec(
                block_size=4 * UNIT, shapes=((1, 1),), dtypes=(torch.float32,),
                mamba_cache_mode="align",
            ),
        )
        for i in range(n_mamba)
    ]
    w._kv_cache_groups = groups
    w.coord = msw.MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=4 * UNIT,
        hash_block_size=UNIT,
        enable_partial_hash_hits=fine_grained,
    )
    w._group_tp_replication_factors = w._compute_group_tp_replication_factors()
    meta = KeyMetadata("m", 0, 0, 0, 0, cache_prefix="pfx")
    w.token_dbs = [
        ChunkedTokenDatabase(
            dataclasses.replace(meta, group_id=g), g_spec.kv_cache_spec.block_size,
            hash_block_size=UNIT,
        )
        for g, g_spec in enumerate(groups)
    ]
    w._init_lookup_key_prefixes()
    w._lookup_rep = rep
    w._lookup_rep_shadow = 0
    w._rep_stats = [0] * 7
    w._rep_members = w._rep_lookup_plan() if rep else None
    return w


class KeyStore:
    """Mooncake store model: a key set; counts probed keys."""

    def __init__(self, keys: set[str]):
        self.keys = keys
        self.probed = 0
        self.calls: list[int] = []

    def batch_is_exist(self, keys):
        self.probed += len(keys)
        self.calls.append(len(keys))
        return [1 if k in self.keys else 0 for k in keys]

    batch_probe_key = batch_is_exist


def _all_keys(w, hashes, units):
    """Every key a full probe could ask for at ``units``: (group, unit) ->
    keys over the group's rank namespaces (chunk-end hashes for non-fine)."""
    out = {}
    for g, prefixes in enumerate(w._lookup_key_prefixes):
        for u in units:
            out[(g, u)] = [PoolKey.build_key_string(p, hashes[u].hex()) for p in prefixes]
    return out


def _random_store(w, hashes, rng, mode):
    n_written = rng.randint(0, N_UNITS)
    keys_by = _all_keys(w, hashes, range(n_written))
    mamba = {g for g, grp in enumerate(w._kv_cache_groups)
             if isinstance(grp.kv_cache_spec, MambaSpec)}
    # Mamba states only at a few units (tails / boundaries).
    state_units = set(rng.sample(range(N_UNITS), k=rng.randint(0, 4)))
    keys: set[str] = set()
    for (g, u), ks in keys_by.items():
        if g in mamba and u not in state_units:
            continue
        keys.update(ks)
    if mode == "consistent":
        return keys
    pairs = [(g, u) for (g, u) in keys_by if keys_by[(g, u)][0] in keys]
    for _ in range(rng.randint(1, 6)):
        if not pairs:
            break
        g, u = rng.choice(pairs)
        ks = keys_by[(g, u)]
        if mode == "sibling_ns" and len(ks) > 1:
            keys.discard(rng.choice(ks[1:]))  # a non-representative namespace
        elif mode == "sibling_group":
            keys.difference_update(ks)  # every namespace of one group
        elif mode == "rep_only":
            keys.discard(ks[0])  # the representative namespace only
        else:  # holes anywhere
            keys.discard(rng.choice(ks))
    return keys


def _full_hit(w, store, n_tokens, hashes, known):
    saved = (w._rep_members, w._selective_lease)
    w._rep_members, w._selective_lease = None, None
    try:
        return w.lookup(n_tokens, hashes, known)
    finally:
        w._rep_members, w._selective_lease = saved


def _check_tail_keys(w, store, hashes, got, full, ctx):
    """Tail keys: the full probe's, or (when a class representative is missing
    but this group's own key is not) a later key of the same chunk that the
    full probe's own upward scan accepts; it must exist in every namespace
    (the load reads it) and cover the hit."""
    fb = {b.group_id: b.num_tokens for b in full.tail_key_boundaries}
    assert {b.group_id for b in got.tail_key_boundaries} == set(fb), ctx
    for b in got.tail_key_boundaries:
        if b.num_tokens == fb[b.group_id]:
            continue
        db = w.token_dbs[b.group_id]
        chunk_end = -(-got.hit_length // db.block_size) * db.block_size
        assert got.hit_length < b.num_tokens <= chunk_end, (ctx, b, fb)
        h = hashes[b.num_tokens // UNIT - 1].hex()
        assert all(PoolKey.build_key_string(p, h) in store.keys
                   for p in w._lookup_key_prefixes[b.group_id]), (ctx, b)


def _check_trials(*, dcp, fine_grained, n_mla, n_mamba, lease, seed):
    w = _make_worker(dcp=dcp, fine_grained=fine_grained, n_mla=n_mla,
                     n_mamba=n_mamba, rep=True)
    rng = random.Random(seed)
    fallbacks = probed_rep = probed_full = 0
    for trial in range(120):
        hashes = _hashes(N_UNITS, seed * 1000 + trial)
        mode = rng.choice(["consistent", "consistent", "sibling_ns",
                           "sibling_group", "rep_only", "holes"])
        store = KeyStore(_random_store(w, hashes, rng, mode))
        n_tokens = N_UNITS * UNIT - rng.randint(0, UNIT - 1)
        known = rng.choice([0, 0, 4 * UNIT * rng.randint(1, 4)]) if fine_grained else 0
        w.store = store
        full = _full_hit(w, store, n_tokens, hashes, known)
        probed_full += store.probed
        store.probed = 0
        w._selective_lease = (
            SelectiveLookupLease(
                store, w.coord, w.token_dbs, w._kv_cache_groups,
                w._lookup_key_prefixes, w._record_kv_connector_operation,
            )
            if lease
            else None
        )
        before = w._rep_stats[3]
        got = w.lookup(n_tokens, hashes, known)
        w._selective_lease = None
        fallbacks += w._rep_stats[3] - before
        probed_rep += store.probed
        assert isinstance(got, MooncakeLookupResult)
        assert got.hit_length == full.hit_length, (mode, trial, got, full)
        _check_tail_keys(w, store, hashes, got, full, (mode, trial))
        if mode == "consistent":
            assert w._rep_stats[3] == before, "consistent store must not fall back"
    return fallbacks, probed_rep, probed_full


@pytest.mark.parametrize("dcp", [1, 4])
@pytest.mark.parametrize("fine_grained", [True, False])
@pytest.mark.parametrize("lease", [False, True])
@pytest.mark.parametrize("n_mamba", [0, 3])
def test_rep_lookup_equals_full_probe(dcp, fine_grained, lease, n_mamba):
    _check_trials(dcp=dcp, fine_grained=fine_grained, n_mla=3, n_mamba=n_mamba,
                  lease=lease, seed=dcp * 17 + fine_grained * 5 + lease * 3 + n_mamba)


def test_rep_plan_classes_and_key_count():
    # 3 MLA + 1 GQA + 3 KDA groups, DCP4: 7 groups x 4 namespaces = 28 keys per
    # unit in the full probe; 3 classes (MLA, GQA, KDA) = 3 keys per unit.
    w = _make_worker(dcp=4, fine_grained=True, n_mla=3, n_mamba=3, rep=True)
    assert sorted(len(m) for m in w._rep_members.values()) == [1, 3, 3]
    hashes = _hashes(N_UNITS, 7)
    keys = set().union(*_all_keys(w, hashes, range(N_UNITS)).values())
    store = KeyStore(keys)
    w.store = store
    got = w.lookup(N_UNITS * UNIT, hashes, 0)
    # one probe of 3 keys per unit, then the check of the hit's loaded keys
    assert store.calls[0] == 3 * N_UNITS and len(store.calls) == 2
    store.calls.clear()
    full = _full_hit(w, store, N_UNITS * UNIT, hashes, 0)
    assert store.calls == [28 * N_UNITS]
    assert got.hit_length == full.hit_length > 0
    assert w._rep_stats[1] == 3 * N_UNITS and w._rep_stats[2] == 28 * N_UNITS


def test_strict_lease_returns_none_on_first_round_miss():
    w = _make_worker(dcp=4, fine_grained=True, n_mla=2, n_mamba=0, rep=True)
    hashes = _hashes(N_UNITS, 3)
    keys = set().union(*_all_keys(w, hashes, range(N_UNITS)).values())
    # drop one non-representative namespace key of MLA group 1 at unit 7, the
    # key of chunk 1 (units 4-7) that a load reads; an interior unit's key
    # (e.g. unit 5) is read by neither probe's hit and changes nothing.
    victim = _all_keys(w, hashes, [7])[(1, 7)][2]
    keys.discard(victim)
    store = KeyStore(keys)
    w.store = store
    lease = SelectiveLookupLease(
        store, w.coord, w.token_dbs, w._kv_cache_groups, w._lookup_key_prefixes,
        w._record_kv_connector_operation,
    )
    w._selective_lease = lease
    got = w.lookup(N_UNITS * UNIT, hashes, 0)
    assert w._rep_stats[3] == 1  # fell back to the full probe
    w._selective_lease = None
    full = _full_hit(w, store, N_UNITS * UNIT, hashes, 0)
    assert got.hit_length == full.hit_length <= 8 * UNIT


def test_interior_sibling_miss_needs_no_fallback():
    w = _make_worker(dcp=4, fine_grained=True, n_mla=2, n_mamba=0, rep=True)
    hashes = _hashes(N_UNITS, 4)
    keys = set().union(*_all_keys(w, hashes, range(N_UNITS)).values())
    keys.discard(_all_keys(w, hashes, [5])[(1, 5)][2])
    store = KeyStore(keys)
    w.store = store
    got = w.lookup(N_UNITS * UNIT, hashes, 0)
    full = _full_hit(w, store, N_UNITS * UNIT, hashes, 0)
    assert w._rep_stats[3] == 0 and got.hit_length == full.hit_length


def test_report_attn_hit_keeps_full_probe():
    w = _make_worker(dcp=4, fine_grained=True, n_mla=2, n_mamba=2, rep=True)
    w._report_attn_hit = True
    hashes = _hashes(N_UNITS, 9)
    store = KeyStore(set().union(*_all_keys(w, hashes, range(N_UNITS)).values()))
    w.store = store
    w.lookup(N_UNITS * UNIT, hashes, 0)
    assert w._rep_stats[0] == 0
