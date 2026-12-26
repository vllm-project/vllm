# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_K31_LOOKUP_HIER: the hierarchical store lookup returns the one-round
probe's hit on any store state.

Differential: the same `MooncakeStoreWorker.lookup` runs one round and
hierarchical against one fake store; they must agree on `hit_length` and
`tail_key_boundaries`, and the hierarchical `older_tail_boundaries` may only
lose orphan tails (whose sentinel key is gone). Geometry scaled from the
served PP4 one: unit 64, chunk 256, block 1024, 3 Mamba groups x 8
namespaces, full attention x 4, 2 DFlash/DSpark windows x 1.
"""

import hashlib
import random
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (  # noqa: E501
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (  # noqa: E501
    MooncakeStoreService,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    MooncakeStoreWorker,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec

pytestmark = pytest.mark.cpu_test

H, C, B, WINDOW = 64, 256, 1024, 300


class FakeStore:
    def __init__(self) -> None:
        self.keys: set[str] = set()
        self.calls = 0
        self.probed = 0

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        self.calls += 1
        self.probed += len(keys)
        return [1 if k in self.keys else 0 for k in keys]


def _groups():
    attn = AttentionSpec(block_size=B, num_kv_heads=1, head_size=64, dtype=None)
    mamba = MambaManager.layer_config(
        MambaSpec(block_size=B, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
    )
    fa = FullAttentionManager.layer_config(attn)
    dfl = DFlashSlidingWindowManager.layer_config(attn, sliding_window=WINDOW)
    layers = [mamba] * 3 + [fa] + [dfl] * 2
    return [
        KVCacheGroup.from_layers({f"l{i}": lc}) for i, lc in enumerate(layers)
    ]


MAMBA, FA, SWA = [0, 1, 2], [3], [4, 5]
PREFIXES = (
    tuple(tuple(f"m{g}|ns{n}" for n in range(8)) for g in MAMBA)
    + (tuple(f"fa|ns{n}" for n in range(4)),)
    + tuple((f"d{g}|ns0",) for g in SWA)
)
CHUNKS = [B] * 3 + [C] * 3


def make_worker(store, hier: bool):
    groups = _groups()
    w = object.__new__(MooncakeStoreWorker)
    w._capacity_only = False
    w.coord = MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=B,
        hash_block_size=H,
        enable_partial_hash_hits=True,
    )
    w.token_dbs = [SimpleNamespace(chunk_size=c) for c in CHUNKS]
    w._kv_cache_groups = groups
    w._lookup_key_prefixes = PREFIXES
    w.hash_block_size = H
    w._keep_loaded_tail = True
    w.store = store
    w.store_service = MooncakeStoreService(store)
    w._selective_lease = None
    w._record_kv_connector_operation = lambda *a, **k: None
    w._k31_hier_enabled = hier
    return w


def hashes_for(stream: str, n_units: int) -> list[BlockHash]:
    return [
        BlockHash(hashlib.blake2b(f"{stream}:{i}".encode(), digest_size=32).digest())
        for i in range(n_units)
    ]


def obj_keys(g, h):
    return [f"{p}@{h.hex()}" for p in PREFIXES[g]]


def put(store, g, hashes, end):
    store.keys.update(obj_keys(g, hashes[end // H - 1]))


def write_prompt(store, hashes, n_tokens, rng, aligned_p=0.3):
    t = min((n_tokens - 1) // H * H, len(hashes) * H)
    if t <= 0:
        return
    for g in FA:
        for e in range(C, t + 1, C):
            put(store, g, hashes, e)
        put(store, g, hashes, t)
    floor = n_tokens - (WINDOW - 1)
    for g in SWA:
        for e in range(C, t + 1, C):
            if e > floor:
                put(store, g, hashes, e)
        put(store, g, hashes, t)
    for g in MAMBA:
        for e in range(B, t + 1, B):
            if rng.random() < aligned_p:
                put(store, g, hashes, e)
        put(store, g, hashes, t)


def compare(store, hashes, num_tokens):
    ref_w = make_worker(store, hier=False)
    hier_w = make_worker(store, hier=True)
    ref = ref_w.lookup(num_tokens, hashes)
    k0 = store.probed
    got = hier_w.lookup(num_tokens, hashes)
    if num_tokens >= H:
        assert hier_w._k31_hier_plan_cache is not None
        st = getattr(hier_w, "_k31_hier_stats", None)
        assert st is None or st.c["fallback"] == 0, "hierarchical lookup fell back"
    assert got.hit_length == ref.hit_length, (num_tokens, got, ref)
    assert tuple(got.tail_key_boundaries) == tuple(ref.tail_key_boundaries)
    older, ref_older = set(got.older_tail_boundaries), set(ref.older_tail_boundaries)
    assert older <= ref_older
    for b in ref_older - older:
        sk = f"{PREFIXES[0][0]}@{hashes[b.num_tokens // H - 1].hex()}"
        assert sk not in store.keys, b
    return ref, store.probed - k0


@pytest.mark.parametrize("seed", range(4))
def test_fuzz_random_store_states(seed):
    rng = random.Random(seed)
    for trial in range(60):
        store = FakeStore()
        n_units = rng.randint(1, 60)
        hashes = hashes_for(f"s{seed}-{trial}", n_units)
        if trial % 3 == 0:
            p = rng.choice([0.2, 0.5, 0.8, 0.95])
            for g in range(len(PREFIXES)):
                for u in range(1, n_units + 1):
                    for k in obj_keys(g, hashes[u - 1]):
                        if rng.random() < p:
                            store.keys.add(k)
        else:
            for _ in range(rng.randint(1, 4)):
                write_prompt(store, hashes, rng.randint(1, n_units * H), rng)
            drop = rng.choice([0.0, 0.05, 0.2])
            store.keys = {k for k in store.keys if rng.random() >= drop}
        for _ in range(3):
            compare(store, hashes, rng.randint(1, n_units * H + H))


def test_multi_turn_stream_probes_fewer_keys():
    rng = random.Random(7)
    store = FakeStore()
    hashes = hashes_for("conv", 200)
    n, hier_keys, ref_keys = 2000, 0, 0
    for _ in range(8):
        before = store.probed
        make_worker(store, hier=False).lookup(n, hashes)
        ref_keys += store.probed - before
        _, k = compare(store, hashes, n)
        hier_keys += k
        write_prompt(store, hashes, n, rng)
        n = min(n + rng.randint(200, 1500), len(hashes) * H)
    assert hier_keys < ref_keys
