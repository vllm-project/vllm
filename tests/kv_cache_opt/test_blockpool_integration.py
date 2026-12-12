"""Runtime verification of the BlockPool policy hooks WITHOUT torch/GPU.

We load the real modified ``vllm/v1/core/block_pool.py`` by path and inject
minimal stubs for its non-blocking dependencies. The queue stub is deliberately
simple; it exists only to exercise the policy lifecycle, not to replace vLLM's
FreeKVCacheBlockQueue tests.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = REPO_ROOT / "vllm" / "v1" / "core" / "eviction_policy.py"
BLOCKPOOL_PATH = REPO_ROOT / "vllm" / "v1" / "core" / "block_pool.py"


def _module(name: str) -> ModuleType:
    m = ModuleType(name)
    sys.modules[name] = m
    return m


@dataclass
class StubBlock:
    block_id: int
    ref_cnt: int = 0
    pool: Any = None
    block_hash: Any = None
    block_hash_num_tokens: int | None = None
    prev_free_block: Any = None
    next_free_block: Any = None
    is_null: bool = False

    def set_block_hash(self, bh, num_tokens=None):
        assert self.block_hash is None
        self.block_hash = bh
        self.block_hash_num_tokens = num_tokens

    def reset_hash(self):
        self.block_hash = None
        self.block_hash_num_tokens = None


class StubQueue:
    """OrderedDict-backed stand-in used only for hook verification."""

    def __init__(self, blocks):
        self.num_free_blocks = len(blocks)
        self._q: OrderedDict[int, StubBlock] = OrderedDict(
            (b.block_id, b) for b in blocks
        )
        self.fake_free_list_head = StubBlock(-1)
        self.fake_free_list_tail = StubBlock(-1)
        self._sync()

    def _sync(self):
        prev = self.fake_free_list_head
        for b in self._q.values():
            prev.next_free_block = b
            b.prev_free_block = prev
            b.next_free_block = self.fake_free_list_tail
            prev = b
        self.fake_free_list_tail.prev_free_block = prev
        self.fake_free_list_tail.next_free_block = None

    def _pop(self, b: StubBlock):
        self._q.pop(b.block_id, None)
        b.prev_free_block = None
        b.next_free_block = None
        self.num_free_blocks -= 1
        self._sync()

    def popleft(self):
        if not self._q:
            raise ValueError("No free blocks available")
        b = next(iter(self._q.values()))
        self._pop(b)
        return b

    def popleft_n(self, n):
        return [self.popleft() for _ in range(n)]

    def remove(self, block):
        self._pop(block)

    def append(self, block):
        self._q[block.block_id] = block
        self.num_free_blocks += 1
        self._sync()

    def append_n(self, blocks):
        for b in blocks:
            self.append(b)

    def prepend_n(self, blocks):
        if not blocks:
            return
        new: OrderedDict[int, StubBlock] = OrderedDict(
            (b.block_id, b) for b in blocks
        )
        new.update(self._q)
        self._q = new
        self.num_free_blocks += len(blocks)
        self._sync()

    def insert_before_cached(self, blocks):
        self.append_n(blocks)

    def reset_cached_head(self):
        pass

    def iter_blocks_after(self, _):
        return iter(self._q.values())


@dataclass
class StubRequest:
    request_id: str
    block_hashes: list[bytes] = field(default_factory=list)
    mm_features: Any = None
    all_token_ids: list[int] = field(default_factory=list)
    lora_request: Any = None
    session_id: str = ""


def _install_stubs() -> ModuleType:
    for name in (
        "vllm", "vllm.distributed", "vllm.multimodal", "vllm.utils",
        "vllm.v1", "vllm.v1.core",
    ):
        _module(name)

    kv_events = _module("vllm.distributed.kv_events")
    kv_events.MEDIUM_GPU = "gpu"
    for n in ("AllBlocksCleared", "BlockRemoved", "BlockStored"):
        setattr(kv_events, n, type(n, (), {}))
    kv_events.KVCacheEvent = object

    logger_mod = _module("vllm.logger")
    logger_mod.init_logger = lambda _: logging.getLogger("stub-blockpool")

    mm = _module("vllm.multimodal.utils")
    mm.get_mm_features_in_window = lambda *a, **k: (0, None)

    gc_utils = _module("vllm.utils.gc_utils")
    gc_utils.gc_untrack = lambda x: x

    metrics = _module("vllm.v1.core.kv_cache_metrics")
    metrics.KVCacheMetricsCollector = type("KVCacheMetricsCollector", (), {})

    ku = _module("vllm.v1.core.kv_cache_utils")
    ku.BlockHash = bytes
    ku.ExternalBlockHash = bytes
    # Real kv_cache_utils defines BlockHashWithGroupId as a bytes NewType.
    ku.BlockHashWithGroupId = bytes
    ku.KVCacheBlock = StubBlock
    ku.FreeKVCacheBlockQueue = StubQueue
    ku.make_block_hash_with_group_id = (
        lambda bh, gid: bytes(bh) + gid.to_bytes(4, "big", signed=False)
    )
    ku.resolve_block_hashes = lambda hashes, hs, bs: list(hashes)
    ku.get_group_id = lambda _: 0
    ku.get_block_hash = lambda bh: bytes(bh)
    ku.maybe_convert_block_hash = lambda bh: bytes(bh)
    ku.generate_block_hash_extra_keys = lambda *a, **k: None
    ku.generate_lookahead_block_hash_extra_keys = lambda *a, **k: None
    ku.to_event_extra_keys = lambda x: x

    req_mod = _module("vllm.v1.request")
    req_mod.Request = StubRequest

    # Load the canonical policy module under the name block_pool imports.
    spec = importlib.util.spec_from_file_location(
        "vllm.v1.core.eviction_policy", POLICY_PATH
    )
    assert spec and spec.loader
    policy_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = policy_mod
    spec.loader.exec_module(policy_mod)
    sys.modules["vllm.v1.core"].eviction_policy = policy_mod

    spec2 = importlib.util.spec_from_file_location(
        "vllm.v1.core.block_pool", BLOCKPOOL_PATH
    )
    assert spec2 and spec2.loader
    bp_mod = importlib.util.module_from_spec(spec2)
    sys.modules[spec2.name] = bp_mod
    spec2.loader.exec_module(bp_mod)
    sys.modules["vllm.v1.core"].block_pool = bp_mod
    return bp_mod


@pytest.fixture(scope="module")
def block_pool_module() -> ModuleType:
    return _install_stubs()


def _new_pool(bp_mod, policy=None, capacity=8):
    return bp_mod.BlockPool(
        num_gpu_blocks=capacity,
        enable_caching=True,
        hash_block_size=16,
        eviction_policy=policy,
    )


def _cache_prefix(pool, rid, hashes):
    req = StubRequest(rid, list(hashes))
    blocks = pool.get_new_blocks(len(hashes))
    pool.cache_full_blocks(req, blocks, 0, len(hashes), 16, 0)
    pool.free_blocks(blocks)
    return blocks


def _hit(pool, block_hash, rid):
    blocks = pool.get_cached_block(block_hash, [0])
    assert blocks is not None
    pool.touch(blocks, request_id=rid)
    return blocks


def _state_consistent(pool) -> bool:
    if pool.eviction_policy is None:
        return True
    expected = {
        b.block_id for b in pool.blocks
        if b.prev_free_block is not None and b.block_hash is not None
    }
    return pool.eviction_policy.candidates() == expected


def test_native_default_has_no_policy_and_keeps_lru_order(block_pool_module):
    pool = _new_pool(block_pool_module, policy=None)
    assert pool.eviction_policy is None
    ids = [b.block_id for b in _cache_prefix(pool, "r0", [b"a", b"b", b"c"])]
    assert ids == [1, 2, 3]  # block 0 is the null block
    # vLLM reuses never-cached blocks first (they sit at the queue head);
    # only then are cached blocks evicted in FIFO/LRU order.
    reused = [b.block_id for b in pool.get_new_blocks(2)]
    assert reused == [4, 5]
    assert [b.block_id for b in pool.get_new_blocks(2)] == [6, 7]
    assert [b.block_id for b in pool.get_new_blocks(1)] == [1]


@pytest.mark.parametrize("policy", ["lru", "2q", "arc", "prefix_cost_2q"])
def test_policy_hooks_keep_candidate_set_consistent(block_pool_module, policy):
    pool = _new_pool(block_pool_module, policy=policy)
    assert pool.eviction_policy is not None
    _cache_prefix(pool, "r0", [b"a", b"b", b"c"])
    assert _state_consistent(pool)
    _hit(pool, b"a", "r1")
    assert _state_consistent(pool)
    pool.free_blocks([pool.blocks[1]])
    assert _state_consistent(pool)
    pool.get_new_blocks(1)
    assert _state_consistent(pool)
    pool.eviction_policy.validate()


@pytest.mark.parametrize("policy", ["2q", "arc", "prefix_cost_2q"])
def test_pinned_shared_hit_reaches_policy(block_pool_module, policy):
    pool = _new_pool(block_pool_module, policy=policy)
    _cache_prefix(pool, "r0", [b"hot"])
    first = _hit(pool, b"hot", "r1")   # ref_cnt 0 -> 1
    assert pool.blocks[1].ref_cnt == 1
    _hit(pool, b"hot", "r2")           # ref_cnt 1 -> 2, pinned hit
    assert pool.blocks[1].ref_cnt == 2
    assert pool.eviction_policy.hits == 2
    assert 1 in pool.eviction_policy.pinned_hot or 1 in pool.eviction_policy.am \
        or 1 in pool.eviction_policy.t2
    # Reverse release order; only the final free may add a candidate.
    pool.free_blocks([first[0]])
    assert pool.blocks[1].ref_cnt == 1
    assert _state_consistent(pool)
    pool.free_blocks([pool.blocks[1]])
    assert pool.blocks[1].ref_cnt == 0
    assert _state_consistent(pool)
    pool.eviction_policy.validate()


@pytest.mark.parametrize("policy", ["2q", "arc", "prefix_cost_2q"])
def test_cached_candidate_hit_pin_free_preserves_heat(block_pool_module, policy):
    pool = _new_pool(block_pool_module, policy=policy)
    _cache_prefix(pool, "r0", [b"hot"])
    assert 1 in pool.eviction_policy.candidates()
    _hit(pool, b"hot", "r1")  # 0 -> 1: hit promotes, pin removes candidate
    assert pool.blocks[1].ref_cnt == 1
    assert 1 not in pool.eviction_policy.candidates()
    pool.free_blocks([pool.blocks[1]])  # 1 -> 0: candidate returns
    assert pool.blocks[1].ref_cnt == 0
    assert _state_consistent(pool)
    tier = pool.eviction_policy.t2 if policy == "arc" else pool.eviction_policy.am
    assert 1 in tier, "hit heat must survive the 0 -> 1 -> 0 lifecycle"
    pool.eviction_policy.validate()


def test_unpinned_cached_block_reenters_policy_candidates(block_pool_module):
    pool = _new_pool(block_pool_module, policy="2q")
    _cache_prefix(pool, "r0", [b"hot"])
    first = _hit(pool, b"hot", "r1")
    assert 1 not in pool.eviction_policy.candidates()
    pool.unpin_blocks(first, on_reuse=lambda _: None)
    assert pool.blocks[1].ref_cnt == 0
    assert 1 in pool.eviction_policy.candidates()
    assert _state_consistent(pool)
    pool.eviction_policy.validate()


def test_request_id_dedup_prevents_decode_step_overcount(block_pool_module):
    pool = _new_pool(block_pool_module, policy="prefix_cost_2q")
    _cache_prefix(pool, "r0", [b"hot"])
    _hit(pool, b"hot", "r1")
    _hit(pool, b"hot", "r1")  # same request: must not count again
    # cache_full_blocks + free only produces on_free (admission), not a hit.
    assert pool.eviction_policy.hits == 1
    assert pool.eviction_policy.duplicate_hits == 1


def test_reset_prefix_cache_clears_policy_state(block_pool_module):
    pool = _new_pool(block_pool_module, policy="2q")
    _cache_prefix(pool, "r0", [b"a", b"b"])
    _hit(pool, b"a", "r1")
    pool.free_blocks([pool.blocks[1]])
    assert pool.reset_prefix_cache() is True
    assert pool.eviction_policy.candidates() == set()
    assert pool._policy_meta == {}
