# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot matching, recovery, eviction and block ownership."""

import gc
import random
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from functools import partial
from threading import Event, Lock
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from tests.v1.core.prefix_cache.snapshot_cache_utils import check_cache
from tests.v1.core.utils import new_kv_cache_group, new_kv_cache_spec, new_mamba_layer
from tests.v1.kv_connector.unit import utils as pd_utils
from tests.v1.simple_kv_offload.test_scheduler import simulate_store_completion
from vllm.config import KVTransferConfig
from vllm.distributed.aux_output_connector.connector import (
    InlineAuxOutputSchedulerConnector,
)
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.sampling_params import SamplingParams
from vllm.utils.collection_utils import chunk_list
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    hash_block_tokens,
    init_none_hash,
    make_block_hash_with_group_id,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.prefix_cache_eviction import SnapshotLRU
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    HiSparseHostManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.core.snapshot import Snapshot
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache
from vllm.v1.engine import EngineStatusType
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

# The scheduler needs no GPU.
pytestmark = pytest.mark.skip_global_cleanup

BS = 16


@pytest.fixture(autouse=True)
def _hashes(monkeypatch):
    init_none_hash(sha256)
    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "0")


def _group(manager_cls, block_size: int = BS, **params) -> KVCacheGroup:
    layer = manager_cls.layer_config(new_kv_cache_spec(block_size), **params)
    return new_kv_cache_group(["layer"], layer)


def _mamba(block_size: int = BS, num_speculative_blocks: int = 0) -> KVCacheGroup:
    layer = new_mamba_layer(True, num_speculative_blocks, block_size=block_size)
    return new_kv_cache_group(["layer"], layer)


def _swa(window: int, **params) -> KVCacheGroup:
    return _group(SlidingWindowManager, sliding_window=window, **params)


FA, SWA, MAMBA = _group(FullAttentionManager), _swa(40), _mamba()
HOST = replace(_group(HiSparseHostManager), host_resident=True)
# A drafter whose window only the end of a request backs.
DFLASH = _group(DFlashSlidingWindowManager, sliding_window=40, num_speculative_tokens=3)
SPARSE = _group(SparseSlidingWindowManager, sliding_window=4, same_step_hits=False)

# Layouts every snapshot scenario runs on.
LAYOUTS = {
    "fa": [FA],
    "fa2": [FA, FA],
    "mamba": [FA, MAMBA],
    "swa": [FA, SWA],
    "chunked": [FA, _group(ChunkedLocalAttentionManager, attention_chunk_size=64)],
    "conv": [FA, SWA, _swa(4, same_step_hits=False)],
    "sparse-swa": [FA, SWA, SPARSE],
    "fa+replay": [FA, _swa(40, bounded_replay=True)],
    "swa+mamba": [FA, SWA, MAMBA],
    # Kimi-K3.1, scaled down. DCP shards only the last group.
    "kimi": [MAMBA, MAMBA, MAMBA, FA],
    # Hits can end inside a Mamba block.
    "mamba32": [FA, _mamba(32)],
    "dflash": [FA, DFLASH],
    "two drafters": [
        FA,
        DFLASH,
        _group(DFlashSlidingWindowManager, sliding_window=90, num_speculative_tokens=3),
    ],
    "swa+dflash": [FA, SWA, DFLASH],
    "mamba+dflash": [FA, MAMBA, DFLASH],
    "mamba-only": [MAMBA],
    "swa-only": [SWA],
    "conv-only": [SWA, _swa(4, same_step_hits=False)],
    "swa+mamba-only": [SWA, MAMBA],
    "swa+dflash-only": [SWA, DFLASH],
}
OTHER_LAYOUTS = {
    "fa+fa64": [FA, _group(FullAttentionManager, 64)],
    # MTP-style speculative decoding with two draft tokens.
    "mamba+mtp": [FA, _mamba(BS, 2)],
    "mamba32+mtp": [FA, _mamba(32, 2)],
    # Snapshots can end inside an attention block.
    "tails": [_mamba(32), SWA, _group(FullAttentionManager, 64)],
}


def _scheduler(
    layout: str | list[KVCacheGroup],
    num_blocks: int = 64,
    mode: str = "snapshot",
    *,
    dcp: int = 1,
    match_unit: int | None = None,
    lookahead: int = 0,
    retention_interval: int | None = 0,
    partial_checkpoints: bool = False,
    **kwargs,
) -> Scheduler:
    """A scheduler over the groups of `layout`, built as the engine core does."""
    config = pd_utils.create_vllm_config(**{"max_num_batched_tokens": 8192} | kwargs)
    if "kv_connector" not in kwargs:
        config.kv_transfer_config = None
    config.cache_config.prefix_caching_mode = mode
    config.cache_config.prefix_match_unit = match_unit
    config.cache_config.enable_mamba_shared_prefix_checkpoint = partial_checkpoints
    config.parallel_config.decode_context_parallel_size = dcp
    config.num_hash_lookahead_tokens = lookahead
    config._verify_prefix_caching_mode()
    if isinstance(layout, str):
        layout = (LAYOUTS | OTHER_LAYOUTS)[layout]
    kv_config = KVCacheConfig(num_blocks, [], layout, retention_interval)
    sizes = resolve_kv_cache_block_sizes(kv_config, config)
    alignment = resolve_cache_hit_alignment_tokens(kv_config, config, *sizes)
    kv_config.cache_hit_alignment_tokens = alignment
    return pd_utils.create_scheduler(config, num_blocks, kv_config, *reversed(sizes))


def _cache(scheduler: Scheduler) -> Any:
    return scheduler.kv_cache_manager.snapshot_cache


def _check(scheduler: Scheduler, quiescent: bool = False) -> None:
    if cache := _cache(scheduler):
        check_cache(cache, quiescent)


_ids = iter(range(1 << 30))


def _request(
    tokens: Sequence[int],
    max_tokens: int = 1,
    hash_size: int = BS,
    lookahead: int = 0,
    **params,
) -> Request:
    sampling = SamplingParams(max_tokens=max_tokens, ignore_eos=True, **params)
    hasher = get_request_block_hasher(hash_size, sha256, lookahead)
    return Request(f"r{next(_ids)}", list(tokens), sampling, None, block_hasher=hasher)


def _step(scheduler: Scheduler, abort: Request | None = None, **kv_output):
    """Simulate one step, sampling token 7 and accepting at most one draft."""
    output = scheduler.schedule()
    if abort is not None:
        scheduler.finish_requests(abort.request_id, RequestStatus.FINISHED_ABORTED)
        _check(scheduler)
    sampled = []
    for req_id in output.num_scheduled_tokens:
        request = scheduler.requests.get(req_id)
        done = request is not None and request.num_computed_tokens >= request.num_tokens
        drafts = output.scheduled_spec_decode_tokens.get(req_id, ())
        sampled.append([7] * min(2, 1 + len(drafts)) if done else [])
    result = ModelRunnerOutput(list(output.num_scheduled_tokens), sampled)
    result.kv_connector_output = KVConnectorOutput(**kv_output)
    scheduler.update_from_output(output, result)
    if scheduler.num_spec_tokens:
        ids = [request.request_id for request in scheduler.running]
        scheduler.update_draft_token_ids(DraftTokenIds(ids, [[7, 7]] * len(ids)))
    _check(scheduler, quiescent=not scheduler.requests)
    return output


def _start(scheduler: Scheduler, request: Request, num_steps: int = 1) -> Request:
    scheduler.add_request(request)
    for _ in range(num_steps):
        _step(scheduler)
    return request


def _run(scheduler: Scheduler, *requests: Request) -> None:
    """Add any new requests and run until the scheduler is idle."""
    for request in requests:
        scheduler.add_request(request)
    for _ in range(1000):
        if scheduler.requests:
            _step(scheduler)
    assert not scheduler.requests


def _turn(scheduler: Scheduler, tokens: Sequence[int]) -> Snapshot:
    """Run a request to completion; return its deepest snapshot."""
    request = _request(tokens)
    _run(scheduler, request)
    return _cache(scheduler).nodes[request.block_hashes[(len(tokens) - 1) // BS - 1]]


def _hit(scheduler: Scheduler, tokens: Sequence[int]) -> int:
    manager = scheduler.kv_cache_manager
    request = _request(tokens, hash_size=manager.block_pool.hash_block_size)
    return manager.get_computed_blocks(request)[1]


def _take(pool: BlockPool, num_cached: int = 1) -> list:
    """Allocate every uncached free block and `num_cached` more, which evicts."""
    return pool.get_new_blocks(pool.free_block_queue.num_free_blocks + num_cached)


def _unneeded_copies(scheduler: Scheduler) -> list:
    """Idle cached blocks with the same content as a block in use."""
    pool = scheduler.kv_cache_manager.block_pool
    in_use = {b.block_hash for b in pool.blocks if b.ref_cnt and b.block_hash}
    return [b for b in pool.iter_cached_idle_blocks() if b.block_hash in in_use]


def _preempt(scheduler: Scheduler, request: Request) -> None:
    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)
    _check(scheduler)


def test_a_window_stays_whole_when_a_snapshot_comes_between():
    """A request goes on from a snapshot that lost its window, so the next one holds
    the whole window. Another request then restores the lost snapshot and takes over
    part of that window. It must give it back when it goes."""
    scheduler = _scheduler(
        "chunked", retention_interval=None, max_num_batched_tokens=BS
    )
    cache = _cache(scheduler)
    prompt = range(3 * BS + 1)
    request = _start(scheduler, _request(prompt), num_steps=2)
    cache._drop(cache.tips[request])
    _run(scheduler)
    assert _resumable(cache) == [BS, 3 * BS]
    _run(scheduler, _request([*prompt[: 2 * BS], 900]))
    cache._drop(cache.nodes[request.block_hashes[1]])
    _check(scheduler, quiescent=True)
    assert _hit(scheduler, prompt) == 3 * BS


@pytest.mark.parametrize("in_use", [True, False])
def test_a_state_that_comes_back_holds_the_attention_in_use(in_use: bool):
    """A prefix lost its state, and the next request recomputes it with its own
    copies of the attention blocks. The prefix must hold the blocks that running
    requests use, the old or the new ones, as eviction takes the idle ones."""
    scheduler = _scheduler("mamba")
    prefix = range(4 * BS)
    prefix_end = _turn(scheduler, [*prefix, 1])
    old = list(prefix_end.blocks[0])
    for start in (100, 200):
        scheduler.add_request(_request([*prefix, *range(start, start + 20)], 40))
    for _ in range(3 if in_use else 45):
        _step(scheduler)
    scheduler.kv_cache_manager.evict_blocks({prefix_end.blocks[1][0].block_id})
    _start(scheduler, _request([*prefix, 2], 20), num_steps=3)
    assert prefix_end.resumable
    assert (prefix_end.blocks[0] == old) == in_use
    assert all(block.ref_cnt for block in prefix_end.blocks[0])


@pytest.mark.parametrize("in_use", [False, True])
@pytest.mark.parametrize("layout", ["fa", "fa2", "mamba", "conv", "kimi", "swa+mamba"])
def test_lazy_stores_see_blocks_in_the_order_they_are_reused(layout: str, in_use: bool):
    """A small window must show the blocks that go next, also after a store held them
    to copy them. What is left of a conversation must still form a prefix."""
    scheduler = _scheduler(layout, 200)

    def prompt(start: int, num_tokens: int) -> list[int]:
        return [*range(33), *range(start, start + num_tokens)]

    # A third turn leaves a superseded state, which goes first.
    turns = (32, 48, 64) if layout in ("mamba", "kimi") else (32, 64)
    for num_tokens in turns:
        for start in (1000, 2000, 3000):
            _run(scheduler, _request(prompt(start, num_tokens)))
    if in_use:
        _run(scheduler, _request(prompt(1000, 32)))
        _start(scheduler, _request(prompt(2000, 32), 40), num_steps=20)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    num_free = pool.get_num_free_blocks()

    def offered(limit: int) -> list[int]:
        return [info.block_id for info in manager.iter_free_block_hashes(limit)]

    before = offered(num_free)
    limit = pool.free_block_queue.num_free_blocks + 8
    assert offered(limit) == before[:limit]
    manager.touch_block_ids(before[limit - 8 : limit])
    manager.free_block_ids(before[limit - 8 : limit])
    assert offered(num_free) == before
    gid, *others = _cache(scheduler).layout.kv_group_ids
    keys = _request(prompt(3000, 64)).block_hashes
    prefix = [manager.get_cached_block_id(key, gid) for key in keys]
    taken = [pool.get_new_blocks(1)[0].block_id for _ in before]
    # A window block that a later snapshot takes over goes a bit earlier.
    late = max(before.index(block_id) - i for i, block_id in enumerate(taken))
    assert late <= (0 if layout == "mamba" else 2 + 2 * len(others))
    # Every conversation starts with the same two blocks.
    assert [i for i in taken if i in prefix] == prefix[2 * in_use :][::-1]
    # The scan also works without any snapshot.
    manager.free_block_ids(taken)
    assert len(offered(num_free)) == num_free


@pytest.mark.parametrize("layout", ["swa", "chunked"])
def test_stored_blocks_stay_next_to_be_evicted(layout: str):
    """Otherwise each step of an idle engine stores the next blocks, and a small CPU
    cache drops the first ones again, without end."""
    scheduler = _scheduler(layout, 200)
    for num_tokens in (32, 64):
        for start in (1000, 2000, 3000):
            _run(scheduler, _request([*range(33), *range(start, start + num_tokens)]))
    manager = scheduler.kv_cache_manager
    limit = manager.block_pool.free_block_queue.num_free_blocks + 4

    def offered() -> list[int]:
        return [info.block_id for info in manager.iter_free_block_hashes(limit)][-4:]

    stored = offered()
    manager.touch_block_ids(stored)
    manager.free_block_ids(stored)
    manager.deprioritize_block_ids(stored)
    assert offered() == stored


@pytest.mark.parametrize("layout", LAYOUTS)
def test_nodes_are_hidden_from_the_gc_and_form_no_cycle(layout: str, monkeypatch):
    """Collections must not visit the many nodes and their block lists. As the GC
    does not see them, a cycle through one would leak, so eviction alone must free
    every node."""
    freed: list[Any] = []
    monkeypatch.setattr(
        Snapshot, "__del__", lambda node: freed.append(node.key), raising=False
    )
    scheduler = _scheduler(layout, num_blocks=48)
    prompts = _prompts(random.Random(0), 20)
    for batch in chunk_list(prompts, 2):
        _run(scheduler, *(_request(p, max_tokens=5) for p in batch))
    nodes = _cache(scheduler).nodes
    assert nodes
    assert not any(map(gc.is_tracked, nodes.values()))
    assert not any(gc.is_tracked(g) for n in nodes.values() for g in n.blocks if g)
    keys = set(nodes)
    freed.clear()
    scheduler.kv_cache_manager.block_pool.get_new_blocks(47)
    assert not nodes and keys <= set(freed)


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_lmcache_stores_idle_blocks_before_eviction(mode: str):
    """Its lazy offload walks the free queue to see which blocks are reused next."""
    lazy = pytest.importorskip("lmcache.integration.vllm.lazy_offload_manager")
    from vllm.distributed.kv_transfer.kv_connector.v1 import lmcache_mp_connector as mp

    scheduler = _scheduler("fa", 8, mode)
    manager = scheduler.kv_cache_manager
    offload = lazy.LazyOffloadManager({}, [BS], SimpleNamespace())
    offload.bind_block_pool(manager.block_pool)
    request = _start(scheduler, _request(range(65), 2))
    tracker = mp.LMCacheMPRequestTracker(request)
    block_ids = manager.get_block_ids(request.request_id)
    tracker.append_block_ids(block_ids)
    tracker.increase_num_scheduled_tokens(64)
    offload.add_store_candidate(
        mp.LMCacheMPRequestMetadata.GetStoreMetadata(tracker, 2 * BS, [BS])
    )
    _run(scheduler)
    # The more blocks a step takes, the further LMCache looks ahead.
    scheduler.add_request(_request(range(1000, 1032)))
    (store,) = offload.on_scheduler_step(_step(scheduler)).stores_to_submit
    assert store.op.block_ids == [list(block_ids[0][:4])]


def test_request_ending_inside_the_tree_refreshes_its_prefix():
    scheduler = _scheduler("fa2", num_blocks=39)
    for tokens in ([*range(97)], [5000] * 65, [*range(65)], [9000] * 177):
        _run(scheduler, _request(tokens))
    assert (_hit(scheduler, range(66)), _hit(scheduler, [5000] * 66)) == (64, 48)


def _split_pools(
    layout: str = "mamba", gid: int = 0, num_blocks: int = 64, **kwargs
) -> tuple[Scheduler, BlockPool, BlockPool]:
    """A scheduler whose group `gid` has a pool of its own. Return that pool and the
    one of the others, which admission counts."""
    scheduler = _scheduler(layout, num_blocks, **kwargs)
    coordinator: Any = scheduler.kv_cache_manager.coordinator
    pool = coordinator.block_pool
    own_pool = BlockPool(num_blocks, True, pool.hash_block_size)
    manager = coordinator.single_type_managers[gid]
    manager.block_pool, manager._null_block = own_pool, own_pool.null_block
    coordinator.connect_pools()
    return scheduler, own_pool, pool


def test_links_of_the_free_queue_lead_to_idle_cached_blocks():
    """LMCache's lazy offload walks the queue like this, up to a block without a
    successor, to see which blocks are reused next."""
    scheduler, *pools = _split_pools()
    _turn(scheduler, range(4 * BS + 1))
    for pool in pools:
        walked = []
        block = pool.free_block_queue.fake_free_list_head.next_free_block
        while block.next_free_block is not None:
            walked.append(block.block_id)
            block = block.next_free_block
        idle = [*pool.iter_cached_idle_blocks()]
        blocks = [*pool.free_block_queue.get_all_free_blocks(), *idle]
        assert idle and [i for i in walked if i >= 0] == [b.block_id for b in blocks]


def _resumable(cache: SnapshotCache) -> list[int]:
    return sorted(node.position for node in cache.nodes.values() if node.resumable)


@pytest.mark.parametrize(
    ("layout", "pressed", "ends", "left"),
    [
        ("tails", 0, range(96, 145, 48), slice(-1)),
        ("conv", 1, range(16, 145, 16), slice(3, None)),
    ],
)
def test_pressure_on_one_pool_evicts_no_more_than_needed(layout, pressed, ends, left):
    """In `tails`, the last snapshot shares a block with an older one, but has one to
    itself. In `conv`, each has a state of its own, but in the other pool, and the
    first three share the oldest window block."""
    scheduler, *pools = _split_pools(
        layout,
        gid=2,
        match_unit=BS,
        max_num_batched_tokens=3 * BS,
        retention_interval=None,
    )
    _run(scheduler, _request(range(9 * BS + 1)))
    before = _resumable(_cache(scheduler))
    assert before == [*ends]
    pools[pressed].free_blocks(_take(pools[pressed]))
    assert _resumable(_cache(scheduler)) == before[left]
    _check(scheduler, quiescent=True)


def test_attention_pool_frees_a_conversation_from_its_end():
    """No turn goes before those that continue it, nor one that a connector reads, as
    it frees nothing. Looking for them must not visit the conversation each time."""
    n = 32
    scheduler, kv_pool, _ = _split_pools()
    policy = _cache(scheduler).eviction = _CountingLRU()
    turns = [range(i * BS + 1) for i in range(1, n + 1)]
    first, *_ = [_turn(scheduler, tokens) for tokens in (*turns, [1000] * (BS + 1))]
    kv_pool.touch(first.blocks[0])
    policy.visits = 0
    _take(kv_pool, 5)
    _check(scheduler, quiescent=True)
    assert len(_cache(scheduler).nodes) == n + 1 - 5
    for _ in range(kv_pool.get_num_free_blocks()):
        kv_pool.get_new_blocks(1)
    assert [*_cache(scheduler).nodes.values()] == [first]
    assert policy.visits <= 5 * n


def test_a_hit_does_not_visit_the_conversations_that_share_it(monkeypatch):
    """Thousands of conversations can share one system prompt."""
    scheduler = _scheduler("fa", num_blocks=256)
    system_prompt = [*range(4 * BS)]
    for i in range(32):
        _run(scheduler, _request(system_prompt + [1000 + i] * 2 * BS))
    cache = _cache(scheduler)
    assert max(len(node.children) for node in cache.nodes.values()) == 32
    visits = []

    class CountingDict(dict):
        def __getitem__(self, key):
            visits.append(key)
            return super().__getitem__(key)

    monkeypatch.setattr(cache, "nodes", CountingDict(cache.nodes))
    scheduler.add_request(_request(system_prompt + [2000] * 2 * BS))
    [request] = scheduler.schedule().scheduled_new_reqs
    assert request.num_computed_tokens == 4 * BS
    assert len(visits) < 8


def test_window_pool_learns_that_a_step_starts():
    scheduler, window_pool, _ = _split_pools("swa", gid=1)
    block = _turn(scheduler, range(2 * BS + 1)).blocks[1][0]
    assert window_pool.is_block_unmaterialized(block)
    _step(scheduler)
    assert not window_pool.is_block_unmaterialized(block)


def test_attention_pool_takes_the_partial_block_of_an_older_turn():
    """A turn that ends inside an attention block has that block to itself, so it
    goes before a newer turn. The first turn ends with a complete block."""
    scheduler, kv_pool, _ = _split_pools("tails", gid=2, match_unit=BS)
    for n in range(4, 8):
        _turn(scheduler, range(n * BS + 1))
    _take(kv_pool, 2)
    assert _resumable(_cache(scheduler)) == [4 * BS, 7 * BS]


@pytest.mark.parametrize("pending_load", [False, True])
@pytest.mark.parametrize("layout", ["mamba", "swa", "kimi"])
def test_eviction_keeps_a_prefix_that_a_request_computed_too(
    layout: str, pending_load: bool
):
    """Two requests compute the same prompt at once. Snapshots hold the blocks of the
    first one, which ends. Under pressure they must hold the copy of the second one
    instead, unless a load can still fail that the copy may depend on."""
    prompt = list(range(20 * BS + 5))
    scheduler = _scheduler(layout, num_blocks=64)
    scheduler.scheduler_config.long_prefill_token_threshold = 4 * BS
    first, second = _request(prompt, 2), _request(prompt, 40)
    scheduler.add_request(first)
    scheduler.add_request(second)
    if pending_load:
        _cache(scheduler).pending_loads.add("other")
        _cache(scheduler).loads[second] = "other"
    while first.request_id in scheduler.requests:
        _step(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))
    _check(scheduler)
    _cache(scheduler).pending_loads.clear()
    _run(scheduler)
    assert (_hit(scheduler, second.all_token_ids) == 0) == pending_load


@pytest.mark.parametrize("case", ["running", "finished", "lost fork"])
@pytest.mark.parametrize("layout", ["mamba", "swa", "kimi", "mamba32"])
def test_preempted_prefill_costs_no_other_request(layout: str, case: str, monkeypatch):
    """`low` is scheduled to compute a prefix that it shares with another request,
    then preempted for `high` in the same step. The snapshots of the other one must
    not depend on the blocks that `low` never computed."""
    scheduler = _scheduler(layout, num_blocks=400)
    scheduler.policy = SchedulingPolicy.PRIORITY
    scheduler.scheduler_config.long_prefill_token_threshold = 2 * BS
    prefix = list(range(6 * BS))
    other = _start(scheduler, _request([*prefix, *[900] * 33], 20), num_steps=6)
    if case != "running":
        _run(scheduler)
        _start(scheduler, _request([7000] * 20, 60))
    if case == "lost fork":
        _run(scheduler, _request([*prefix, *[800] * 33]))
        cache = _cache(scheduler)
        for node in list(cache.nodes.values()):
            if len(node.children) > 1:
                cache._drop(node)
        _start(scheduler, _request([7000] * 20, 60))
    low = _start(scheduler, _request([*prefix, *[901] * 40]))
    low.priority = 9
    high = _start(scheduler, _request([5000] * 5, 30))
    high.priority = 1
    running = list(scheduler.running)
    tokens = [*other.all_token_ids, 1]
    before = _hit(scheduler, tokens)
    allocate, seen = scheduler.kv_cache_manager.allocate_slots, []

    def no_room_once(request, *args, **kwargs):
        seen.append(request)
        return None if seen == running else allocate(request, *args, **kwargs)

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", no_room_once)
    _step(scheduler)
    assert low.status == RequestStatus.PREEMPTED
    assert _hit(scheduler, tokens) == before > 0


@pytest.mark.parametrize("layout", ["mamba", "swa", "kimi"])
def test_older_copies_go_before_other_conversations(layout: str):
    """A prefix is computed again. Its older copies stay for that step, but must not
    cost an idle conversation its blocks when another request needs room."""
    scheduler = _scheduler(layout, num_blocks=256)
    prefix = list(range(40 * BS))
    idle = [5000 + i for i in range(20 * BS + 1)]
    _run(scheduler, _request([*prefix, *[900] * 33]))
    _run(scheduler, _request(idle))
    before = _hit(scheduler, idle)
    pool = scheduler.kv_cache_manager.block_pool
    num_free = pool.free_block_queue.num_free_blocks
    scheduler.add_request(_request([*prefix, *[901] * 40], 5))
    scheduler.schedule()
    num_used = sum(block.ref_cnt > 0 for block in pool.blocks if not block.is_null)
    # All that was free, and 30 of the 40 older copies.
    pool.get_new_blocks(num_free - num_used + 30)
    assert _hit(scheduler, idle) == before > 0


@pytest.mark.parametrize("layout", ["mamba", "swa", "kimi", "mamba32"])
def test_a_prefix_in_use_twice_is_held_once(layout: str):
    """A request computes a prefix again that another one uses. When that one ends,
    its copy must be free."""
    scheduler = _scheduler(layout, num_blocks=256)
    scheduler.scheduler_config.long_prefill_token_threshold = 2 * BS
    prefix = list(range(6 * BS))
    first = _start(scheduler, _request([*prefix, *[900] * 33], 20), num_steps=6)
    second = _start(scheduler, _request([*prefix, *[901] * 40], 60))
    while first.request_id in scheduler.requests:
        _step(scheduler)
    assert second.request_id in scheduler.requests
    assert not _unneeded_copies(scheduler)


@pytest.mark.parametrize("layout", ["fa", "swa", "mamba", "kimi", "mamba32"])
def test_a_cached_prefix_computed_again_is_held_once(layout: str):
    """Some requests, such as those for prompt logprobs, do not read the cache. The
    copies that they compute must replace the cached ones, not add to them."""
    scheduler = _scheduler(layout, num_blocks=256)
    prompt = list(range(8 * BS + 1))
    _run(scheduler, _request(prompt))
    again = _request(prompt, 40, skip_reading_prefix_cache=True)
    _start(scheduler, again, num_steps=3)
    assert not _unneeded_copies(scheduler)


@pytest.mark.parametrize("budget", [2 * BS, 2048])
def test_a_shared_part_computed_again_is_held_once(budget: int):
    """Many prompts share only their beginning, and long ones take several steps."""
    scheduler = _scheduler("fa", num_blocks=256, max_num_batched_tokens=budget)
    prompt = list(range(16 * BS + 1))
    _run(scheduler, _request(prompt))
    again = _request(prompt[: 8 * BS] + [5000] * 20, 40, skip_reading_prefix_cache=True)
    _start(scheduler, again, num_steps=8)
    assert not _unneeded_copies(scheduler)


@pytest.mark.parametrize("layout", ["fa", "swa", "mamba", "kimi", "mamba32"])
def test_a_short_request_leaves_the_copy_in_use(layout: str):
    """A request computes a prefix again that another one goes on using. Once it is
    gone, its copies must not stay next to those."""
    scheduler = _scheduler(layout, num_blocks=256)
    prompt = list(range(8 * BS + 1))
    first = _request(prompt, 40)
    _start(scheduler, first, num_steps=3)
    again = _request(prompt, 2, skip_reading_prefix_cache=True)
    scheduler.add_request(again)
    while again.request_id in scheduler.requests:
        _step(scheduler)
    assert first.request_id in scheduler.requests
    assert not _unneeded_copies(scheduler)


def test_attention_pool_in_use_costs_one_conversation():
    """The snapshots of each conversation end inside one attention block, so none
    frees it alone. All of the oldest conversation go, and no other, also if a
    reader of each pins one of them."""
    scheduler, kv_pool, _ = _split_pools(
        "tails", gid=2, num_blocks=256, match_unit=BS, max_num_batched_tokens=BS
    )
    prompts = [[1000 * i] * (3 * BS + 1) for i in range(1, 5)]
    # The first conversation is used again, so the second is the oldest.
    for prompt in (*prompts, prompts[0]):
        _run(scheduler, _request(prompt))
    kv_pool.free_blocks(_take(kv_pool))
    assert [_hit(scheduler, p) > 0 for p in prompts] == [True, False, True, True]

    del prompts[1]
    for prompt in prompts:
        scheduler.add_request(_request([*prompt, 5], 100))
    for _ in range(6):
        _step(scheduler)
    before = len(_resumable(_cache(scheduler)))
    _take(kv_pool)
    _check(scheduler)
    # Each conversation has two snapshots.
    assert len(_resumable(_cache(scheduler))) == before - 2


def _count_lookups(pool: BlockPool):
    name = "get_cached_block_for_group"
    return patch.object(pool, name, wraps=getattr(pool, name))


def test_miss_reads_few_blocks():
    """A waiting request repeats its lookup every step."""
    n = 120
    scheduler = _scheduler("mamba", 2 * n)
    _run(scheduler, _request(range(n * BS)))
    for num_cached in (0, 40, n - 2):
        tokens = [*range(num_cached * BS), *[-1] * ((n - num_cached) * BS)]
        with _count_lookups(scheduler.kv_cache_manager.block_pool) as lookup:
            hit = _cache(scheduler).match(_request(tokens).block_hashes, n * BS, n * BS)
        assert hit[1:] == (None, 0, num_cached * BS)
        assert lookup.call_count <= 2 * n.bit_length()


def test_admission_reads_only_the_last_state_of_a_hit():
    """A long Mamba hit is null blocks up to its state, which takes a free block only
    when it is idle."""
    manager = _scheduler("mamba").kv_cache_manager.coordinator.single_type_managers[1]
    pool = manager.block_pool
    (state,) = pool.get_new_blocks(1)
    not_iterable = type("Hit", (list,), {"__iter__": None})
    hit = not_iterable([pool.null_block] * 2 + [state])
    end = 3 * BS
    assert manager.get_num_blocks_to_allocate("r", end + 1, hit, end, end, end + 1) == 1
    pool.free_blocks([state])
    assert manager.get_num_blocks_to_allocate("r", end + 1, hit, end, end, end + 1) == 2


@pytest.mark.parametrize(("layout", "gid"), [("mamba", 0), ("swa", 1), ("tails", 2)])
def test_split_pools_match_one_pool(layout: str, gid: int):
    """The split changes no hit. Under pressure on either pool, every block stays
    with its own pool."""
    options = {"match_unit": BS, "max_num_batched_tokens": BS}
    one = _scheduler(layout, 1000, **options)
    split, *pools = _split_pools(layout, gid, 1000, **options)
    for prompt in _prompts(random.Random(0), 30):
        assert _hit(split, prompt) == _hit(one, prompt)
        for scheduler in (one, split):
            _run(scheduler, _request(prompt, 3))
    for pool in pools:
        _take(pool, 0)
    while _cache(split).nodes:
        for pool in pools:
            pool.get_new_blocks(1)
            _check(split, quiescent=True)


def test_lost_block_does_not_affect_the_same_id_in_another_pool():
    scheduler, _, state_pool = _split_pools()
    first, second = (_turn(scheduler, [i] * (2 * BS + 1)) for i in range(2))
    (state,) = second.blocks[1]
    assert state.block_id in [block.block_id for block in first.blocks[0]]
    state_pool.evict_blocks([state.block_id])
    assert first.alive and not second.alive


def test_a_state_that_conversations_share_outlives_their_turns():
    """The first conversation is cached before the shared state exists. It moves
    below that state, which is then not a superseded turn of the second one."""
    scheduler = _scheduler("mamba")
    for prompt in ([*range(32), *[50] * 32], range(41), range(81), range(121)):
        _run(scheduler, _request(prompt))
    _take(scheduler.kv_cache_manager.block_pool)
    assert _hit(scheduler, [*range(32), *[90] * 40]) == 32


SYSTEM = [*range(64)]


def _run_sharing(scheduler: Scheduler, system: list[int], evict: bool) -> Request:
    """Make the end of `system` a known fork, then leave a request running that
    resumed there or, with `evict`, had to save the states there again."""
    for i in range(3):
        _run(scheduler, _request(system + [50 + i] * 40))
    if evict:
        assert not _hit_if_all_idle_go(scheduler, system)
    return _start(scheduler, _request(system + [60] * 90, 60), num_steps=20)


def _hit_if_all_idle_go(scheduler: Scheduler, shared: list[int]) -> int:
    pool = scheduler.kv_cache_manager.block_pool
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    _check(scheduler)
    hit = _hit(scheduler, shared + [90] * 40)
    pool.free_blocks(taken)
    return hit


@pytest.mark.parametrize("evict", [False, True], ids=["resumed", "saved"])
@pytest.mark.parametrize("layout", ["mamba", "kimi", "swa", "conv", "swa+mamba"])
def test_a_shared_prefix_in_use_stays_reusable(layout: str, evict: bool):
    """A request keeps the attention KV of the prefix it shares. Others could not
    use that without the states there."""
    scheduler = _scheduler(layout, 128)
    _run_sharing(scheduler, SYSTEM, evict)
    assert _hit_if_all_idle_go(scheduler, SYSTEM) == 64
    _run(scheduler)
    assert not _hit_if_all_idle_go(scheduler, SYSTEM)


@pytest.mark.parametrize("layout", ["mamba", "swa", "conv", "swa+mamba"])
def test_states_are_held_in_the_copy_that_the_snapshot_keeps(layout: str):
    """The states at a known fork are gone, but a snapshot further on has a part of
    the window. A request that saves the fork again first shares that part, and the
    snapshot then takes the copy of the request."""
    scheduler = _scheduler(layout, 128)
    for i in range(3):
        _run(scheduler, _request(SYSTEM + [80 + i] * 20))
    assert not _hit_if_all_idle_go(scheduler, SYSTEM)
    _run(scheduler, _request(SYSTEM + [50] * 17, skip_reading_prefix_cache=True))
    _start(scheduler, _request(SYSTEM + [60] * 90, 60), num_steps=20)
    assert _hit_if_all_idle_go(scheduler, SYSTEM) == 64


@pytest.mark.parametrize("layout", ["mamba", "swa"])
@pytest.mark.parametrize("end", ["finish", "abort", "preempt"])
def test_states_held_for_others_are_returned(layout: str, end: str):
    scheduler = _scheduler(layout, 128)
    pool = scheduler.kv_cache_manager.block_pool
    num_free = pool.get_num_free_blocks()
    request = _run_sharing(scheduler, SYSTEM, evict=False)
    assert _cache(scheduler).held_states
    if end == "preempt":
        _preempt(scheduler, request)
        assert not _cache(scheduler).held_states
    elif end == "abort":
        _step(scheduler, abort=request)
    _run(scheduler)
    assert pool.get_num_free_blocks() == num_free


@pytest.mark.parametrize("layout", ["mamba", "kimi", "swa"])
def test_states_held_for_others_never_cost_the_last_blocks(layout: str):
    """A request that needs nearly the whole pool takes back what it holds, so that
    it does not preempt itself for that, again and again."""

    def finishes_at_once(num_blocks: int, *cached: Request) -> bool:
        scheduler = _scheduler(layout, num_blocks)
        _run(scheduler, *cached)
        request = _start(scheduler, _request(SYSTEM + [60] * 90, 200), num_steps=400)
        return request.is_finished() and not request.num_preemptions

    fits = next(n for n in range(20, 60) if finishes_at_once(n))
    assert finishes_at_once(fits, *(_request(SYSTEM + [i] * 16) for i in (50, 55)))


@pytest.mark.parametrize("num_dropped", [0, 20])
@pytest.mark.parametrize("layout", ["mamba", "kimi", "swa"])
def test_a_conversation_alone_has_no_forks(layout: str, num_dropped: int):
    """Only this conversation resumes at its last turns, also if each turn drops the
    end of the last answer. So their states may go."""
    scheduler = _scheduler(layout, 256)
    turn = SYSTEM
    for i in range(5):
        request = _request(turn, 41)
        _run(scheduler, request)
        end = request.num_tokens - num_dropped
        turn = [*request.all_token_ids[:end], *[60 + i] * 40]
    assert not _cache(scheduler).forks


@pytest.mark.parametrize(("layout", "length"), [("swa", 270), ("kimi", 385)])
def test_a_load_holds_no_states_for_others(layout: str, length: int):
    """The connector continues the local hit, so the request takes no states from
    there, and admission did not count them. The pool has no block to spare."""
    scheduler = _connector_scheduler(layout, num_blocks=32)
    _run(scheduler, *(_request(SYSTEM + [i] * 20) for i in (50, 55)))
    scheduler.connector.get_num_new_matched_tokens = lambda *_: (64, False)
    scheduler.add_request(_request(SYSTEM + [60] * (length - 64), 8))
    (new,) = _step(scheduler).scheduled_new_reqs
    assert new.num_computed_tokens == 128


def test_a_copied_state_is_held_in_place_of_the_original():
    """A request writes on in the block of a state it saved inside a block. The
    snapshot goes on with a copy, so that one must stay."""
    scheduler = _scheduler("mamba32", match_unit=BS, partial_checkpoints=True)
    _run_sharing(scheduler, SYSTEM[:48], evict=True)
    assert _hit_if_all_idle_go(scheduler, SYSTEM[:48]) == 48


@pytest.mark.parametrize("layout", ["mamba", "kimi", "mamba32"])
def test_a_fork_is_saved_again_after_its_eviction(layout: str, monkeypatch):
    """The first request that computes the shared prefix again saves the states at
    the fork. Only the forks used last are remembered."""
    monkeypatch.setattr("vllm.v1.core.snapshot_prefix_cache._MAX_KNOWN_FORKS", 2)
    scheduler = _scheduler(layout, 128)
    prefixes = [[i, *SYSTEM[1:]] for i in range(3)]
    for i, prefix in enumerate((0, 0, 0, 1, 1, 1, 0, 2, 2, 2)):
        _run(scheduler, _request(prefixes[prefix] + [100 + i] * 40))
    assert not _hit_if_all_idle_go(scheduler, prefixes[0])
    for prefix, hit in zip(prefixes, (64, 0)):
        _run(scheduler, _request(prefix + [60] * 40))
        assert _hit(scheduler, prefix + [90] * 40) == hit


@pytest.mark.parametrize(
    ("length", "keep_answers", "num_questions", "expected"),
    [(65, True, 0, 80), (65, True, 8, 80), (321, False, 0, 0), (17, False, 0, 80)],
)
@pytest.mark.parametrize(("layout", "num_states"), [("mamba", 2), ("kimi", 4)])
def test_an_idle_chat_or_the_prompt_end_of_a_running_one_goes_first(
    layout: str,
    num_states: int,
    length: int,
    keep_answers: bool,
    num_questions: int,
    expected: int,
):
    """A running request saves a newer state at its end. The one at the end of its
    prompt only serves clients that drop the answer. If the last turns kept theirs,
    or the prompt is too short to be worth its states, it goes before a chat that
    ended later, as in block mode. Of short questions after one system prompt, at
    most the first counts as a turn."""
    scheduler = _scheduler(layout, 400)
    for i in range(4):
        turn = _request([100 + i] * 65, 40)
        _run(scheduler, turn)
        answered = turn.all_token_ids[: None if keep_answers else 65]
        _run(scheduler, _request([*answered, *range(40)]))
    for i in range(num_questions):
        _run(scheduler, _request(SYSTEM + [200 + i] * 9, 40))
    pool = scheduler.kv_cache_manager.block_pool
    pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))
    _start(scheduler, _request([1000] * length, 200), num_steps=41)
    chat = _request([3000] * 65, 20)
    scheduler.add_request(chat)
    while not chat.is_finished():
        _step(scheduler)
    _take(pool, num_states)
    assert _hit(scheduler, chat.all_token_ids) == expected


@pytest.mark.parametrize(("layout", "num_states"), [("mamba", 1), ("kimi", 3)])
def test_a_state_left_behind_goes_before_chats_that_ended(layout: str, num_states: int):
    """Two chats end, and each has saved a newer state than the one at the end of its
    prompt. The older states of both go before either newer one."""
    scheduler = _scheduler(layout, 400)
    chats = [_request([100 + i] * 65, 20 * (i + 1)) for i in range(2)]
    _run(scheduler, *chats)
    _take(scheduler.kv_cache_manager.block_pool, 2 * num_states)
    hits = [_hit(scheduler, [*chat.all_token_ids, *range(40)]) for chat in chats]
    assert hits == [80, 96]


@pytest.mark.parametrize("has_sibling", [False, True])
@pytest.mark.parametrize(("layout", "num_states"), [("mamba", 1), ("kimi", 3)])
def test_a_chat_without_a_newer_state_counts_as_used_when_it_ends(
    layout: str, num_states: int, has_sibling: bool
):
    """Neither answer reaches a boundary, so the state at the end of each prompt stays
    the newest one. The chat that starts first ends last, so its state goes last, also
    if a request with the same prompt goes on."""
    scheduler = _scheduler(layout, 400)
    if has_sibling:
        scheduler.add_request(_request([100] * 65, 40))
    chats = [_request([100 + i] * 65, 14 - 10 * i) for i in range(2)]
    _start(scheduler, chats[0], num_steps=2)
    _run(scheduler, chats[1])
    _take(scheduler.kv_cache_manager.block_pool, num_states)
    hits = [_hit(scheduler, [*chat.all_token_ids, *range(40)]) for chat in chats]
    assert hits == [64, 0]


def test_a_state_left_behind_can_go_from_the_pool_of_the_attention():
    """That pool passes over snapshots with children. The one that a request resumed
    from had a child, which went while the request ran."""
    scheduler, attention, others = _split_pools()
    for i in range(4):
        # The clients keep the answers.
        turn = _request([i] * 65, 40)
        _run(scheduler, turn)
        _run(scheduler, _request([*turn.all_token_ids, *range(40)]))
    for pool in (attention, others):
        pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))
    longer = _start(scheduler, _request([100] * 65, 32), num_steps=20)
    _start(scheduler, _request([100] * 65, 14), num_steps=13)
    assert longer.is_finished()
    attention.free_blocks(_take(attention))
    _run(scheduler)
    _take(attention)
    assert not _cache(scheduler).nodes


def test_conversations_share_attention_that_no_snapshot_ends_at():
    """The shared prefix ends inside a Mamba block, so there is no state to resume
    from. The conversations must still not hold a copy of its attention each."""
    scheduler = _scheduler("mamba32", num_blocks=128)
    for i in range(1, 4):
        _run(scheduler, _request([*range(3 * BS), *[1000 * i] * 40]))
    pool = scheduler.kv_cache_manager.block_pool
    held = [block.block_hash for block in pool.blocks if block.cache_ref_cnt]
    assert len(held) == len(set(held))


def test_a_shared_prefix_keeps_the_copy_in_use():
    """A request that recomputed a shared prefix uses its own copy. The older one
    must become free, not stay for the only other conversation that held it."""
    scheduler = _scheduler("mamba32", num_blocks=128)
    _run(scheduler, _request([*range(3 * BS), *[1000] * 40]))
    request = _request([*range(3 * BS), *[2000] * 40], max_tokens=8)
    # Two steps compute the prompt.
    _start(scheduler, request, num_steps=3)
    pool = scheduler.kv_cache_manager.block_pool
    keys = {make_block_hash_with_group_id(h, 0) for h in request.block_hashes[:3]}
    held = [b for b in pool.blocks if b.block_hash in keys and b.cache_ref_cnt]
    assert len(held) == 3
    assert all(block.ref_cnt for block in held)


@pytest.mark.parametrize("layout", ["swa", "chunked"])
@pytest.mark.parametrize("num_branches", [2, 3])
def test_a_fork_outlives_its_branches_only_if_new_ones_come(
    layout: str, num_branches: int
):
    """Only new branches use the window at an old fork. It must not cost the two
    that made the fork their next turns, but a third shows that more will come."""
    scheduler = _scheduler(layout, num_blocks=256)
    context = list(range(97))
    fork = _turn(scheduler, context)
    turns = [context + [1000 * i] * 64 for i in range(1, 3)]
    for length in (0, 128):
        tips = [_turn(scheduler, turn + [7] * length) for turn in turns]
    labels = {fork: "fork", tips[0]: "a", tips[1]: "b"}
    order = ["fork", "a", "b"]
    if num_branches == 3:
        labels[_turn(scheduler, context + [3000] * 192)] = "c"
        order = ["a", "b", "c", "fork"]
    assert len(fork.children) == num_branches
    assert _eviction_order(scheduler, labels) == order


def test_reset_clears_both_pools_or_neither():
    scheduler, kv_pool, _ = _split_pools()
    node = _turn(scheduler, [1] * (BS + 1))
    busy = kv_pool.get_new_blocks(1)
    assert not scheduler.reset_prefix_cache() and node.alive
    kv_pool.free_blocks(busy)
    assert scheduler.reset_prefix_cache()
    _check(scheduler, quiescent=True)


def _eviction_order(scheduler: Scheduler, labels: dict[Snapshot, str]) -> list[str]:
    """Node labels in the order pressure takes what a request resumes from."""
    pool = scheduler.kv_cache_manager.block_pool
    order = []
    _take(pool, 0)
    while _cache(scheduler).nodes:
        live = {n for n in labels if n.alive and n.resumable}
        pool.get_new_blocks(1)
        _check(scheduler)
        order += sorted(labels[n] for n in live if not (n.alive and n.resumable))
    return order


class _CountingLRU(SnapshotLRU):
    """Counts the snapshots looked at to find victims."""

    visits = 0
    num_queued = 0

    def __init__(self) -> None:
        super().__init__()
        policy = self

        class Leaves(OrderedDict[Snapshot, None]):
            def __iter__(self) -> Iterator[Snapshot]:
                for node in super().__iter__():
                    policy.visits += 1
                    yield node

        self.leaves = Leaves()

    def restore_order(self, node: Snapshot) -> None:
        self.num_queued += 1
        visits = self.visits
        super().restore_order(node)
        self.visits = visits

    def __iter__(self) -> Iterator[Snapshot]:
        for node in super().__iter__():
            self.visits += 1
            yield node


def test_eviction_does_not_revisit_a_long_session():
    """Most snapshots of a long prompt in use free nothing. Looking for victims must
    not visit them again each time."""
    scheduler = _scheduler([FA, _swa(8 * BS)], 256, retention_interval=None)
    policy = _cache(scheduler).eviction = _CountingLRU()
    prompt = range(40 * BS)
    _turn(scheduler, [*prompt[: 20 * BS], *[2000] * (9 * BS)])
    _start(scheduler, _request(prompt, 99))
    num_snapshots = len(_cache(scheduler).nodes)
    pool = scheduler.kv_cache_manager.block_pool
    _take(pool, 0)
    policy.visits = 0
    for _ in range(20):
        pool.get_new_blocks(1)
    assert policy.visits <= num_snapshots + 20


@pytest.mark.parametrize("groups", [[FA, _swa(8 * BS)], [_swa(8 * BS)]])
def test_window_pressure_shortens_a_path_from_its_start(groups):
    """Overlapping windows share blocks. A conversation resumes at its end, so the
    snapshots go that alone need the oldest block, without repeated scans."""
    n = 40
    scheduler = _scheduler(groups, 256, retention_interval=None)
    policy = _cache(scheduler).eviction = _CountingLRU()
    prompt = range(n * BS + 1)
    _turn(scheduler, prompt)
    pool = scheduler.kv_cache_manager.block_pool
    _take(pool, 0)
    policy.visits = 0
    for _ in range(20):
        pool.get_new_blocks(1)
    assert _hit(scheduler, prompt) == n * BS
    assert _resumable(_cache(scheduler))[0] > 20 * BS
    assert policy.visits <= 2 * n
    _check(scheduler, quiescent=True)


@pytest.mark.parametrize("num_forks", [0, 1])
def test_window_pressure_keeps_the_snapshot_at_a_fork(num_forks: int):
    """A branch that loses its end resumes where it left the path."""
    scheduler = _scheduler([FA, _swa(8 * BS)], 256, retention_interval=None)
    prompt = [*range(40 * BS)]
    for tokens in (prompt, [*prompt[: 20 * BS], *[2000] * (9 * BS)])[: 1 + num_forks]:
        _turn(scheduler, tokens)
    _take(scheduler.kv_cache_manager.block_pool, 20)
    for num_blocks, stays in ((20, num_forks > 0), (15, False)):
        tokens = [*prompt[: num_blocks * BS], *[3000] * BS]
        assert _hit(scheduler, tokens) == (num_blocks * BS if stays else 0)
    _check(scheduler, quiescent=True)


@pytest.mark.parametrize("num_shared", [4, 8])
def test_snapshots_that_lose_the_same_block_go_in_one_pass(num_shared, monkeypatch):
    """Thousands can need a shared window block. Queueing their parents, or going
    through all children of the fork for each, stalled the scheduler."""
    scheduler = _scheduler([FA, _swa(8 * BS)], 2000, retention_interval=None)
    cache = _cache(scheduler)
    policy = cache.eviction = _CountingLRU()
    system = list(range(num_shared * BS))
    for i in range(20):
        _run(scheduler, _request(system + [1000 + i] * (7 * BS + 1)))
    num_snapshots = len(cache.nodes)
    fork = next(node for node in cache.nodes.values() if len(node.children) > 1)
    num_read = 0
    needed_below = cache._needed_below

    def count(node: Snapshot) -> Sequence[int]:
        nonlocal num_read
        num_read += len(node.children)
        return needed_below(node)

    monkeypatch.setattr(cache, "_needed_below", count)
    policy.num_queued = 0
    scheduler.kv_cache_manager.evict_blocks({fork.blocks[1][0].block_id})
    assert num_snapshots - len(cache.nodes) > 50
    assert policy.num_queued <= 20
    assert num_read <= num_snapshots
    _check(scheduler, quiescent=True)


@pytest.mark.parametrize("layout", ["fa", "fa2"])
def test_requests_that_compute_the_same_share_one_node(layout: str):
    """Each step, the first of them extends the node that all of them pin. They part
    in the next turn, inside that node."""
    scheduler = _scheduler(layout, 256)
    manager = scheduler.kv_cache_manager
    requests = [_request(range(33), num_tokens) for num_tokens in (40, 60, 80)]
    for request in requests:
        scheduler.add_request(request)
    while scheduler.requests:
        _step(scheduler)
        assert len(_cache(scheduler).nodes) == 1
        for request in scheduler.running:
            num_cached = manager.estimate_cached_tokens(request)
            assert num_cached == request.num_computed_tokens // BS * BS
    turns = [[*r.all_token_ids, *range(i, i + 40)] for i, r in enumerate(requests)]
    assert [_hit(scheduler, turn) for turn in turns] == [64, 80, 112]
    _run(scheduler, *map(_request, turns))
    ends = [(len(turn) - 1) // BS * BS for turn in turns]
    assert [_hit(scheduler, turn) for turn in turns] == ends


def test_a_request_behind_another_does_not_cut_its_node():
    """It computes the same prompt and answer some steps later."""
    scheduler = _scheduler("fa", 256)
    _start(scheduler, _request(range(65), 200), num_steps=40)
    late = _start(scheduler, _request(range(65), 120), num_steps=100)
    assert len(_cache(scheduler).nodes) <= 2
    _run(scheduler)
    assert _hit(scheduler, [*late.all_token_ids, 1]) == 176
    # It resumed at 64 and ended at 176, inside what the first one has.
    ends = sorted(node.position for node in _cache(scheduler).nodes.values())
    assert ends[:-1] == [64, 176]


def test_a_block_that_lost_its_key_does_not_come_back_with_another():
    """The end of the prompt is inside the lost block. The block then gets a key for
    that boundary, which is not the one that a range needs."""
    fa32 = _group(FullAttentionManager, 32)
    scheduler = _scheduler([fa32, FA], 128)
    manager = scheduler.kv_cache_manager
    _run(scheduler, _request([*range(80), *range(7000, 7040)]))
    request = _start(scheduler, _request(range(91), 60), num_steps=12)
    manager.evict_blocks({manager.get_block_ids(request.request_id)[0][2]})
    _run(scheduler)
    assert _hit(scheduler, [*request.all_token_ids[:96], 5]) == 64


def test_a_request_leaves_a_node_that_others_extended_and_split():
    """While `b` loads what follows the prompt of `a`, `a` extends the node that both
    pin, and `c` splits it after that prompt."""
    a, b = _request(range(65), 40), _request([*range(64), *range(1000, 1033)])
    c = _request([*range(65), *[7] * 15, 9000])
    scheduler = _connector_scheduler(
        "fa", lambda request, _: (32, True) if request is b else (0, False)
    )
    _start(scheduler, a)
    _start(scheduler, b, num_steps=34)
    assert b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.add_request(c)
    _step(scheduler, finished_recving={b.request_id})
    _run(scheduler)
    hits = [_hit(scheduler, [*r.all_token_ids, 1]) for r in (a, b, c)]
    assert hits == [96, 96, 80]


@pytest.mark.parametrize(
    ("lost", "computed_again", "left"), [(4, False, 64), (4, True, 128), (0, True, 128)]
)
def test_a_request_goes_on_after_it_loses_a_block(lost, computed_again, left):
    """What is left of its prefix was used last, so an older prompt goes first. If
    another request computes the block again, all of it can be reused."""
    scheduler = _scheduler("fa", 40)
    manager = scheduler.kv_cache_manager
    old, new = range(1000, 1097), range(97)
    _run(scheduler, _request(old))
    request = _start(scheduler, _request(new, 40), num_steps=3)
    manager.evict_blocks({manager.get_block_ids(request.request_id)[0][lost]})
    _run(scheduler, *([_request(new)] if computed_again else []))
    assert _hit(scheduler, [*new, *[7] * 60]) == left
    _take(manager.block_pool, 6)
    _check(scheduler, quiescent=True)
    assert _hit(scheduler, [*old, 7]) == 0
    assert _hit(scheduler, [*new, *[7] * 60]) == left


@pytest.mark.parametrize("layout", ["fa", "fa2"])
def test_blocks_before_a_pinned_end_are_evicted_in_turn(layout: str):
    """A connector can still read the end of an old prompt when the pool is full."""
    num_groups = len(LAYOUTS[layout])
    scheduler = _scheduler(layout, 40 * num_groups)
    manager = scheduler.kv_cache_manager
    old, new = range(1000, 1161), range(161)
    _run(scheduler, _request(old))
    groups = manager.get_computed_blocks(_request(old))[0].blocks
    pinned = [block.block_id for group in groups for block in group[-2:]]
    manager.touch_block_ids(pinned)
    _run(scheduler, _request(new))
    _take(manager.block_pool, 3 * num_groups)
    _check(scheduler)
    assert (_hit(scheduler, [*old, 7]), _hit(scheduler, [*new, 7])) == (80, 160)
    manager.free_block_ids(pinned)
    _check(scheduler, quiescent=True)


def test_a_short_hit_does_not_read_a_long_node():
    """Prompts often share only their start with a long conversation."""
    scheduler = _scheduler("fa", 128)
    _run(scheduler, _request(range(1601)))
    cache = _cache(scheduler)
    with patch.object(cache, "_key_at", wraps=cache._key_at) as read:
        assert _hit(scheduler, [*range(32), *[7] * 1600]) == 32
    assert read.call_count < 10


@pytest.mark.parametrize("layout", ["mamba", "swa"])
def test_turn_eviction_order(layout: str):
    scheduler = _scheduler(layout, num_blocks=48)
    labels = {_turn(scheduler, list(range(5000, 5037))): "b"}
    for name, base in (("a", 0), ("c", 1000)):
        for turn, end in enumerate((37, 53, 69)):
            node = _turn(scheduler, list(range(base, base + end)))
            labels[node] = f"{name}{turn + 1}"
    if layout == "mamba":
        expected = ["a1", "c1", "b", "a2", "a3", "c2", "c3"]
    else:
        expected = ["b", "a1", "a2", "a3", "c1", "c2", "c3"]
    assert _eviction_order(scheduler, labels) == expected


def test_only_a_continued_turn_supersedes_the_one_before_it():
    """These prompts jump back and forth in one text. None continues the previous
    one, so all of them stay equally likely to return."""
    scheduler = _scheduler("mamba", num_blocks=48)
    for length in (37, 69, 53, 69):
        _turn(scheduler, list(range(length)))
    cache = _cache(scheduler)
    assert _resumable(cache) == [32, 48, 64]
    assert not cache.eviction.deprioritized


def test_only_preemption_saves_incomplete_prefill():
    scheduler = _scheduler("mamba", max_num_batched_tokens=48)
    request = _start(scheduler, _request([1] * 100))
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert _hit(scheduler, [1] * 100) == 0
    _preempt(scheduler, _start(scheduler, _request(range(100))))
    assert _hit(scheduler, range(100)) == 48


def _prompts(rng: random.Random, num: int) -> list[list[int]]:
    """Multi-turn sessions over two shared system prompts, with forks."""
    systems = [list(range(40)), list(range(500, 530))]
    prompts: list[list[int]] = []
    for _ in range(num):
        if prompts and rng.random() < 0.6:
            base = [*rng.choice(prompts), 7, 7, 7]
            if rng.random() < 0.3:
                base = base[: rng.randrange(len(base) + 1)]
        else:
            base = rng.choice(systems)
        message = [rng.randrange(2000, 3000) for _ in range(rng.randrange(1, 40))]
        prompts.append([*base, *message][:400])
    return prompts


# (layout, DCP size, --prefix-match-unit) of the cross-mode scenarios: every
# layout; full attention, Mamba and Kimi's layout under DCP (where block mode hits
# every hash block inside the full-attention block); and a prefix match unit
# below every block.
CASES = [
    *((layout, 1, None) for layout in LAYOUTS),
    *((layout, dcp, None) for layout in ("fa2", "mamba", "kimi") for dcp in (2, 4)),
    ("mamba", 1, 8),
    ("kimi", 1, 8),
    ("kimi", 2, 8),
    ("fa+fa64", 1, None),
]


@pytest.mark.parametrize(
    ("layout", "dcp", "match_unit"),
    [*CASES, ("mamba+mtp", 1, None), ("mamba32+mtp", 1, None)],
)
@pytest.mark.parametrize("seed", [0, 2])
def test_match_equals_block_mode_finder(layout, dcp, match_unit, seed):
    """The hit and the shared-prefix junction equal those of block mode's finder on
    the same pool, unless a known fork is further on. With speculative decoding,
    every decode step rejects a draft."""
    rng = random.Random(seed)
    spec = layout.endswith("+mtp")
    options = dict(
        num_blocks=32 * len((LAYOUTS | OTHER_LAYOUTS)[layout]),
        max_num_batched_tokens=64,
        dcp=dcp,
        match_unit=match_unit,
        num_speculative_tokens=2 if spec else None,
        lookahead=int(spec),
    )
    scheduler = _scheduler(layout, **options)
    pool = scheduler.kv_cache_manager.block_pool
    finder = _scheduler(layout, mode="block", **options).kv_cache_manager.coordinator
    for manager in (finder, *finder.single_type_managers):
        manager.block_pool = pool
    request = partial(_request, hash_size=pool.hash_block_size, lookahead=int(spec))
    prompts = _prompts(rng, 40)
    for batch in chunk_list(prompts, 3):
        _run(scheduler, *(request(p, 9 if spec else 3) for p in batch))
        for probe in rng.sample(prompts, 8):
            hashes, limit = request([*probe, 1]).block_hashes, len(probe)
            expected = finder.find_longest_cache_hit(hashes, limit, limit + 1)[1:]
            cache = _cache(scheduler)
            _, _, hit, junction = cache.match(hashes, limit, limit + 1)
            if layout.endswith("-only"):
                # Block mode can combine windows of two requests. Snapshot mode
                # reports them as shared, so that the next snapshot ends there.
                assert hit <= expected[0] and hit + junction >= sum(expected)
            else:
                # Block mode forgets a junction once its attention KV is gone.
                last = cache._last_fork(hashes, sum(expected), limit)
                assert (hit, hit + junction) == (expected[0], last)


def test_lookup_does_not_combine_windows_of_two_requests():
    """At 48, block mode would combine the window blocks of both requests. Snapshot
    mode needs a request that had all of them, but recomputes them only once."""
    scheduler = _scheduler("swa")
    for length, hit in ((65, 0), (17, 0), (49, 16), (49, 48)):
        assert _hit(scheduler, range(length)) == hit
        _run(scheduler, _request(range(length)))


def test_lookup_skips_positions_that_need_a_missing_draft_block():
    scheduler = _scheduler("dflash")
    request = _request(range(97))
    _run(scheduler, request)
    pool = scheduler.kv_cache_manager.block_pool
    lost = pool.get_cached_block_for_group(request.block_hashes[4], 1)
    pool.evict_blocks({lost.block_id})
    with _count_lookups(pool) as lookup:
        assert _hit(scheduler, range(97)) == 64
    # Two to find the gap, one for the window below it.
    assert sum(call.args[1] == 1 for call in lookup.call_args_list) == 3


def test_a_conversation_with_a_drafter_is_one_node():
    """One node per block costs several times the scheduler time of block mode."""
    scheduler = _scheduler("dflash", 128)
    for num_tokens in (193, 385):
        _run(scheduler, _request(range(num_tokens)))
        assert len(_cache(scheduler).nodes) == 1
    assert _hit(scheduler, range(400)) == 384


@pytest.mark.parametrize("layout", ["dflash", "swa+dflash", "mamba+dflash"])
def test_old_drafter_windows_go_before_the_last_turn(layout: str):
    """A drafter reads only the window before the end of a request, so eviction must
    take the windows of old turns before what the next turn resumes from."""
    scheduler = _scheduler(layout)
    for num_tokens in (64, 128, 192):
        _run(scheduler, _request(range(num_tokens)))
    _take(scheduler.kv_cache_manager.block_pool, 6)
    assert _hit(scheduler, range(200)) == 192


def test_the_end_of_a_conversation_goes_with_its_drafter_blocks():
    """Without the attention at the end, the drafter blocks there are of no use. They
    must go before the attention below."""
    scheduler = _scheduler("dflash")
    _run(scheduler, _request(range(193)))
    _take(scheduler.kv_cache_manager.block_pool, 2)
    assert _hit(scheduler, range(200)) == 176


def test_superseded_states_go_before_older_drafter_blocks():
    """The state of two turns ago is worth less than the drafter blocks of any turn."""
    scheduler = _scheduler("mamba+dflash")
    for num_tokens in (64, 128, 192):
        _run(scheduler, _request(range(num_tokens)))
    first_turn = [*range(64), *range(1000, 1100)]
    assert _hit(scheduler, first_turn) == 64
    _take(scheduler.kv_cache_manager.block_pool)
    assert _hit(scheduler, first_turn) == 48


@pytest.mark.parametrize("mode", ["snapshot", "block"])
def test_match_has_no_side_effects(mode: str):
    """The one lookup of the GPU cache, in both modes. The hit can be allocated."""
    scheduler = _scheduler("mamba+dflash", 128, mode)
    manager = scheduler.kv_cache_manager
    _run(scheduler, _request(range(97)))
    request = _request(range(97))
    _collect_events(scheduler)
    request.kv_cache_report_mode = "full"
    free = manager.get_num_free_blocks()
    hit, num_tokens, _ = manager.match(request)
    assert num_tokens == manager.get_num_cached_tokens(request) == 96
    scoring = dict(prompt_logprobs=1, prompt_logprob_start=32)
    scored = _request(range(97), skip_reading_prefix_cache=False, **scoring)
    assert manager.match(scored)[1] <= 32
    assert manager.get_num_free_blocks() == free
    assert not manager.take_events()
    assert manager.allocate_slots(request, 1, num_tokens, hit) is not None


class _Connector(pd_utils.MockKVConnector, SupportsHMA):
    def request_finished_all_groups(self, request, block_ids):
        return False, None


def _connector_scheduler(
    layout: str = "mamba",
    load: Callable[[Request, int], tuple[int, bool]] = lambda *_: (0, False),
    *,
    role: str = "kv_both",
    remote_state: bool = True,
    connector: type = _Connector,
    **kwargs,
) -> Scheduler:
    """`load` maps a request and its local hit to the number of tokens that the
    connector offers, and whether they load asynchronously."""
    extra = dict(matched_tokens=0, is_async=False)
    extra["supports_divergent_local_hybrid_hits"] = remote_state
    scheduler = _scheduler(
        layout,
        kv_connector=connector.__name__,
        kv_connector_module_path=connector.__module__,
        kv_role=role,
        kv_connector_extra_config=extra,
        **kwargs,
    )
    scheduler.connector.get_num_new_matched_tokens = load
    return scheduler


# For `_request`: the state at the end of the prompt comes from another instance.
REMOTE = {"extra_args": {"kv_transfer_params": {"do_remote_prefill": True}}}


@pytest.mark.parametrize(
    "case", ["alone", "third in same step", "third in next step", "state was lost"]
)
@pytest.mark.parametrize(
    "layout",
    ["fa", "fa2", "mamba", "swa", "kimi", "mamba32", "swa+dflash", "swa+mamba"],
)
def test_a_failed_load_does_not_cost_others_their_cache(layout: str, case: str):
    """A request loads a prefix that a cached conversation shares, and a third one
    can go on from there before the load has failed. The conversation must not
    depend on the blocks of either, also if the load brings back a lost state."""
    external: dict[str, int] = {}
    scheduler = _connector_scheduler(
        layout,
        lambda r, local: (max(external.get(r.request_id, 0) - local, 0), False),
        remote_state=False,
        num_blocks=128,
    )
    cache = _cache(scheduler)
    shared = list(range(96))
    conversation = shared + [1000] * 40
    _run(scheduler, _request(conversation))
    if case == "state was lost":
        _run(scheduler, _request(shared[:64] + [4000] * 40))
        for node in list(cache.nodes.values()):
            if node.position <= 64 and node.resumable:
                cache._drop(node)
    hit = _hit(scheduler, conversation + [1])
    assert hit

    request = _request(shared[:64] + [2000] * 40, max_tokens=5)
    other = _request(shared + [3000] * 40, max_tokens=5)
    external[request.request_id] = 64
    scheduler.add_request(request)
    if case == "third in same step":
        scheduler.add_request(other)
    outputs = [scheduler.schedule()]
    if case == "third in next step":
        scheduler.add_request(other)
        outputs.append(scheduler.schedule())
    for output in outputs:
        ids = list(output.num_scheduled_tokens)
        result = ModelRunnerOutput(ids, [[7]] * len(ids))
        result.kv_connector_output = KVConnectorOutput(
            failed_sync_recving=set(external)
        )
        external.clear()
        scheduler.update_from_output(output, result)
        check_cache(cache)
        assert _hit(scheduler, conversation + [1]) == hit
    _run(scheduler)
    assert _hit(scheduler, conversation + [1]) == hit


@pytest.mark.parametrize(
    ("name", "method", "supported"),
    [
        ("SimpleCPUOffloadConnector", "mtp", True),
        ("SimpleCPUOffloadConnector", "dflash", False),
        ("SimpleCPUOffloadConnector", None, True),
        ("ExampleConnector", None, True),
        ("ExampleConnector", "mtp", True),
        ("OffloadingConnector", "mtp", True),
        ("NixlConnector", "mtp", True),
        ("MultiConnector", "mtp", True),
        ("MultiConnector", "dflash", False),
        ("HiSparseConnector", "mtp", True),
    ],
)
def test_connector_with_drafts_selects_the_mode(name, method, supported, monkeypatch):
    children = [
        {"kv_connector": child, "kv_role": "kv_both"}
        for child in ("NixlConnector", "OffloadingConnector")
    ]
    config = pd_utils.create_vllm_config()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector=name,
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": children},
    )
    if method:
        pd_utils.set_mtp_config(config)
        config.speculative_config.method = method
    warning = Mock()
    monkeypatch.setattr("vllm.config.vllm.logger.warning_once", warning)
    config._verify_prefix_caching_mode()
    mode = config.cache_config.prefix_caching_mode
    assert mode == ("snapshot" if supported else "block")
    assert warning.called == (not supported)


@pytest.mark.parametrize("layout", ["fa", "mamba", "kimi", "mamba32"])
def test_load_that_ends_inside_a_dcp_block(layout: str):
    """A sharded block spans twice its tokens. Hits are those of block mode."""
    for length, external, max_tokens in ((100, 99, 20), (200, 144, 90)):
        hits = []
        for mode in ("block", "snapshot"):
            load = lambda *_, n=external: (n, False)  # noqa: E731
            scheduler = _connector_scheduler(layout, load, mode=mode, dcp=2)
            request = _request(range(length), max_tokens)
            _run(scheduler, request)
            hits.append(_hit(scheduler, request.all_token_ids))
        assert hits[0] == hits[1]


@pytest.mark.parametrize("is_remote", [False, True])
def test_state_serves_again_once_its_window_is_back(is_remote: bool):
    """The state at the end of an answer is kept without its window. A next turn
    that is shorter than the window computes or loads it, so the state is good for
    a hit again."""
    layout = "swa+mamba" if is_remote else [FA, _swa(20 * BS), _mamba(4 * BS)]
    hits = []
    for mode in ("block", "snapshot"):
        load = lambda r, n: ((r.num_prompt_tokens - 1 - n) * is_remote, False)  # noqa: E731
        scheduler = _connector_scheduler(layout, load, mode=mode, num_blocks=256)
        first = _request(range(100), 20 if is_remote else 80, **REMOTE)
        _run(scheduler, first)
        history = [*first.all_token_ids]
        # Another conversation that loads in the same step does not matter.
        scheduler.add_request(_request(range(9000, 9100), **REMOTE))
        _run(scheduler, _request([*history, *[1000] * 30], **REMOTE))
        hits.append(_hit(scheduler, [*history, *[2000] * 30]))
    assert hits[0] == hits[1] > 100


def test_pd_decode_evicts_the_previous_state_first():
    """The prefill node serves rollbacks, too."""
    load = lambda request, local: (request.num_prompt_tokens - 1 - local, False)  # noqa: E731
    scheduler = _connector_scheduler(load=load, role="kv_consumer")
    other, first = (
        _request([1000] * 100, 20, **REMOTE),
        _request(range(100), 20, **REMOTE),
    )
    _run(scheduler, other)
    _run(scheduler, first)
    _run(scheduler, _request([*first.all_token_ids, *range(12)], 20, **REMOTE))
    cache = _cache(scheduler)
    assert _resumable(cache) == [112, 112, 144]
    _take(scheduler.kv_cache_manager.block_pool)
    assert _resumable(cache) == [112, 144]
    assert _hit(scheduler, other.all_token_ids) == 112


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("layout", ["fa", "mamba-only", "swa-only"])
def test_connector_for_a_single_group(layout: str, mode: str):
    """It gets the blocks of the one group, and what it loads can be hit."""
    scheduler = _connector_scheduler(
        layout,
        lambda _, local: (64 - local, False),
        connector=pd_utils.MockKVConnector,
        mode=mode,
    )
    scheduler.connector.request_finished = Mock(return_value=(False, None))
    request = _request(range(100))
    stats = request.prefill_stats
    _run(scheduler, request)
    assert stats.num_external_cached_tokens == 64
    (_, block_ids), _ = scheduler.connector.request_finished.call_args
    assert len(block_ids) == 7 and all(isinstance(i, int) for i in block_ids)
    assert _hit(scheduler, [*range(100), 1]) == 96


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("local", ["swa", "chunked"])
def test_decode_node_lookup_with_fewer_hashes_than_blocks(local: str, mode: str):
    """With two lookahead tokens, the block that ends one token before the prompt
    has no hash yet."""
    scheduler = _connector_scheduler(
        [*LAYOUTS[local], MAMBA],
        lambda request, hit: (request.num_prompt_tokens - 1 - hit, False),
        role="kv_consumer",
        mode=mode,
        lookahead=2,
    )
    for _ in range(2):
        _run(scheduler, _request(range(81), lookahead=2, **REMOTE))


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_reused_state_block_is_not_offered_to_the_connector(mode: str):
    """With two lookahead tokens, a state gets its key after decode passed it. The
    next step can give its block to another request before the connector looks."""
    kwargs = {"num_speculative_tokens": 2, "lookahead": 2, "retention_interval": None}
    scheduler = _connector_scheduler("mamba+mtp", mode=mode, num_blocks=16, **kwargs)
    pool = scheduler.kv_cache_manager.block_pool
    connector: Any = scheduler.connector
    build_meta = connector.build_connector_meta
    offered = 0

    def check_offers(output):
        nonlocal offered
        offers = output.kv_connector_block_state.boundary_state_offloads
        for req_id, entries in offers.items():
            hashes = scheduler.requests[req_id].block_hashes
            for gid, block_id, end in entries:
                key = make_block_hash_with_group_id(hashes[end // BS - 1], gid)
                assert pool.blocks[block_id].block_hash == key
                offered += 1
        return build_meta(output)

    connector.build_connector_meta = check_offers
    for i in range(12):
        tokens = range(1000 * i, 1000 * i + 16 + i)
        scheduler.add_request(_request(tokens, 40, lookahead=2))
    _run(scheduler)
    assert offered


def test_pd_decode_extends_only_kv():
    """No decode step ends at a boundary, so there is no state to keep. The KV alone
    saves a part of the next transfer."""
    hits = []

    def load(request, local):
        hits.append(local)
        return request.num_prompt_tokens - 1 - local, False

    scheduler = _connector_scheduler("mamba32", load, role="kv_consumer")
    tokens = list(range(100))
    for _ in range(3):
        request = _request(tokens, 20, **REMOTE)
        _run(scheduler, request)
        tokens = [*request.all_token_ids, *range(12)]
        assert _hit(scheduler, tokens) == 0
        assert len(_cache(scheduler).nodes) == 1
    assert hits == [0, 96, 128]


@pytest.mark.parametrize(("max_tokens", "end"), [(12, 96), (13, 112)])
def test_pd_decode_with_drafts_keeps_only_verified_kv(max_tokens: int, end: int):
    """The drafter's KV depends on the next token. The KV that decode adds ends
    where that token is known, and serves only prompts that go on with it."""
    scheduler = _connector_scheduler(
        "mamba+mtp",
        lambda request, local: (request.num_prompt_tokens - 1 - local, False),
        role="kv_consumer",
        num_speculative_tokens=2,
        lookahead=1,
    )
    request = _request(range(100), max_tokens, lookahead=1, **REMOTE)
    _run(scheduler, request)
    assert max(node.position for node in _cache(scheduler).nodes.values()) == end
    tokens = list(request.all_token_ids)
    for next_token, hit in ((tokens[end], end), (999, end - BS)):
        turn = _request([*tokens[:end], next_token, 1], lookahead=1, **REMOTE)
        assert scheduler._get_local_prefix_cache_hit(turn)[1] == hit


@pytest.mark.parametrize(
    ("layout", "role", "remote_state", "length", "external", "expected"),
    [
        ("mamba", "kv_consumer", True, 100, 0, 112),
        ("mamba", "kv_consumer", False, 100, 99, 112),
        ("mamba", "kv_both", True, 100, 99, 112),
        ("mamba", "kv_consumer", True, 100, 99, 112),
        ("mamba", "kv_consumer", True, 97, 96, 112),
        # There is no KV to keep instead of the state.
        ("mamba-only", "kv_consumer", True, 100, 99, 112),
    ],
)
def test_pd_decode_keeps_local_fallback(
    layout, role, remote_state, length, external, expected
):
    is_async = external == 96
    scheduler = _connector_scheduler(
        layout,
        lambda *_: (external, is_async),
        role=role,
        remote_state=remote_state,
    )
    request = _start(scheduler, _request(range(length), 20, **REMOTE))
    if is_async:
        _step(scheduler, finished_recving={request.request_id})
    _run(scheduler)
    assert _hit(scheduler, request.all_token_ids) == expected


def test_pd_decode_preemption_keeps_state():
    external = [99, 0]
    scheduler = _connector_scheduler(
        load=lambda *_: (external.pop(0), False), role="kv_consumer"
    )
    request = _start(scheduler, _request(range(100), 30, **REMOTE), num_steps=17)
    _preempt(scheduler, request)
    assert _hit(scheduler, request.all_token_ids) == 112
    _run(scheduler)
    assert _hit(scheduler, request.all_token_ids) == 128


@pytest.mark.parametrize("load", [False, True])
def test_full_report_uses_only_the_adopted_prefix(load: bool):
    """The attention hit is longer than the last local state. Only a load of the
    state at its end adopts all of it."""
    scheduler = _connector_scheduler(
        load=lambda _, local: (16 if load and local == 96 else 0, False),
    )
    for n in (33, 97):
        node = _turn(scheduler, range(n))
    scheduler.kv_cache_manager.evict_blocks({node.blocks[1][0].block_id})
    events = _collect_events(scheduler)
    request = _request(range(113), **REMOTE)
    request.kv_cache_report_mode = "full"
    _start(scheduler, request)
    hit, new = ([(0, 96)], 16) if load else ([(0, 32), (1, 16)], 64)
    stored = [(event.group_idx, len(event.token_ids)) for event in events]
    assert stored == [*hit, (0, new), (1, 16)]


@pytest.mark.parametrize(
    ("layout", "dcp", "starts"),
    [("fa", 1, [0]), ("kimi", 4, [32] * 4), ("mamba32", 1, [0, 32])],
)
def test_full_report_of_a_hit_inside_a_block(layout: str, dcp: int, starts: list[int]):
    scheduler = _scheduler(layout, dcp=dcp)
    writer, reader = _request(range(49), 9), _request(range(49))
    stats = writer.prefill_stats
    _start(scheduler, writer, num_steps=3)
    assert stats is not None and stats.num_cache_creation_tokens == 48
    events = _collect_events(scheduler)
    reader.kv_cache_report_mode = "full"
    # The writer still decodes in the block. Its reader must not wait.
    _start(scheduler, reader)
    reported = {event.group_idx: event.token_ids for event in events}
    assert reported == {i: list(range(start, 48)) for i, start in enumerate(starts)}


def _collect_events(scheduler: Scheduler) -> list:
    """Enable KV events and return the list they are published to."""
    events: list = []
    manager = scheduler.kv_cache_manager
    manager.enable_kv_cache_events = manager.block_pool.enable_kv_cache_events = True
    scheduler.kv_event_publisher.publish = lambda batch: events.extend(batch.events)
    return events


def _replay(pool: BlockPool, events: list, copies: Counter) -> None:
    """Follow the events as a router does. It must know the keys in the pool and get
    their tokens. A key goes only with its last copy, but then once per copy."""
    gone = set()
    for event in [*events, *pool.take_events()]:
        if stored := isinstance(event, BlockStored):
            end = event.parent_block_hash
            for tokens in chunk_list(event.token_ids, pool.hash_block_size):
                end = hash_block_tokens(sha256, end, tokens)
            assert end == event.block_hashes[-1]
            assert len(event.token_ids) == len(event.block_hashes) * event.block_size
        for key in event.block_hashes:
            key = make_block_hash_with_group_id(key, event.group_idx)
            copies[key] += 1 if stored else -1
            (gone.discard if stored else gone.add)(key)
    events.clear()
    keys = {key for block in pool.blocks for key in pool.block_keys(block)}
    assert keys == {key for key, n in copies.items() if n} and not keys & gone


def _check_hit(cache: SnapshotCache, request: Request) -> None:
    """The blocks of a hit belong to the prompt's prefix. The hit is its longest
    snapshot. Attention alone and drafters follow other rules, not checked here."""
    layout, hashes = cache.layout, request.block_hashes
    limit = len(hashes) * layout.hash_block_size
    tables, _, hit, _ = cache.match(hashes, limit, request.num_tokens)
    if not (layout.ranges or layout.tail_groups):
        nodes = [n for n in cache.nodes.values() if n.resumable and n.position <= limit]
        ends = (n.position for n in nodes if n.key == layout.key(hashes, n.position))
        assert hit == max(ends, default=0)
    for gid, table in enumerate(tables):
        for i, block in enumerate(table, 1):
            if not block.is_null:
                key = layout.key(hashes, min(i * layout.block_sizes[gid], hit))
                key = make_block_hash_with_group_id(key, gid)
                assert key in cache.pools[gid].block_keys(block)


@pytest.mark.parametrize(("layout", "dcp", "match_unit"), CASES)
def test_cache_under_pressure(layout, dcp, match_unit):
    """Multi-turn sessions with forks, aborts and connector evictions. Every step
    checks the cache and its events."""
    scheduler = _scheduler(
        layout, 32, max_num_batched_tokens=96, dcp=dcp, match_unit=match_unit
    )
    rng = random.Random(1)
    manager, cache = scheduler.kv_cache_manager, _cache(scheduler)
    pool = manager.block_pool
    pool.keep_evicted_keys = True
    prompts = _prompts(rng, 80)
    pending = prompts.copy()
    events, copies = _collect_events(scheduler), Counter()
    while pending or scheduler.requests:
        while pending and rng.random() < 0.5:
            request = _request(
                pending.pop(0), rng.randrange(1, 24), pool.hash_block_size
            )
            scheduler.add_request(request)
        abort = None
        if scheduler.running and rng.random() < 0.08:
            abort = rng.choice(scheduler.running)
        _step(scheduler, abort=abort)
        _replay(pool, events, copies)
        _check_hit(cache, _request(rng.choice(prompts), 1, pool.hash_block_size))
        held = [b.block_id for b in pool.blocks if b.cache_ref_cnt]
        if held and rng.random() < 0.1:
            manager.evict_blocks(set(rng.choices(held, k=rng.randrange(1, 4))))
        for node in cache.nodes.values():
            if not (node.resumable or node.pins):
                # It stays only for what the snapshots below need.
                spare = cache.spare(node, cache.layout.prefix_group_ids)
                assert node.children and not any(spare)


@pytest.mark.parametrize("extended", [False, True])
def test_sparse_replay_eviction(extended: bool):
    """The same prompt again resumes one block before its end, an extension at its
    end. Of these two snapshots, the one that the last request did not use goes
    first, by default the one at the end."""
    scheduler = _scheduler([FA, _swa(2 * BS)], 32)

    def hits():
        return _hit(scheduler, range(128)), _hit(scheduler, range(129))

    _start(scheduler, _request(range(128), 2))
    assert hits() == (112, 128)
    _run(scheduler)
    if extended:
        _run(scheduler, _request(range(129)))
    _take(scheduler.kv_cache_manager.block_pool)
    assert hits() == ((0, 128) if extended else (112, 112))


def test_sparse_prefill_can_borrow_an_earlier_sibling_window():
    """The long prompt computes everything itself, but keeps no window there."""
    scheduler = _scheduler("swa", 128, max_num_batched_tokens=256)
    _run(scheduler, _request(range(129)))
    request = _request(range(512), skip_reading_prefix_cache=True)
    _start(scheduler, request)
    assert _cache(scheduler).committed_length(request) == 128


@pytest.mark.parametrize("abort", [False, True])
def test_unfinished_load_does_not_publish_windows(abort: bool):
    """A slot an async load never wrote must not become a prefix cache key."""
    scheduler = _connector_scheduler("swa", lambda *_: (64, True))
    request = _start(scheduler, _request(range(97)))
    ids = {request.request_id}
    if abort:
        scheduler.finish_requests(ids, RequestStatus.FINISHED_ABORTED)
    _step(scheduler, finished_recving=ids, failed_recving=set() if abort else ids)
    assert request.is_finished()
    pool = scheduler.kv_cache_manager.block_pool
    assert all(block.block_hash is None for block in pool.blocks)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize("is_async", [False, True])
def test_a_load_without_the_window_is_refused(is_async):
    """Attention KV alone cannot skip prefill."""
    scheduler = _connector_scheduler("swa", lambda *_: (64, is_async))
    connector = scheduler.connector
    connector.get_loaded_kv_cache_group_ids_for_prefix = lambda *_: (0,)
    connector.update_state_after_alloc = Mock()
    request = _request(range(160))
    scheduler.add_request(request)
    assert _step(scheduler).num_scheduled_tokens == {request.request_id: 160}
    assert connector.update_state_after_alloc.call_args.args[2] == 0


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("layout", ["mamba-only", "swa-only"])
def test_failed_load_restarts_from_the_beginning(layout, is_async, mode):
    """A load brings no blocks before the window or state it is for. Without that,
    the request cannot resume, and nobody may reuse what its step computed."""
    offers = [(64, is_async), (0, False)]
    scheduler = _connector_scheduler(
        layout,
        lambda *_: offers.pop(0),
        mode=mode,
        kv_load_failure_policy="recompute",
        max_num_batched_tokens=100,
    )
    request = _request(range(230))
    scheduler.add_request(request)
    output = scheduler.schedule()
    [blocks] = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    ids = list(output.num_scheduled_tokens)
    result = ModelRunnerOutput(ids, [[]] * len(ids))
    result.kv_connector_output = KVConnectorOutput(
        finished_recving={request.request_id} if is_async else None,
        invalid_block_ids=set(blocks[: 64 // BS]) - {0},
    )
    scheduler.update_from_output(output, result)
    assert _hit(scheduler, range(230)) == 0
    # Mamba stops at a block boundary.
    assert _step(scheduler).num_scheduled_tokens[request.request_id] >= 96
    assert request.num_computed_tokens <= 100


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("preempt", [False, True])
@pytest.mark.parametrize("layout", ["fa", "mamba-only", "swa+mamba"])
def test_requests_that_end_before_a_load_fails_leave_nothing(layout, preempt, mode):
    """The report comes too late to find them. What they computed from the load must
    not stay in the cache, also not that of a request that shares the blocks, nor
    behind blocks that someone could compute again."""
    offers = [(64, False), (0, False)]
    scheduler = _connector_scheduler(layout, lambda *_: offers.pop(0), mode=mode)
    request, sharer = _request(range(97)), _request([*range(96), *range(500, 534)])
    scheduler.add_request(request)
    while request.num_computed_tokens < 97:
        scheduler.schedule()
    scheduler.add_request(sharer)
    [shared] = scheduler.schedule().scheduled_new_reqs
    assert shared.num_computed_tokens == 96
    if preempt:
        for r in (request, sharer):
            scheduler.running.remove(r)
            scheduler._preempt_request(r, 0.0, drop_stale_output=True)
    else:
        ids = {request.request_id, sharer.request_id}
        scheduler.finish_requests(ids, RequestStatus.FINISHED_ABORTED)
    blocks = scheduler.kv_cache_manager.block_pool.blocks
    assert not any(block.block_hash for block in blocks)


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_a_load_that_arrives_stays_cached(mode):
    """Also if the step that loads it is the last one of its request."""
    scheduler = _connector_scheduler("mamba", lambda *_: (64, False), mode=mode)
    _run(scheduler, _request(range(97)))
    assert _hit(scheduler, range(97)) == 96


def test_remote_state_cannot_replace_missing_window():
    scheduler = _scheduler("swa+mamba")
    manager = scheduler.kv_cache_manager
    node = _turn(scheduler, range(72))
    manager.evict_blocks({node.blocks[1][0].block_id})
    request = _request(range(97), **REMOTE)
    _, length, _, diverged = manager.get_computed_blocks_for_connector(request)
    assert not diverged and length == _hit(scheduler, range(97)) < 64


@pytest.mark.parametrize(
    ("layout", "problem"),
    [
        *((layout, None) for layout in ("mamba", "swa", "dflash", "sparse-swa")),
        *((layout, None) for layout in ("mamba-only", "swa-only", "swa+mamba-only")),
        *((layout, None) for layout in ("fa", "fa2", "fa+replay")),
        ([DFLASH], "without full-attention"),
        ([_swa(40, bounded_replay=True)], "without full-attention"),
        # A snapshot between two chunks holds no block, so nothing evicts it.
        (LAYOUTS["chunked"][1:], "without full-attention"),
        ([_group(SinkFullAttentionManager, sink_len=BS)], "SinkFullAttentionManager"),
        ([FA, HOST], "HiSparse on models without recurrent layers"),
        ([FA, MAMBA, DFLASH, HOST], "HiSparse with sliding-window or drafter groups"),
    ],
)
def test_layout_selects_the_mode(layout, problem, monkeypatch):
    """Layouts that snapshots do not support yet start in block mode, and the log
    says why."""
    warning = Mock()
    log = "vllm.v1.core.kv_cache_coordinator.logger.warning_once"
    monkeypatch.setattr(log, warning)
    assert (_cache(_scheduler(layout)) is None) == (problem is not None)
    assert warning.called == (problem is not None)
    assert (problem or "") in str(warning.call_args)
    assert _cache(_scheduler(layout, mode="block")) is None


@pytest.mark.parametrize("long_wait", [False, True])
def test_lazy_cpu_store_recovers_an_evicted_conversation(long_wait: bool):
    """Small allocations evict a whole conversation at once, then reuse its
    blocks a few at a time. The store must get to copy them before that."""
    scheduler, offload = _cpu_offload(lazy=True, num_blocks=40)
    offload._target_free = 6
    tokens = range(321)
    for prompt in (tokens, *(range(i, i + 33) for i in range(1000, 13000, 1000))):
        scheduler.add_request(_request(prompt))
        while scheduler.requests or offload.has_pending_stores():
            simulate_store_completion(offload, _store(scheduler))
    assert _hit(scheduler, tokens) == 0
    scheduler.add_request(request := _request(tokens))
    offload._num_lazy_stores += offload.num_cpu_blocks * long_wait
    # The load first waits for the stores of what it would evict, unless the CPU
    # replaced its blocks while the request was queued.
    simulate_store_completion(offload, _store(scheduler))
    assert (request.status == RequestStatus.WAITING) == (not long_wait)
    simulate_store_completion(offload, _store(scheduler))
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    _step(scheduler, finished_recving={request.request_id})
    assert _step(scheduler).scheduled_new_reqs[0].num_computed_tokens == 320
    assert _hit(scheduler, tokens) == 320


@pytest.mark.parametrize("lazy", [False, True])
def test_cpu_load_matches_the_token_that_the_drafter_read(lazy: bool):
    """The drafter's KV at the end of a block depends on the next token, so a load
    must not serve that block to a prompt that goes on differently."""
    scheduler, offload = _cpu_offload(lazy, lookahead=1, num_blocks=40)
    pool = scheduler.kv_cache_manager.block_pool
    offload._target_free = pool.num_gpu_blocks
    prompt = [*range(65)]
    scheduler.add_request(_request(prompt, lookahead=1))
    for _ in range(4):  # a lazy store starts after the request ended
        simulate_store_completion(offload, _store(scheduler))
    pool.free_blocks(_take(pool))
    hits = []
    for next_token in (64, 999):
        request = _request([*prompt[:64], next_token, 1], lookahead=1)
        assert scheduler.kv_cache_manager.get_computed_blocks(request)[1] == 0
        hits.append(scheduler.connector.get_num_new_matched_tokens(request, 0)[0])
    assert hits == [64, 0]


def test_eager_cpu_store_completes_after_its_snapshot_is_gone():
    scheduler, offload = _cpu_offload(lazy=False)
    scheduler.add_request(_request(range(30), 3))
    events = [_store(scheduler)]
    (node,) = _cache(scheduler).nodes.values()
    key = node.blocks[1][-1].block_hash
    _cache(scheduler)._drop(node)
    for event in (*events, *(_store(scheduler) for _ in range(5))):
        simulate_store_completion(offload, event)
    assert not offload.has_pending_stores()
    assert offload.cpu_block_pool.cached_block_hash_to_block.get_one_block(key)


@pytest.mark.parametrize("layout", ["swa", "swa-only"])
def test_decoding_does_not_retry_old_positions(layout: str):
    """No snapshot can end in the answer, which lacks windows."""
    scheduler = _scheduler(layout)
    cache = _cache(scheduler)
    with patch.object(cache, "commit", wraps=cache.commit) as commit:
        _run(scheduler, _request(range(40), 800))
    # Each position once, and once more at the end.
    assert commit.call_count <= 2 * 840 // BS


@pytest.mark.parametrize("layout", ["fa", "swa", "conv", "mamba+mtp"])
def test_rejected_draft_is_never_reusable(layout: str):
    """Draft `[7, 13]`, sample `[7, 29]`, around every offset of a block end."""
    for prompt_len in range(28, 45):
        scheduler = _scheduler(layout, 128, num_speculative_tokens=2)
        request = _request(range(prompt_len), 40)
        rid = request.request_id
        scheduler.add_request(request)
        while scheduler.requests:
            output = scheduler.schedule()
            before = list(request.all_token_ids)
            sampled = [[7, 29] if output.scheduled_spec_decode_tokens else [7]]
            scheduler.update_from_output(output, ModelRunnerOutput([rid], sampled))
            # The sampled 29 replaces the rejected 13, whose KV must not be reused.
            assert _hit(scheduler, [*before, 7, 13, *[5] * 32]) <= len(before) + 1
            hit = _hit(scheduler, [*request.all_token_ids, *[5] * 32])
            assert hit <= request.num_computed_tokens < request.num_tokens
            if scheduler.requests:
                scheduler.update_draft_token_ids(DraftTokenIds([rid], [[7, 13]]))


def test_growing_a_partial_block_keeps_its_evicted_keys():
    """A store can still want the key at 16 after the snapshot there was evicted and
    the block grew."""
    scheduler = _scheduler(
        "kimi", dcp=4, max_num_batched_tokens=16, retention_interval=None
    )
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    pool.keep_evicted_keys = True
    request = _start(scheduler, _request(range(41), 40), num_steps=5)
    block = manager.get_blocks(request.request_id).blocks[-1][0]
    pool.free_blocks(_take(pool))
    assert _hit(scheduler, range(17)) == 0
    _run(scheduler)
    assert block.block_hash_num_tokens == 64
    key = make_block_hash_with_group_id(request.block_hashes[0], 3)
    assert key in pool.block_keys(block)


def test_evicted_blocks_stay_cached_until_their_pool_reuses_them():
    """One pool needs a block, and that frees a whole conversation in two."""
    scheduler, pool, state_pool = _split_pools()
    kv, states = map(list, _turn(scheduler, range(4 * BS + 1)).blocks)
    held = _take(pool)
    assert not _cache(scheduler).nodes
    assert all(state_pool.block_keys(state) for state in states)
    assert sum(not pool.block_keys(block) for block in kv) == 1
    pool.free_blocks(held + pool.get_new_blocks(pool.get_num_free_blocks()))
    assert not any(pool.block_keys(block) for block in kv)


def test_evicted_keys_do_not_outlive_their_contents():
    """One eviction frees a whole conversation. The blocks not reused yet keep their
    keys, so a lazy store can still copy them, but serve no hit."""
    scheduler = _scheduler("mamba")
    pool = scheduler.kv_cache_manager.block_pool
    pool.keep_evicted_keys = True
    tokens = range(161)
    for forget in (
        lambda _: pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks())),
        pool.evict_blocks,
        lambda _: pool.reset_prefix_cache(),
    ):
        kv, states = map(list, _turn(scheduler, tokens).blocks)
        keys = {block.block_id: block.block_hash for block in kv + states}
        held = _take(pool)
        for block in held:
            keys.pop(block.block_id, None)
        assert keys and not _cache(scheduler).nodes
        assert {i: info[0] for i, info in pool.evicted_keys.items()} == keys
        assert _hit(scheduler, tokens) == 0
        pool.free_blocks(held)
        forget(keys)
        assert not pool.evicted_keys


@pytest.mark.parametrize(("hit", "is_async"), [(32, True), (40, False)])
def test_refused_load_keeps_the_local_hit(hit: int, is_async: bool):
    """The connector offers more than the local hit, but the auxiliary outputs of
    the offer are missing. The request must resume from its local state, also if
    that is inside a block, and not from the boundary below, which has none."""
    scheduler = _connector_scheduler(
        load=lambda _, local: (32, is_async) if local else (0, False),
        remote_state=False,
        match_unit=8,
    )
    _run(scheduler, _request(range(hit + 2), hash_size=8))
    manager = scheduler.kv_cache_manager
    scheduler.aux_output_connector = InlineAuxOutputSchedulerConnector(manager, 1000)
    # It needs no auxiliary outputs for the part that it hits locally.
    tokens = [*range(hit), *range(500, 540)]
    fork = _request(tokens, hash_size=8, routed_experts_prompt_start=hit)
    scheduler.add_request(fork)
    (new,) = scheduler.schedule().scheduled_new_reqs
    assert new.num_computed_tokens == hit
    states = manager.get_blocks(fork.request_id).blocks[1]
    assert not states[(hit - 1) // BS].is_null


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_delayed_free_keeps_the_last_state(mode: str):
    """The step in flight when a turn stops reaches the next boundary, whose KV is
    never cached. The connector frees the blocks later. The next turn must still
    resume from the state at the end of the turn."""
    scheduler = _connector_scheduler(mode=mode)
    scheduler.connector.request_finished_all_groups = lambda *_: (True, None)
    request = _start(scheduler, _request(range(40), 24), num_steps=25)
    request.num_computed_tokens += 1
    _step(scheduler, finished_sending={request.request_id})
    assert not scheduler.requests
    assert _hit(scheduler, [*request.all_token_ids, 1]) == 48


def _cpu_offload(lazy: bool, **kwargs) -> tuple:
    """A scheduler with the CPU offload connector, and the connector's own."""
    scheduler = _scheduler(
        "mamba",
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"num_cpu_blocks": 64, "lazy_offload": lazy},
        **kwargs,
    )
    connector: Any = scheduler.connector
    return scheduler, connector.scheduler_manager


def _store(scheduler: Scheduler) -> int:
    """Run one step and return its store event, or -1."""
    return _step(scheduler).kv_connector_metadata.store_event


def _fail_step(scheduler: Scheduler, policy: str = "recompute") -> None:
    sentinel = EngineCoreSentinel.__new__(EngineCoreSentinel)
    ft_config = SimpleNamespace(request_failure_policy=policy)
    vars(sentinel).update(
        engine=Mock(scheduler=scheduler),
        engine_index=0,
        parallel_config=SimpleNamespace(fault_tolerance_config=ft_config),
        pause_requested=False,
        resumed=Event(),
        status_type=EngineStatusType.DEAD,
        _status_lock=Lock(),
        _push_status=Mock(),
    )
    sentinel.on_fault(RuntimeError())


@pytest.mark.parametrize("policy", ["fail", "recompute"])
@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("layout", ["fa", "swa", "mamba"])
def test_failed_steps_leave_only_what_was_computed(layout: str, mode: str, policy: str):
    """Several steps can be in flight when one fails, and requests can end in the
    meantime. Later requests must not hit what these steps never wrote."""
    scheduler = _scheduler(layout, mode=mode)
    computed, aborted, running = (range(i, i + 4 * BS + 1) for i in (0, 1000, 2000))
    _run(scheduler, _request(computed))
    ends_early = _request(aborted)
    for request in (ends_early, _request(running)):
        scheduler.add_request(request)
        scheduler.schedule()
    scheduler.finish_requests(ends_early.request_id, RequestStatus.FINISHED_ABORTED)
    _fail_step(scheduler, policy)
    hits = [_hit(scheduler, tokens) for tokens in (computed, aborted, running)]
    assert hits == [4 * BS, 0, 0]


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("is_async", [False, True])
def test_failed_step_keeps_a_load_that_finished(is_async: bool, mode: str):
    """A synchronous load runs in the failed step, an asynchronous one before it."""
    scheduler = _connector_scheduler("fa", lambda *_: (64, is_async), mode=mode)
    request = _request(range(97))
    scheduler.add_request(request)
    if is_async:
        _step(scheduler)
        _step(scheduler, finished_recving={request.request_id})
    assert scheduler.schedule().num_scheduled_tokens == {request.request_id: 33}
    _fail_step(scheduler)
    assert _hit(scheduler, range(97)) == (64 if is_async else 0)


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("layout", ["fa", "mamba"])
def test_failed_step_does_not_cost_later_requests_their_cache(layout: str, mode: str):
    """A synchronous load runs in the failed step and is never confirmed. Later
    requests that get the same blocks must still be cached."""
    scheduler = _connector_scheduler(layout, lambda *_: (64, False), mode=mode)
    scheduler.add_request(_request(range(97)))
    scheduler.schedule()
    _fail_step(scheduler, "fail")
    scheduler.connector.get_num_new_matched_tokens = lambda *_: (0, False)
    for start in range(1000, 6000, 1000):
        tokens = range(start, start + 97)
        _run(scheduler, _request(tokens))
        assert _hit(scheduler, tokens) == 96


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("layout", ["fa", "swa", "mamba"])
@pytest.mark.parametrize("is_loading", [True, False])
def test_failed_step_restarts_queued_requests(layout: str, mode: str, is_loading: bool):
    """A queued request that shares blocks with the failed step must not go on from
    them, whether its own load is still running or over."""
    offers = {}
    scheduler = _connector_scheduler(
        layout, lambda r, _: offers.get(r.request_id, (0, False)), mode=mode
    )
    scheduler.add_request(_request(range(65)))
    scheduler.schedule()
    waiting = _request([*range(64), *range(500, 629)])
    offers[waiting.request_id] = (64, True)
    scheduler.add_request(waiting)
    scheduler.schedule()
    assert waiting.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    if not is_loading:
        scheduler.finished_recving_kv_req_ids.add(waiting.request_id)
        assert scheduler._handle_blocked_waiting_request(waiting)
    _fail_step(scheduler)
    if is_loading:
        offers.clear()
        _step(scheduler, finished_recving={waiting.request_id})
        # The other request can have computed the first 64 tokens again.
        num_scheduled = scheduler.schedule().num_scheduled_tokens
        assert num_scheduled[waiting.request_id] >= 128
        return
    assert not any(scheduler.kv_cache_manager.get_block_ids(waiting.request_id))
    reserved = scheduler._parked_reservations[waiting]
    assert reserved == scheduler._request_remaining_blocks(waiting)
    # Its load did not fail, so it can load again.
    scheduler.schedule()
    assert waiting.status == RequestStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_failed_step_keeps_paused_sessions(mode: str):
    """A session that waits for input keeps what earlier steps computed, even if
    the failed step was the one to cache its last block."""
    scheduler = _scheduler("fa", mode=mode)
    session = _request(range(28), max_tokens=9, stop_token_ids=[8])
    session.resumable = True
    scheduler.add_request(session)
    in_flight = []
    while session.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
        in_flight.append(scheduler.schedule())
        if len(in_flight) == 2:
            output = in_flight.pop(0)
            token = 8 if session.num_output_tokens == 4 else 7
            result = ModelRunnerOutput([session.request_id], [[token]])
            scheduler.update_from_output(output, result)
    num_computed = session.num_computed_tokens
    held = scheduler.kv_cache_manager.get_block_ids(session.request_id)[0]
    assert set(held) & set().union(*scheduler.new_block_ids)
    _fail_step(scheduler)
    assert session.num_computed_tokens == num_computed > 0


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_failed_step_keeps_blocks_that_are_being_sent(mode: str):
    """The connector still reads the blocks of a finished request."""
    scheduler = _connector_scheduler(mode=mode)
    scheduler.connector.request_finished_all_groups = lambda *_: (True, None)
    request = _request(range(65))
    scheduler.add_request(request)
    scheduler.schedule()
    _fail_step(scheduler, "fail")
    assert any(scheduler.kv_cache_manager.get_block_ids(request.request_id))
    _step(scheduler, finished_sending={request.request_id})
    assert not scheduler.requests


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("layout", ["fa2", "mamba"])
def test_failed_load_that_fails_the_step_leaves_no_key(layout: str, mode: str):
    """With several groups, block IDs do not tell which request a load failed for.
    Preempting that request must not cache its state again."""
    scheduler = _connector_scheduler(layout, lambda *_: (64, False), mode=mode)
    scheduler.add_request(_request(range(70)))
    with pytest.raises(RuntimeError):
        _step(scheduler, invalid_block_ids={1})
    _fail_step(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    assert all(block.block_hash is None for block in pool.blocks)
