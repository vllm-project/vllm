# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot matching, eviction and block ownership."""

import gc
import random
from collections.abc import Sequence
from functools import partial
from typing import Any
from unittest.mock import Mock

import pytest

from tests.v1.core.prefix_cache.snapshot_cache_utils import (
    check_cache,
    check_hit,
    multi_turn_prompts,
)
from tests.v1.core.utils import new_kv_cache_group, new_kv_cache_spec, new_mamba_layer
from tests.v1.kv_connector.unit import utils as pd_utils
from vllm.sampling_params import SamplingParams
from vllm.utils.collection_utils import chunk_list
from vllm.utils.hashing import sha256
from vllm.v1.core import single_type_kv_cache_manager as mgr
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.snapshot import Snapshot
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.skip_global_cleanup

BS = 16


@pytest.fixture(autouse=True)
def _hashes():
    init_none_hash(sha256)


def _group(manager_cls, block_size: int = BS, **params) -> KVCacheGroup:
    layer = manager_cls.layer_config(new_kv_cache_spec(block_size), **params)
    return new_kv_cache_group(["layer"], layer)


def _mamba(block_size: int = BS, num_speculative_blocks: int = 0) -> KVCacheGroup:
    layer = new_mamba_layer(True, num_speculative_blocks, block_size=block_size)
    return new_kv_cache_group(["layer"], layer)


def _swa(window: int, **params) -> KVCacheGroup:
    return _group(mgr.SlidingWindowManager, sliding_window=window, **params)


FA, SWA, MAMBA = _group(mgr.FullAttentionManager), _swa(40), _mamba()
SINK = _group(mgr.SinkFullAttentionManager, sink_len=BS)
DFLASH = _group(
    mgr.DFlashSlidingWindowManager, sliding_window=40, num_speculative_tokens=3
)

LAYOUTS = {
    "mamba": [FA, MAMBA],
    "fa+fa64+mamba": [FA, _group(mgr.FullAttentionManager, 64), MAMBA],
    "swa": [FA, SWA],
    "conv": [FA, SWA, _swa(4, same_step_hits=False)],
    "sparse-swa": [FA, SWA, _group(mgr.SparseSlidingWindowManager, sliding_window=4)],
    # Gemma 4. Every other window block ends between two snapshots.
    "swa+fa32": [SWA, _group(mgr.FullAttentionManager, 32)],
    "swa+mamba": [FA, SWA, MAMBA],
    "sink+swa": [SINK, SWA],
    "sink+mamba": [SINK, MAMBA],
    # Kimi-K3.1, scaled down. DCP shards only the last group.
    "kimi": [MAMBA, MAMBA, MAMBA, FA],
    # Hits can end inside a Mamba block.
    "mamba32": [FA, _mamba(32)],
    # MTP-style speculative decoding with two draft tokens.
    "mamba+mtp": [FA, _mamba(BS, 2)],
    "mamba32+mtp": [FA, _mamba(32, 2)],
    "swa+dflash": [FA, SWA, DFLASH],
    "mamba+dflash": [FA, MAMBA, DFLASH],
    # Snapshots can end inside an attention block.
    "tails": [_mamba(32), SWA, _group(mgr.FullAttentionManager, 64)],
}
# (layout, DCP size, --prefix-match-unit)
CASES = [
    *((layout, 1, None) for layout in LAYOUTS if layout != "tails"),
    *((layout, dcp, None) for layout in ("mamba", "kimi") for dcp in (2, 4)),
    *(("mamba", 1, 8), ("kimi", 1, 8), ("kimi", 2, 8)),
]


def _scheduler(
    layout: str | list[KVCacheGroup],
    num_blocks: int = 64,
    mode: str = "snapshot",
    *,
    dcp: int = 1,
    match_unit: int | None = None,
    lookahead: int = 0,
    retention_interval: int | None = 0,
    **kwargs,
) -> Scheduler:
    """A scheduler over the groups of `layout`, built as the engine core does."""
    config = pd_utils.create_vllm_config(**{"max_num_batched_tokens": 8192} | kwargs)
    if "kv_connector" not in kwargs:
        config.kv_transfer_config = None
    config.cache_config.prefix_caching_mode = mode
    config.cache_config.prefix_match_unit = match_unit
    config.parallel_config.decode_context_parallel_size = dcp
    config.num_hash_lookahead_tokens = lookahead
    if isinstance(layout, str):
        layout = LAYOUTS[layout]
    kv_config = KVCacheConfig(num_blocks, [], layout, retention_interval)
    sizes = resolve_kv_cache_block_sizes(kv_config, config)
    alignment = resolve_cache_hit_alignment_tokens(kv_config, config, *sizes)
    kv_config.cache_hit_alignment_tokens = alignment
    return pd_utils.create_scheduler(config, num_blocks, kv_config, *reversed(sizes))


def _cache(scheduler: Scheduler) -> Any:
    return scheduler.kv_cache_manager.snapshot_cache


_ids = iter(range(1 << 30))
REMOTE: Any = {"extra_args": {"kv_transfer_params": {"do_remote_prefill": True}}}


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


def _step(scheduler: Scheduler, abort: Request | None = None) -> None:
    """Simulate one step, sampling token 7 and accepting at most one draft."""
    output = scheduler.schedule()
    if abort is not None:
        scheduler.finish_requests(abort.request_id, RequestStatus.FINISHED_ABORTED)
        check_cache(_cache(scheduler))
    sampled = []
    for req_id in output.num_scheduled_tokens:
        request = scheduler.requests.get(req_id)
        done = request is not None and request.num_computed_tokens >= request.num_tokens
        drafts = output.scheduled_spec_decode_tokens.get(req_id, ())
        sampled.append([7] * min(2, 1 + len(drafts)) if done else [])
    result = ModelRunnerOutput(list(output.num_scheduled_tokens), sampled)
    scheduler.update_from_output(output, result)
    if scheduler.num_spec_tokens:
        ids = [request.request_id for request in scheduler.running]
        scheduler.update_draft_token_ids(DraftTokenIds(ids, [[7, 7]] * len(ids)))
    check_cache(_cache(scheduler), quiescent=not scheduler.requests)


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


def _turn(scheduler: Scheduler, tokens: Sequence[int], **params) -> Snapshot:
    """Run a request to completion; return its deepest snapshot."""
    request = _request(tokens, **params)
    _run(scheduler, request)
    return _cache(scheduler).nodes[request.block_hashes[(len(tokens) - 1) // BS - 1]]


def _hit(scheduler: Scheduler, tokens: Sequence[int]) -> int:
    manager = scheduler.kv_cache_manager
    request = _request(tokens, hash_size=manager.block_pool.hash_block_size)
    return manager.get_computed_blocks(request)[1]


def _take(pool: BlockPool, num_cached: int = 1) -> list:
    """Allocate every uncached free block and `num_cached` more, which evicts."""
    return pool.get_new_blocks(pool.free_block_queue.num_free_blocks + num_cached)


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


@pytest.mark.parametrize(
    "layout",
    [
        # Attention can resume after every block.
        [FA],
        # Not supported yet.
        [MAMBA],
        [FA, DFLASH],
        [FA, _group(mgr.RSWAManager, rswa_window=BS)],
        [FA, _group(mgr.ChunkedLocalAttentionManager, attention_chunk_size=64)],
    ],
)
def test_other_layouts_use_block_mode(layout):
    assert _cache(_scheduler(layout)) is None


@pytest.mark.parametrize(("layout", "dcp", "match_unit"), CASES)
def test_match_equals_block_mode_finder(layout, dcp, match_unit):
    """The hit and the shared prefix behind it equal those of block mode's finder on
    the same pool, unless a known fork is further on. With speculative decoding,
    every decode step rejects a draft."""
    rng = random.Random(0)
    spec = layout.endswith("+mtp")
    options = dict(max_num_batched_tokens=64, dcp=dcp, match_unit=match_unit)
    if spec:
        options |= dict(num_speculative_tokens=2, lookahead=1)
    num_blocks = 32 * len(LAYOUTS[layout])
    scheduler = _scheduler(layout, num_blocks, **options)
    pool, cache = scheduler.kv_cache_manager.block_pool, _cache(scheduler)
    block_mode = _scheduler(layout, num_blocks, "block", **options)
    finder = block_mode.kv_cache_manager.coordinator
    for manager in (finder, *finder.single_type_managers):
        manager.block_pool = pool
    request = partial(_request, hash_size=pool.hash_block_size, lookahead=int(spec))
    prompts = multi_turn_prompts(0, 40)
    for batch in chunk_list(prompts, 3):
        _run(scheduler, *(request(p, 9 if spec else 3) for p in batch))
        for probe in rng.sample(prompts, 8):
            hashes, limit = request([*probe, 1]).block_hashes, len(probe)
            expected = finder.find_longest_cache_hit(hashes, limit, limit + 1)[1:]
            _, hit, junction = cache.match(hashes, limit, limit + 1)
            if "swa" in layout:
                # Block mode can combine windows of two requests, or what eviction
                # left of them. The next snapshot then ends there.
                assert hit <= expected[0] and hit + junction >= sum(expected)
            else:
                # Block mode forgets a junction once its attention KV is gone.
                forks = (
                    end
                    for key, end in cache.forks.items()
                    if sum(expected) < end <= limit
                    and cache.layout.key(hashes, end) == key
                )
                last = max(forks, default=sum(expected))
                assert (hit, hit + junction) == (expected[0], last)


@pytest.mark.parametrize(("layout", "dcp", "match_unit"), CASES)
def test_cache_under_pressure(layout, dcp, match_unit):
    """Multi-turn sessions with forks, aborts and lost blocks. Every step checks the
    cache."""
    options = dict(max_num_batched_tokens=96, dcp=dcp, match_unit=match_unit)
    scheduler = _scheduler(layout, 32, **options)
    rng = random.Random(1)
    manager, cache = scheduler.kv_cache_manager, _cache(scheduler)
    pool = manager.block_pool
    prompts = multi_turn_prompts(1, 80)
    pending = prompts.copy()
    request = partial(_request, hash_size=pool.hash_block_size)
    while pending or scheduler.requests:
        while pending and rng.random() < 0.5:
            scheduler.add_request(request(pending.pop(0), rng.randrange(1, 24)))
        is_abort = scheduler.running and rng.random() < 0.08
        _step(scheduler, abort=rng.choice(scheduler.running) if is_abort else None)
        probe = request(rng.choice(prompts))
        check_hit(cache, probe.block_hashes, probe.num_tokens)
        # The nodes are many, so GC pauses must not grow with them.
        assert not any(map(gc.is_tracked, cache.nodes.values()))
        held = [b.block_id for b in pool.blocks if b.cache_ref_cnt]
        if held and rng.random() < 0.1:
            pool.evict_blocks(set(rng.choices(held, k=rng.randrange(1, 4))))
    assert scheduler.reset_prefix_cache()


@pytest.mark.parametrize("layout", ["swa", "mamba+mtp"])
def test_rejected_draft_is_never_reusable(layout: str):
    """Draft `[7, 13]`, sample `[7, 29]`, around every offset of a block end."""
    for prompt_len in range(28, 45, 2):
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


SYSTEM = [*range(64)]


def _hit_if_all_idle_go(scheduler: Scheduler, shared: list[int]) -> int:
    pool = scheduler.kv_cache_manager.block_pool
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    check_cache(_cache(scheduler))
    hit = _hit(scheduler, shared + [90] * 40)
    pool.free_blocks(taken)
    return hit


@pytest.mark.parametrize("evict", [False, True], ids=["resumed", "saved"])
@pytest.mark.parametrize("layout", ["mamba", "kimi", "swa", "conv", "swa+mamba"])
def test_a_shared_prefix_in_use_stays_reusable(layout: str, evict: bool):
    """A request keeps the attention KV of the prefix it shares. Others could not use
    that without the states there, which it resumed from or had to save again."""
    scheduler = _scheduler(layout, 128)
    for i in range(3):
        _run(scheduler, _request(SYSTEM + [50 + i] * 40))
    if evict:
        assert not _hit_if_all_idle_go(scheduler, SYSTEM)
    _start(scheduler, _request(SYSTEM + [60] * 90, 60), num_steps=20)
    assert _hit_if_all_idle_go(scheduler, SYSTEM) == 64
    _run(scheduler)
    assert not _hit_if_all_idle_go(scheduler, SYSTEM)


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


def test_a_fork_outlives_its_branches():
    """Each turn of a branch counts as a use of the fork, where new ones start."""
    scheduler = _scheduler("swa", num_blocks=256)
    context = list(range(97))
    fork = _turn(scheduler, context)
    turns = [context + [1000 * i] * 64 for i in range(1, 3)]
    for length in (0, 128):
        tips = [_turn(scheduler, turn + [7] * length) for turn in turns]
    labels = {fork: "fork", tips[0]: "a", tips[1]: "b"}
    assert _eviction_order(scheduler, labels) == ["a", "b", "fork"]


@pytest.mark.parametrize("layout", ["mamba32", "swa+fa32"])
def test_conversations_share_blocks_that_no_snapshot_ends_at(layout: str):
    """The shared prefix ends inside a block of the other group, so no snapshot is
    there. The conversations must still not hold a copy of its last block each."""
    scheduler = _scheduler(layout, num_blocks=128)
    for i in range(1, 4):
        _run(scheduler, _request([*range(3 * BS), *[1000 * i] * 40]))
    pool = scheduler.kv_cache_manager.block_pool
    held = [block.block_hash for block in pool.blocks if block.cache_ref_cnt]
    assert len(held) == len(set(held))


def _eviction_order(scheduler: Scheduler, labels: dict[Snapshot, str]) -> list[str]:
    """Node labels in the order pressure takes them."""
    pool = scheduler.kv_cache_manager.block_pool
    order = []
    _take(pool, 0)
    while _cache(scheduler).nodes:
        live = {n for n in labels if n.alive}
        pool.get_new_blocks(1)
        check_cache(_cache(scheduler))
        order += sorted(labels[n] for n in live if not n.alive)
    return order


@pytest.mark.parametrize(
    ("layout", "expected"),
    [("mamba", "c1 a1 b a2 a3 c2 c3"), ("swa", "b a1 a2 a3 c1 c2 c3")],
)
def test_turn_eviction_order(layout: str, expected: str):
    scheduler = _scheduler(layout, num_blocks=48)
    labels = {_turn(scheduler, list(range(5000, 5037))): "b"}
    for name, base in (("a", 0), ("c", 1000)):
        for turn, end in enumerate((37, 53, 69)):
            node = _turn(scheduler, list(range(base, base + end)))
            labels[node] = f"{name}{turn + 1}"
    assert _eviction_order(scheduler, labels) == expected.split()


@pytest.mark.parametrize(("layout", "first"), [("mamba", 1), ("mamba+dflash", 0)])
def test_decode_node_keeps_one_turn(layout: str, first: int):
    """The prefill node serves rollbacks, so the turn before the last goes first. With
    a drafter it stays: the last turn can lack the drafter's window."""
    scheduler = _scheduler(layout, num_blocks=48)
    turns = [_turn(scheduler, range(end), **REMOTE) for end in (37, 53, 69)]
    assert next(iter(_cache(scheduler).eviction)) is turns[first]


@pytest.mark.parametrize(
    ("length", "keep_answers", "num_questions", "expected"),
    [
        (65, True, 0, 80),
        (65, True, 8, 80),
        (321, False, 0, 0),
        (17, False, 0, 80),
        (65, None, 0, 0),
    ],
)
@pytest.mark.parametrize(("layout", "num_states"), [("mamba", 2), ("kimi", 4)])
def test_an_idle_chat_or_the_prompt_end_of_a_running_one_goes_first(
    layout, num_states, length, keep_answers, num_questions, expected
):
    """The state at the end of a running prompt only serves clients that drop the
    answer. If the last turns kept theirs, or the prompt is short, it goes before a
    chat that ended later. Short questions after a system prompt are no turns. Before
    the first turn (None), it stays."""
    scheduler = _scheduler(layout, 400)
    for i in range(0 if keep_answers is None else 4):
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
    prompt. As clients have kept the answers, the older states of both go before either
    newer one."""
    scheduler = _scheduler(layout, 400)
    old = _request([1] * 65, 40)
    _run(scheduler, old)
    _run(scheduler, _request([*old.all_token_ids, *range(40)]))
    pool = scheduler.kv_cache_manager.block_pool
    pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))
    chats = [_request([100 + i] * 65, 20 * (i + 1)) for i in range(2)]
    _run(scheduler, *chats)
    _take(pool, 2 * num_states)
    hits = [_hit(scheduler, [*chat.all_token_ids, *range(40)]) for chat in chats]
    assert hits == [80, 96]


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


def test_eviction_skips_snapshots_that_a_child_covers(monkeypatch):
    """Until the window of a prompt starts to move, each snapshot holds only what the
    next one needs, too. Looking at the blocks of all of them, for each allocation,
    took most of the step."""
    scheduler = _scheduler([FA, _swa(64 * BS)], 256, retention_interval=None)
    cache = _cache(scheduler)
    visits = Mock(wraps=cache._frees_idle_blocks)
    monkeypatch.setattr(cache, "_frees_idle_blocks", visits)
    _turn(scheduler, range(40 * BS))
    pool = scheduler.kv_cache_manager.block_pool
    _take(pool, 0)
    visits.reset_mock()
    pool.get_new_blocks(1)
    assert visits.call_count <= 2


def test_a_hit_can_end_inside_an_attention_block():
    options = dict(max_num_batched_tokens=3 * BS, retention_interval=None)
    scheduler = _scheduler("tails", match_unit=BS, **options)
    _run(scheduler, _request(range(9 * BS + 1)))
    assert [_hit(scheduler, range(n * BS + 1)) for n in (6, 9)] == [6 * BS, 9 * BS]


def test_attention_pool_takes_the_partial_block_of_an_older_turn():
    """A turn that ends inside an attention block has that block to itself, so it
    goes before a newer turn. The first turn ends with a complete block."""
    scheduler, kv_pool, _ = _split_pools("tails", gid=2, match_unit=BS)
    for n in range(4, 8):
        _turn(scheduler, range(n * BS + 1))
    _take(kv_pool, 2)
    left = {node.position for node in _cache(scheduler).nodes.values()}
    assert left == {4 * BS, 7 * BS}


@pytest.mark.parametrize("fails", [False, True])
def test_decode_node(fails: bool, monkeypatch):
    """A decode node takes over what a prefill node computed once it has arrived. It
    keeps the attention KV of a turn too short to save a state, so that the next one
    loads only the state and the new part, also if others used every free block."""
    scheduler = _scheduler("mamba", kv_connector="NixlConnector")
    cache, connector = _cache(scheduler), scheduler.connector
    offers: list[tuple[int, int]] = []

    def load(request, num_local):
        offers.append((num_local, request.num_prompt_tokens - 1 - num_local))
        return offers[-1][1], True

    monkeypatch.setattr(connector, "get_num_new_matched_tokens", load)
    monkeypatch.setattr(connector, "update_state_after_alloc", lambda *_: None)
    monkeypatch.setattr(connector, "build_connector_meta", lambda *_: None)
    request = _request(range(4 * BS + 5), max_tokens=3, **REMOTE)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not cache.nodes
    result = ModelRunnerOutput([], [])
    ids = {request.request_id}
    result.kv_connector_output = KVConnectorOutput(
        **{"failed_recving" if fails else "finished_recving": ids}
    )
    scheduler.update_from_output(output, result)
    if fails:
        assert not cache.nodes and _hit(scheduler, range(4 * BS + 5)) == 0
        return
    _run(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    pool.free_blocks(pool.get_new_blocks(pool.free_block_queue.num_free_blocks))
    turn = [*request.all_token_ids]
    scheduler.add_request(_request([*turn, *range(BS)], **REMOTE))
    scheduler.schedule()
    assert offers[-1][0] == 4 * BS
    check_cache(cache)


@pytest.mark.parametrize("layout", ["mamba", "swa", "kimi"])
@pytest.mark.parametrize("num_taken", range(26, 34))
def test_load_at_a_fork_takes_no_more_than_admitted(layout, num_taken, monkeypatch):
    """Others share the prefix that the loading request resumes from. Keeping the
    states there for them would take blocks that admission did not count."""
    scheduler = _scheduler(layout, num_blocks=40, kv_connector="NixlConnector")
    connector, shared = scheduler.connector, range(4 * BS)
    monkeypatch.setattr(scheduler, "_connector_finished", lambda _: (False, None))
    monkeypatch.setattr(connector, "update_state_after_alloc", lambda *_: None)
    monkeypatch.setattr(connector, "build_connector_meta", lambda *_: None)
    _run(scheduler, *(_request([*shared, *[100 + i] * 40]) for i in range(3)))

    def load(request, num_local):
        return request.num_prompt_tokens - 1 - num_local, True

    monkeypatch.setattr(connector, "get_num_new_matched_tokens", load)
    scheduler.kv_cache_manager.block_pool.get_new_blocks(num_taken)
    scheduler.add_request(_request([*shared, *[9] * 24], **REMOTE))
    scheduler.schedule()
    check_cache(_cache(scheduler))


@pytest.mark.parametrize("layout", ["mamba", "mamba32", "swa", "swa+fa32"])
def test_failed_synchronous_load_costs_others_nothing(layout: str, monkeypatch):
    """A chat keeps its hit if a request that parts from it loads the shared prefix
    and the load fails."""
    scheduler = _scheduler(
        layout, kv_connector="ExampleConnector", kv_load_failure_policy="recompute"
    )
    connector = scheduler.connector
    monkeypatch.setattr(scheduler, "_connector_finished", lambda _: (False, None))
    monkeypatch.setattr(connector, "update_state_after_alloc", lambda *_: None)
    monkeypatch.setattr(connector, "build_connector_meta", lambda *_: None)
    chat = range(8 * BS + 1)
    _turn(scheduler, chat)
    hit = _hit(scheduler, chat)
    assert hit

    def load(request, num_local):
        return 4 * BS - num_local, False

    monkeypatch.setattr(connector, "get_num_new_matched_tokens", load)
    request = _request([*range(4 * BS), 90], max_tokens=2)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.request_id in _cache(scheduler).pending_loads
    result = ModelRunnerOutput([request.request_id], [[7]])
    failed = {request.request_id}
    result.kv_connector_output = KVConnectorOutput(failed_sync_recving=failed)
    scheduler.update_from_output(output, result)
    check_cache(_cache(scheduler))
    assert not _cache(scheduler).pending_loads
    assert _hit(scheduler, chat) == hit


def test_an_offer_ends_when_its_block_gets_a_state_of_the_same_length():
    """A connector would store the new state under the prompt of the old one."""
    scheduler = _scheduler("mamba")
    pool = scheduler.kv_cache_manager.block_pool
    manager: Any = scheduler.kv_cache_manager.coordinator.single_type_managers[1]
    block = pool.get_new_blocks(1)[0]
    requests = [_request(range(start, start + BS)) for start in (0, 1000)]
    for request in requests:
        pool.evict_blocks({block.block_id})
        pool.cache_full_blocks(request, [block], 0, 1, BS, manager.kv_cache_group_id)
        manager._record_cached_boundary(request.request_id, block)
    offers = manager.take_pending_boundary_state_offloads()
    assert [offer[0] for offer in offers] == [requests[1].request_id]


@pytest.mark.parametrize("layout", ["swa", "swa+fa32"])
def test_a_snapshot_takes_no_window_block_that_nothing_holds(layout: str):
    """A request that was aborted while it loaded can leave such a block behind. If the
    load then fails, only the loaded blocks lose their keys."""
    scheduler = _scheduler(layout, retention_interval=None)
    cache, pool = _cache(scheduler), scheduler.kv_cache_manager.block_pool
    gid = next(iter(cache.layout.state_groups))
    request = _start(scheduler, _request(range(97), 20))
    tables = scheduler.kv_cache_manager.coordinator.get_blocks(request.request_id)
    index = 96 // BS - 2
    pool.evict_blocks({tables[gid][index].block_id})
    assert _hit(scheduler, range(97)) < 96
    stray = pool.get_new_blocks(1)[0]
    pool.cache_full_blocks(
        request, [*tables[gid][:index], stray], index, index + 1, BS, gid
    )
    cache.commit(request, 96, tables, {})
    assert _hit(scheduler, range(97)) < 96
    assert not stray.cache_ref_cnt


def test_lazy_stores_are_offered_every_idle_block():
    """Those that snapshots hold come after the free ones."""
    scheduler = _scheduler("mamba")
    _turn(scheduler, range(4 * BS + 1))
    manager = scheduler.kv_cache_manager
    offered = [info.block_hash for info in manager.iter_free_block_hashes(1000)]
    assert len(offered) == manager.block_pool.get_num_free_blocks()
    assert offered[0] is None and offered[-1] is not None


def test_load_can_end_where_the_last_hash_is_missing():
    """Some drafters need more than one token after a block for its hash."""
    cache = _cache(_scheduler("swa", lookahead=2))
    request = _request(range(4 * BS + 1), lookahead=2)
    assert len(request.block_hashes) == 3
    cache.acquire(request, 4 * BS, is_loading=True, is_sync=False)
    assert not cache.tips


def test_reset_clears_both_pools_or_neither():
    scheduler, kv_pool, _ = _split_pools()
    node = _turn(scheduler, [1] * (BS + 1))
    busy = kv_pool.get_new_blocks(1)
    assert not scheduler.reset_prefix_cache() and node.alive
    kv_pool.free_blocks(busy)
    assert scheduler.reset_prefix_cache()
    check_cache(_cache(scheduler), quiescent=True)
