# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot matching, recovery, eviction and block ownership."""

import gc
import random
from collections import Counter
from collections.abc import Iterator, Sequence
from functools import partial
from types import FunctionType, ModuleType

import pytest

from tests.v1.core.prefix_cache.snapshot_cache_utils import check_cache
from tests.v1.core.utils import (
    chunked_local_layer,
    create_scheduler,
    full_layer,
    new_kv_cache_group,
    new_kv_cache_spec,
    new_mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit import utils as pd_utils
from vllm.config import KVTransferConfig
from vllm.config.kv_transfer import KVRole
from vllm.distributed.aux_output_connector.connector import (
    InlineAuxOutputSchedulerConnector,
)
from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.sampling_params import SamplingParams
from vllm.utils.collection_utils import chunk_list
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.prefix_cache_eviction import SnapshotLRU
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    HiSparseHostManager,
    SinkFullAttentionManager,
    SparseSlidingWindowManager,
)
from vllm.v1.core.snapshot import Snapshot
from vllm.v1.core.snapshot_kv_cache_coordinator import SnapshotKVCacheCoordinator
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
)
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

BS = 16


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


def _fa_group(block_size: int = BS, name: str = "attn") -> KVCacheGroup:
    return new_kv_cache_group([name], full_layer(_spec(block_size)))


def _mamba_group(
    name: str = "mamba", block_size: int = BS, num_speculative_blocks: int = 0
) -> KVCacheGroup:
    return new_kv_cache_group(
        [name],
        new_mamba_layer(
            enable_prefix_caching=True,
            num_speculative_blocks=num_speculative_blocks,
            block_size=block_size,
        ),
    )


def _spec(block_size: int = BS):
    return new_kv_cache_spec(block_size=block_size, num_kv_heads=1, head_size=1)


def _manager_group(manager_cls, *, name=None, **params) -> KVCacheGroup:
    return new_kv_cache_group(
        [name or manager_cls.__name__], manager_cls.layer_config(_spec(), **params)
    )


def _swa_group(
    window: int = 40, block_size: int = BS, name: str = "swa", **kwargs
) -> KVCacheGroup:
    layer = sliding_window_layer(_spec(block_size), window, **kwargs)
    return new_kv_cache_group([name], layer)


def _chunked_group(chunk: int = 64) -> KVCacheGroup:
    return new_kv_cache_group(["chunked"], chunked_local_layer(_spec(), chunk))


def _dflash_group() -> KVCacheGroup:
    """A DFlash/DSpark drafter: a sliding window over context KV that
    allocations back only near the end of the request."""
    return _manager_group(
        DFlashSlidingWindowManager,
        name="drafter",
        sliding_window=40,
        num_speculative_tokens=3,
    )


def _kimi_groups() -> list[KVCacheGroup]:
    """Kimi-K3.1's layout, scaled down: three KDA (Mamba-like) groups and an
    MLA group of the same block size, the one group DCP shards."""
    return [*(_mamba_group(f"kda{i}") for i in range(3)), _fa_group(name="mla")]


# Layouts every snapshot scenario runs on.
LAYOUTS = {
    "fa": lambda: [_fa_group()],
    "fa2": lambda: [_fa_group(), _fa_group(name="attn2")],
    "mamba": lambda: [_fa_group(), _mamba_group()],
    "swa": lambda: [_fa_group(), _swa_group()],
    "chunked": lambda: [_fa_group(), _chunked_group()],
    "conv": lambda: [
        _fa_group(),
        _swa_group(40),
        _swa_group(4, name="conv", same_step_hits=False),
    ],
    "sparse-swa": lambda: [
        _fa_group(),
        _swa_group(40),
        _manager_group(
            SparseSlidingWindowManager, sliding_window=4, same_step_hits=False
        ),
    ],
    "fa+replay": lambda: [_fa_group(), _swa_group(bounded_replay=True)],
    "swa+mamba": lambda: [_fa_group(), _swa_group(), _mamba_group()],
    "kimi": _kimi_groups,
    # The hash block (16) is below the Mamba block: hits inside it.
    "mamba32": lambda: [_fa_group(), _mamba_group(block_size=32)],
    "dflash": lambda: [_fa_group(), _dflash_group()],
    "swa+dflash": lambda: [_fa_group(), _swa_group(), _dflash_group()],
    "mamba+dflash": lambda: [_fa_group(), _mamba_group(), _dflash_group()],
    "swa-replay": lambda: [
        _fa_group(),
        _fa_group(name="attn2"),
        _swa_group(bounded_replay=True),
    ],
}


def _scheduler(
    groups: list[KVCacheGroup],
    num_blocks: int,
    mode: str | None = "snapshot",
    max_num_batched_tokens: int = 8192,
    kv_transfer_config: KVTransferConfig | None = None,
    dcp: int = 1,
    prefix_match_unit: int | None = None,
    num_hash_lookahead_tokens: int = 0,
    mamba_shared_prefix_checkpoint: bool = False,
    retention_interval: int | None = 0,
    **kwargs,
) -> Scheduler:
    """A scheduler over `groups`, built as the engine core builds one."""

    class LayoutScheduler(Scheduler):
        def __init__(self, vllm_config, kv_cache_config, **options):
            cache = vllm_config.cache_config
            if mode is not None:
                cache.prefix_caching_mode = mode
            cache.prefix_match_unit = prefix_match_unit
            cache.enable_mamba_shared_prefix_checkpoint = mamba_shared_prefix_checkpoint
            vllm_config.parallel_config.decode_context_parallel_size = dcp
            vllm_config.num_hash_lookahead_tokens = num_hash_lookahead_tokens
            if kv_transfer_config is not None:
                vllm_config.kv_transfer_config = kv_transfer_config
            kv_cache_config.kv_cache_groups = groups
            block, hash_size = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )
            kv_cache_config.hash_block_size = hash_size
            kv_cache_config.cache_hit_alignment_tokens = (
                resolve_cache_hit_alignment_tokens(
                    kv_cache_config, vllm_config, block, hash_size
                )
            )
            options.update(block_size=block, hash_block_size=hash_size)
            super().__init__(vllm_config, kv_cache_config, **options)

    return create_scheduler(
        scheduler_cls=LayoutScheduler,
        enable_prefix_caching=True,
        prefix_cache_retention_interval=retention_interval,
        block_size=BS,
        num_blocks=num_blocks,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        **kwargs,
    )


def _hash_block_size(scheduler: Scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.hash_block_size


def _cache(scheduler: Scheduler) -> SnapshotCache:
    coordinator = scheduler.kv_cache_manager.coordinator
    assert isinstance(coordinator, SnapshotKVCacheCoordinator)
    return coordinator.snapshot_cache


_next_id = iter(range(1 << 30))


def _request(
    tokens: list[int],
    max_tokens: int = 1,
    priority: int = 0,
    hash_block_size: int = BS,
    num_hash_lookahead_tokens: int = 0,
    **params,
) -> Request:
    return Request(
        request_id=f"r{next(_next_id)}",
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(
            max_tokens=max_tokens, ignore_eos=True, **params
        ),
        pooling_params=None,
        priority=priority,
        block_hasher=get_request_block_hasher(
            hash_block_size, sha256, num_hash_lookahead_tokens
        ),
    )


def _step(
    scheduler: Scheduler,
    abort: Request | None = None,
    **kv_connector_output,
) -> SchedulerOutput:
    """Simulate one step, sampling token 7 and accepting at most one draft."""
    check = isinstance(
        scheduler.kv_cache_manager.coordinator, SnapshotKVCacheCoordinator
    )
    output = scheduler.schedule()
    if abort is not None:
        scheduler.finish_requests(abort.request_id, RequestStatus.FINISHED_ABORTED)
        if check:
            check_cache(_cache(scheduler))
    req_ids = list(output.num_scheduled_tokens)
    sampled = []
    for req_id in req_ids:
        request = scheduler.requests.get(req_id)
        done = request is not None and request.num_computed_tokens >= request.num_tokens
        drafts = output.scheduled_spec_decode_tokens.get(req_id, ())
        sampled.append([7] * min(2, 1 + len(drafts)) if done else [])
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            kv_connector_output=(
                KVConnectorOutput(**kv_connector_output)
                if kv_connector_output
                else None
            ),
        ),
    )
    if scheduler.num_spec_tokens:
        running = [r.request_id for r in scheduler.running]
        draft_ids = [[7] * scheduler.num_spec_tokens for _ in running]
        scheduler.update_draft_token_ids(DraftTokenIds(running, draft_ids))
    if check:
        check_cache(_cache(scheduler))
    return output


def _run(scheduler: Scheduler, *requests: Request) -> None:
    """Add any new requests and run until the scheduler is idle."""
    for request in requests:
        scheduler.add_request(request)
    for _ in range(1000):
        if not scheduler.requests:
            break
        _step(scheduler)
    assert not scheduler.requests
    if isinstance(scheduler.kv_cache_manager.coordinator, SnapshotKVCacheCoordinator):
        check_cache(_cache(scheduler), quiescent=True)


def _hit(scheduler: Scheduler, tokens: list[int]) -> int:
    request = _request(tokens, hash_block_size=_hash_block_size(scheduler))
    _, num_hit, _ = scheduler.kv_cache_manager.get_computed_blocks(request)
    return num_hit


@pytest.mark.parametrize("layout", ["conv", "sparse-swa"])
def test_conv_hit_waits_for_writer(layout: str):
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=128)
    first, repeat = _request(list(range(53))), _request(list(range(53)))
    scheduler.add_request(first)
    scheduler.add_request(repeat)
    assert _step(scheduler).num_scheduled_tokens == {first.request_id: 53}
    assert _step(scheduler).num_scheduled_tokens == {repeat.request_id: 5}


@pytest.mark.parametrize("preempt", [False, True])
@pytest.mark.parametrize("layout", ["swa", "conv", "sparse-swa", "swa+mamba", "mamba"])
def test_answers_are_kept_as_in_block_mode(layout: str, preempt: bool):
    hits = []
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(LAYOUTS[layout](), num_blocks=400, mode=mode)
        request = _request(list(range(40)), max_tokens=60)
        scheduler.add_request(request)
        for _ in range(59):
            _step(scheduler)
        if preempt:
            scheduler.running.remove(request)
            scheduler._preempt_request(request, 0.0)
        else:
            _run(scheduler)
        hits.append(_hit(scheduler, list(request.all_token_ids)))
    assert hits[0] == hits[1] == (96 if layout == "mamba" else 32)


def test_unused_answers_do_not_evict_prompts():
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=56)
    idle = list(range(65))
    _run(scheduler, _request(idle))
    for i in range(1, 5):
        prompt = list(range(1000 * i, 1000 * i + 33))
        _run(scheduler, _request(prompt, max_tokens=100))
    assert _hit(scheduler, idle) == 64


def test_a_window_stays_whole_when_a_snapshot_comes_between():
    """A request goes on from a snapshot that lost its window, so the next one holds
    the whole window. Another request then restores the lost snapshot and takes over
    part of that window. It must give it back when it goes."""
    scheduler = _scheduler(
        LAYOUTS["chunked"](),
        num_blocks=64,
        retention_interval=None,
        max_num_batched_tokens=BS,
    )
    cache = _cache(scheduler)
    prompt = list(range(3 * BS + 1))
    request = _request(prompt)
    scheduler.add_request(request)
    _step(scheduler)
    _step(scheduler)
    lost = cache.tips[request.request_id]
    assert lost.position == 2 * BS
    cache._drop(lost)
    _run(scheduler)
    assert _resumable(cache) == [BS, 3 * BS]

    _run(scheduler, _request([*prompt[: 2 * BS], 900]))
    (between,) = (n for n in cache.nodes.values() if n.position == 2 * BS)
    cache._drop(between)
    check_cache(cache, quiescent=True)
    assert _hit(scheduler, prompt) == 3 * BS


@pytest.mark.parametrize("in_use", [True, False])
def test_a_state_that_comes_back_holds_the_attention_in_use(in_use: bool):
    """A prefix lost its state, and the next request recomputes it with its own
    copies of the attention blocks. The prefix must hold the blocks that running
    requests use, the old or the new ones: eviction takes idle blocks, and
    everything below them."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64)
    cache = _cache(scheduler)
    prefix = list(range(4 * BS))
    prefix_end = _turn(scheduler, [*prefix, 1])
    for start in (100, 200):
        request = _request([*prefix, *range(start, start + 20)], max_tokens=40)
        scheduler.add_request(request)
    for _ in range(3 if in_use else 45):
        _step(scheduler)
    old = list(prefix_end.blocks[0])
    assert all(bool(block.ref_cnt) == in_use for block in old)
    scheduler.kv_cache_manager.evict_blocks({prefix_end.blocks[1][0].block_id})
    assert prefix_end.alive and not prefix_end.resumable

    scheduler.add_request(_request([*prefix, 2], max_tokens=20))
    for _ in range(3):
        _step(scheduler)
    assert prefix_end.resumable
    assert (prefix_end.blocks[0] == old) == in_use
    assert all(block.ref_cnt for block in prefix_end.blocks[0])
    check_cache(cache)


def _pop_uncached(scheduler: Scheduler) -> list:
    """Hand out every uncached free block, so the next pop needs a victim."""
    pool = scheduler.kv_cache_manager.block_pool
    return pool.get_new_blocks(pool.free_block_queue.num_free_blocks)


def test_state_being_copied_keeps_its_key():
    """A connector reads the key of a state when its copy completes, even if
    the snapshot lost that state meanwhile."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64)
    manager, cache = scheduler.kv_cache_manager, _cache(scheduler)
    request = _request(list(range(32)), max_tokens=2)
    scheduler.add_request(request)
    for _ in range(2):
        _step(scheduler)
    node = next(n for n in cache.nodes.values() if n.position == 32)
    (state,) = node.blocks[1]
    manager.touch_block_ids([state.block_id])
    cache._drop(node)
    _run(scheduler)
    assert manager.get_block_hash_info(state.block_id).block_hash is not None
    manager.free_block_ids([state.block_id])


@pytest.mark.parametrize("layout", ["fa", "mamba", "swa", "conv", "swa+mamba"])
def test_lazy_store_sees_blocks_before_they_are_reused(layout: str):
    """A store copies the blocks offered first. Allocating as many blocks must
    not hand out any other block with a key."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=600)
    for start in range(0, 20000, 1000):
        for end in (97, 161):
            _run(scheduler, _request(list(range(start, start + end))))
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    held = _pop_uncached(scheduler)
    for num in (3, 5, 8, 13):
        offered = {i.block_id for i in manager.iter_free_block_hashes(2 * num)}
        keyed = {
            b.block_id
            for b in pool.blocks
            if manager.get_block_hash_info(b.block_id).block_hash is not None
        }
        taken = pool.get_new_blocks(num)
        assert keyed & {b.block_id for b in taken} <= offered
        held += taken


def test_eviction_leaves_surplus_blocks_for_a_lazy_store():
    """One eviction frees a whole conversation. The blocks not reused yet keep
    their keys, so a lazy store can still copy them."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64)
    _run(scheduler, _request(list(range(161))))
    held = _pop_uncached(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    pool.keep_evicted_keys = True
    held += pool.get_new_blocks(1)
    assert not _cache(scheduler).nodes
    offered = scheduler.kv_cache_manager.iter_free_block_hashes(64)
    # Ten attention blocks and one state, less the block handed out.
    assert sum(info.block_hash is not None for info in offered) == 10
    pool.free_blocks(held)


def _reaches_itself(obj: object) -> bool:
    """Whether `obj` is on a reference cycle (not through types, modules or
    functions)."""
    seen: set[int] = set()
    stack = gc.get_referents(obj)
    while stack:
        o = stack.pop()
        if o is obj:
            return True
        if id(o) in seen or isinstance(o, (type, ModuleType, FunctionType)):
            continue
        seen.add(id(o))
        stack.extend(gc.get_referents(o))
    return False


@pytest.mark.parametrize("layout", LAYOUTS)
def test_nodes_are_hidden_from_the_gc_and_form_no_cycle(layout: str):
    """Collections must not visit the many nodes and their block lists. As the GC
    does not see them, a cycle through one would leak: after multi-turn sessions
    under eviction, no node reaches itself."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=48)
    prompts = _sessions(random.Random(0), 20)
    for batch in chunk_list(prompts, 2):
        _run(scheduler, *(_request(p, max_tokens=5) for p in batch))
    nodes = _cache(scheduler).nodes.values()
    assert nodes
    assert not any(map(gc.is_tracked, nodes))
    assert not any(gc.is_tracked(g) for node in nodes for g in node.blocks if g)
    assert not any(_reaches_itself(node) for node in nodes)


@pytest.mark.parametrize(
    ("layout", "mode", "num_blocks"), [("fa", "block", 20), ("fa2", "snapshot", 39)]
)
def test_request_ending_inside_the_tree_refreshes_its_prefix(
    layout: str, mode: str, num_blocks: int
):
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=num_blocks, mode=mode)
    a = list(range(64))
    b = list(range(5000, 5064))
    _run(scheduler, _request(a + list(range(1000, 1033))))
    _run(scheduler, _request(b + [1]))
    _run(scheduler, _request(a + [2]))
    _run(scheduler, _request(list(range(9000, 9177))))
    assert (_hit(scheduler, a + [3]), _hit(scheduler, b + [3])) == (64, 48)


def _split_pools(
    layout: str = "mamba",
    gid: int | None = None,
    num_own_blocks: int = 64,
    num_blocks: int = 64,
    **kwargs,
) -> tuple[Scheduler, BlockPool, BlockPool]:
    """A scheduler whose group `gid`, by default all attention groups, has a pool
    of its own. Return that pool and the one of the others, which admission
    counts."""
    make_groups, options = SPLIT_LAYOUTS[layout]
    scheduler = _scheduler(make_groups(), num_blocks, **options, **kwargs)
    coordinator = scheduler.kv_cache_manager.coordinator
    assert isinstance(coordinator, SnapshotKVCacheCoordinator)
    pool = coordinator.block_pool
    own_pool = BlockPool(num_own_blocks, True, pool.hash_block_size)
    for g in coordinator.layout.kv_group_ids if gid is None else (gid,):
        manager = coordinator.single_type_managers[g]
        manager.block_pool = own_pool
        manager._null_block = own_pool.null_block
    coordinator.connect_pools()
    return scheduler, own_pool, pool


SPLIT_LAYOUTS: dict[str, tuple] = {
    **{name: (make_groups, {}) for name, make_groups in LAYOUTS.items()},
    # A snapshot can end inside an attention block.
    "tails": (
        lambda: [_mamba_group(block_size=2 * BS), _swa_group(), _fa_group(4 * BS)],
        {"prefix_match_unit": BS},
    ),
}


def _resumable(cache: SnapshotCache) -> list[int]:
    return sorted(node.position for node in cache.nodes.values() if node.resumable)


def test_pressure_on_one_pool_keeps_snapshots_that_cannot_help():
    """Only the last snapshot of a conversation can free attention KV. The states
    before it are in the other pool."""
    scheduler, kv_pool, state_pool = _split_pools()
    cache = _cache(scheduler)
    for turn in range(1, 6):
        _run(scheduler, _request(list(range(turn * BS + 1))))
    turns = [BS * i for i in range(1, 6)]
    assert _resumable(cache) == turns
    for pool, left in ((kv_pool, turns[:-1]), (state_pool, turns[1:-1])):
        taken = pool.get_new_blocks(pool.free_block_queue.num_free_blocks + 1)
        assert _resumable(cache) == left
        pool.free_blocks(taken)
        check_cache(cache, quiescent=True)


def test_pressure_on_one_pool_keeps_snapshots_that_share_their_window_there():
    """Each has a convolution state of its own, but in the other pool."""
    scheduler, _, pool = _split_pools("conv", gid=2, retention_interval=None)
    cache = _cache(scheduler)
    _run(scheduler, _request(list(range(6 * BS + 1))))
    before = _resumable(cache)
    assert before == [BS * i for i in range(1, 7)]
    taken = pool.get_new_blocks(pool.free_block_queue.num_free_blocks + 1)
    assert _resumable(cache) == before[:-1]
    pool.free_blocks(taken)
    check_cache(cache, quiescent=True)


def test_attention_pool_keeps_a_turn_that_a_connector_reads():
    """The turn after it can go, but it frees nothing itself."""
    scheduler, kv_pool, _ = _split_pools()
    read, last = (_turn(scheduler, list(range(n * BS + 1))) for n in (1, 2))
    other = _turn(scheduler, [1000] * (2 * BS + 1))
    readers = list(read.blocks[0])
    kv_pool.touch(readers)
    taken = kv_pool.get_new_blocks(kv_pool.free_block_queue.num_free_blocks + 3)
    assert (read.alive, last.alive, other.alive) == (True, False, False)
    kv_pool.free_blocks([*readers, *taken])
    check_cache(_cache(scheduler), quiescent=True)


def test_attention_pool_does_not_rescan_a_conversation():
    """A turn frees attention KV only once all that continue it are gone, here
    two for the first one."""
    n = 32
    scheduler, kv_pool, _ = _split_pools()
    cache = _cache(scheduler)
    policy = cache.eviction = _CountingLRU()
    for turn in range(1, n + 1):
        _run(scheduler, _request(list(range(turn * BS + 1))))
        if turn == 2:
            _run(scheduler, _request([*range(BS), *range(1000, 1001 + BS)]))
    policy.visits = 0
    # All but the block of the first turn.
    kv_pool.free_blocks(kv_pool.get_new_blocks(kv_pool.get_num_free_blocks() - 1))
    assert _resumable(cache) == [BS]
    assert policy.visits <= 3 * n
    check_cache(cache, quiescent=True)


@pytest.mark.parametrize("num_blocks", [1, 2])
def test_attention_pool_takes_the_partial_block_of_an_older_turn(num_blocks: int):
    """A turn that ends inside an attention block has that block to itself, so it
    goes before a newer turn. The turn before it ends with a complete block."""
    scheduler, kv_pool, pool = _split_pools("tails")
    turns = [_turn(scheduler, list(range(n * BS + 1))) for n in (4, 5, 7)]
    states = [b for gid in (0, 1) for b in turns[1].blocks[gid]]
    pool.touch(states)
    free = kv_pool.free_block_queue.num_free_blocks
    kv_pool.free_blocks(kv_pool.get_new_blocks(free + num_blocks))
    assert _resumable(_cache(scheduler)) == [4 * BS, 7 * BS][: 3 - num_blocks]
    pool.free_blocks(states)
    check_cache(_cache(scheduler), quiescent=True)


def test_snapshots_that_share_a_partial_block_go_together():
    """The snapshots of each conversation end inside one attention block, so none
    frees it alone. All of the oldest conversation go, and no other."""
    scheduler, kv_pool, _ = _split_pools(
        "tails", None, 256, 256, max_num_batched_tokens=BS
    )
    cache = _cache(scheduler)
    prompts = [[1000 * i] * (4 * BS) for i in (1, 2, 3)]
    # The first conversation is used again, so the second is the oldest.
    for prompt in (*prompts, prompts[0]):
        _run(scheduler, _request(prompt))
    owners = {
        node: i
        for i, prompt in enumerate(prompts)
        for key in _request(prompt).block_hashes
        if (node := cache.nodes.get(key)) is not None
    }
    kv_pool.free_blocks(
        kv_pool.get_new_blocks(kv_pool.free_block_queue.num_free_blocks + 1)
    )
    left = {owners[node] for node in owners if node.alive and node.resumable}
    gone = {owners[node] for node in owners if not (node.alive and node.resumable)}
    assert (left, gone) == ({0, 2}, {1})
    check_cache(cache, quiescent=True)


def test_attention_pool_evicts_no_more_than_needed():
    """The last snapshot shares one block with an older one and has another to
    itself, which is enough."""
    scheduler, kv_pool, _ = _split_pools(
        "tails", None, 256, 256, max_num_batched_tokens=3 * BS, retention_interval=None
    )
    _turn(scheduler, list(range(9 * BS + 1)))
    cache = _cache(scheduler)
    before = _resumable(cache)
    kv_pool.free_blocks(
        kv_pool.get_new_blocks(kv_pool.free_block_queue.num_free_blocks + 1)
    )
    assert _resumable(cache) == before[:-1]
    check_cache(cache, quiescent=True)


def test_attention_pool_in_use_costs_one_conversation():
    """A reader of each conversation pins one of the snapshots that share its last
    block. Freeing one block may cost one conversation, not all of them."""
    scheduler, kv_pool, _ = _split_pools(
        "tails", None, 256, 256, max_num_batched_tokens=BS
    )
    cache = _cache(scheduler)
    prompts = [[1000 * i] * (3 * BS + 1) for i in range(1, 5)]
    for prompt in prompts:
        _run(scheduler, _request(prompt))
    for prompt in prompts:
        scheduler.add_request(_request([*prompt, 5], max_tokens=100))
    for _ in range(6):
        _step(scheduler)

    before = len(_resumable(cache))
    kv_pool.free_blocks(
        kv_pool.get_new_blocks(kv_pool.free_block_queue.num_free_blocks + 1)
    )
    # Each conversation has two snapshots.
    assert len(_resumable(cache)) == before - 2
    check_cache(cache)


def test_copy_in_another_pool_takes_over_all_partial_keys():
    scheduler, kv_pool, _ = _split_pools("tails", max_num_batched_tokens=BS)
    _run(scheduler, _request(list(range(3 * BS + 1))))
    cache = _cache(scheduler)
    (block,) = {id(b): b for n in cache.nodes.values() for b in n.blocks[2]}.values()
    keys = set(kv_pool.block_keys(block))
    assert len(keys) == len(cache.nodes) > 1
    kv_pool.touch([block])
    (copy,) = kv_pool.get_new_blocks(1)
    kv_pool.move_block_hashes(block, copy)
    assert set(kv_pool.block_keys(copy)) == keys
    kv_pool.free_blocks([block, copy])
    check_cache(cache, quiescent=True)


def test_lazy_offload_sees_only_blocks_of_its_pool():
    scheduler, *pools = _split_pools()
    victim, _ = (_turn(scheduler, [i] * (4 * BS + 1)) for i in range(2))
    for pool, blocks in zip(pools, map(list, victim.blocks)):
        # They were idle first. Now only the eviction order offers them first.
        pool.touch(blocks)
        pool.free_blocks(blocks)
        held = pool.get_new_blocks(pool.free_block_queue.num_free_blocks)
        # A conversation is reused from its end.
        assert list(pool.iter_idle_blocks(len(blocks))) == blocks[::-1]
        idle = {id(block) for block in pool.iter_cached_idle_blocks()}
        assert {id(b) for b in pool.iter_idle_blocks(len(pool.blocks))} == idle
        pool.free_blocks(held)


def test_window_pool_learns_that_a_step_starts():
    scheduler, window_pool, _ = _split_pools("swa", gid=1)
    scheduler.add_request(_request(list(range(4 * BS + 1)), max_tokens=3))
    _step(scheduler)
    cached = [b for b in window_pool.blocks if b.block_hash is not None]
    assert cached and all(map(window_pool.is_block_unmaterialized, cached))
    _step(scheduler)
    assert not any(map(window_pool.is_block_unmaterialized, cached))


@pytest.mark.parametrize("num_cached", [0, 100, 511])
def test_miss_reads_few_blocks(num_cached: int, monkeypatch: pytest.MonkeyPatch):
    """A waiting request repeats its lookup every step. A miss must not read every
    cached block."""
    n = 512
    scheduler = _scheduler([_fa_group(), _swa_group(4 * BS)], num_blocks=2 * n + 1)
    cache = _cache(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    session, fa, swa = _commit_windows(scheduler, (n,))
    # The attention stays cached, but nothing can resume from it.
    pool.evict_blocks({b.block_id for b in swa})

    reads = []
    get_cached_block = pool.get_cached_block_for_group

    def get_block(*args):
        reads.append(args)
        return get_cached_block(*args)

    monkeypatch.setattr(pool, "get_cached_block_for_group", get_block)
    prompt = [*range(num_cached * BS), *([-1] * ((n - num_cached) * BS))]
    request = _request(prompt)
    _, node, length, extra = cache.match(request.block_hashes, n * BS - 1, n * BS)
    assert (node, length, extra) == (None, 0, num_cached * BS)
    assert len(reads) <= 2 * n.bit_length()

    monkeypatch.undo()
    cache.finish_request(session)
    pool.free_blocks([*fa, *swa])


@pytest.mark.parametrize("layout", ["mamba", "swa", "kimi", "mamba32"])
def test_split_pools_match_one_pool(layout: str):
    """Without pressure, the split changes no hit. Under pressure on either
    pool, every block stays with its own pool."""
    prompts = _trace_prompts(random.Random(0), 30)
    one = _scheduler(LAYOUTS[layout](), num_blocks=4000)
    split, _, _ = _split_pools(layout, None, 4000, 4000)
    hash_size = _hash_block_size(one)
    for prompt in prompts:
        assert _hit(split, prompt) == _hit(one, prompt)
        for scheduler in (one, split):
            _run(scheduler, _request(prompt, 3, hash_block_size=hash_size))

    for sizes in ((40, 400), (400, 40)):
        scheduler, *pools = _split_pools(
            layout, None, *sizes, max_num_batched_tokens=64
        )
        for prompt in prompts:
            _run(scheduler, _request(prompt, 3, hash_block_size=hash_size))
            # Admission counts one pool here. Pressure comes from outside.
            for pool in pools:
                pool.free_blocks(pool.get_new_blocks(pool.num_gpu_blocks // 2))
            check_cache(_cache(scheduler), quiescent=True)


def test_lost_block_does_not_affect_the_same_id_in_another_pool():
    scheduler, kv_pool, state_pool = _split_pools()
    offset = kv_pool.get_new_blocks(1)
    turns = [_turn(scheduler, [i] * (BS + 1)) for i in range(1, 6)]
    kv_pool.free_blocks(offset)
    # One conversation's state has the block ID of an older one's attention KV.
    kv_owner = {node.blocks[0][0].block_id: node for node in turns}
    lost, other = next(
        (node, kv_owner[node.blocks[1][0].block_id])
        for node in turns
        if kv_owner.get(node.blocks[1][0].block_id, node) is not node
    )
    assert turns.index(other) < turns.index(lost)
    state_pool.evict_blocks([lost.blocks[1][0].block_id])
    assert not lost.alive
    assert other.alive and other.resumable
    check_cache(_cache(scheduler), quiescent=True)


@pytest.mark.parametrize("lost", [[0], [0, 2]])
def test_no_hit_after_losing_a_full_block_and_a_partial_tail(lost: list[int]):
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64, prefix_match_unit=8)
    manager = scheduler.kv_cache_manager
    prompt = list(range(44))
    request = _request(prompt, max_tokens=30, hash_block_size=8)
    scheduler.add_request(request)
    while not request.num_output_tokens:
        _step(scheduler)
    pool = manager.block_pool
    # The snapshot at 40 takes over the attention of the one at 32.
    state = pool.get_cached_block_for_group(request.block_hashes[3], 1)
    assert state is not None
    pool.evict_blocks([state.block_id])
    attention = manager.get_blocks(request.request_id).blocks[0]
    pool.evict_blocks({attention[i].block_id for i in lost})
    _run(scheduler)
    assert _hit(scheduler, prompt + [1] * 8) == 0
    check_cache(_cache(scheduler), quiescent=True)


@pytest.mark.parametrize(
    ("groups", "options"),
    [
        (_kimi_groups, {"dcp": 4}),
        (lambda: [_fa_group(64), _mamba_group()], {"prefix_match_unit": 8}),
    ],
    ids=["dcp", "match-unit"],
)
def test_checkpoint_at_an_evicted_partial_position(groups, options):
    """Publishing its partial key must not drop the snapshot it is for."""
    scheduler = _scheduler(groups(), num_blocks=64, **options)
    pool = scheduler.kv_cache_manager.block_pool
    request = partial(_request, hash_block_size=pool.hash_block_size)
    running = request(list(range(128)), max_tokens=60)
    scheduler.add_request(running)
    for _ in range(3):
        _step(scheduler)
    # Under pressure, the snapshot at 112 keeps only the KV that 128 needs.
    pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))
    shorter = request(list(range(107)))
    scheduler.add_request(shorter)
    while shorter.request_id in scheduler.requests:
        _step(scheduler)
    # Its last KV block grows from an earlier key to one at 112.
    _run(scheduler, request(list(range(112)), max_tokens=2))
    assert _hit(scheduler, list(range(113))) == 112


def test_a_state_that_conversations_share_outlives_their_turns():
    """The first conversation is cached before the shared state exists. It moves
    below that state, which is then not a superseded turn of the second one."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64)
    system = list(range(32))
    _run(scheduler, _request(system + [50] * 32))
    turn = list(system)
    for i, length in enumerate((9, 40, 40)):
        turn += [60 + i] * length
        _run(scheduler, _request(turn))
    pool = scheduler.kv_cache_manager.block_pool
    held = pool.get_new_blocks(pool.free_block_queue.num_free_blocks + 1)
    assert _hit(scheduler, system + [90] * 40) == 32
    pool.free_blocks(held)


def test_conversations_share_attention_that_no_snapshot_ends_at():
    """The shared prefix ends inside a Mamba block, so there is no state to resume
    from. The conversations must still not hold a copy of its attention each."""
    scheduler = _scheduler(LAYOUTS["mamba32"](), num_blocks=128)
    for i in range(1, 4):
        _run(scheduler, _request([*range(3 * BS), *[1000 * i] * 40]))
    pool = scheduler.kv_cache_manager.block_pool
    held = [block.block_hash for block in pool.blocks if block.cache_ref_cnt]
    assert len(held) == len(set(held))


def test_a_shared_prefix_keeps_the_copy_in_use():
    """A request that recomputed a shared prefix uses its own copy. The older one
    must become free, not stay for the only other conversation that held it."""
    scheduler = _scheduler(LAYOUTS["mamba32"](), num_blocks=128)
    _run(scheduler, _request([*range(3 * BS), *[1000] * 40]))
    request = _request([*range(3 * BS), *[2000] * 40], max_tokens=8)
    scheduler.add_request(request)
    _step(scheduler)
    _step(scheduler)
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
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=256)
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


def test_attention_without_its_window_is_not_kept():
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=64)
    request = _request(list(range(65)), max_tokens=8)
    scheduler.add_request(request)
    while not request.num_output_tokens:
        _step(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    window = pool.get_cached_block_for_group(request.block_hashes[3], 1)
    assert window is not None
    pool.evict_blocks([window.block_id])
    _run(scheduler)
    # No request can resume there.
    assert all(node.resumable for node in _cache(scheduler).nodes.values())


def test_losses_in_two_groups_do_not_depend_on_the_order_of_snapshots():
    """The second request adds a snapshot above an older one."""
    scheduler = _scheduler(LAYOUTS["kimi"](), num_blocks=128)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    prompt = list(range(48))
    hashes = _request(prompt).block_hashes

    def cached(position: int, gid: int) -> int:
        block = pool.get_cached_block_for_group(hashes[position // BS - 1], gid)
        assert block is not None
        return block.block_id

    first, second = (_request(prompt, max_tokens=40) for _ in range(2))
    for request in (first, second):
        scheduler.add_request(request)
        while not request.num_output_tokens:
            _step(scheduler)
        if request is first:
            for position in (32, 48):
                pool.evict_blocks([cached(position, 0)])
    lost = {cached(32, 0), cached(32, 3)}
    pool.evict_blocks(lost)
    check_cache(_cache(scheduler))
    hit, _, _ = manager.get_computed_blocks(_request(prompt + [1]))
    assert lost.isdisjoint(b.block_id for group in hit.blocks for b in group)
    _run(scheduler)
    check_cache(_cache(scheduler), quiescent=True)


def test_a_partial_attention_block_grows_while_a_snapshot_holds_it():
    """An attention block of 64 tokens keeps the keys of states every 16."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64, dcp=4)
    prompt = list(range(96))
    request = _request(prompt, max_tokens=3)
    scheduler.add_request(request)
    _step(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    state = pool.get_cached_block_for_group(request.block_hashes[4], 1)
    assert request.num_computed_tokens == 80 and state is not None
    pool.evict_blocks([state.block_id])
    _run(scheduler)
    assert _hit(scheduler, prompt + [1, 2]) == 96


def test_reset_clears_both_pools_or_neither():
    scheduler, kv_pool, _ = _split_pools()
    node = _turn(scheduler, [1] * (BS + 1))
    manager = scheduler.kv_cache_manager
    busy = kv_pool.get_new_blocks(1)
    assert not manager.reset_prefix_cache()
    assert node.alive
    check_cache(_cache(scheduler))
    kv_pool.free_blocks(busy)
    assert manager.reset_prefix_cache()
    check_cache(_cache(scheduler), quiescent=True)


def _eviction_order(scheduler: Scheduler, labels: dict[Snapshot, str]) -> list[str]:
    """Node labels in the order pressure takes what a request resumes from."""
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)

    def resumable(node: Snapshot) -> bool:
        return node.alive and node.resumable

    order = []
    held = _pop_uncached(scheduler)
    while cache.nodes:
        live = {n for n in labels if resumable(n)}
        held += pool.get_new_blocks(1)
        check_cache(cache)
        order += sorted(labels[n] for n in live if not resumable(n))
    pool.free_blocks(held)
    return order


def _turn(scheduler: Scheduler, tokens: list[int]) -> Snapshot:
    """Run a request to completion; return its deepest snapshot."""
    request = _request(tokens)
    _run(scheduler, request)
    full_blocks = (len(tokens) - 1) // BS
    return _cache(scheduler).nodes[request.block_hashes[full_blocks - 1]]


def test_eviction_skips_active_blocks_and_stops_at_budget():
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=48)
    roots = [_turn(scheduler, [i] * 17) for i in range(4)]
    cache = _cache(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    # The oldest snapshot cannot free anything until its reader is done.
    readers = [block for group in roots[0].blocks for block in group]
    pool.touch(readers)
    assert pool.make_room is not None
    pool.make_room(pool, pool.free_block_queue.num_free_blocks + 3)
    assert list(cache.nodes.values()) == [roots[0], roots[3]]
    pool.free_blocks(readers)
    check_cache(cache, quiescent=True)


class _CountingLRU(SnapshotLRU):
    visits = 0

    def __iter__(self) -> Iterator[Snapshot]:
        for node in super().__iter__():
            self.visits += 1
            yield node


def _commit_windows(
    scheduler: Scheduler, ends: Sequence[int]
) -> tuple[Request, list[KVCacheBlock], list[KVCacheBlock]]:
    """Commit snapshots that end after each block count in `ends`. Return the
    active request and its blocks."""
    pool = scheduler.kv_cache_manager.block_pool
    n = ends[-1]
    req = _request(list(range(n * BS)))
    fa, swa = pool.get_new_blocks(n), pool.get_new_blocks(n)
    for gid, blocks in enumerate((fa, swa)):
        pool.cache_full_blocks(req, blocks, 0, n, BS, gid, materialized=True)
    for i in ends:
        _cache(scheduler).commit(req, i * BS, (fa, swa))
    return req, fa, swa


def test_eviction_does_not_revisit_a_long_session():
    """The blocks behind the window of a running session are the oldest. They go
    first, and only once is each of its snapshots visited."""
    n, width, num_short = 64, 8, 16
    scheduler = _scheduler(
        [_fa_group(), _swa_group(width * BS)], num_blocks=2 * (n + num_short) + 5
    )
    cache = _cache(scheduler)
    policy = cache.eviction = _CountingLRU()
    pool = scheduler.kv_cache_manager.block_pool
    session, fa, swa = _commit_windows(scheduler, range(1, n + 1))
    pool.free_blocks(swa[:-width])
    for i in range(num_short):
        _step_until_done(scheduler, _request([5000 + i] * (BS + 1)))
    held = _pop_uncached(scheduler)

    policy.visits = 0
    for _ in range(num_short):
        held += pool.get_new_blocks(2)
    assert policy.visits <= n + 2 * num_short

    cache.finish_request(session)
    pool.free_blocks([*fa, *swa[-width:], *held])
    check_cache(cache, quiescent=True)


def test_eviction_reconsiders_a_child_of_its_victim():
    """The child frees nothing until its parent goes. Then it is older than the
    next prompt and must go first."""
    scheduler = _scheduler([_fa_group(), _swa_group(2 * BS)], num_blocks=13)
    cache = _cache(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    session, fa, swa = _commit_windows(scheduler, (2, 3, 4))
    pool.free_blocks(swa[:2])
    prompt = [5000] * (BS + 1)
    _step_until_done(scheduler, _request(prompt))
    held = _pop_uncached(scheduler)

    victims = pool.get_new_blocks(2)
    assert {b.block_id for b in victims} == {b.block_id for b in swa[:2]}
    assert _hit(scheduler, prompt) == BS
    cache.finish_request(session)
    pool.free_blocks([*fa, *swa[2:], *held, *victims])
    check_cache(cache, quiescent=True)


def _step_until_done(scheduler: Scheduler, request: Request) -> None:
    """`_run` without its check, which rejects blocks held by a test."""
    scheduler.add_request(request)
    while scheduler.requests:
        _step(scheduler)


@pytest.mark.parametrize(
    "layout", ["swa", "chunked", "conv", "sparse-swa", "swa+mamba"]
)
def test_skipping_covered_snapshots_matches_full_scans(
    layout: str, monkeypatch: pytest.MonkeyPatch
):
    """Snapshots that free nothing leave the eviction order until that changes.
    This changes no commit or hit of a pressure trace with forks, aborts and
    connector evictions."""
    runs = []
    for skip in (True, False):
        trace = _pressure_trace(layout, 1, None)
        scheduler = next(trace)
        if not skip:

            def full_scan(self, *args, select=SnapshotLRU.select):
                order = self.lru.copy()
                victims = select(self, *args)
                self.lru = order
                return victims

            monkeypatch.setattr(SnapshotLRU, "select", full_scan)
        cache = _cache(scheduler)
        log: list = []
        skipped = 0
        for scheduler in trace:
            log.append(sorted(cache.nodes))
            log.append([r.num_computed_tokens for r in scheduler.running])
            skipped += sum(not n.pins for n in cache.nodes.values()) > len(
                list(cache.eviction)
            )
        runs.append(log)
        if skip and layout in ("swa", "chunked"):
            assert skipped
    assert runs[0] == runs[1]


@pytest.mark.parametrize("layout", ["fa", "mamba", "conv", "kimi"])
def test_lazy_stores_see_ancestors_in_the_order_they_are_reused(layout: str):
    """Evicting the end of a conversation makes its earlier snapshots the next to
    go. A store must see them before the ends of newer conversations."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=200)
    system = list(range(33))
    for turn in (32, 64):
        for start in (1000, 2000, 3000):
            _run(scheduler, _request([*system, *range(start, start + turn)]))
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    num_blocks = pool.get_num_free_blocks()
    offered = [info.block_id for info in manager.iter_free_block_hashes(num_blocks)]
    taken = [pool.get_new_blocks(1)[0] for _ in range(num_blocks)]
    # A window block that a later snapshot takes over goes a bit earlier.
    late = [offered.index(block.block_id) - i for i, block in enumerate(taken)]
    assert max(late) <= 2
    pool.free_blocks(taken)


def test_lazy_stores_see_an_ancestor_that_stays_longer_in_its_own_turn():
    """Evicting the end of a conversation does not reach a prefix that is in use,
    or that was used again later."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=100)
    for start in (1000, 2000, 3000):
        for turn in (33, 65):
            _run(scheduler, _request(list(range(start, start + turn))))
    _run(scheduler, _request(list(range(1000, 1033))))
    scheduler.add_request(_request(list(range(2000, 2033)), max_tokens=40))
    for _ in range(20):
        _step(scheduler)
    cache = _cache(scheduler)
    assert any(node.pins and node.children for node in cache.nodes.values())
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    num_blocks = pool.get_num_free_blocks()
    offered = [info.block_id for info in manager.iter_free_block_hashes(num_blocks)]
    taken = [pool.get_new_blocks(1)[0] for _ in range(num_blocks)]
    assert offered == [block.block_id for block in taken]
    pool.free_blocks(taken)


@pytest.mark.parametrize("layout", ["fa", "swa", "swa+mamba", "kimi"])
def test_a_full_lazy_scan_offers_every_idle_block_once(layout: str):
    for scheduler in _pressure_trace(layout, 1, None):
        pool = scheduler.kv_cache_manager.block_pool
        num_blocks = pool.get_num_free_blocks()
        offered = [block.block_id for block in pool.iter_idle_blocks(num_blocks)]
        assert len(set(offered)) == len(offered) == num_blocks


@pytest.mark.parametrize("layout", ["fa", "mamba", "swa", "conv", "kimi"])
def test_copying_blocks_does_not_change_what_lazy_stores_see(layout: str):
    """A store holds the blocks it copies for a while. If that moved them behind
    others, it would copy the whole cache with nothing evicted."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=200)
    for start in range(1000, 9000, 1000):
        _run(scheduler, _request(list(range(start, start + 65)), max_tokens=34))
    manager = scheduler.kv_cache_manager
    limit = manager.block_pool.free_block_queue.num_free_blocks + 12
    offered = [info.block_id for info in manager.iter_free_block_hashes(limit)]
    manager.touch_block_ids(offered[-12:])
    manager.free_block_ids(offered[-12:])
    again = [info.block_id for info in manager.iter_free_block_hashes(limit)]
    assert again == offered


def test_lazy_offload_sees_superseded_state_before_older_idle_blocks():
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64)
    _turn(scheduler, [1000] * 37)
    first = _turn(scheduler, list(range(37)))
    _turn(scheduler, list(range(53)))
    _turn(scheduler, list(range(69)))
    pool = scheduler.kv_cache_manager.block_pool
    held = _pop_uncached(scheduler)
    assert list(pool.iter_idle_blocks(1)) == first.blocks[1]
    candidates = list(pool.iter_idle_blocks(pool.get_num_free_blocks()))
    assert candidates[0] is first.blocks[1][0]
    assert len({b.block_id for b in candidates}) == len(candidates)
    assert len(candidates) == pool.get_num_free_blocks()
    (victim,) = pool.get_new_blocks(1)
    assert victim is candidates[0]
    pool.free_blocks([victim, *held])
    check_cache(_cache(scheduler), quiescent=True)


@pytest.mark.parametrize("layout", ["mamba", "fa2", "swa"])
def test_turn_eviction_order(layout: str):
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=48)
    labels = {_turn(scheduler, list(range(5000, 5037))): "b"}
    for name, base in (("a", 0), ("c", 1000)):
        for turn, end in enumerate((37, 53, 69)):
            node = _turn(scheduler, list(range(base, base + end)))
            labels[node] = f"{name}{turn + 1}"
    if layout == "mamba":
        expected = ["a1", "c1", "b", "a2", "a3", "c2", "c3"]
    else:
        expected = ["b", "a3", "a2", "a1", "c3", "c2", "c1"]
    assert _eviction_order(scheduler, labels) == expected


def test_only_a_continued_turn_supersedes_the_one_before_it():
    """These prompts jump back and forth in one text. None continues the previous
    one, so all of them stay equally likely to return."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=48)
    for length in (37, 69, 53, 69):
        _turn(scheduler, list(range(length)))
    cache = _cache(scheduler)
    positions = sorted(n.position for n in cache.nodes.values() if n.resumable)
    assert positions == [32, 48, 64]
    assert not cache.eviction.deprioritized


def test_only_the_cache_chooses_victims():
    """The coordinator must follow any order the cache's policy gives."""

    class NewestFirst(SnapshotLRU):
        def __iter__(self) -> Iterator[Snapshot]:
            return iter(list(reversed(self.lru)))

    orders = []
    for policy in (SnapshotLRU, NewestFirst):
        scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=48)
        _cache(scheduler).eviction = policy()
        labels = {_turn(scheduler, [i] * 17): str(i) for i in range(4)}
        orders.append(_eviction_order(scheduler, labels))
    assert orders == [["0", "1", "2", "3"], ["3", "2", "1", "0"]]


@pytest.mark.parametrize("preempt", [True, False])
def test_only_preemption_saves_incomplete_prefill(preempt: bool):
    prompt = list(range(100))
    scheduler = _load_scheduler(
        True, "snapshot", num_blocks=64, max_num_batched_tokens=48
    )
    request = _request(prompt, max_tokens=4)
    scheduler.add_request(request)
    _step(scheduler)
    assert request.num_computed_tokens == 48
    if preempt:
        scheduler.running.remove(request)
        scheduler._preempt_request(request, 0.0)
    else:
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    check_cache(_cache(scheduler))
    assert _hit(scheduler, prompt) == (48 if preempt else 0)


def _oracle(scheduler: Scheduler):
    """Block mode's coordinator reading the snapshot pool."""
    coordinator = scheduler.kv_cache_manager.coordinator
    oracle = get_kv_cache_coordinator(
        kv_cache_config=scheduler.kv_cache_config,
        max_model_len=scheduler.max_model_len,
        max_in_flight_tokens=scheduler.max_model_len,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=scheduler.dcp_world_size,
        scheduler_block_size=coordinator.scheduler_block_size,
        hash_block_size=coordinator.block_pool.hash_block_size,
        allow_partial_hash_hits=coordinator.enable_partial_hash_hits,
    )
    assert oracle.enable_partial_hash_hits == coordinator.enable_partial_hash_hits
    assert not isinstance(oracle, SnapshotKVCacheCoordinator)
    oracle.block_pool = coordinator.block_pool
    for manager in oracle.single_type_managers:
        manager.block_pool = coordinator.block_pool
    return oracle


def _trace_prompts(rng: random.Random, num: int) -> list[list[int]]:
    """Multi-turn sessions over two shared system prompts, with forks."""
    systems = [list(range(40)), list(range(500, 530))]
    sessions: list[list[int]] = []
    prompts = []
    for _ in range(num):
        if sessions and rng.random() < 0.6:
            base = rng.choice(sessions)
            if rng.random() < 0.3:
                base = base[: rng.randrange(len(base) + 1)]
        else:
            base = list(rng.choice(systems))
        prompt = base + [rng.randrange(2000, 3000) for _ in range(rng.randrange(1, 40))]
        prompt = prompt[:400]
        sessions.append(prompt + [7] * 3)
        prompts.append(prompt)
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
]


# MTP-style speculative decoding: two draft tokens, as many speculative Mamba
# blocks, and a hash lookahead of one token.
SPEC_LAYOUTS = {
    "mamba+mtp": lambda: [_fa_group(), _mamba_group(num_speculative_blocks=2)],
    "mamba32+mtp": lambda: [
        _fa_group(),
        _mamba_group(block_size=32, num_speculative_blocks=2),
    ],
}


@pytest.mark.parametrize(
    ("layout", "dcp", "pmu"),
    [*CASES, *((layout, 1, None) for layout in SPEC_LAYOUTS)],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_match_equals_block_mode_finder(
    layout: str, dcp: int, pmu: int | None, seed: int
):
    """On the snapshot pool, the hit and the shared-prefix junction equal those
    of block mode's finder with the same partial hits. With speculative
    decoding, every decode step rejects a draft."""
    rng = random.Random(seed)
    spec = layout in SPEC_LAYOUTS
    groups = (SPEC_LAYOUTS if spec else LAYOUTS)[layout]()
    scheduler = _scheduler(
        groups,
        num_blocks=48 * len(groups) * dcp,
        max_num_batched_tokens=64,
        dcp=dcp,
        prefix_match_unit=pmu,
        num_speculative_tokens=2 if spec else None,
        num_hash_lookahead_tokens=int(spec),
    )
    make_request = partial(
        _request,
        hash_block_size=_hash_block_size(scheduler),
        num_hash_lookahead_tokens=scheduler.num_hash_lookahead_tokens,
    )
    cache = _cache(scheduler)
    oracle = _oracle(scheduler)
    prompts = _trace_prompts(rng, 40)
    max_tokens = 9 if spec else 3
    for batch in chunk_list(prompts, 3):
        _run(scheduler, *(make_request(p, max_tokens=max_tokens) for p in batch))
        for probe in rng.sample(prompts, 8):
            request = make_request(probe + [1])
            max_len = request.get_max_cache_hit_length()
            hashes = request.block_hashes
            _, expected, expected_junction = oracle.find_longest_cache_hit(
                hashes, max_len, request.num_tokens
            )
            _, _, hit, junction = cache.match(hashes, max_len, max_len + 1)
            assert (hit, junction) == (expected, expected_junction)


@pytest.mark.parametrize(("lengths", "expected"), [((65, 17), 16), ((17, 65), 48)])
def test_lookup_does_not_combine_windows_of_two_requests(
    lengths: tuple[int, int], expected: int
):
    """At 48, block mode combines the window blocks of both requests. Snapshot
    mode needs a request that had all of them, but recomputes them only once."""
    scheduler = _scheduler([_fa_group(), _swa_group(40)], num_blocks=64)
    tokens = list(range(65))
    for length in lengths:
        _run(scheduler, _request(tokens[:length]))
    request = _request(tokens[:49])
    oracle = _oracle(scheduler)
    assert oracle.find_longest_cache_hit(request.block_hashes, 48, 49)[1] == 48
    assert _hit(scheduler, tokens[:49]) == expected
    _run(scheduler, request)
    assert _hit(scheduler, tokens[:49]) == 48


# With attention blocks of 32 tokens, the second lost block ends inside one.
@pytest.mark.parametrize(("block_size", "lost_index"), [(BS, 47), (2 * BS, 46)])
def test_lookup_skips_positions_that_need_a_missing_draft_block(
    block_size: int, lost_index: int, monkeypatch: pytest.MonkeyPatch
):
    drafter = _manager_group(
        DFlashSlidingWindowManager, sliding_window=512, num_speculative_tokens=3
    )
    scheduler = _scheduler([_fa_group(block_size), drafter], num_blocks=256)
    first = _request(list(range(1025)))
    _run(scheduler, first)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    lost = pool.get_cached_block_for_group(first.block_hashes[lost_index], 1)
    assert lost is not None
    manager.evict_blocks_by_group([set(), {lost.block_id}])

    probes: Counter[int] = Counter()
    lookup = pool.get_cached_block_for_group

    def count(key, gid):
        probes[gid] += 1
        return lookup(key, gid)

    request = _request(list(range(1025)))
    args = request.block_hashes, request.get_max_cache_hit_length(), request.num_tokens
    expected = _oracle(scheduler).find_longest_cache_hit(*args)[1]
    monkeypatch.setattr(pool, "get_cached_block_for_group", count)
    _, hit, _ = manager.coordinator.find_longest_cache_hit(*args)
    assert hit == expected == lost_index * BS
    # Once to find the gap, once for the prefix below it.
    assert probes[1] <= 2 * 512 // BS


def _sessions(
    rng: random.Random,
    num: int,
    system_len: int = 70,
    max_message: int = 60,
    max_len: int = 300,
) -> list[list[int]]:
    """Multi-turn sessions over one shared system prompt."""
    system = list(range(system_len))
    sessions: list[list[int]] = []
    prompts = []
    for _ in range(num):
        if sessions and rng.random() < 0.7:
            i = rng.randrange(len(sessions))
            base = sessions[i] + [7] * 3
            if len(base) > max_len:
                base = list(system)
        else:
            i, base = len(sessions), list(system)
            sessions.append([])
        message = [
            rng.randrange(2000, 30000) for _ in range(rng.randrange(1, max_message))
        ]
        sessions[i] = prompt = base + message
        prompts.append(prompt)
    return prompts


def _hits(scheduler: Scheduler, prompts: list[list[int]]) -> list[int]:
    """Run `prompts`, two at a time; the local hit of each at admission."""
    hbs = _hash_block_size(scheduler)
    stats = []
    for batch in chunk_list(prompts, 2):
        requests = [_request(p, max_tokens=4, hash_block_size=hbs) for p in batch]
        stats += [r.prefill_stats for r in requests]
        _run(scheduler, *requests)
    return [s.num_local_cached_tokens for s in stats if s is not None]


@pytest.mark.parametrize("dcp", [4, 8])
@pytest.mark.parametrize("budget", ["block", "sub-block"])
def test_kimi_hits_at_least_block_mode(dcp: int, budget: str):
    prompts = _sessions(random.Random(0), 60, 300, 200, 1500)
    hits = {}
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(_kimi_groups(), num_blocks=4096, mode=mode, dcp=dcp)
        scheduler_block = scheduler.block_size
        scheduler.max_num_scheduled_tokens = (
            scheduler_block if budget == "block" else scheduler_block * 4 // 5
        )
        hits[mode] = _hits(scheduler, prompts)
    assert all(s >= b for s, b in zip(hits["snapshot"], hits["block"]))
    assert sum(h % (BS * dcp) != 0 for h in hits["block"]) > len(hits["block"]) // 2


def test_sparse_snapshot_events_describe_only_stored_ranges():
    pool = _scheduler(LAYOUTS["swa"](), num_blocks=64).kv_cache_manager.block_pool
    pool.enable_kv_cache_events = True
    request = _request(list(range(7 * BS + 1)))
    blocks = pool.get_new_blocks(6)
    blocks.insert(4, pool.null_block)
    pool.cache_full_blocks(request, blocks, 1, 7, BS, 0, block_mask=[False] * 6)
    assert not pool.take_events()

    mask = [False, True, True, True, False, True]
    pool.cache_full_blocks(request, blocks, 1, 7, BS, 0, block_mask=mask)
    events = pool.take_events()
    assert len(events) == 2
    hashes = list(map(maybe_convert_block_hash, request.block_hashes))
    for event, (start, end) in zip(events, [(2, 4), (6, 7)]):
        assert isinstance(event, BlockStored)
        assert event.parent_block_hash == hashes[start - 1]
        assert event.block_hashes == hashes[start:end]
        assert event.token_ids == list(range(start * BS, end * BS))


@pytest.mark.parametrize("keep_evicted_keys", [False, True])
def test_removed_events_wait_for_the_last_copy_and_count_all_copies(keep_evicted_keys):
    scheduler = _scheduler([_fa_group()], num_blocks=16)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    pool.keep_evicted_keys = keep_evicted_keys
    manager.enable_kv_cache_events = pool.enable_kv_cache_events = True
    events = []
    scheduler.kv_event_publisher.publish = lambda batch: events.extend(batch.events)
    # An aligned prompt recomputes its last block, so each run caches a copy.
    for _ in range(3):
        _run(scheduler, _request(list(range(32))))
    reader = _request(list(range(33)))
    reader.kv_cache_report_mode = "full"
    _run(scheduler, reader)
    first, last = map(maybe_convert_block_hash, reader.block_hashes)
    stored = Counter(
        key for e in events if isinstance(e, BlockStored) for key in e.block_hashes
    )
    # A full report sends each reused key again, without another copy.
    assert stored == {first: 1 + 1, last: 3 + 1}

    pool.take_events()
    removed = []
    while pool.get_num_free_blocks():
        pool.get_new_blocks(1)
        if batch := pool.take_events():
            assert all(isinstance(e, BlockRemoved) for e in batch)
            removed.append([key for e in batch for key in e.block_hashes])
    assert removed == [[last] * 3, [first]]


def test_partial_snapshot_event_describes_the_checkpoint_prefix():
    scheduler = _scheduler(_kimi_groups(), num_blocks=128, dcp=4)
    events = []
    scheduler.kv_cache_manager.block_pool.enable_kv_cache_events = True
    scheduler.kv_event_publisher.publish = lambda batch: events.extend(batch.events)
    request = _request(list(range(48)), max_tokens=2)
    _run(scheduler, request)
    key = maybe_convert_block_hash(request.block_hashes[2])
    (event,) = [
        e
        for e in events
        if isinstance(e, BlockStored) and e.group_idx == 3 and key in e.block_hashes
    ]
    assert event.parent_block_hash == maybe_convert_block_hash(request.block_hashes[1])
    assert event.token_ids == list(range(32, 48))

    manager = scheduler.kv_cache_manager
    manager.enable_kv_cache_events = True
    retry = _request(list(range(49)))
    retry.kv_cache_report_mode = "full"
    hit, length, _ = manager.get_computed_blocks(retry)
    assert length == 48 and not manager.block_pool.take_events()
    _allocate(scheduler, retry, 1, hit, local=length)
    replayed = manager.block_pool.take_events()
    manager.free(retry)
    assert {e.group_idx for e in replayed if isinstance(e, BlockStored)} == set(
        range(4)
    )
    assert all(
        isinstance(e, BlockStored) and e.token_ids == event.token_ids for e in replayed
    )


def test_cache_creation_counts_detached_checkpoint():
    scheduler = _scheduler(LAYOUTS["mamba32"](), num_blocks=64)
    request = _request(list(range(49)), max_tokens=3)
    stats = request.prefill_stats
    _run(scheduler, request)
    assert stats is not None and stats.num_cache_creation_tokens == 48


@pytest.mark.parametrize("layout", ["fa", "fa2", "swa", "mamba"])
def test_lookup_takes_no_blocks(layout):
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=128, mode=None)
    manager = scheduler.kv_cache_manager
    prompt = list(range(65))
    _run(scheduler, _request(prompt))
    request = _request(prompt)
    free = manager.get_num_free_blocks()
    hit, num_tokens, _ = manager.get_computed_blocks(request)
    assert num_tokens == 64
    assert manager.get_num_free_blocks() == free
    assert manager.allocate_slots(request, 1, num_tokens, hit) is not None
    assert manager.get_block_ids(request.request_id)[0][:4] == hit.get_block_ids()[0]
    manager.free(request)


@pytest.mark.parametrize("mode", ["snapshot", "block"])
@pytest.mark.parametrize("layout", ["fa", "fa2", "swa", "mamba"])
def test_match_has_no_side_effects(layout: str, mode: str):
    """The one lookup of the GPU cache, in both modes. The hit can be allocated."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=128, mode=mode)
    manager = scheduler.kv_cache_manager
    prompt = list(range(65))
    _run(scheduler, _request(prompt))
    request = _request(prompt)
    manager.block_pool.enable_kv_cache_events = manager.enable_kv_cache_events = True
    request.kv_cache_report_mode = "full"
    free = manager.get_num_free_blocks()
    hit, num_tokens, _ = manager.match(request)
    assert num_tokens == manager.get_num_cached_tokens(request) == 64
    assert manager.get_num_free_blocks() == free
    assert not manager.take_events()
    assert manager.allocate_slots(request, 1, num_tokens, hit) is not None
    assert manager.get_block_ids(request.request_id)[0][:4] == hit.get_block_ids()[0]
    manager.free(request)


@pytest.mark.parametrize("layout", ["fa", "fa2", "dflash"])
def test_waiting_request_probe_honors_prompt_scoring_limit(layout):
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=128, mode=None)
    manager = scheduler.kv_cache_manager
    prompt = list(range(97))
    _run(scheduler, _request(prompt))
    request = _request(prompt)
    assert manager.get_num_cached_tokens(request) == 96
    request = _request(
        prompt,
        prompt_logprobs=1,
        prompt_logprob_start=32,
        skip_reading_prefix_cache=False,
    )
    assert (
        manager.get_num_cached_tokens(request)
        == manager.get_computed_blocks(request)[1]
        == 32
    )


def _allocate(
    scheduler: Scheduler,
    request: Request,
    num_new_tokens: int,
    hit: KVCacheBlocks | None = None,
    *,
    local: int = 0,
    external: int = 0,
    delay: bool = False,
):
    blocks = scheduler.kv_cache_manager.allocate_slots(
        request,
        num_new_tokens,
        new_computed_blocks=hit,
        num_new_computed_tokens=local,
        num_external_computed_tokens=external,
        delay_cache_blocks=delay,
    )
    assert blocks is not None
    request.num_computed_tokens += num_new_tokens + local + external
    check_cache(_cache(scheduler))


def test_single_group_connector_falls_back_only_in_auto():
    name = "ExampleConnector"
    vllm_config = pd_utils.create_vllm_config(kv_connector=name, kv_role="kv_both")
    vllm_config.cache_config.prefix_caching_mode = "auto"
    vllm_config._verify_prefix_caching_mode()
    assert vllm_config.cache_config.prefix_caching_mode == "block"
    vllm_config.cache_config.prefix_caching_mode = "snapshot"
    with pytest.raises(ValueError, match=f"KV connectors \\({name}\\).*#supported"):
        vllm_config._verify_prefix_caching_mode()


class _HybridMockKVConnector(pd_utils.MockKVConnector, SupportsHMA):
    def request_finished_all_groups(self, request, block_ids):
        return False, None


def _load_scheduler(
    hybrid: bool,
    mode: str,
    policy: str = "recompute",
    *,
    role: KVRole = "kv_both",
    remote_state: bool = False,
    **kwargs,
) -> Scheduler:
    if "groups" not in kwargs:
        kwargs["groups"] = LAYOUTS["mamba" if hybrid else "fa"]()
    kwargs.setdefault("num_blocks", 32)
    return _scheduler(
        mode=mode,
        kv_transfer_config=KVTransferConfig(
            kv_connector=_HybridMockKVConnector.__name__,
            kv_connector_module_path=__name__,
            kv_role=role,
            kv_load_failure_policy=policy,
            kv_connector_extra_config={
                "matched_tokens": 0,
                "is_async": False,
                "supports_divergent_local_hybrid_hits": remote_state,
            },
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    "case", ["alone", "third in same step", "third in next step", "state was lost"]
)
@pytest.mark.parametrize("layout", ["mamba", "swa", "kimi", "mamba32", "swa+dflash"])
def test_a_failed_load_does_not_cost_others_their_cache(layout: str, case: str):
    """A request loads a prefix that a cached conversation shares, and a third one
    can go on from there before the load has failed. The conversation must not
    depend on the blocks of either, also if the load brings back a lost state."""
    scheduler = _load_scheduler(
        True, "snapshot", groups=LAYOUTS[layout](), num_blocks=128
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
    scheduler.connector.get_num_new_matched_tokens = lambda r, n: (
        max(64 - n, 0) if r is request else 0,
        False,
    )
    scheduler.add_request(request)
    if case == "third in same step":
        scheduler.add_request(other)
    outputs = [scheduler.schedule()]
    if case == "third in next step":
        scheduler.add_request(other)
        outputs.append(scheduler.schedule())
    scheduler.connector.get_num_new_matched_tokens = lambda r, n: (0, False)
    failed = {request.request_id}
    for output in outputs:
        req_ids = list(output.num_scheduled_tokens)
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[[7]] * len(req_ids),
                kv_connector_output=KVConnectorOutput(failed_sync_recving=failed),
            ),
        )
        failed = set()
        check_cache(cache)
        assert _hit(scheduler, conversation + [1]) == hit
    _run(scheduler)
    assert _hit(scheduler, conversation + [1]) == hit


@pytest.mark.parametrize("layout,first_end", [("mamba", 112), ("mamba32", 96)])
def test_pd_decode_extends_only_kv(layout, first_end):
    scheduler = _load_scheduler(
        True,
        "snapshot",
        role="kv_consumer",
        remote_state=True,
        groups=LAYOUTS[layout](),
    )
    cache = _cache(scheduler)
    assert scheduler.connector is not None
    hits = []

    def load(request, local):
        hits.append(local)
        return request.num_prompt_tokens - 1 - local, False

    scheduler.connector.get_num_new_matched_tokens = load
    tokens = list(range(100))
    for end in (first_end, first_end + 32, first_end + 64):
        request = _request(tokens, max_tokens=20)
        request.kv_transfer_params = {"do_remote_prefill": True}
        _run(scheduler, request)
        tokens = list(request.all_token_ids) + list(range(12))
        assert _hit(scheduler, tokens) == 0
        (node,) = cache.nodes.values()
        assert node.position == end and not node.resumable
        assert all(b.cache_ref_cnt == 1 for b in node.blocks[0])
    assert hits == [0, first_end, first_end + 32]


def test_pd_decode_preserves_aligned_async_prefill():
    scheduler = _load_scheduler(True, "snapshot", role="kv_consumer", remote_state=True)
    assert scheduler.connector is not None
    scheduler.connector.get_num_new_matched_tokens = lambda req, n: (96, True)
    request = _request(list(range(97)), max_tokens=20)
    request.kv_transfer_params = {"do_remote_prefill": True}
    scheduler.add_request(request)
    _step(scheduler)
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    _step(scheduler, finished_recving={request.request_id})
    _run(scheduler)
    tokens = list(request.all_token_ids)
    assert _hit(scheduler, tokens) == 96
    followup = _request(tokens)
    followup.kv_transfer_params = {"do_remote_prefill": True}
    _, local, _, diverged = scheduler._get_local_prefix_cache_hit(followup)
    assert diverged and local == 112


@pytest.mark.parametrize(
    "role,can_load,external",
    [("kv_consumer", True, 0), ("kv_consumer", False, 99), ("kv_both", True, 99)],
)
def test_pd_decode_keeps_local_fallback(role, can_load, external):
    scheduler = _load_scheduler(True, "snapshot", role=role, remote_state=can_load)
    assert scheduler.connector is not None
    scheduler.connector.get_num_new_matched_tokens = lambda req, n: (external, False)
    request = _request(list(range(100)), max_tokens=20)
    request.kv_transfer_params = {"do_remote_prefill": True}
    _run(scheduler, request)
    assert _hit(scheduler, list(request.all_token_ids)) == 112


def test_pd_decode_preemption_keeps_state():
    scheduler = _load_scheduler(True, "snapshot", role="kv_consumer", remote_state=True)
    assert scheduler.connector is not None
    scheduler.connector.get_num_new_matched_tokens = lambda req, n: (99, False)
    request = _request(list(range(100)), max_tokens=30)
    request.kv_transfer_params = {"do_remote_prefill": True}
    scheduler.add_request(request)
    for _ in range(17):
        _step(scheduler)
    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)
    assert _hit(scheduler, list(request.all_token_ids)) == 112
    scheduler.connector.get_num_new_matched_tokens = lambda req, n: (0, False)
    _run(scheduler)
    assert _hit(scheduler, list(request.all_token_ids)) == 128


@pytest.mark.parametrize("load", [False, True])
def test_full_report_uses_only_the_adopted_prefix(load: bool):
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=128)
    manager = scheduler.kv_cache_manager
    tokens = list(range(113))
    for n in (33, 97):
        _run(scheduler, _request(tokens[:n]))
    node = next(n for n in _cache(scheduler).nodes.values() if n.position == 96)
    # A reader keeps the attention blocks while the state goes.
    hit, _, _ = manager.get_computed_blocks(_request(tokens))
    manager.block_pool.touch(hit.blocks[0])
    manager.evict_blocks({node.blocks[1][0].block_id})
    manager.block_pool.free_blocks(reversed(hit.blocks[0]))
    manager.enable_kv_cache_events = manager.block_pool.enable_kv_cache_events = True
    request = _request(tokens)
    request.kv_cache_report_mode = "full"
    request.kv_transfer_params = {"do_remote_prefill": True}
    hit, length, _, diverged = manager.get_computed_blocks_for_connector(request)
    assert diverged and length == 96
    if not load:
        hit, length, _ = manager.get_computed_blocks(request)
        assert length == 32
    assert not manager.take_events()
    if load:
        _allocate(scheduler, request, 0, hit, local=length, external=16, delay=True)
    else:
        _allocate(scheduler, request, 1, hit, local=length)
    stored = [
        (e.group_idx, len(e.token_ids))
        for e in manager.take_events()
        if isinstance(e, BlockStored)
    ]
    assert stored == ([(0, 96)] if load else [(0, 32), (1, 16)])
    manager.free(request)


NUM_PRESSURE_BLOCKS = 32
_CACHE_CALLS = (
    "acquire",
    "commit",
    "finish_request",
    "match",
    "evict",
    "invalidate",
    "rehome",
    "clear",
)


def _pressure_trace(
    layout: str, dcp: int, pmu: int | None, lose_blocks: bool = True
) -> Iterator[Scheduler]:
    """Multi-turn sessions with forks, aborts and connector evictions under
    pressure."""
    scheduler = _scheduler(
        LAYOUTS[layout](),
        num_blocks=NUM_PRESSURE_BLOCKS,
        max_num_batched_tokens=96,
        dcp=dcp,
        prefix_match_unit=pmu,
    )
    rng = random.Random(dcp)
    hbs = _hash_block_size(scheduler)
    manager = scheduler.kv_cache_manager
    pending = _trace_prompts(rng, 40)
    while pending or scheduler.requests:
        while pending and rng.random() < 0.5:
            max_tokens = rng.randrange(1, 24)
            scheduler.add_request(
                _request(pending.pop(0), max_tokens=max_tokens, hash_block_size=hbs)
            )
        abort = None
        if scheduler.running and rng.random() < 0.08:
            abort = rng.choice(scheduler.running)
        _step(scheduler, abort=abort)
        held = [b.block_id for b in manager.block_pool.blocks if b.cache_ref_cnt]
        if lose_blocks and held and rng.random() < 0.1:
            manager.evict_blocks({rng.choice(held)})
        yield scheduler


@pytest.mark.parametrize(("layout", "dcp", "pmu"), CASES)
def test_the_cache_is_never_reentered(
    layout: str, dcp: int, pmu: int | None, monkeypatch: pytest.MonkeyPatch
):
    trace = _pressure_trace(layout, dcp, pmu)
    scheduler = next(trace)
    cache = _cache(scheduler)
    calls = set()
    active = None

    def guard(name, fn):
        def call(*args, **kwargs):
            nonlocal active
            if (active, name) == ("evict", "invalidate"):  # Its last resort.
                return fn(*args, **kwargs)
            assert active is None, f"{active} reentered the cache through {name}"
            calls.add(name)
            active = name
            try:
                return fn(*args, **kwargs)
            finally:
                active = None

        return call

    for name in _CACHE_CALLS:
        monkeypatch.setattr(cache, name, guard(name, getattr(cache, name)))
    for _ in trace:
        pass
    assert {"invalidate", "evict"} <= calls


def test_rejected_commit_adds_no_key():
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64, prefix_match_unit=8)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    _run(scheduler, _request(list(range(40)), hash_block_size=8))
    request = _request(list(range(1000, 1030)), hash_block_size=8)
    unhashed, tail, state = pool.get_new_blocks(3)
    num_keys = len(pool.cached_block_hash_to_block)

    cache.commit(request, 24, ([unhashed, tail], []), {1: state})
    assert tail.block_hash is None
    assert len(pool.cached_block_hash_to_block) == num_keys
    cache.finish_request(request)
    pool.free_blocks([unhashed, tail, state])
    check_cache(cache, quiescent=True)


ROUTING = {
    **{name: (make, 1) for name, make in LAYOUTS.items()},
    "mamba-only": (lambda: [_mamba_group()], 1),
    "swa-dcp": (LAYOUTS["swa"], 2),
    "hisparse": (lambda: [_manager_group(HiSparseHostManager)], 1),
    "sink": (
        lambda: [_manager_group(SinkFullAttentionManager, sink_len=BS)],
        1,
    ),
}


def test_sparse_prefill_publishes_both_replay_windows_before_free():
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=64, max_num_batched_tokens=64)
    prompt = list(range(192))
    req = _request(prompt, max_tokens=5)
    scheduler.add_request(req)
    for _ in range(2):
        _step(scheduler)
        assert not _cache(scheduler).nodes
    _step(scheduler)
    assert _hit(scheduler, prompt) == len(prompt) - BS
    assert _hit(scheduler, prompt + [0]) == len(prompt)
    _run(scheduler)


@pytest.mark.parametrize("reuse", ["cold", "replay", "extension"])
def test_sparse_replay_eviction(reuse: str):
    scheduler = _scheduler([_fa_group(), _swa_group(2 * BS)], num_blocks=32)
    prompt = list(range(8 * BS))
    extension = prompt + [0]
    _run(scheduler, _request(prompt))
    assert _hit(scheduler, prompt) == len(prompt) - BS
    assert _hit(scheduler, extension) == len(prompt)
    if reuse != "cold":
        _run(scheduler, _request(extension if reuse == "extension" else prompt))

    pool = scheduler.kv_cache_manager.block_pool
    held = _pop_uncached(scheduler)
    held += pool.get_new_blocks(1)
    if reuse == "extension":
        # An extension hit takes precedence over the initial tie-break.
        assert _hit(scheduler, extension) == len(prompt)
    else:
        assert _hit(scheduler, prompt) == len(prompt) - BS
        assert _hit(scheduler, extension) == len(prompt) - BS
    pool.free_blocks(held)
    check_cache(_cache(scheduler), quiescent=True)


def test_sparse_prefill_can_borrow_an_earlier_sibling_window():
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=128)
    tokens = list(range(512))
    _run(scheduler, _request([7] * 385))
    _run(scheduler, _request(tokens[:129]))

    # The first chunk retains no local window. The shorter sibling can
    # supply one even though the first indexed snapshot was much deeper.
    request = _request(tokens)
    _allocate(scheduler, request, 256)
    assert _cache(scheduler).committed_length(request.request_id) == 128
    scheduler.kv_cache_manager.free(request)
    check_cache(_cache(scheduler), quiescent=True)


@pytest.mark.parametrize("abort", [False, True])
def test_unfinished_load_does_not_publish_windows(abort: bool):
    """A slot an async load never wrote must not become a prefix cache key."""
    scheduler = _load_scheduler(True, "snapshot", "fail", groups=LAYOUTS["swa"]())
    scheduler.connector.config = pd_utils.MockKVConfig(matched_tokens=64, is_async=True)
    request = _request(list(range(97)))
    scheduler.add_request(request)
    _step(scheduler)
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    ids = {request.request_id}
    if abort:
        scheduler.finish_requests(ids, RequestStatus.FINISHED_ABORTED)
    _step(scheduler, finished_recving=ids, failed_recving=set() if abort else ids)
    pool = scheduler.kv_cache_manager.block_pool
    assert request.is_finished()
    assert all(block.block_hash is None for block in pool.blocks)


def test_loaded_state_shares_attention_without_a_snapshot_at_the_fork():
    """A remote state after a fork must stay reusable when another snapshot
    already holds the shared attention blocks."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64)
    manager = scheduler.kv_cache_manager
    first = list(range(97))
    second = first[:64] + list(range(200, 217))
    _run(scheduler, _request(first))
    request = _request(second)
    request.kv_transfer_params = {"do_remote_prefill": True}
    hit, local, _, diverged = manager.get_computed_blocks_for_connector(request)
    assert diverged and local == 64
    _allocate(scheduler, request, 0, hit, local=local, external=16, delay=True)
    manager.cache_blocks(request, 80)
    manager.free(request)
    assert _hit(scheduler, first) == 96 and _hit(scheduler, second) == 80
    check_cache(_cache(scheduler), quiescent=True)


def test_remote_state_cannot_replace_missing_window():
    scheduler = _scheduler(LAYOUTS["swa+mamba"](), num_blocks=64)
    manager = scheduler.kv_cache_manager
    tokens = list(range(97))
    _run(scheduler, _request(tokens[:72]))
    node = next(n for n in _cache(scheduler).nodes.values() if n.position == 64)
    manager.evict_blocks({node.blocks[1][0].block_id})
    req = _request(tokens)
    req.kv_transfer_params = {"do_remote_prefill": True}
    _, length, _, diverged = manager.get_computed_blocks_for_connector(req)
    assert not diverged and length == _hit(scheduler, tokens) < 64


@pytest.mark.parametrize(
    ("layout", "mode", "expected"),
    [
        ("mamba", None, "snapshot"),
        ("swa", None, "snapshot"),
        ("fa2", None, "block"),
        ("mamba", "block", "block"),
        ("fa", None, "block"),
        ("fa", "snapshot", "snapshot"),
        ("dflash", None, "snapshot"),
        ("dflash", "snapshot", "snapshot"),
        ("fa+replay", None, "block"),
        ("fa+replay", "snapshot", "snapshot"),
        ("mamba-only", None, "block"),
        ("mamba-only", "snapshot", "without full-attention"),
        ("swa-dcp", "snapshot", "decode context parallelism"),
        ("sparse-swa", None, "snapshot"),
        ("sparse-swa", "snapshot", "snapshot"),
        ("hisparse", "snapshot", "HiSparseHostManager"),
        ("sink", "snapshot", "SinkFullAttentionManager"),
    ],
)
def test_mode_selection(layout: str, mode: str | None, expected: str):
    """`auto` (None) picks snapshots where supported; `snapshot` rejects the
    rest. Explicit snapshot mode must build the index even for one group."""
    groups, dcp = ROUTING[layout]
    if expected not in ("snapshot", "block"):
        with pytest.raises(ValueError, match=f"does not support.*{expected}"):
            _scheduler(groups(), num_blocks=32, mode=mode, dcp=dcp)
        return
    scheduler = _scheduler(groups(), num_blocks=64, mode=mode, dcp=dcp)
    snapshot_cache = scheduler.kv_cache_manager.snapshot_cache
    assert (snapshot_cache is not None) == (expected == "snapshot")
    info = scheduler.cache_config.metrics_info()
    assert info["prefix_caching_mode"] == expected
    if layout in LAYOUTS:
        tokens = list(range(49))
        _run(scheduler, _request(tokens))
        assert _hit(scheduler, tokens) == 48


def _cpu_offload_scheduler(lazy: bool, num_blocks: int = 32, hash_size: int = BS):
    """Return a scheduler and its CPU offload manager."""
    from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
        SimpleCPUOffloadConnector,
    )

    config = pd_utils.create_vllm_config(
        block_size=BS,
        max_num_batched_tokens=512,
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"num_cpu_blocks": 64, "lazy_offload": lazy},
    )
    config.cache_config.prefix_match_unit = hash_size
    kv = pd_utils.make_kv_cache_config(
        BS, mamba_enabled=True, num_blocks=num_blocks, enable_prefix_caching=True
    )
    kv.prefix_cache_retention_interval = 0
    scheduler = pd_utils.create_scheduler(
        config, num_blocks=num_blocks, kv_cache_config=kv, hash_block_size=hash_size
    )
    assert isinstance(scheduler.connector, SimpleCPUOffloadConnector)
    assert scheduler.connector.scheduler_manager is not None
    return scheduler, scheduler.connector.scheduler_manager


def _offload_step(scheduler: Scheduler) -> int:
    """Run one step and return its store event, or -1."""
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    meta = _step(scheduler).kv_connector_metadata
    assert isinstance(meta, SimpleCPUOffloadMetadata)
    return meta.store_event


@pytest.mark.parametrize("lazy", [False, True])
def test_cpu_offload_restores_snapshot(lazy):
    from tests.v1.simple_kv_offload.test_scheduler import simulate_store_completion

    scheduler, offload = _cpu_offload_scheduler(lazy)
    tokens = list(range(65))
    req = _request(tokens)
    scheduler.add_request(req)
    # Lazy offload sees idle blocks on the step after the request finishes.
    for _ in range(5):
        idle = req.is_finished()
        if (event := _offload_step(scheduler)) >= 0:
            simulate_store_completion(offload, event)
        elif idle and not offload.has_pending_stores():
            break
    assert _cache(scheduler).nodes and scheduler.reset_prefix_cache(
        reset_connector=False
    )
    req = _request(tokens)
    scheduler.add_request(req)
    _step(scheduler)
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not _cache(scheduler).nodes
    _step(scheduler, finished_recving={req.request_id})
    assert _step(scheduler).scheduled_new_reqs[0].num_computed_tokens == 64
    assert _hit(scheduler, tokens) == 64


def test_lazy_cpu_store_recovers_an_evicted_conversation():
    """Small allocations evict a whole conversation at once, then reuse its
    blocks a few at a time. The store must get to copy them before that."""
    from tests.v1.simple_kv_offload.test_scheduler import simulate_store_completion

    scheduler, offload = _cpu_offload_scheduler(lazy=True, num_blocks=40)
    offload._target_free = 6
    pool = scheduler.kv_cache_manager.block_pool
    tokens = list(range(321))
    _run(scheduler, _request(tokens))
    for start in range(1000, 13000, 1000):
        request = _request(list(range(start, start + 33)))
        scheduler.add_request(request)
        while not request.is_finished() or offload.has_pending_stores():
            if (event := _offload_step(scheduler)) >= 0:
                simulate_store_completion(offload, event)
    request = _request(tokens)
    _, local, _ = scheduler.kv_cache_manager.get_computed_blocks(request)
    external, _ = scheduler.connector.get_num_new_matched_tokens(request, local)
    assert (local, external) == (0, 320)
    # No remembered key outlives the reuse of its block.
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    assert all(
        scheduler.kv_cache_manager.get_block_hash_info(b.block_id).block_hash is None
        for b in held
    )
    pool.free_blocks(held)


def test_lazy_cpu_store_sees_blocks_evicted_before_its_first_store():
    scheduler, offload = _cpu_offload_scheduler(lazy=True, num_blocks=40)
    offload._target_free = 0
    pool = scheduler.kv_cache_manager.block_pool
    _run(scheduler, _request(list(range(321))))
    pool.free_blocks(_pop_uncached(scheduler) + pool.get_new_blocks(1))
    assert not _cache(scheduler).nodes
    offload._target_free = pool.num_gpu_blocks
    assert _offload_step(scheduler) >= 0


def test_lazy_cpu_store_keeps_evicted_keys_of_a_shared_block():
    """The prompt and the answer end in one attention block. Evicting the prompt's
    snapshot must not stop a store from saving that block for it."""
    from tests.v1.simple_kv_offload.test_scheduler import simulate_store_completion

    scheduler, offload = _cpu_offload_scheduler(lazy=True, hash_size=8)
    pool = scheduler.kv_cache_manager.block_pool
    offload._target_free = 1
    tokens = list(range(13))
    _run(scheduler, _request(tokens, max_tokens=5, hash_block_size=8))
    # The window reaches the prompt's state, but not the block it shares.
    offload._target_free = pool.free_block_queue.num_free_blocks + 1
    simulate_store_completion(offload, _offload_step(scheduler))
    held = _pop_uncached(scheduler) + pool.get_new_blocks(1)
    assert _hit(scheduler, tokens) == 0
    pool.free_blocks(held)
    offload._target_free = pool.num_gpu_blocks
    simulate_store_completion(offload, _offload_step(scheduler))
    request = _request(tokens, hash_block_size=8)
    assert scheduler.connector.get_num_new_matched_tokens(request, 0)[0] == 8


def test_eager_cpu_store_keeps_evicted_keys_of_a_shared_block():
    """Evicting the prompt's snapshot while the store of the attention block it
    shares with the answer is pending must not lose the prompt's key."""
    from tests.v1.simple_kv_offload.test_scheduler import simulate_store_completion

    scheduler, offload = _cpu_offload_scheduler(lazy=False, hash_size=8)
    pool = scheduler.kv_cache_manager.block_pool
    tokens = list(range(13))
    scheduler.add_request(_request(tokens, max_tokens=5, hash_block_size=8))
    events = [_offload_step(scheduler) for _ in range(6)]
    state_store, kv_store = [event for event in events if event >= 0]
    simulate_store_completion(offload, state_store)
    held = _pop_uncached(scheduler) + pool.get_new_blocks(1)
    assert _hit(scheduler, tokens) == 0
    simulate_store_completion(offload, kv_store)
    request = _request(tokens, hash_block_size=8)
    assert scheduler.connector.get_num_new_matched_tokens(request, 0)[0] == 8
    pool.free_blocks(held)


def test_eager_cpu_store_completes_after_its_snapshot_is_gone():
    from tests.v1.simple_kv_offload.test_scheduler import simulate_store_completion

    scheduler, offload = _cpu_offload_scheduler(lazy=False)
    cache = _cache(scheduler)
    scheduler.add_request(_request(list(range(30)), max_tokens=3))
    events = [_offload_step(scheduler)]
    (node,) = cache.nodes.values()
    assert node.resumable
    key = node.blocks[1][-1].block_hash
    cache._drop(node)
    events += [_offload_step(scheduler) for _ in range(5)]
    for event in events:
        if event >= 0:
            simulate_store_completion(offload, event)
    assert not offload.has_pending_stores()
    assert offload.cpu_block_pool.cached_block_hash_to_block.get_one_block(key)


@pytest.mark.parametrize("layout", ["fa", "swa"])
def test_decoding_inside_a_block_commits_nothing(layout: str, monkeypatch):
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=64)
    request = _request(list(range(97)), max_tokens=40)
    scheduler.add_request(request)
    while request.num_computed_tokens <= 112:
        _step(scheduler)
    monkeypatch.setattr(SnapshotKVCacheCoordinator, "_commit_snapshots", None)
    while request.num_computed_tokens < 127:
        _step(scheduler)


@pytest.mark.parametrize("layout", ["fa", "swa", "conv", "mamba+mtp"])
def test_rejected_draft_is_never_reusable(layout: str):
    """Draft `[7, 13]`, sample `[7, 29]`, around every offset of a block end."""
    groups = (LAYOUTS | SPEC_LAYOUTS)[layout]
    for prompt_len in range(28, 45):
        scheduler = _scheduler(groups(), num_blocks=128, num_speculative_tokens=2)
        request = _request(list(range(prompt_len)), max_tokens=40)
        scheduler.add_request(request)
        while scheduler.requests:
            output = scheduler.schedule()
            before = list(request.all_token_ids)
            drafts = output.scheduled_spec_decode_tokens.get(request.request_id)
            scheduler.update_from_output(
                output,
                ModelRunnerOutput(
                    req_ids=[request.request_id],
                    sampled_token_ids=[[7, 29] if drafts else [7]],
                ),
            )
            if drafts:
                assert _hit(scheduler, before + [7, 13] + [5] * 32) <= len(before) + 1
            # The sampled 29 replaces the rejected 13, whose KV must not be reused.
            hit = _hit(scheduler, list(request.all_token_ids) + [5] * 32)
            assert hit <= request.num_computed_tokens < request.num_tokens
            if scheduler.requests:
                scheduler.update_draft_token_ids(
                    DraftTokenIds([request.request_id], [[7, 13]])
                )


@pytest.mark.parametrize("layout", ["fa", "mamba", "swa", "conv"])
def test_evicted_conversation_is_reused_from_its_end(layout: str):
    """The blocks not reused yet must still form a usable prefix."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=64)
    for end in (97, 161):
        _run(scheduler, _request(list(range(end))))
    pool = scheduler.kv_cache_manager.block_pool
    ends = {
        b.block_id: b.block_hash_num_tokens
        for b in pool.blocks
        if b.block_hash is not None and get_group_id(b.block_hash) == 0
    }
    held = _pop_uncached(scheduler)
    while pool.get_num_free_blocks():
        held += pool.get_new_blocks(1)
    order = [ends[b.block_id] for b in held if b.block_id in ends]
    assert order == list(range(160, 0, -BS))
    pool.free_blocks(held)


def test_evicted_keys_stay_in_the_pool_whose_store_reads_them():
    scheduler, kv_pool, state_pool = _split_pools()
    kv_pool.keep_evicted_keys = True
    tokens = [1] * (4 * BS + 1)
    victim = _turn(scheduler, tokens)
    kv = list(victim.blocks[0])
    keys = {block.block_id: block.block_hash for block in kv}
    kv_pool.get_new_blocks(kv_pool.free_block_queue.num_free_blocks + 1)
    assert not victim.alive
    assert _hit(scheduler, tokens) == 0
    # The last block was reused, and the others can still be stored.
    del keys[kv[-1].block_id]
    assert {i: info[0] for i, info in kv_pool.evicted_keys.items()} == keys
    assert not state_pool.evicted_keys


@pytest.mark.parametrize("nesting", [0, 1, 2])
@pytest.mark.parametrize("lazy", [False, True])
def test_free_queue_walker_uses_block_mode(lazy: bool, nesting: int):
    """LMCache's lazy offload stores the blocks it finds in the pool's free
    queue. A snapshot's idle blocks are not there, so it would store nothing."""
    transfer = {
        "kv_connector": _HybridMockKVConnector.__name__,
        "kv_connector_module_path": __name__,
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"lmcache.mp.lazy_offload": lazy},
    }
    for _ in range(nesting):
        transfer = {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": [transfer]},
        }
    config = pd_utils.create_vllm_config(
        kv_connector=None, disable_hybrid_kv_cache_manager=False
    )
    config.kv_transfer_config = KVTransferConfig(**transfer)
    config.cache_config.prefix_caching_mode = "auto"
    config._verify_prefix_caching_mode()
    assert config.cache_config.prefix_caching_mode == ("block" if lazy else "auto")
    if lazy:
        config.cache_config.prefix_caching_mode = "snapshot"
        with pytest.raises(ValueError, match="lmcache.mp.lazy_offload"):
            config._verify_prefix_caching_mode()


@pytest.mark.parametrize(
    ("layout", "dcp", "pmu"), [("mamba", 1, 8), ("kimi", 2, 8), ("fa2", 2, None)]
)
def test_keeping_evicted_keys_does_not_change_the_cache(layout, dcp, pmu):
    """They only stay on the block: under pressure every snapshot and hit is the
    same, and no evicted key serves a hit."""
    runs = []
    for keep in (False, True):
        trace = _pressure_trace(layout, dcp, pmu, lose_blocks=False)
        scheduler = next(trace)
        cache = _cache(scheduler)
        pool = scheduler.kv_cache_manager.block_pool
        pool.keep_evicted_keys = keep
        log: list = []
        kept = 0
        for scheduler in trace:
            log.append(sorted(cache.nodes))
            log.append([r.num_computed_tokens for r in scheduler.running])
            kept += bool(pool.evicted_keys)
        assert bool(kept) == keep
        check_cache(cache, quiescent=True)
        runs.append(log)
    assert runs[0] == runs[1]


@pytest.mark.parametrize("how", ["reuse", "invalidate", "reset"])
def test_remembered_keys_do_not_outlive_their_contents(how: str):
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    pool.keep_evicted_keys = True
    _run(scheduler, _request(list(range(161))))
    cached = {
        b.block_id: manager.get_block_hash_info(b.block_id)
        for b in pool.blocks
        if b.block_hash is not None
    }
    held = _pop_uncached(scheduler)
    held += pool.get_new_blocks(1)
    left = set(cached) - {b.block_id for b in held}
    assert left and not _cache(scheduler).nodes
    assert all(manager.get_block_hash_info(i) == cached[i] for i in left)
    assert _hit(scheduler, list(range(161))) == 0
    if how == "reuse":
        held += pool.get_new_blocks(pool.get_num_free_blocks())
    elif how == "invalidate":
        pool.evict_blocks(left)
    pool.free_blocks(held)
    if how == "reset":
        assert pool.reset_prefix_cache()
    assert all(manager.get_block_hash_info(i).block_hash is None for i in cached)


@pytest.mark.parametrize("evict_all", [False, True])
def test_growing_a_partial_block_keeps_its_evicted_keys(evict_all: bool):
    """Prefill saves snapshots at 32 and 64 in one attention block. A store can
    still want the first one's key after it was evicted and the block grew."""
    scheduler = _scheduler(
        [_fa_group(128), _mamba_group(block_size=32)],
        num_blocks=64,
        max_num_batched_tokens=32,
        retention_interval=None,
        prefix_match_unit=16,
    )
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    pool.keep_evicted_keys = True
    request = _request(list(range(81)), max_tokens=64)
    scheduler.add_request(request)
    for _ in range(8):
        _step(scheduler)
    block = manager.get_blocks(request.request_id).blocks[0][0]
    first = make_block_hash_with_group_id(request.block_hashes[1], 0)
    held = _pop_uncached(scheduler)
    held += pool.get_new_blocks(pool.get_num_free_blocks() if evict_all else 1)
    assert bool(block.cache_ref_cnt) != evict_all
    pool.free_blocks(held)
    while request.num_computed_tokens < 128:
        _step(scheduler)
    assert block.block_hash_num_tokens == 128
    assert first in pool.block_keys(block)


def test_umbp_lazy_store_sees_evicted_blocks():
    from tests.v1.kv_connector.umbp_test_utils import (
        _SchedulerHandle,
        _vllm_config,
        make_scheduler_output,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
        BlockIdentityCodec,
        UMBPNamespace,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
        UMBPStoreConnectorScheduler,
    )

    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=32)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    store = UMBPStoreConnectorScheduler(
        _vllm_config({"mode": "embedded", "lazy_offload": True}),
        scheduler.kv_cache_config,
        _SchedulerHandle({}),
        BlockIdentityCodec(UMBPNamespace("evicted")),
    )
    store.bind_kv_cache_manager(manager)
    request = _request(list(range(161)))
    _run(scheduler, request)
    # One allocation evicts the whole conversation and reuses its state.
    held = _pop_uncached(scheduler) + pool.get_new_blocks(1)
    assert not _cache(scheduler).nodes
    plans = store.build_connector_meta(make_scheduler_output()).store_plans
    assert {plan.key for plan in plans} >= {
        store.codec.key(key, 0) for key in request.block_hashes
    }
    pool.free_blocks(held)
    store.close()


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("first", ["writer"])
def test_sparse_extension_hit_while_pinned(replay: bool, first: str):
    scheduler = _scheduler([_fa_group(), _swa_group(2 * BS)], num_blocks=32)
    manager = scheduler.kv_cache_manager
    prompt = list(range(8 * BS))
    if replay:
        _run(scheduler, _request(prompt))
        manager.new_step_starts()

    writer, reader = _request(prompt), _request(prompt + [0])
    hit, length, _ = manager.get_computed_blocks(writer)
    assert length == (len(prompt) - BS if replay else 0)
    _allocate(scheduler, writer, len(prompt) - length, hit, local=length)
    manager.new_step_starts()
    shorter = _request(prompt[:-1]) if first == "shorter" else None
    if shorter is not None:
        # Releasing a separate reader of the parent changes its LRU age.
        hit, length, _ = manager.get_computed_blocks(shorter)
        assert length == len(prompt) - BS
        _allocate(scheduler, shorter, BS - 1, hit, local=length)
    hit, length, _ = manager.get_computed_blocks(reader)
    assert length == len(prompt)
    _allocate(scheduler, reader, 1, hit, local=length)

    if shorter is not None:
        manager.free(shorter)
    order = (writer, reader) if first == "writer" else (reader, writer)
    for request in order:
        manager.free(request)
    held = _pop_uncached(scheduler)
    held += manager.block_pool.get_new_blocks(1)
    assert _hit(scheduler, prompt + [0]) == len(prompt)
    manager.block_pool.free_blocks(held)
    check_cache(_cache(scheduler), quiescent=True)


@pytest.mark.parametrize("mode", ["snapshot", "block"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("hit", [32, 40])
def test_refused_load_keeps_the_local_hit(mode: str, is_async: bool, hit: int):
    """The connector offers more than the local hit, but the auxiliary outputs of
    the offer are missing. The request must resume from its local state, also if
    that is inside a block, and not from the boundary below, which has none."""
    scheduler = _load_scheduler(True, mode, prefix_match_unit=8)
    request = partial(_request, hash_block_size=8)
    _run(scheduler, request(list(range(hit + 2))))
    scheduler.connector.get_num_new_matched_tokens = lambda *_: (32, is_async)
    scheduler.aux_output_connector = InlineAuxOutputSchedulerConnector(
        scheduler.kv_cache_manager, 1000
    )
    # It needs no auxiliary outputs for the part that it hits locally.
    fork = request([*range(hit), *range(500, 540)], routed_experts_prompt_start=hit)
    scheduler.add_request(fork)
    (new,) = scheduler.schedule().scheduled_new_reqs
    assert new.num_computed_tokens == hit
    states = scheduler.kv_cache_manager.get_blocks(fork.request_id).blocks[1]
    assert not states[(hit - 1) // BS].is_null


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("layout", ["mamba", "kimi"])
def test_delayed_free_keeps_the_last_state(layout: str, mode: str):
    """The step in flight when a turn stops reaches the next boundary, whose KV is
    never cached. The connector frees the blocks later. The next turn must still
    resume from the state at the end of the turn."""
    scheduler = _load_scheduler(True, mode, groups=LAYOUTS[layout](), num_blocks=64)
    scheduler.connector.request_finished_all_groups = lambda *_: (True, None)
    request = _request(list(range(40)), max_tokens=24)
    scheduler.add_request(request)
    while not request.is_finished():
        _step(scheduler)
    request.num_computed_tokens += 1
    _step(scheduler, finished_sending={request.request_id})
    assert not scheduler.requests
    assert _hit(scheduler, [*request.all_token_ids, 1]) == 48
