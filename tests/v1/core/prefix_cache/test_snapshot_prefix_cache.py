# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--prefix-caching-mode snapshot`: the snapshot cache keeps every cached
block resumable (no dead KV), matches like block mode's finder, and stays
consistent with the block pool on every path that uncaches a block.

Every scenario checks the cache invariants after each step."""

import gc
import random
from collections import Counter
from collections.abc import Iterator
from math import gcd, lcm
from types import FunctionType, ModuleType

import pytest

from tests.v1.core.prefix_cache.snapshot_cache_utils import check_cache
from tests.v1.core.utils import (
    chunked_local_layer,
    create_scheduler,
    mamba_layer,
    new_kv_cache_group,
    new_kv_cache_layer,
    new_kv_cache_spec,
    new_mamba_layer,
    new_mamba_spec,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit import utils as pd_utils
from vllm.config import KVTransferConfig
from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool, Released
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_manager import SnapshotHit
from vllm.v1.core.kv_cache_utils import (
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    get_block_hash,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_cache_hit_alignment_tokens,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    HiSparseHostManager,
    SinkFullAttentionManager,
    SparseSlidingWindowManager,
)
from vllm.v1.core.snapshot_prefix_cache import (
    Snapshot,
    SnapshotCache,
    SnapshotKVCacheCoordinator,
    SnapshotLayout,
    SnapshotLRU,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    PrefixLookupGroup,
    prefix_lookup_groups,
)
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test

BS = 16


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


def _fa_group(block_size: int = BS, name: str = "attn") -> KVCacheGroup:
    return new_kv_cache_group(
        [name], new_kv_cache_layer(block_size=block_size, num_kv_heads=1, head_size=1)
    )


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


def _swa_group(
    window: int = 40, block_size: int = BS, name: str = "swa", **kwargs
) -> KVCacheGroup:
    return new_kv_cache_group(
        [name],
        sliding_window_layer(
            new_kv_cache_spec(block_size=block_size, num_kv_heads=1, head_size=1),
            window,
            **kwargs,
        ),
    )


def _chunked_group(chunk: int = 64) -> KVCacheGroup:
    return new_kv_cache_group(
        ["chunked"],
        chunked_local_layer(
            new_kv_cache_spec(block_size=BS, num_kv_heads=1, head_size=1), chunk
        ),
    )


def _dflash_group() -> KVCacheGroup:
    """A DFlash/DSpark drafter: a sliding window over context KV that
    allocations back only near the end of the request."""
    return new_kv_cache_group(
        ["drafter"],
        DFlashSlidingWindowManager.layer_config(
            new_kv_cache_spec(block_size=BS, num_kv_heads=1, head_size=1),
            sliding_window=40,
            num_speculative_tokens=3,
        ),
    )


@pytest.mark.parametrize(
    ("group", "hit", "length", "expected"),
    [
        (_fa_group(), 64, 80, (0, 4)),
        (_mamba_group(block_size=32), 48, 80, (1, 2)),
        (_swa_group(window=33), 64, 80, (2, 4)),
        (_swa_group(window=1), 64, 80, (4, 4)),
        (_swa_group(window=33, extra_retained_tokens=1), 64, 80, (1, 4)),
        (_chunked_group(), 64, 80, (4, 4)),
        (_chunked_group(), 80, 96, (4, 5)),
        (_dflash_group(), 64, 80, (2, 4)),
        (_dflash_group(), 64, 103, (4, 4)),
        (_dflash_group(), 56, 100, (4, 4)),
    ],
)
def test_required_context_block_range(group, hit, length, expected):
    (lookup,) = prefix_lookup_groups([group])
    assert lookup.get_required_context_block_range(hit, length) == expected


def _sparse_swa_group() -> KVCacheGroup:
    """A sliding window that snapshot mode does not classify."""
    return new_kv_cache_group(
        ["sparse_swa"],
        SparseSlidingWindowManager.layer_config(
            new_kv_cache_spec(block_size=BS, num_kv_heads=1, head_size=1),
            sliding_window=40,
        ),
    )


def _full_attention_subclass_group(manager_cls, **params) -> KVCacheGroup:
    """A full-attention spec under a `FullAttentionManager` subclass, which
    snapshot mode does not classify."""
    return new_kv_cache_group(
        ["fa_subclass"],
        manager_cls.layer_config(
            new_kv_cache_spec(block_size=BS, num_kv_heads=1, head_size=1), **params
        ),
    )


def _kimi_groups() -> list[KVCacheGroup]:
    """Kimi-K3.1's layout, scaled down: three KDA (Mamba-like) groups and an
    MLA group of the same block size, the one group DCP shards."""
    return [*(_mamba_group(f"kda{i}") for i in range(3)), _fa_group(name="mla")]


# Layouts every cache scenario runs on, except `fa`: a single cacheable
# full-attention group runs block mode, so `fa2` (two groups, as with an EAGLE
# drafter) keeps the cache. Window groups: sliding window (window of 3 blocks),
# chunked local, a short-conv-like window of one block that a request may not
# hit in the step that fills it (Inkling), a sliding window beside a Mamba
# state, and a sliding window that a hit replays instead of caching
# (DeepSeek-V4.1's bounded replay) beside two full-attention groups (as with a
# drafter).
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
    "swa+mamba": lambda: [_fa_group(), _swa_group(), _mamba_group()],
    "kimi": _kimi_groups,
    # The hash block (16) is below the Mamba block: hits inside it.
    "mamba32": lambda: [_fa_group(), _mamba_group(block_size=32)],
    "dflash": lambda: [_fa_group(), _dflash_group()],
    "swa-replay": lambda: [
        _fa_group(),
        _fa_group(name="attn2"),
        _swa_group(bounded_replay=True),
    ],
}
INDEX_LAYOUTS = [layout for layout in LAYOUTS if layout != "fa"]


def _scheduler(
    groups: list[KVCacheGroup],
    num_blocks: int,
    mode: str | None = "snapshot",
    max_num_batched_tokens: int = 8192,
    kv_transfer_config: KVTransferConfig | None = None,
    dcp: int = 1,
    prefix_match_unit: int | None = None,
    mamba_shared_prefix_checkpoint: bool = False,
    num_hash_lookahead_tokens: int = 0,
    **kwargs,
) -> Scheduler:
    """A scheduler over `groups`, built as `create_scheduler` and the engine
    core build one (DCP scales the sharded groups' blocks). Requests must
    hash at `_hash_block_size(scheduler)`, with its hash lookahead."""
    base = create_scheduler(
        enable_prefix_caching=True,
        block_size=BS,
        num_blocks=num_blocks,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        **kwargs,
    )
    vllm_config = base.vllm_config
    if mode is not None:
        vllm_config.cache_config.prefix_caching_mode = mode  # type: ignore[assignment]
    vllm_config.cache_config.prefix_match_unit = prefix_match_unit
    vllm_config.cache_config.enable_mamba_shared_prefix_checkpoint = (
        mamba_shared_prefix_checkpoint
    )
    vllm_config.parallel_config.decode_context_parallel_size = dcp
    vllm_config.num_hash_lookahead_tokens = num_hash_lookahead_tokens
    if kv_transfer_config is not None:
        vllm_config.kv_transfer_config = kv_transfer_config
    block_sizes = [g.block_size * (dcp if g.dcp_sharded else 1) for g in groups]
    scheduler_block_size = lcm(*block_sizes)
    hash_block_size = prefix_match_unit or gcd(*block_sizes)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        # The engine default: keep only the semantic save points.
        prefix_cache_retention_interval=0,
    )
    kv_cache_config.hash_block_size = hash_block_size
    kv_cache_config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
    )
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=base.structured_output_manager,
        block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        collect_stats=True,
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
    cache_salt: str | None = None,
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
        cache_salt=cache_salt,
    )


def _step(
    scheduler: Scheduler,
    check: bool = True,
    abort: Request | None = None,
    **kv_connector_output,
) -> tuple[SchedulerOutput, dict[str, dict | None]]:
    """Run one step; every request that reached its end samples token 7 and,
    verifying drafts, accepts the first one only. Running requests then get
    drafts of token 7. `abort` is aborted while the step runs, between
    `schedule()` and `update_from_output()`. `kv_connector_output` fills the
    step's `KVConnectorOutput`. Returns the scheduler output and the
    `kv_transfer_params` of each finished request."""
    check = check and isinstance(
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
    finished = {}
    outputs = scheduler.update_from_output(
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
    for eco in outputs.values():
        for out in eco.outputs:
            if out.finish_reason is not None:
                finished[out.request_id] = out.kv_transfer_params
    if scheduler.num_spec_tokens:
        running = [r.request_id for r in scheduler.running]
        draft_ids = [[7] * scheduler.num_spec_tokens for _ in running]
        scheduler.update_draft_token_ids(DraftTokenIds(running, draft_ids))
    if check:
        check_cache(_cache(scheduler))
    return output, finished


def _drain(scheduler: Scheduler, max_steps: int = 1000) -> None:
    for _ in range(max_steps):
        if not scheduler.requests:
            break
        _step(scheduler)
    assert not scheduler.requests
    if isinstance(scheduler.kv_cache_manager.coordinator, SnapshotKVCacheCoordinator):
        check_cache(_cache(scheduler), quiescent=True)


def _run(scheduler: Scheduler, *requests: Request) -> None:
    for request in requests:
        scheduler.add_request(request)
    _drain(scheduler)


def _hit(scheduler: Scheduler, tokens: list[int]) -> int:
    request = _request(tokens, hash_block_size=_hash_block_size(scheduler))
    _, num_hit, _ = scheduler.kv_cache_manager.get_computed_blocks(request)
    return num_hit


@pytest.mark.parametrize("hybrid", [True, False])
def test_cache_salt_separates_snapshots(hybrid: bool):
    """A snapshot keys the block hashes, so a `cache_salt` hits only its own
    salt's snapshots, as in block mode."""
    groups = LAYOUTS["mamba" if hybrid else "fa2"]()
    tokens = list(range(53))
    hits = {}
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(groups, num_blocks=48, mode=mode)
        _run(scheduler, _request(tokens, cache_salt="a"))
        hits[mode] = []
        for salt in ("a", "b", None):
            request = _request(tokens, cache_salt=salt)
            _, num_hit, _ = scheduler.kv_cache_manager.get_computed_blocks(request)
            hits[mode].append(num_hit)
    assert hits["snapshot"] == hits["block"]
    assert hits["snapshot"][0] > 0 and hits["snapshot"][1:] == [0, 0]


def _queue(scheduler: Scheduler) -> list[int]:
    pool = scheduler.kv_cache_manager.block_pool
    return [b.block_id for b in pool.free_block_queue.iter_blocks_after(None)]


def _hashed(scheduler: Scheduler) -> set[int]:
    pool = scheduler.kv_cache_manager.block_pool
    return {b.block_id for b in pool.blocks if b.block_hash is not None}


# No dead KV.


@pytest.mark.parametrize("in_flight", [False, True])
def test_no_dead_kv_after_abort_mid_prefill(in_flight: bool):
    """A hybrid request aborted between prefill chunks hashed full-attention
    blocks but saved no state. Block mode keeps them cached although no
    request can resume from them; snapshot mode returns them uncached to the
    queue head. In flight: the abort lands while the step computing the
    chunk runs, and a KV-loading connector with overlapping steps (pipeline
    parallelism) defers the free of its blocks until the step ends."""
    prompt = list(range(100))
    hashed = {}
    for mode in ("block", "snapshot"):
        scheduler = _load_scheduler(
            True,
            mode,
            num_blocks=64,
            max_num_batched_tokens=48,
            pipeline_parallel_size=2 if in_flight else 1,
        )
        assert scheduler.defer_block_free == in_flight
        request = _request(prompt, max_tokens=4)
        scheduler.add_request(request)
        output, _ = _step(scheduler, abort=request if in_flight else None)
        assert request.num_computed_tokens == 48
        (new_req,) = output.scheduled_new_reqs
        table = list(new_req.block_ids[0])
        if not in_flight:
            scheduler.finish_requests(
                request.request_id, RequestStatus.FINISHED_ABORTED
            )
        hashed[mode] = _hashed(scheduler)
        if mode == "snapshot":
            check_cache(_cache(scheduler), quiescent=True)
            # Uncached, so the request's blocks are handed out first.
            assert set(table) <= set(_queue(scheduler)[: len(table) + 1])
        assert _hit(scheduler, prompt) == 0
    assert hashed["block"] == set(table[:3])
    assert hashed["snapshot"] == set()


def test_no_dead_kv_after_decode():
    """Prompt and decode save states at 48 and 64; everything cached is
    resumable, and the blocks past the last state are uncached."""
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=64)
    prompt = list(range(53))
    request = _request(prompt, max_tokens=20)
    _run(scheduler, request)
    cache = _cache(scheduler)
    assert sorted(n.position for n in cache.nodes.values()) == [48, 64]
    assert all(n.state is not None for n in cache.nodes.values() if not n.children)
    assert _hit(scheduler, prompt + [7] * 19 + [1]) == 64
    assert _hit(scheduler, prompt + [1]) == 48
    # Pressure: every free block can be handed out, and the cache follows.
    pool = scheduler.kv_cache_manager.block_pool
    blocks = pool.get_new_blocks(pool.get_num_free_blocks())
    check_cache(cache)
    assert not cache.nodes
    pool.free_blocks(blocks)
    check_cache(cache, quiescent=True)


@pytest.mark.parametrize("aborted", [True, False])
def test_hybrid_fork_hits_after_an_open_tail(aborted: bool):
    """Hits of block vs snapshot mode on one request sequence (the open-tail
    case of 'Hits compared with block mode'). R1 stops 6 blocks past its last
    state (none): aborted mid-prefill. Then forks R2, R3, R4 share its first
    100 tokens. Block mode: R2 finds R1's dead KV and saves a state at the
    junction 96, which R3 hits. Snapshot mode freed that KV, so R3 saves the
    junction state from R2's live KV and only R4 hits it: one request hits
    shallower, by junction - R1's last state. A finished R1 keeps its KV up
    to its last state (128) in a snapshot and leaves less than a block past
    it, so R2 saves the junction state in both modes (see
    `test_full_attention_past_a_coarse_state_is_kept` for a state block
    larger than the full-attention block)."""
    shared = list(range(100))
    hits = {}
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(
            [_fa_group(), _mamba_group()],
            num_blocks=128,
            mode=mode,
            max_num_batched_tokens=48,
        )
        r1 = _request(shared + list(range(500, 540)), max_tokens=20)
        if aborted:
            scheduler.add_request(r1)
            _step(scheduler)
            _step(scheduler)
            assert r1.num_computed_tokens == 96
            scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            _run(scheduler, r1)
        hits[mode] = []
        for user in range(4):
            prompt = shared + [1000 + user] * 40
            hits[mode].append(_hit(scheduler, prompt))
            _run(scheduler, _request(prompt))
    if aborted:
        assert hits["block"] == [0, 96, 96, 96]
        assert hits["snapshot"] == [0, 0, 96, 96]
    else:
        assert hits["block"] == hits["snapshot"] == [0, 96, 96, 96]


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_full_attention_past_a_coarse_state_is_kept(mode: str):
    """Mamba block 32 over 16-token full-attention blocks: R0 finishes at 81
    computed tokens, its last state at 64 (the 32-token grid). Its
    full-attention block [64, 80) stays cached, so R1, which continues R0's
    history, saves a shared-prefix state at 80, and R2, forking from R1
    there, hits 80."""
    scheduler = _scheduler(
        LAYOUTS["mamba32"](),
        num_blocks=400,
        mode=mode,
        mamba_shared_prefix_checkpoint=True,
    )
    history = list(range(1000, 1078))
    _run(scheduler, _request(history, max_tokens=4))
    history += [7] * 3
    _run(scheduler, _request(history + list(range(2000, 2038))))
    assert _hit(scheduler, history + list(range(3000, 3020))) == 80


@pytest.mark.parametrize("layout", ["swa", "conv", "swa+mamba"])
def test_window_layout_keeps_the_decode_crossed_window(layout: str):
    """A finished request saves its windows at its last scheduler block, as
    Mamba keeps its decode-crossed state, so the next turn hits the end of
    the previous turn's decode (block mode: the prompt end, 32, and only
    the turn after it hits 96)."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=400)
    prompt = list(range(40))
    _run(scheduler, _request(prompt, max_tokens=60))
    assert _hit(scheduler, prompt + [7] * 60 + list(range(1000, 1030))) == 96


@pytest.mark.parametrize("window", [32, 33, 34, 128])
def test_first_complete_window_after_gap(window: int):
    """An absent earlier window must not hide the first usable boundary."""
    scheduler = _scheduler([_fa_group(), _swa_group(window=window)], num_blocks=400)
    prompt = list(range(257))
    _run(scheduler, _request(prompt))
    cache = _cache(scheduler)
    assert any(n.position == 256 and n.state is not None for n in cache.nodes.values())
    assert _hit(scheduler, prompt) == 256
    check_cache(cache, quiescent=True)


# Eviction by snapshot.


def _pop_uncached(scheduler: Scheduler) -> list:
    """Hand out every uncached free block, so the next pop needs a victim."""
    pool = scheduler.kv_cache_manager.block_pool
    return pool.get_new_blocks(pool.free_block_queue.num_free_blocks)


def test_hybrid_victim_with_children_drops_only_its_state():
    """Chain N1 -> N2, N1 older. One block: N1 becomes KV-only (its KV backs
    N2). One more: N2 is freed and the free cascades to N1."""
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=32)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    prompt = list(range(69))
    _run(scheduler, _request(prompt[:37]))
    _run(scheduler, _request(prompt))
    n1, n2 = sorted(cache.nodes.values(), key=lambda n: n.position)
    assert (n1.position, n2.position, n2.parent) == (32, 64, n1)
    assert list(cache.eviction.lru) == [n1, n2]
    assert n1.state is not None
    (state,) = n1.state

    num_free = pool.get_num_free_blocks()
    held = _pop_uncached(scheduler)
    held += pool.get_new_blocks(1)
    check_cache(cache)
    assert n1.alive and n1.state is None and n2.alive
    assert state in held
    assert _hit(scheduler, prompt[:37]) == 0
    assert _hit(scheduler, prompt) == 64

    held += pool.get_new_blocks(1)
    check_cache(cache)
    assert not cache.nodes
    assert not _hashed(scheduler)
    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == num_free


def test_full_attention_evicts_leaves_in_lru_order():
    """Leaves only; a parent that becomes a leaf goes before newer nodes; a
    chain touched again moves behind the others."""
    scheduler = _scheduler(LAYOUTS["fa2"](), num_blocks=63)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    a = list(range(49))
    b = list(range(1000, 1033))

    def eviction_order() -> list[tuple[int, int]]:
        positions = {}
        for node in cache.nodes.values():
            positions[node.key] = (node.chain()[0].key == key_a, node.position)
        order = []
        while cache.nodes:
            before = set(cache.nodes)
            # A node holds a block of each group.
            held.extend(pool.get_new_blocks(2))
            check_cache(cache)
            (gone,) = before - set(cache.nodes)
            order.append(positions[gone])
        return order

    _run(scheduler, _request(a), _request(b))
    key_a = min(
        (n for n in cache.nodes.values() if n.parent is None),
        key=lambda n: n.blocks[0][0].block_id,
    ).key
    held = _pop_uncached(scheduler)
    # `a` finished first: its chain goes first, tail first.
    a_first = [(True, 48), (True, 32), (True, 16), (False, 32), (False, 16)]
    assert eviction_order() == a_first
    pool.free_blocks(held)

    _run(scheduler, _request(a), _request(b))
    _run(scheduler, _request(a))
    held = _pop_uncached(scheduler)
    assert eviction_order() == a_first[3:] + a_first[:3]
    pool.free_blocks(held)
    check_cache(_cache(scheduler), quiescent=True)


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


@pytest.mark.parametrize("layout", INDEX_LAYOUTS)
def test_nodes_form_no_reference_cycle(layout: str):
    """Nodes are hidden from the cyclic GC, so a cycle through one would
    leak: after multi-turn sessions under eviction, no node reaches itself."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=48)
    prompts = _sessions(random.Random(0), 20)
    for i in range(0, len(prompts), 2):
        _run(scheduler, *(_request(p, max_tokens=5) for p in prompts[i : i + 2]))
    nodes = _cache(scheduler).nodes.values()
    assert nodes
    assert not any(_reaches_itself(node) for node in nodes)


@pytest.mark.parametrize(
    ("layout", "mode", "num_blocks"), [("fa", "block", 20), ("fa2", "snapshot", 39)]
)
def test_request_ending_inside_the_tree_refreshes_its_prefix(
    layout: str, mode: str, num_blocks: int
):
    """A request that ends on a snapshot with children (`a` plus one token)
    makes `a` the most recently used prefix, in block mode (one group) and in
    the index: under pressure `a`'s child goes, then `b`, and `a` stays. Block
    mode on two groups evicts group by group, so its hits differ there."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=num_blocks, mode=mode)
    a = list(range(64))
    b = list(range(5000, 5064))
    _run(scheduler, _request(a + list(range(1000, 1033))))
    _run(scheduler, _request(b + [1]))
    _run(scheduler, _request(a + [2]))
    _run(scheduler, _request(list(range(9000, 9177))))
    assert (_hit(scheduler, a + [3]), _hit(scheduler, b + [3])) == (64, 48)


def test_hybrid_state_is_ranked_by_its_own_uses():
    """Victim order vector (hybrid): a state is touched only when a request
    lets go of it, as block mode refreshes only the state blocks a request
    held. The system prompt state `s`, used once and then only passed through by later
    turns, goes first; each session's states follow by their own last use."""
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=48)
    cache = _cache(scheduler)
    system = list(range(32))
    _run(scheduler, _request(system + [1]))
    labels = {}
    for turn in range(2):
        for name, base in (("a", 1000), ("b", 2000), ("c", 3000)):
            prompt = system + list(range(base, base + 16 * (turn + 1))) + [0]
            request = _request(prompt)
            _run(scheduler, request)
            labels[cache.nodes[request.block_hashes[2 + turn]]] = f"{name}{turn + 1}"
    (s,) = (n for n in cache.nodes.values() if n.parent is None)
    assert s.position == 32 and len(s.children) == 3
    labels[s] = "s"
    assert [labels[n] for n in cache.eviction.lru] == [
        "s",
        "a1",
        "a2",
        "b1",
        "b2",
        "c1",
        "c2",
    ]
    order = _eviction_order(scheduler, labels)
    assert order == ["s", "a1", "a2", "b1", "b2", "c1", "c2"]


def _eviction_order(scheduler: Scheduler, labels: dict[Snapshot, str]) -> list[str]:
    """Under pressure, the labels of the nodes in the order they lose what a
    request resumes from: their state (hybrid) or the node (full attention)."""
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)

    def resumable(node: Snapshot) -> bool:
        return node.alive and (not cache.hybrid or node.state is not None)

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
    pos = (len(tokens) - 1) // BS * BS
    return _cache(scheduler).nodes[request.block_hashes[pos // BS - 1]]


@pytest.mark.parametrize("layout", ["mamba", "full", "swa"])
def test_superseded_turn_goes_first(layout: str):
    """Block mode's hybrid rule (`MambaManager._deprioritize_superseded_state`): a
    finished turn keeps its state and the one it resumed from (a fallback);
    the state before goes ahead of every other victim, here an older session
    `b`, first superseded first. Without a Mamba group, as in block mode, no
    snapshot goes ahead of LRU order."""
    extra = {
        "mamba": [_mamba_group()],
        "full": [_fa_group(name="attn2")],
        "swa": [_swa_group()],
    }[layout]
    groups = [_fa_group(), *extra]
    scheduler = _scheduler(groups, num_blocks=48)
    cache = _cache(scheduler)
    labels = {_turn(scheduler, list(range(5000, 5037))): "b"}
    for name, base in (("a", 0), ("c", 1000)):
        for turn, end in enumerate((37, 53, 69)):
            node = _turn(scheduler, list(range(base, base + end)))
            labels[node] = f"{name}{turn + 1}"
    if layout != "mamba":
        assert not cache.eviction.deprioritized and not cache.eviction.tips
    order = _eviction_order(scheduler, labels)
    assert (
        order
        == {
            "mamba": ["a1", "c1", "b", "a2", "a3", "c2", "c3"],
            "full": ["b", "a3", "a2", "a1", "c3", "c2", "c1"],
            "swa": ["b", "a3", "a2", "a1", "c3", "c2", "c1"],
        }[layout]
    )


def test_fork_point_is_not_deprioritized():
    """A state two requests resumed from (a fork, `a1` -> `x2`, `y2`) stays in
    LRU order when a branch moves on (`x3`), as in block mode."""
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=48)
    cache = _cache(scheduler)
    a = list(range(32))
    x = a + list(range(1000, 1037))
    labels = {_turn(scheduler, list(range(5000, 5037))): "b"}
    labels[_turn(scheduler, a + [1] * 5)] = "a1"
    labels[_turn(scheduler, x[:53])] = "x2"
    labels[_turn(scheduler, a + [2] * 21)] = "y2"
    labels[_turn(scheduler, x)] = "x3"
    assert not cache.eviction.deprioritized
    assert _eviction_order(scheduler, labels) == ["b", "a1", "y2", "x2", "x3"]


@pytest.mark.parametrize("preempted", [False, True])
def test_unfinished_turn_supersedes_nothing(preempted: bool):
    """Only a finished request moves the tip chain, as in block mode: a third
    turn that is aborted or preempted after its prefill deprioritizes
    nothing."""
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=48)
    cache = _cache(scheduler)
    a = list(range(69))
    _turn(scheduler, a[:37])
    _turn(scheduler, a[:53])
    tips = dict(cache.eviction.tips)
    request = _request(a, max_tokens=8)
    scheduler.add_request(request)
    _step(scheduler)
    (tip,) = [n for n in cache.nodes.values() if n.pins]
    assert tip.position == 64
    if preempted:
        scheduler.running.remove(request)
        scheduler._preempt_request(request, 0.0)
    else:
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    check_cache(cache)
    assert cache.eviction.tips == tips and not cache.eviction.deprioritized
    _drain(scheduler)


# Matches equal block mode's finder on the same pool.


def _oracle(scheduler: Scheduler):
    """Block mode's coordinator for this layout, reading the snapshot pool, with
    the snapshot coordinator's DCP size and partial hits."""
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
                base = base[: rng.randrange(len(base) + 1)]  # fork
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
    *((layout, 1, None) for layout in INDEX_LAYOUTS),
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
    hbs = _hash_block_size(scheduler)
    lookahead = scheduler.num_hash_lookahead_tokens
    coordinator = scheduler.kv_cache_manager.coordinator
    assert isinstance(coordinator, SnapshotKVCacheCoordinator)
    oracle = _oracle(scheduler)
    prompts = _trace_prompts(rng, 40)
    for i in range(0, len(prompts), 3):
        _run(
            scheduler,
            *(
                _request(
                    p,
                    max_tokens=9 if spec else 3,
                    hash_block_size=hbs,
                    num_hash_lookahead_tokens=lookahead,
                )
                for p in prompts[i : i + 3]
            ),
        )
        for probe in rng.sample(prompts, 8):
            request = _request(
                probe + [1], hash_block_size=hbs, num_hash_lookahead_tokens=lookahead
            )
            max_len = request.get_max_cache_hit_length()
            hashes = request.block_hashes
            _, expected, expected_junction = oracle.find_longest_cache_hit(
                hashes, max_len, request.num_tokens
            )
            _, hit, junction = coordinator.find_longest_cache_hit(hashes, max_len)
            assert (hit, junction) == (expected, expected_junction)


@pytest.mark.parametrize("unit", [8, 16])
def test_snapshot_hit_skips_earlier_hashes(unit: int):
    """An exact hit needs only the last hash, even inside an attention block."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=128, prefix_match_unit=unit)
    end = 64 + unit
    prompt = list(range(end + 1))
    _run(scheduler, _request(prompt, hash_block_size=unit))
    request = _request(prompt, hash_block_size=unit)
    coordinator = scheduler.kv_cache_manager.coordinator
    expected, hit, _ = coordinator.find_longest_cache_hit(request.block_hashes, end)
    assert hit == end

    reads = []

    class Hashes(list):
        def __getitem__(self, index):
            reads.append(index)
            return super().__getitem__(index)

    hashes = Hashes(request.block_hashes)
    blocks, hit, extra = coordinator.find_longest_cache_hit(hashes, end)
    assert (hit, extra) == (end, 0)
    assert blocks == expected
    assert set(reads) == {len(hashes) - 1}


@pytest.mark.parametrize(("layout", "unit"), [("mamba", 16), ("swa", 16), ("mamba", 8)])
def test_exact_snapshot_hit_uses_held_blocks(layout: str, unit: int, monkeypatch):
    """An indexed prefix already has its KV and state, including a partial tail."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=128, prefix_match_unit=unit)
    end = 64 + unit
    prompt = list(range(end + 1))
    _run(scheduler, _request(prompt, hash_block_size=unit))
    request = _request(prompt, hash_block_size=unit)
    cache = _cache(scheduler)
    node = cache.nodes[request.block_hashes[-1]]
    assert node.state is not None

    def unexpected_lookup(*args):
        pytest.fail("A snapshot hit looked up a physical copy by hash")

    monkeypatch.setattr(
        scheduler.kv_cache_manager.block_pool.cached_block_hash_to_block,
        "get_one_block",
        unexpected_lookup,
    )
    hit, length, _ = scheduler.kv_cache_manager.get_computed_blocks(request)
    assert isinstance(hit, SnapshotHit)
    assert hit.snapshot is node and not node.pins
    assert (hit.num_tokens, hit.extra) == (length, 0) == (end, 0)
    blocks = hit.blocks
    assert blocks[0][-1] is node.blocks[0][-1]
    assert [b.block_id for b in blocks[1] if not b.is_null] == [
        b.block_id for b in node.state
    ]
    cache.acquire(request.request_id, hit)
    assert cache.reqs[request.request_id].current_snapshot is node and node.pins == 1
    scheduler.kv_cache_manager.block_pool.release_cache_held(
        cache.finish_request(request)
    )
    check_cache(cache, quiescent=True)


def _sessions(
    rng: random.Random,
    num: int,
    system_len: int = 70,
    max_message: int = 60,
    max_len: int = 300,
) -> list[list[int]]:
    """Prompts of multi-turn sessions over one shared system prompt: each turn
    is the previous one, its output and a new user message."""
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


@pytest.mark.parametrize(
    ("layout", "dcp", "pmu"),
    [("kimi", 2, None), ("kimi", 4, None), ("kimi", 2, 8), ("mamba32", 1, None)],
)
@pytest.mark.parametrize("budget", ["block", "sub-block"])
@pytest.mark.parametrize("num_blocks", [512, 80])
def test_sub_block_multi_turn_trace(
    layout: str, dcp: int, pmu: int | None, budget: str, num_blocks: int
):
    """Snapshots inside a block (Kimi's layout under DCP, a prefix match unit,
    a Mamba block above the hash block): multi-turn sessions, with a step
    budget of one scheduler block or below it (Kimi: 8192 tokens, a
    10240-token block), with and without memory pressure. The cache
    invariants hold after every step, and once drained every cached block
    and key is resumable."""
    scheduler = _scheduler(
        LAYOUTS[layout](), num_blocks=num_blocks, dcp=dcp, prefix_match_unit=pmu
    )
    scheduler_block = scheduler.block_size
    scheduler.max_num_scheduled_tokens = (
        scheduler_block if budget == "block" else scheduler_block * 3 // 4
    )
    assert _cache(scheduler).sub_block
    hbs = _hash_block_size(scheduler)
    prompts = _sessions(random.Random(dcp), 30)
    for i in range(0, len(prompts), 3):
        _run(
            scheduler,
            *(
                _request(p, max_tokens=5, hash_block_size=hbs)
                for p in prompts[i : i + 3]
            ),
        )
        assert _hit(scheduler, prompts[i] + [7] * 4 + [1]) > 0


def _hits(scheduler: Scheduler, prompts: list[list[int]]) -> list[int]:
    """Run `prompts`, two at a time; the local hit of each at admission."""
    hbs = _hash_block_size(scheduler)
    stats = []
    for i in range(0, len(prompts), 2):
        requests = [
            _request(p, max_tokens=4, hash_block_size=hbs) for p in prompts[i : i + 2]
        ]
        stats += [r.prefill_stats for r in requests]
        _run(scheduler, *requests)
    return [s.num_local_cached_tokens for s in stats if s is not None]


@pytest.mark.parametrize("dcp", [4, 8])
@pytest.mark.parametrize("budget", ["block", "sub-block"])
def test_kimi_hits_at_least_block_mode(dcp: int, budget: str):
    """CPU simulation of Kimi-K3.1 at DCP, scaled down (16-token hash and KDA
    blocks, an MLA block of 16 x dcp tokens): multi-turn sessions without
    memory pressure hit, request by request, at least as deep as in block
    mode, which hits at every hash block inside the MLA block. Deeper only at
    a state saved inside an MLA block that block mode has not cached up to
    it."""
    hits = {}
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(_kimi_groups(), num_blocks=4096, mode=mode, dcp=dcp)
        scheduler_block = scheduler.block_size
        scheduler.max_num_scheduled_tokens = (
            scheduler_block if budget == "block" else scheduler_block * 4 // 5
        )
        prompts = _sessions(random.Random(0), 60, 300, 200, 1500)
        hits[mode] = _hits(scheduler, prompts)
    assert all(s >= b for s, b in zip(hits["snapshot"], hits["block"]))
    # Most hits end inside an MLA block.
    assert sum(h % (BS * dcp) != 0 for h in hits["block"]) > len(hits["block"]) // 2


def test_tail_block_shared_with_a_deeper_snapshot():
    """Kimi's layout at DCP 4: a 64-token MLA block over 16-token hash and
    KDA blocks. A 41-token prompt saves states at 32 (its last hash boundary,
    inside MLA block 0) and, decoding, at 64. The snapshot at 32 ends in block
    0 under the key at 32; the one at 64 holds the same block under its full
    key. Both resume, as in block mode; under pressure the state at 32 goes
    first, then 64 and the KV-only 32 with it."""
    prompt = list(range(41))
    probes = [prompt[:33] + [9999] * 8, prompt + [7] * 29 + [1]]
    hits = {}
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(_kimi_groups(), num_blocks=64, mode=mode, dcp=4)
        _run(scheduler, _request(prompt, max_tokens=30))
        hits[mode] = [_hit(scheduler, p) for p in probes]
    assert hits["block"] == hits["snapshot"] == [32, 64]

    cache = _cache(scheduler)
    n32, n64 = sorted(cache.nodes.values(), key=lambda n: n.position)
    assert (n32.position, n64.position, n64.parent) == (32, 64, n32)
    (block,) = n32.blocks[3]
    assert n64.blocks[3] == [block]
    assert block.cache_ref_cnt == 2
    assert block.block_hash_num_tokens == 64
    assert make_block_hash_with_group_id(n32.key, 3) in cache.pool.block_keys(block)
    assert _eviction_order(scheduler, {n32: "32", n64: "64"}) == ["32", "64"]
    assert not _hashed(scheduler)


@pytest.mark.parametrize("dcp", [2, 4])
def test_state_inside_a_full_attention_block_is_kept(dcp: int):
    """Kimi's layout at DCP: a 48-token prompt saves a state at 48, inside an
    MLA block that block mode keys only at the prompt's reusable boundary (32).
    Snapshot mode keys the request's block at 48 too, so the state resumes
    at once; block mode hits it only after a longer prompt caches the whole
    block, and then both modes hit it."""
    prompt = list(range(1000, 1200))
    probes = [prompt[:48] + [5] * 20, prompt[:150] + [5] * 20]
    hits = {}
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(_kimi_groups(), num_blocks=4096, mode=mode, dcp=dcp)
        _run(scheduler, _request(prompt[:48], max_tokens=2))
        first = _hit(scheduler, probes[0])
        _run(scheduler, _request(prompt, max_tokens=2))
        hits[mode] = [first, _hit(scheduler, probes[1])]
    assert hits == {"block": [32, 48], "snapshot": [48, 48]}


def test_partial_snapshot_event_describes_the_checkpoint_prefix():
    """The MLA block spans 64 tokens, but the checkpoint ends at 48."""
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


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_window_hit_from_blocks_two_requests_cached(mode: str):
    """Sliding window 40: R1 (80 tokens) caches window blocks 1 to 4 at its
    save points, R2 (R1's first 40 tokens) blocks 0 and 1. A request sharing
    R1's first 48 tokens hits 48, from R2's block 0 and R1's block 2, as
    block mode combines them."""
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=400, mode=mode)
    prompt = list(range(1000, 1080))
    _run(scheduler, _request(prompt))
    _run(scheduler, _request(prompt[:40]))
    assert _hit(scheduler, prompt[:48] + [1]) == 48


def test_window_probe_borrows_until_allocation():
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=400)
    prompt = list(range(1000, 1080))
    probe = prompt[:48] + [1]
    _run(scheduler, _request(prompt))
    assert _hit(scheduler, probe) < 48
    _run(scheduler, _request(prompt[:40]))
    cache = _cache(scheduler)
    before = list(cache.eviction.lru)
    request = _request(probe)
    manager = scheduler.kv_cache_manager
    hit, length, _ = manager.get_computed_blocks(request)
    assert isinstance(hit, SnapshotHit) and length == 48
    assert hit.snapshot and hit.snapshot.key not in cache.nodes
    assert list(cache.eviction.lru) == before
    check_cache(cache, quiescent=True)
    assert manager.allocate_slots(request, 1, new_computed_blocks=hit) is not None
    node = cache.nodes[hit.snapshot.key]
    assert node.pins == 1 and node.state is not None
    assert [b.block_hash_num_tokens for b in node.state] == [16, 32, 48]
    request.num_computed_tokens = request.num_tokens
    manager.free(request)
    assert _hit(scheduler, probe) == 48
    check_cache(cache, quiescent=True)


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_session_window_takes_another_request_s_copy(mode: str):
    """Sliding window 40: a streaming session decodes past window block 6
    ([96, 112)) without caching it; then F, whose prompt ends at 112,
    caches its own copy. The session's next turn ends at 152 and saves its
    window at 144 (blocks 6 to 8) from F's copy and its own blocks 7, 8."""
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=400, mode=mode)

    def add(tokens: list[int], resumable: bool) -> None:
        scheduler.add_request(
            Request(
                request_id="session",
                prompt_token_ids=tokens,
                sampling_params=SamplingParams(max_tokens=2, ignore_eos=True),
                pooling_params=None,
                block_hasher=get_request_block_hasher(BS, sha256),
                resumable=resumable,
            )
        )

    def run_until(done) -> None:
        while not done():
            _step(scheduler)

    def paused() -> bool:
        return session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    add(list(range(1000, 1111)), resumable=True)
    session = scheduler.requests["session"]
    run_until(paused)
    fork = _request(list(session.all_token_ids)[:112] + [1])
    scheduler.add_request(fork)
    run_until(lambda: fork.request_id not in scheduler.requests)
    add(list(range(5000, 5040)), resumable=True)
    run_until(paused)
    assert session.num_prompt_tokens == 152
    assert _hit(scheduler, list(session.prompt_token_ids or ()) + [9]) == 144
    add([1], resumable=False)
    _drain(scheduler)


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_drafter_reads_only_before_the_request_end(mode: str, monkeypatch):
    """DFlash/DSpark drafter (window 40): a 100-token request caches drafter
    KV only near its end. A 100-token request sharing its first 80 tokens
    reads drafter blocks only from 61 on, which are cached, and hits 80."""
    scheduler = _scheduler(LAYOUTS["dflash"](), num_blocks=400, mode=mode)
    prompt = list(range(100))
    _run(scheduler, _request(prompt, max_tokens=4))
    if mode == "snapshot":
        pool = scheduler.kv_cache_manager.block_pool
        lookup = pool.get_cached_block
        reads = []

        def read(key, gids):
            if gids == [1]:
                reads.append(key)
            return lookup(key, gids)

        monkeypatch.setattr(pool, "get_cached_block", read)
    assert _hit(scheduler, prompt[:80] + [5] * 20) == 80
    if mode == "snapshot":
        # The two cached draft blocks are fetched once each, including validation.
        assert len(reads) == len(set(reads)) == 2


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_drafter_blocks_under_an_existing_snapshot_are_kept(mode: str):
    """DFlash/DSpark drafter (window 40) over a 70-token system prompt. R1
    (125 tokens) caches full attention past 64 but drafter KV only near its
    end. R2 (96 tokens) hits 48 and caches drafter block 3 ([48, 64)) below
    R1's snapshot at 64, which keeps it. A third 96-token request reads
    drafter blocks from 57 on and hits 64."""
    scheduler = _scheduler(LAYOUTS["dflash"](), num_blocks=400, mode=mode)
    system = list(range(70))
    _run(scheduler, _request(system + list(range(1000, 1055))))
    assert _hit(scheduler, system + list(range(2000, 2026))) == 48
    _run(scheduler, _request(system + list(range(2000, 2026))))
    assert _hit(scheduler, system + list(range(3000, 3026))) == 64


@pytest.mark.parametrize(
    ("groups", "hybrid"),
    [
        (lambda: [_fa_group(), _dflash_group()], False),
        (lambda: [_fa_group(), _swa_group(), _dflash_group()], True),
    ],
)
def test_drafter_window_is_not_a_state(groups, hybrid: bool):
    """A snapshot keeps a window state for a sliding window, not for a
    DFlash/DSpark drafter's window."""
    assert _cache(_scheduler(groups(), num_blocks=400)).hybrid == hybrid


# Eviction reaches pinned snapshots last.


def test_pinned_tip_states_go_last():
    """A running request's retired tip states (two Mamba groups) are idle and
    held by its pinned tip. An allocation takes another snapshot first; with
    no candidate left, the last resort takes the tip's states. The tip stays
    pinned as KV-only, and the request finishes."""
    scheduler = _scheduler(
        [_fa_group(), _mamba_group("m0"), _mamba_group("m1")], num_blocks=48
    )
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    prompt = list(range(37))
    _run(scheduler, _request(prompt))
    _run(scheduler, _request(list(range(1000, 1037))))
    request = _request(prompt + [5] * 4, max_tokens=40)
    scheduler.add_request(request)
    for _ in range(30):
        _step(scheduler)
    (tip,) = [n for n in cache.nodes.values() if n.pins]
    assert tip.position == 32 and tip.state is not None
    # The hit's states are retired: idle, still cached, held by the tip.
    assert all(b.ref_cnt == 0 and b.cache_ref_cnt == 1 for b in tip.state)
    (other,) = cache.eviction.lru

    held = _pop_uncached(scheduler)
    held += pool.get_new_blocks(1)
    check_cache(cache)
    assert not other.alive and tip.state is not None

    held += _pop_uncached(scheduler)
    assert not cache.eviction.lru
    # Invalidating the first state drops the tip's state, both blocks.
    num_free = pool.get_num_free_blocks()
    held += pool.get_new_blocks(2)
    check_cache(cache)
    assert pool.get_num_free_blocks() == len(_queue(scheduler)) == num_free - 2
    assert tip.alive and tip.pins == 1 and tip.state is None
    pool.free_blocks(held)
    _drain(scheduler)


@pytest.mark.parametrize("layout", ["mamba", "kimi"])
def test_last_resort_inside_blocks_releases_each_block_once(layout: str):
    """Snapshots inside a block (DCP 2): after each step an allocation takes
    every free block, so evictions reach the last resort, whose victims an
    earlier drop of the same eviction may have trimmed. Each block goes back
    to the free queue once and the cache invariants hold."""
    scheduler = _scheduler(
        LAYOUTS[layout](), num_blocks=140, max_num_batched_tokens=96, dcp=2
    )
    pool = scheduler.kv_cache_manager.block_pool
    hbs = _hash_block_size(scheduler)
    for prompt in _trace_prompts(random.Random(0), 12):
        scheduler.add_request(_request(prompt, max_tokens=8, hash_block_size=hbs))
        _step(scheduler)
        blocks = pool.get_new_blocks(pool.get_num_free_blocks())
        check_cache(_cache(scheduler))
        pool.free_blocks(blocks)
    _drain(scheduler)


def test_shared_window_blocks_are_reclaimed():
    """Consecutive snapshots of one branch share sliding-window blocks. With
    every block a single snapshot holds read by requests, no victim frees a
    block alone: the oldest snapshot sharing an idle block goes first, which
    lets the next free one. Every idle block stays reachable, and idle blocks
    out of sync with the holds raise instead of popping."""
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=64)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    prompt = list(range(100, 197))
    _run(scheduler, _request(prompt))
    _run(scheduler, _request(prompt[:96] + list(range(500, 533))))
    n96, n112, n128 = sorted(cache.nodes.values(), key=lambda n: n.position)
    assert list(cache.eviction.lru) == [n96, n112, n128]
    readers = [b for n in cache.eviction.lru for b in n.blocks[0]]
    readers += [
        b for n in cache.eviction.lru for b in n.state or () if b.cache_ref_cnt == 1
    ]
    pool.touch(readers)
    shared = {
        b.block_id for n in cache.eviction.lru for b in n.state or () if not b.ref_cnt
    }
    assert shared and all(pool.blocks[i].cache_ref_cnt > 1 for i in shared)

    held = _pop_uncached(scheduler)
    held += pool.get_new_blocks(1)
    check_cache(cache)
    assert n96.state is None and n112.state is None and n128.state is not None
    held += pool.get_new_blocks(pool.get_num_free_blocks())
    check_cache(cache)
    assert not cache.nodes

    pool.free_blocks(held)
    pool.free_blocks(readers)
    check_cache(cache, quiescent=True)
    # Idle bookkeeping that counts a block the source does not hold.
    pool.cached_idle_queue.num_free_blocks += 1
    with pytest.raises(RuntimeError, match="out of sync"):
        pool.get_new_blocks(pool.get_num_free_blocks())


# Pins and truncated hits.


def _allocate(scheduler: Scheduler, request: Request, num_new_tokens: int, **kwargs):
    manager = scheduler.kv_cache_manager
    blocks = manager.allocate_slots(request, num_new_tokens, **kwargs)
    assert blocks is not None
    request.num_computed_tokens += (
        num_new_tokens
        + kwargs.get("num_new_computed_tokens", 0)
        + kwargs.get("num_external_computed_tokens", 0)
    )
    check_cache(_cache(scheduler))


def test_allocate_from_snapshot_hit():
    """A hit carries the accepted prefix and its parent into allocation."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64)
    manager = scheduler.kv_cache_manager
    cache = _cache(scheduler)
    prompt = list(range(65))
    _run(scheduler, _request(prompt))
    request = _request(prompt + [100])
    hit, length, _ = manager.get_computed_blocks(request)
    assert isinstance(hit, SnapshotHit) and hit.snapshot is not None
    assert length == 64 and not hit.snapshot.pins

    assert manager.allocate_slots(request, 2, new_computed_blocks=hit) is not None
    assert cache.reqs[request.request_id].current_snapshot is hit.snapshot
    assert hit.snapshot.pins == 1
    request.num_computed_tokens = request.num_tokens
    manager.free(request)
    check_cache(cache, quiescent=True)


@pytest.mark.parametrize("hybrid", [False, True])
def test_external_load_after_a_truncated_hit(hybrid: bool):
    """A connector load supersedes the last 16 tokens of a 64-token local hit
    under memory pressure. Full attention pins the node at the cut before the
    load allocates, so making room evicts the untouched 64 and never the cut;
    the request then extends the chain from the cut. A hybrid cut pins
    nothing, so making room drops the 64 and uncaches the hit: the request
    has no snapshot to extend and commits nothing."""
    groups = LAYOUTS["mamba" if hybrid else "fa2"]()
    scheduler = _scheduler(groups, num_blocks=24 if hybrid else 47)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    cache = _cache(scheduler)
    prompt = list(range(65))
    _run(scheduler, _request(prompt))
    nodes_before = set(cache.nodes)

    request = _request(prompt + list(range(100, 140)))
    blocks, num_hit, _ = manager.get_computed_blocks(request)
    assert num_hit == 64
    hit_node = cache.nodes[request.block_hashes[64 // BS - 1]]
    cut_node = hit_node.parent
    blocks = manager.truncate_computed_blocks(blocks, 48)
    assert isinstance(blocks, SnapshotHit)
    assert blocks.snapshot is hit_node and blocks.num_tokens == 48
    held = _pop_uncached(scheduler)
    pool.free_blocks(held[:2])
    _allocate(
        scheduler,
        request,
        16,
        num_new_computed_tokens=48,
        new_computed_blocks=blocks,
        num_external_computed_tokens=16,
    )
    assert not hit_node.alive
    state = cache.reqs[request.request_id]
    if hybrid:
        assert state.current_snapshot is None
    else:
        # The request re-created 64 from its loaded block and added 80.
        assert cut_node is not None and cut_node.alive
        assert (
            state.current_snapshot is not None and state.current_snapshot.position == 80
        )
        assert (
            state.current_snapshot.parent is not None
            and state.current_snapshot.parent.parent is cut_node
        )
    pool.free_blocks(held[2:])
    _allocate(scheduler, request, request.num_tokens - request.num_computed_tokens)
    if hybrid:
        assert not set(cache.nodes) - nodes_before
    else:
        tip = cache.reqs[request.request_id].current_snapshot
        assert tip is not None and tip.position == 96
    request.status = RequestStatus.FINISHED_ABORTED
    manager.free(request)
    check_cache(cache, quiescent=True)


# Duplicates and repair.


def test_duplicate_copies_and_repair():
    """Identical prompts in chunks: R2 hits R1's first chunk in the step that
    cached it and computes ahead; R1 adopts R2's snapshots and keeps its own
    copies hashed while it runs. When the pool pops R2's copy, the node takes
    R1's copy instead and R1's tip survives. A key's events stay stored while
    a copy is cached, and pair up per copy once every copy is gone."""
    scheduler = _scheduler(
        LAYOUTS["fa2"](),
        num_blocks=47,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=32,
    )
    events = []
    scheduler.kv_cache_manager.block_pool.enable_kv_cache_events = True
    scheduler.kv_event_publisher.publish = lambda batch: events.extend(batch.events)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    prompt = list(range(97))
    r1, r2 = _request(prompt, max_tokens=6), _request(prompt, max_tokens=1)
    scheduler.add_request(r1)
    scheduler.add_request(r2)
    _step(scheduler)
    assert r2.num_computed_tokens == 64  # 32 hit + 32 computed
    while r2.request_id in scheduler.requests:
        _step(scheduler)
    tip = cache.reqs[r1.request_id].current_snapshot
    assert tip is not None and tip.position == 96
    r2_copy = tip.blocks[0][0]
    assert r2_copy.ref_cnt == 0
    (r1_copy,) = [
        b
        for b in scheduler.kv_cache_manager.get_blocks(r1.request_id).blocks[0]
        if b.block_hash == r2_copy.block_hash and b is not r2_copy
    ]

    held = _pop_uncached(scheduler)
    while r2_copy.block_hash is not None:
        held += pool.get_new_blocks(1)
        check_cache(cache)
    assert tip.alive and tip.blocks[0] == [r1_copy]
    pool.free_blocks(held)
    _drain(scheduler)

    stored = _replay(events)
    cached = Counter(
        maybe_convert_block_hash(get_block_hash(b.block_hash))
        for b in pool.blocks
        if b.block_hash is not None
    )
    assert (+stored).keys() == cached.keys()
    # One copy per group.
    assert set(cached.values()) == {2}
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert not _hashed(scheduler)
    events += pool.take_events()
    assert not any(_replay(events).values())


@pytest.mark.parametrize("held_first", [True, False])
@pytest.mark.parametrize("position", [48, 96])
@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_connector_evicts_both_copies_of_a_key(
    mode: str, position: int, held_first: bool
):
    """R1 and R2 cache two copies of one prompt (as above); the snapshots hold
    R2's copies, and R1's tip at 96 is pinned. A connector reports both
    copies of the key ending at `position` as failed. With the held copy
    first, the snapshots move to R1's copy, then lose it. Either way hits
    then stop before the key, as in block mode."""
    scheduler = _scheduler(
        LAYOUTS["fa2"](),
        num_blocks=47,
        mode=mode,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=32,
    )
    pool = scheduler.kv_cache_manager.block_pool
    prompt = list(range(97))
    r1, r2 = _request(prompt, max_tokens=6), _request(prompt, max_tokens=1)
    scheduler.add_request(r1)
    scheduler.add_request(r2)
    while r2.request_id in scheduler.requests:
        _step(scheduler)
    block_hash = r1.block_hashes[position // BS - 1]
    key = make_block_hash_with_group_id(block_hash, 0)
    block_ids = sorted(b.block_id for b in pool.blocks if b.block_hash == key)
    if mode == "snapshot":
        cache = _cache(scheduler)
        held = cache.nodes[block_hash].blocks[0][-1]
        assert len(block_ids) == 2 and held.ref_cnt == 0
        block_ids.sort(key=lambda i: (i == held.block_id) != held_first)
    # In this order (a set's order depends on the ids).
    in_order = dict.fromkeys(block_ids).keys()
    scheduler.kv_cache_manager.evict_blocks(in_order)  # type: ignore[arg-type]
    if mode == "snapshot":
        check_cache(cache)
    _drain(scheduler)
    assert _hit(scheduler, prompt + [1]) == position - BS


def _replay(events: list) -> Counter:
    """Per key, `BlockStored` minus `BlockRemoved` events."""
    stored: Counter = Counter()
    for event in events:
        if isinstance(event, BlockStored):
            stored.update(event.block_hashes)
        elif isinstance(event, BlockRemoved):
            stored.subtract(event.block_hashes)
    return stored


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_duplicate_copy_uncached_while_another_is_cached_is_not_removed(mode: str):
    """R2 recomputes R1's prompt (prompt logprobs skip the cache); snapshot
    mode uncaches R2's duplicate copies when it ends, block mode keeps them.
    In both, no key is reported removed: a consumer that indexes events by
    key (a KV-aware router) still sees every cached prefix."""
    scheduler = _scheduler(LAYOUTS["fa2"](), num_blocks=127, mode=mode)
    events: list = []
    pool = scheduler.kv_cache_manager.block_pool
    pool.enable_kv_cache_events = True
    scheduler.kv_event_publisher.publish = lambda batch: events.extend(batch.events)
    prompt = list(range(100))
    _run(scheduler, _request(prompt, max_tokens=2))
    _run(scheduler, _request(prompt, max_tokens=2, prompt_logprobs=1))
    assert not any(isinstance(e, BlockRemoved) for e in events)
    assert _hit(scheduler, prompt + [1]) == 96


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_hit_on_a_running_request_s_copy(mode: str):
    """R1 and R2 compute duplicate KV. R3 can use either valid copy without
    invalidating R1's future snapshots when it releases its hit."""
    scheduler = _scheduler(
        [_fa_group(), _mamba_group()],
        num_blocks=64,
        mode=mode,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=32,
    )
    shared = list(range(32))
    prompt = shared + list(range(100, 300))
    scheduler.add_request(_request(prompt))
    scheduler.add_request(_request(shared + [1]))
    _step(scheduler)
    _step(scheduler)
    assert _hit(scheduler, shared + [2]) == 32
    scheduler.add_request(_request(shared + [2]))
    _drain(scheduler)
    assert _hit(scheduler, prompt + [7, 1]) == 224


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_abort_keeps_blocks_another_request_s_hit_holds(mode: str):
    """R and Q cache the same KV. Aborting R preserves the physical blocks
    R2 borrowed, including when its snapshot points at Q's copy."""
    scheduler = _scheduler(
        [_fa_group(), _mamba_group()],
        num_blocks=128,
        mode=mode,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=32,
    )
    shared = list(range(64))
    r = _request(shared + list(range(1000, 1200)))
    scheduler.add_request(r)
    _step(scheduler)
    q = _request(shared + [1] * 6)
    scheduler.add_request(q)
    while not q.is_finished():
        _step(scheduler)
    r2 = _request(shared + [2] * 20, max_tokens=30)
    scheduler.add_request(r2)
    _step(scheduler)
    coordinator = scheduler.kv_cache_manager.coordinator
    hit = coordinator.get_blocks(r2.request_id)[0][:4]
    if mode == "snapshot":
        node = _cache(scheduler).nodes[r2.block_hashes[3]]
        expected = [b for n in node.chain() for b in n.blocks[0]]
        assert all(b is saved for b, saved in zip(hit, expected, strict=True))
        assert any(
            b is not other
            for b, other in zip(hit, coordinator.get_blocks(r.request_id)[0])
        )
    else:
        assert hit == coordinator.get_blocks(r.request_id)[0][:4]
    scheduler.finish_requests(r.request_id, RequestStatus.FINISHED_ABORTED)
    assert all(b.block_hash is not None for b in hit)
    _drain(scheduler)


def test_evicting_a_snapshot_keeps_a_running_request_s_block_cached():
    """A snapshot repaired onto a running request's own copy (its block was
    evicted outside the cache) is then evicted under pressure. The copy stays
    cached while the request holds it, so the request still saves its
    snapshot and a later prompt hits it."""
    scheduler = _scheduler(
        [_fa_group(), _mamba_group()], num_blocks=64, max_num_batched_tokens=48
    )
    cache = _cache(scheduler)
    shared = list(range(48))
    _run(scheduler, _request(shared + [1] * 5))
    (node,) = cache.nodes.values()
    assert node.position == 48
    # Prompt logprobs skip the cache: the request computes its own copies.
    prompt = shared + list(range(100, 140))
    request = _request(prompt, prompt_logprobs=1)
    scheduler.add_request(request)
    _step(scheduler)
    copy = scheduler.kv_cache_manager.coordinator.get_blocks(request.request_id)[0][2]
    scheduler.kv_cache_manager.evict_blocks({node.blocks[0][2].block_id})
    assert node.blocks[0][2] is copy
    scheduler.kv_cache_manager.block_pool.release_cache_held(cache.evict(1))
    assert not node.alive and copy.block_hash is not None
    _drain(scheduler)
    assert _hit(scheduler, prompt + [1]) == 80


def test_repair_skips_a_snapshot_its_eviction_already_removed():
    """With a prefix match unit of 8, block 7 holds N120's tail (key 120, no
    other copy) and N128's full block (key 128; B, mid-prefill, has a copy).
    Evicting it outside the cache removes N120 and its subtree, N128 too; the
    repair must not then move dead N128 onto B's copy, which would stay
    cached with no snapshot to resume it."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=128, prefix_match_unit=8)
    hbs = _hash_block_size(scheduler)
    cache = _cache(scheduler)
    prompt = list(range(1000, 1121))
    _run(scheduler, _request(prompt, max_tokens=12, hash_block_size=hbs))
    shared = prompt + [7] * 7
    # A child keeps N128 when pressure drops the states up to 128.
    _run(scheduler, _request(shared + list(range(30)), hash_block_size=hbs))
    nodes = {n.position: n for n in cache.nodes.values()}
    block = nodes[128].blocks[0][-1]
    assert nodes[120].blocks[0][-1] is block
    while any(n.state is not None for n in nodes.values() if n.position <= 128):
        scheduler.kv_cache_manager.block_pool.release_cache_held(cache.evict(1))
    scheduler.max_num_scheduled_tokens = 136
    b = _request(shared + list(range(5000, 5200)), hash_block_size=hbs)
    scheduler.add_request(b)
    _step(scheduler)
    copy = scheduler.kv_cache_manager.coordinator.get_blocks(b.request_id)[0][7]
    assert copy.block_hash == block.block_hash and not copy.cache_ref_cnt
    scheduler.kv_cache_manager.evict_blocks({block.block_id})
    assert not nodes[128].alive and not copy.cache_ref_cnt
    _drain(scheduler)


# Preemption inside the step that cached the blocks.


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("layout", ["fa", "fa2"])
def test_in_step_preemption_rolls_back_unwritten_blocks(layout: str, mode: str):
    """The last chunk of a request preempted before execution has no KV.
    Neither cache mode can reuse it, including the single-group fallback.
    """
    scheduler = _scheduler(
        LAYOUTS[layout](),
        num_blocks=11 if layout == "fa" else 21,
        mode=mode,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=32,
        scheduling_policy="priority",
    )
    prompt = list(range(128))
    low = _request(prompt, priority=1)
    high = _request(list(range(1000, 1048)), priority=0)
    scheduler.add_request(low)
    _step(scheduler)
    scheduler.add_request(high)
    _step(scheduler)
    assert (low.num_computed_tokens, high.num_computed_tokens) == (96, 32)
    # `low` caches [96, 128) and is preempted for `high`, which takes one
    # of its blocks.
    _step(scheduler)
    assert low.status == RequestStatus.PREEMPTED
    assert _hit(scheduler, prompt) == 96
    _drain(scheduler)


# Stale states, accounting, reset.


def test_foreign_state_is_not_attached():
    """A state block hashed under another prompt's key and let go of before
    the next commit: the pool uncaches it at once (no snapshot holds it).
    It is no block of the committing request, which attaches its own
    state."""
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=32)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    other = _request(list(range(1000, 1037)))
    (foreign,) = pool.get_new_blocks(1)
    foreign_key = make_block_hash_with_group_id(other.block_hashes[1], 1)
    pool._insert_block_hash(foreign_key, foreign, 32)
    pool.free_blocks([foreign])
    request = _request(list(range(37)))
    _run(scheduler, request)
    assert foreign.block_hash != foreign_key
    (node,) = cache.nodes.values()
    assert node.state is not None and node.state != [foreign]


def _checkpoint_mamba_group(block_size: int = 64) -> KVCacheGroup:
    """A Mamba group that saves a detached state at the prompt's last hash
    boundary inside a block (`prepare_prefill_checkpoint`)."""
    return new_kv_cache_group(
        ["mamba"],
        mamba_layer(
            new_mamba_spec(block_size=block_size),
            enable_prefix_caching=True,
            num_speculative_blocks=0,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=BS,
        ),
    )


def test_each_request_commits_its_own_states_across_chunks():
    """Two requests share a 128-token prefix and prefill side by side in
    40-token chunks. Each commits the states its own calls hashed: the state
    at 128 (a Mamba block end) in one chunk, the detached prompt-end
    checkpoint at 144 in a later one. The second state at 128 is a copy of
    a cached one: it is not committed again, and it is uncached (no dead
    KV)."""
    scheduler = _scheduler(
        [_fa_group(), _checkpoint_mamba_group()],
        num_blocks=200,
        max_num_batched_tokens=40,
    )
    cache = _cache(scheduler)
    shared = list(range(1000, 1128))
    prompts = [shared + list(range(k, k + 22)) for k in (2000, 3000)]
    for prompt in prompts:
        scheduler.add_request(_request(prompt, max_tokens=3))
    _drain(scheduler)
    parent, *branches = sorted(cache.nodes.values(), key=lambda n: n.position)
    assert parent.position == 128 and len(branches) == 2
    for node in branches:
        assert node.parent is parent and node.position == 144
        assert len(node.blocks[0]) == 1
    for prompt in prompts:
        assert _hit(scheduler, prompt + [1]) == 144
    assert _hit(scheduler, shared + list(range(4000, 4030))) == 128


def test_copy_on_write_keeps_the_request_s_state():
    """With a prefix match unit of 8, a request saves its prompt-end state
    at 40, inside its Mamba block, which its next step keeps writing: the
    pool moves the state to a copy (`move_block_hashes`). The snapshot that
    holds it follows to the copy; the state stays the request's own and is
    not committed twice."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=200, prefix_match_unit=8)
    hbs = _hash_block_size(scheduler)
    cache = _cache(scheduler)
    prompt = list(range(1000, 1045))
    request = _request(prompt, max_tokens=10, hash_block_size=hbs)
    scheduler.add_request(request)
    _step(scheduler)
    _step(scheduler)
    assert request.num_computed_tokens == 40
    node = cache.nodes[request.block_hashes[40 // hbs - 1]]
    (state,) = node.state or ()
    table = scheduler.kv_cache_manager.coordinator.get_blocks(request.request_id)
    assert state is table[1][2]
    _step(scheduler)
    (copy,) = node.state or ()
    assert copy is not state and copy not in table[1]
    assert state.block_hash is None and not state.cache_ref_cnt
    assert [n.position for n in cache.nodes.values()].count(40) == 1
    _drain(scheduler)
    assert node.state == [copy]
    other = prompt[:40] + list(range(3000, 3020))
    assert _hit(scheduler, other) == 40


def test_in_step_preemption_drops_the_request_s_new_states():
    """A request caches its next chunk, with the state at its end (128), then
    is preempted in the same `schedule()`. The state never gets KV: its
    snapshot is dropped and no later commit takes it. The request is
    recomputed and saves it again."""
    scheduler = _scheduler(
        [_fa_group(), _checkpoint_mamba_group()],
        num_blocks=14,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=32,
        scheduling_policy="priority",
    )
    cache = _cache(scheduler)
    prompt = list(range(150))
    low = _request(prompt, priority=1)
    scheduler.add_request(low)
    _step(scheduler)
    scheduler.add_request(_request(list(range(1000, 1048)), priority=0))
    _step(scheduler)
    assert low.num_computed_tokens == 96
    _step(scheduler)
    assert low.status == RequestStatus.PREEMPTED
    assert 128 not in {n.position for n in cache.nodes.values()}
    assert _hit(scheduler, prompt + [1]) == 0
    _drain(scheduler)
    assert _hit(scheduler, prompt + [1]) == 144


@pytest.mark.parametrize(("layout", "dcp", "pmu"), CASES)
def test_free_count_tracks_physical_usage(layout: str, dcp: int, pmu: int | None):
    """Every idle block is allocatable. Identical prefixes can occupy different
    numbers of active copies, but their distinct KV footprint must agree."""
    groups = LAYOUTS[layout]()
    schedulers = {
        mode: _scheduler(
            groups,
            num_blocks=256,
            mode=mode,
            max_num_batched_tokens=64,
            dcp=dcp,
            prefix_match_unit=pmu,
        )
        for mode in ("block", "snapshot")
    }
    prompts = _trace_prompts(random.Random(2), 12)
    for scheduler in schedulers.values():
        hbs = _hash_block_size(scheduler)
        for prompt in prompts[:6]:
            scheduler.add_request(_request(prompt, max_tokens=5, hash_block_size=hbs))
    while any(s.requests for s in schedulers.values()):
        counts = {}
        for mode, scheduler in schedulers.items():
            _step(scheduler)
            pool = scheduler.kv_cache_manager.block_pool
            free = pool.get_num_free_blocks()
            assert free == sum(not b.is_null and not b.ref_cnt for b in pool.blocks)
            keys = [
                b.block_hash
                for b in pool.blocks
                if b.ref_cnt and b.block_hash is not None
            ]
            counts[mode] = free + len(keys) - len(set(keys))
        assert counts["block"] == counts["snapshot"]

    scheduler = schedulers["snapshot"]
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    num_free = pool.get_num_free_blocks()
    pool.release_cache_held(cache.evict(1))
    check_cache(cache)
    assert pool.get_num_free_blocks() == num_free
    for block in pool.blocks:
        if block.cache_ref_cnt:
            scheduler.kv_cache_manager.evict_blocks({block.block_id})
            break
    check_cache(cache, quiescent=True)
    assert pool.get_num_free_blocks() == num_free


@pytest.mark.parametrize("dcp", [2, 4])
def test_a_state_saved_inside_a_block_this_step_does_not_hold_admission(dcp: int):
    """Kimi under DCP with `--prefix-match-unit 8`: a request prefilling in
    chunks saves states inside a full-attention block, which snapshot mode
    keys at once. A waiting request that shares the prompt does not wait for
    the KV this step writes there: both modes schedule the same tokens."""
    scheduled: dict[str, list[list[int]]] = {}
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(
            LAYOUTS["kimi"](),
            num_blocks=4096,
            mode=mode,
            max_num_batched_tokens=40,
            dcp=dcp,
            prefix_match_unit=8,
        )
        hbs = _hash_block_size(scheduler)
        prompt = list(range(124))
        requests = [_request(prompt, hash_block_size=hbs)]
        scheduler.add_request(requests[0])
        steps = []
        for i in range(12):
            if i == 1:
                for tokens in (
                    prompt + [7] + list(range(1000, 1080)),
                    list(range(5000, 5100)),
                    list(range(6000, 6100)),
                ):
                    requests.append(_request(tokens, max_tokens=4, hash_block_size=hbs))
                    scheduler.add_request(requests[-1])
            num_scheduled = _step(scheduler)[0].num_scheduled_tokens
            steps.append([num_scheduled.get(r.request_id, 0) for r in requests])
        scheduled[mode] = steps
    assert scheduled["snapshot"] == scheduled["block"]


@pytest.mark.parametrize(
    "groups",
    [
        pytest.param(LAYOUTS["fa"], id="fa"),
        pytest.param(
            lambda: [_fa_group(), _swa_group(bounded_replay=True)], id="fa+replay"
        ),
    ],
)
def test_a_single_full_attention_group_runs_block_mode(groups):
    """With one cacheable full-attention group every cached block is a
    snapshot and block mode already frees a request's tail blocks first, so
    snapshot mode builds block mode's coordinator and pool, whatever groups
    prefix caching skips (as a sliding window a hit replays). Two
    full-attention groups keep the cache."""

    def coordinator(groups, mode: str):
        scheduler = _scheduler(groups(), num_blocks=64, mode=mode)
        return scheduler.kv_cache_manager.coordinator

    snapshot, block = coordinator(groups, "snapshot"), coordinator(groups, "block")
    assert type(snapshot) is type(block)
    assert snapshot.block_pool.eviction_source is None
    two_groups = coordinator(LAYOUTS["fa2"], "snapshot")
    assert isinstance(two_groups, SnapshotKVCacheCoordinator)


@pytest.mark.parametrize("allow", [True, False])
def test_partial_hash_hits_follow_the_caller(allow: bool):
    """As block mode's coordinators, snapshot mode hits inside a block (here
    the 32-token Mamba block over 16-token hashes) only if its caller allows
    partial hits; otherwise snapshots sit on the 32-token scheduler block."""
    coordinator = get_kv_cache_coordinator(
        kv_cache_config=KVCacheConfig(
            num_blocks=64, kv_cache_tensors=[], kv_cache_groups=LAYOUTS["mamba32"]()
        ),
        max_model_len=2048,
        max_in_flight_tokens=2048,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=32,
        hash_block_size=BS,
        allow_partial_hash_hits=allow,
        prefix_caching_mode="snapshot",
    )
    assert isinstance(coordinator, SnapshotKVCacheCoordinator)
    assert coordinator.enable_partial_hash_hits == allow
    assert coordinator.snapshot_cache.alignment == (BS if allow else 32)


def test_reset_clears_the_index_only_when_the_pool_resets():
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=64)
    cache = _cache(scheduler)
    prompt = list(range(53))
    _run(scheduler, _request(prompt))
    running = _request(prompt + [1] * 20, max_tokens=50)
    scheduler.add_request(running)
    _step(scheduler)
    nodes = dict(cache.nodes)
    assert not scheduler.reset_prefix_cache()
    assert cache.nodes == nodes
    check_cache(cache)
    _drain(scheduler)
    assert scheduler.reset_prefix_cache()
    assert not cache.nodes and not cache.eviction.lru
    assert not any(
        b.cache_ref_cnt for b in scheduler.kv_cache_manager.block_pool.blocks
    )
    assert not _hashed(scheduler)
    _run(scheduler, _request(prompt))
    assert _hit(scheduler, prompt) == 48


# Supported and unsupported setups.


@pytest.mark.parametrize(
    ("layout", "uses_snapshots"),
    [("mamba", True), ("swa", True), ("fa2", True), ("fa", False)],
)
def test_default_and_block_opt_out(layout: str, uses_snapshots: bool):
    for mode in (None, "block"):
        scheduler = _scheduler(LAYOUTS[layout](), num_blocks=64, mode=mode)
        cache = scheduler.kv_cache_manager.snapshot_cache
        assert (cache is not None) == (mode is None and uses_snapshots)
        tokens = list(range(49))
        _run(scheduler, _request(tokens))
        assert _hit(scheduler, tokens) == 48


def test_default_falls_back_without_a_full_attention_group():
    scheduler = _scheduler([_mamba_group()], num_blocks=64, mode=None)
    assert scheduler.kv_cache_manager.snapshot_cache is None


@pytest.mark.parametrize(
    ("groups", "dcp", "match"),
    [
        (lambda: [_mamba_group()], 1, "without full-attention"),
        # Block mode refuses DCP beside a sliding window too.
        (lambda: [_fa_group(), _swa_group()], 2, "decode context parallelism"),
        (lambda: [_fa_group(), _sparse_swa_group()], 1, "SparseSlidingWindowManager"),
        (
            lambda: [_full_attention_subclass_group(HiSparseHostManager)],
            1,
            "HiSparseHostManager",
        ),
        (
            lambda: [
                _full_attention_subclass_group(SinkFullAttentionManager, sink_len=BS)
            ],
            1,
            "SinkFullAttentionManager",
        ),
    ],
)
def test_unsupported_layouts_are_rejected(groups, dcp: int, match: str):
    with pytest.raises(ValueError, match=f"does not support.*{match}"):
        _scheduler(groups(), num_blocks=32, dcp=dcp)


@pytest.mark.parametrize("window", [_swa_group, _chunked_group])
def test_window_covering_max_model_len_is_a_window_group(window):
    """A sliding window or local-attention chunk of 4096 tokens skips nothing
    within `max_model_len` (2048), yet block mode caches it as a window, at
    its save points. So does snapshot mode: it starts, and hits at least as
    deep (a finished turn's decode-end window is a snapshot)."""
    hits = {}
    for mode in ("block", "snapshot"):
        scheduler = _scheduler(
            [_fa_group(), window(4096)],
            num_blocks=256,
            mode=mode,
            max_num_batched_tokens=64,
        )
        hits[mode] = _hits(scheduler, _sessions(random.Random(0), 12))
    assert all(s >= b for s, b in zip(hits["snapshot"], hits["block"]))
    assert any(hits["block"])


def test_full_attention_groups_of_different_block_sizes():
    """EAGLE-style layouts: snapshots every 32 tokens with per-group deltas;
    a preempted request resumes from its own snapshots."""
    scheduler = _scheduler(
        [_fa_group(16, "a"), _fa_group(32, "b")],
        num_blocks=19,
        max_num_batched_tokens=64,
    )
    cache = _cache(scheduler)
    assert cache.alignment == 32
    prompts = [list(range(70)), list(range(100, 170))]
    requests = [_request(p, max_tokens=40) for p in prompts]
    _run(scheduler, *requests)
    (preempted,) = [r for r in requests if r.num_preemptions]
    prompt = list(preempted.prompt_token_ids or ())
    assert _hit(scheduler, prompt + [7] * 39 + [1]) == 96


def test_partial_tail_key_left_in_a_lost_hit_block():
    """With a 32-token group over 16-token hashes, a request whose prompt ends
    at 85 also keys the hit block [64, 96) at 80 (a partial tail). A connector
    eviction of that block drops the node at 96; the request's next caching
    step keys the block at 80 again. No snapshot can own it, so the release
    uncaches it (no dead KV)."""
    scheduler = _scheduler([_fa_group(16, "a"), _fa_group(32, "b")], num_blocks=40)
    manager = scheduler.kv_cache_manager
    cache = _cache(scheduler)
    tokens = list(range(110))
    _run(scheduler, _request(tokens[:97]))
    # A resumed request: prompt 85, its output already past 96.
    request = _request(tokens[:85], max_tokens=50)
    request.append_output_token_ids(tokens[85:])
    blocks, num_hit, _ = manager.get_computed_blocks(request)
    assert num_hit == 96
    _allocate(
        scheduler, request, 8, num_new_computed_tokens=96, new_computed_blocks=blocks
    )
    block = manager.coordinator.get_blocks(request.request_id)[1][2]
    manager.evict_blocks({block.block_id})
    check_cache(cache)
    _allocate(scheduler, request, 8)
    assert block.block_hash_num_tokens == 80
    request.status = RequestStatus.FINISHED_ABORTED
    manager.free(request)
    check_cache(cache, quiescent=True)


@pytest.mark.parametrize(
    ("connectors", "rejected"),
    [
        ([("NixlConnector", "kv_producer")], None),
        ([("NixlPullConnector", "kv_producer")], None),
        ([("MooncakeStoreConnector", "kv_both")], None),
        ([("MooncakeStoreConnector", "kv_producer")], None),
        (
            [("NixlConnector", "kv_producer"), ("MooncakeStoreConnector", "kv_both")],
            None,
        ),
        (
            [("NixlConnector", "kv_consumer")],
            "NixlPullConnector with kv_role=kv_consumer",
        ),
        ([("NixlConnector", "kv_both")], "NixlPullConnector with kv_role=kv_both"),
        (
            [("NixlConnector", "kv_producer", {"transfer_mode": "push"})],
            "NixlPushConnector with kv_role=kv_producer",
        ),
        (
            [("MooncakeStoreConnector", "kv_consumer")],
            "MooncakeStoreConnector with kv_role=kv_consumer",
        ),
        (
            [("NixlConnector", "kv_producer"), ("ExampleConnector", "kv_both")],
            "ExampleConnector with kv_role=kv_both in MultiConnector",
        ),
        ([("OffloadingConnector", "kv_both")], "OffloadingConnector with kv_role"),
    ],
)
def test_connectors(connectors: list[tuple], rejected: str | None):
    """Prefill side of P/D (NIXL pull mode) and MooncakeStore are supported;
    KV received from a prefill instance is not yet. The error names the
    connector class that does not support snapshot mode."""
    if len(connectors) == 1:
        name, role, *rest = connectors[0]
        extra = rest[0] if rest else {}
    else:
        name, role = "MultiConnector", "kv_both"
        extra = {
            "connectors": [{"kv_connector": n, "kv_role": r} for n, r in connectors]
        }
    vllm_config = pd_utils.create_vllm_config(
        kv_connector=name, kv_role=role, kv_connector_extra_config=extra
    )
    vllm_config.cache_config.prefix_caching_mode = "auto"
    vllm_config._verify_prefix_caching_mode()
    assert vllm_config.cache_config.prefix_caching_mode == (
        "auto" if rejected is None else "block"
    )
    vllm_config.cache_config.prefix_caching_mode = "snapshot"
    if rejected is None:
        vllm_config._verify_prefix_caching_mode()
    else:
        with pytest.raises(
            ValueError, match=f"does not support {rejected}.*#supported"
        ):
            vllm_config._verify_prefix_caching_mode()


def test_connector_check_holds_where_snapshot_mode_runs_block_mode():
    """The connector check runs with the config, before the KV cache groups
    exist, so snapshot mode rejects a connector it does not support also for
    a model with one full-attention group, which would run block mode: the
    flag's contract does not depend on the model."""
    vllm_config = pd_utils.create_vllm_config(kv_role="kv_consumer")
    vllm_config.cache_config.prefix_caching_mode = "snapshot"
    with pytest.raises(ValueError, match="kv_role=kv_consumer"):
        vllm_config._verify_prefix_caching_mode()
    scheduler = _scheduler([_fa_group()], num_blocks=8)
    assert not isinstance(
        scheduler.kv_cache_manager.coordinator, SnapshotKVCacheCoordinator
    )


def test_prefill_context_parallel_is_rejected_and_disabled_caching_is_not():
    """Decode context parallelism is supported, prefill context parallelism
    is not. Without prefix caching, snapshot mode has no effect, so it is
    accepted (vLLM itself disables caching for some models)."""
    vllm_config = create_scheduler(enable_prefix_caching=True).vllm_config
    vllm_config.cache_config.prefix_caching_mode = "snapshot"
    vllm_config._verify_prefix_caching_mode()
    vllm_config.parallel_config.decode_context_parallel_size = 2
    vllm_config._verify_prefix_caching_mode()
    vllm_config.parallel_config.prefill_context_parallel_size = 2
    vllm_config.cache_config.prefix_caching_mode = "auto"
    vllm_config._verify_prefix_caching_mode()
    assert vllm_config.cache_config.prefix_caching_mode == "block"
    vllm_config.cache_config.prefix_caching_mode = "snapshot"
    with pytest.raises(ValueError, match="prefill context parallelism"):
        vllm_config._verify_prefix_caching_mode()
    vllm_config.cache_config.enable_prefix_caching = False
    vllm_config._verify_prefix_caching_mode()


# Prefill side of disaggregated prefill.


def test_prefill_instance_keeps_blocks_being_sent():
    """On a NIXL prefill instance a finished request's blocks stay referenced
    until the decode instance has read them. Making room never reclaims them,
    and after the send they are ordinary snapshots that the next request
    hits."""
    vllm_config = pd_utils.create_vllm_config(kv_role="kv_producer")
    vllm_config.cache_config.prefix_caching_mode = "snapshot"
    vllm_config._verify_prefix_caching_mode()
    scheduler = pd_utils.create_scheduler(
        vllm_config,
        num_blocks=23,
        kv_cache_config=KVCacheConfig(
            num_blocks=23, kv_cache_tensors=[], kv_cache_groups=LAYOUTS["fa2"]()
        ),
    )
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)

    first = pd_utils.create_request(
        num_tokens=40, common_prefix_len=40, do_remote_decode=True
    )
    scheduler.add_request(first)
    output = scheduler.schedule()
    outputs = scheduler.update_from_output(
        output, pd_utils.create_model_runner_output(reqs=[first])
    )
    assert first.is_finished()
    params = outputs[0].outputs[0].kv_transfer_params
    assert params is not None and params["remote_block_ids"]
    sent = scheduler.kv_cache_manager.get_blocks(first.request_id).blocks[0]
    assert all(b.ref_cnt == 1 for b in sent)
    nodes = dict(cache.nodes)
    assert sorted(n.position for n in nodes.values()) == [16, 32]
    check_cache(cache)

    held = pool.get_new_blocks(pool.get_num_free_blocks())
    check_cache(cache)
    assert cache.nodes == nodes
    assert all(b.block_hash is not None for b in sent[:2])
    pool.free_blocks(held)

    # The decode instance has read the blocks.
    scheduler.update_from_output(
        scheduler.schedule(),
        pd_utils.create_model_runner_output(
            reqs=[], finished_sending={first.request_id}
        ),
    )
    check_cache(cache, quiescent=True)
    assert cache.nodes == nodes

    second = pd_utils.create_request(
        num_tokens=40, common_prefix_len=40, do_remote_decode=True
    )
    scheduler.add_request(second)
    output = scheduler.schedule()
    assert output.scheduled_new_reqs[0].num_computed_tokens == 32
    scheduler.update_from_output(
        output, pd_utils.create_model_runner_output(reqs=[second])
    )
    scheduler.update_from_output(
        scheduler.schedule(),
        pd_utils.create_model_runner_output(
            reqs=[], finished_sending={second.request_id}
        ),
    )
    pd_utils.assert_scheduler_empty(scheduler)
    check_cache(cache, quiescent=True)


# Connector loads. MooncakeStoreConnector loads asynchronously, colocated
# (`kv_both`) and as a child of the prefill side's MultiConnector: the request
# waits with its local hit allocated and caches the loaded blocks only when
# the load lands (`delay_cache_blocks`).


class _HybridMockKVConnector(pd_utils.MockKVConnector, SupportsHMA):
    def request_finished_all_groups(self, request, block_ids):
        return False, None


def _load_scheduler(
    hybrid: bool, mode: str, policy: str = "recompute", **kwargs
) -> Scheduler:
    kwargs.setdefault(
        "groups", [_fa_group(), _mamba_group()] if hybrid else [_fa_group()]
    )
    kwargs.setdefault("num_blocks", 32)
    scheduler = _scheduler(
        mode=mode,
        kv_transfer_config=KVTransferConfig(
            kv_connector=_HybridMockKVConnector.__name__,
            kv_connector_module_path=__name__,
            kv_role="kv_both",
            kv_load_failure_policy=policy,
            kv_connector_extra_config={"matched_tokens": 0, "is_async": False},
        ),
        **kwargs,
    )
    return scheduler


def _start_load(scheduler: Scheduler, request: Request, num_tokens: int) -> None:
    """Admit `request`; the connector loads `num_tokens` past its local hit."""
    connector = scheduler.connector
    assert isinstance(connector, pd_utils.MockKVConnector)
    connector.config = pd_utils.MockKVConfig(matched_tokens=num_tokens, is_async=True)
    scheduler.add_request(request)
    _step(scheduler)
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    connector.config = pd_utils.MockKVConfig()


@pytest.mark.parametrize("indexed", [False, True])
def test_remote_window_becomes_local_only_after_load(indexed: bool):
    """The same transfer rebuilds the local tree from either lookup format."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (  # noqa: E501
        MooncakeStoreCoordinator,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
        TailKeyBoundary,
    )

    groups = LAYOUTS["swa"]()
    scheduler = _load_scheduler(True, "snapshot", groups=groups)
    coord = MooncakeStoreCoordinator(groups, BS, BS)
    tokens = list(range(69))
    request = _request(tokens)
    hashes = request.block_hashes
    keys = {(0, h) for h in hashes} | {(1, h) for h in hashes[1:]}
    snapshots = {hashes[3]: (TailKeyBoundary(0, 64), TailKeyBoundary(1, 64))}
    hit, masks = coord.match(hashes, 68, snapshots if indexed else keys)
    assert masks == ([True] * 4, [False, True, True, True])
    _start_load(scheduler, request, hit.hit_length)
    assert not _cache(scheduler).nodes
    _step(scheduler, finished_recving={request.request_id})
    while scheduler.requests:
        _step(scheduler)
    # The store can now evict everything. This fork reads only local blocks.
    snapshots.clear()
    keys.clear()
    assert _hit(scheduler, tokens[:64] + [777]) == 64
    check_cache(_cache(scheduler), quiescent=True)


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("hybrid", [False, True])
def test_async_load_extends_the_local_hit(hybrid: bool, mode: str):
    """A request with a 32-token local hit waits for 32 more tokens from the
    connector. Its hit stays pinned while the pool runs dry; when the load
    lands it resumes at 64, and later requests hit what it cached as in block
    mode."""
    scheduler = _load_scheduler(
        hybrid,
        mode,
        groups=LAYOUTS["mamba" if hybrid else "fa2"](),
        num_blocks=32 if hybrid else 63,
    )
    pool = scheduler.kv_cache_manager.block_pool
    prompt = list(range(40))
    _run(scheduler, _request(prompt))
    tokens = prompt[:32] + list(range(500, 569))
    request = _request(tokens, max_tokens=2)
    if mode == "snapshot":
        # A scheduling probe must not pin the hit or acquire any blocks.
        cache = _cache(scheduler)
        hit = cache.nodes[request.block_hashes[1]]
        assert _hit(scheduler, tokens) == 32
        assert hit.pins == 0 and hit in cache.eviction.lru
        assert all(b.ref_cnt == 0 for b in hit.all_blocks())
    _start_load(scheduler, request, 32)
    if mode == "snapshot":
        assert cache.reqs[request.request_id].current_snapshot is hit
        assert hit.pins == 1 and hit not in cache.eviction.lru
    # All but one free block: the pinned hit (and its retired state, handed
    # out last) survives.
    held = pool.get_new_blocks(pool.get_num_free_blocks() - 1)
    if mode == "snapshot":
        check_cache(cache)
        assert hit.alive and hit.pins == 1
        assert not hybrid or hit.state is not None
    pool.free_blocks(held)

    _step(scheduler, finished_recving={request.request_id})
    output, _ = _step(scheduler)
    (new_req,) = output.scheduled_new_reqs
    assert new_req.num_computed_tokens == 64
    while scheduler.requests:
        _step(scheduler)
    if mode == "snapshot":
        check_cache(cache, quiescent=True)
        # Ending the request gives up the pin, not the reusable prefix.
        assert request.request_id not in cache.reqs and hit.pins == 0
        chain = cache.nodes[request.block_hashes[5]].chain()
        assert hit in chain
        assert [n.position for n in chain] == (
            [32, 96] if hybrid else [16, 32, 48, 64, 80, 96]
        )
    # No state is saved at the loaded end (64) or inside the prompt, so
    # hybrid forks resume at 32.
    forks = [_hit(scheduler, tokens[:p] + [9999] * 20) for p in (32, 48, 64, 80)]
    assert forks == ([32] * 4 if hybrid else [32, 48, 64, 80])
    assert _hit(scheduler, tokens + [7, 7, 1]) == 96


@pytest.mark.parametrize(("layout", "dcp"), [("kimi", 2), ("mamba32", 1)])
def test_load_past_a_cut_sub_block_hit_is_indexed(layout: str, dcp: int):
    """A 48-token local hit ends inside a 32-token block (Kimi's MLA block at
    DCP 2, or the Mamba block), so a longer connector load cuts it to 32,
    where no snapshot sits. The request still indexes what it loads and
    computes, from the snapshot at 48, so its next turn hits all of it, as in
    block mode."""
    prompt = list(range(50))
    tokens = prompt[:48] + list(range(500, 620))
    hits = {}
    for mode in ("block", "snapshot"):
        scheduler = _load_scheduler(
            True, mode, groups=LAYOUTS[layout](), num_blocks=4000, dcp=dcp
        )
        hbs = _hash_block_size(scheduler)
        _run(scheduler, _request(prompt, hash_block_size=hbs))
        request = _request(tokens, max_tokens=3, hash_block_size=hbs)
        _start_load(scheduler, request, 64)
        _step(scheduler, finished_recving={request.request_id})
        _drain(scheduler)
        hits[mode] = _hit(scheduler, tokens + [7] * 3 + list(range(900, 920)))
    assert hits == {"block": 160, "snapshot": 160}


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize(
    ("layout", "failure", "policy", "resume"),
    [
        ("fa", "block", "recompute", 48),
        ("fa", "block", "fail", None),
        ("fa", "request", "recompute", 32),
        ("fa2", "request", "recompute", 32),
        ("fa2", "request", "fail", None),
        ("mamba", "request", "recompute", 32),
        ("mamba", "request", "fail", None),
    ],
)
def test_failed_async_load(
    layout: str, failure: str, policy: str, resume: int | None, mode: str
):
    """A load into [32, 64) fails: one block or the whole request. Block-level
    failures need a single group, which runs block mode in both modes. With
    `recompute` the request resumes at its valid prefix; a whole-request
    failure frees its blocks and reschedules it, so it resumes from its local
    hit again. With `fail` the request errors out. Either way the local hit
    stays cached, as in block mode."""
    scheduler = _load_scheduler(
        layout == "mamba",
        mode,
        policy,
        groups=LAYOUTS[layout](),
        num_blocks=63 if layout == "fa2" else 32,
    )
    prompt = list(range(40))
    _run(scheduler, _request(prompt))
    tokens = prompt[:32] + list(range(500, 569))
    request = _request(tokens, max_tokens=2)
    _start_load(scheduler, request, 32)
    if failure == "block":
        block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        failed = {"invalid_block_ids": {block_ids[0][3]}}
    else:
        failed = {"failed_recving": {request.request_id}}
    _step(scheduler, finished_recving={request.request_id}, **failed)
    if resume is None:
        assert request.status == RequestStatus.FINISHED_ERROR
    else:
        output, _ = _step(scheduler)
        (new_req,) = output.scheduled_new_reqs
        assert new_req.num_computed_tokens == resume
    _drain(scheduler)
    assert _hit(scheduler, prompt[:32] + [9999] * 20) == 32


# Contracts between the cache and the pool.


NUM_PRESSURE_BLOCKS = 32
_CACHE_CALLS = (
    "acquire",
    "commit",
    "finish_request",
    "match",
    "evict",
    "on_uncached",
    "rehome",
    "clear",
)


def _pressure_trace(layout: str, dcp: int, pmu: int | None) -> Iterator[Scheduler]:
    """Steps of multi-turn sessions with forks, aborts and connector
    evictions of held blocks, on a pool too small to keep every snapshot."""
    scheduler = _scheduler(
        LAYOUTS[layout](),
        num_blocks=NUM_PRESSURE_BLOCKS,
        max_num_batched_tokens=96,
        dcp=dcp,
        prefix_match_unit=pmu,
    )
    rng = random.Random(dcp)
    hbs = _hash_block_size(scheduler)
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
        held = [
            b.block_id
            for b in scheduler.kv_cache_manager.block_pool.blocks
            if b.cache_ref_cnt
        ]
        if held and rng.random() < 0.1:
            block_id = rng.choice(held)
            scheduler.kv_cache_manager.evict_blocks({block_id})
        yield scheduler


@pytest.mark.parametrize(("layout", "dcp", "pmu"), CASES)
def test_the_cache_is_never_reentered(
    layout: str, dcp: int, pmu: int | None, monkeypatch: pytest.MonkeyPatch
):
    """C-REENTRY: no cache call runs inside another, and the pool applies a
    `Released` only after the call that made it returns. A key the cache adds
    inside a held block (`_cover`) does not call back into it."""
    trace = _pressure_trace(layout, dcp, pmu)
    scheduler = next(trace)
    cache = _cache(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    calls: Counter = Counter()
    depth = [0]

    def guard(name, fn):
        def call(*args, **kwargs):
            calls[name] += 1
            calls["nested"] += depth[0] > 0
            depth[0] += 1
            try:
                return fn(*args, **kwargs)
            finally:
                depth[0] -= 1

        return call

    for name in _CACHE_CALLS:
        monkeypatch.setattr(cache, name, guard(name, getattr(cache, name)))
    monkeypatch.setattr(
        pool, "release_cache_held", guard("apply", pool.release_cache_held)
    )
    for _ in trace:
        pass
    assert calls["on_uncached"] and calls["evict"]
    assert calls["nested"] == 0


def _mid_trace(layout: str, dcp: int, pmu: int | None) -> Scheduler:
    """A scheduler stopped under pressure with requests running and idle
    blocks held, some by the running requests' pinned tips."""
    for step, scheduler in enumerate(_pressure_trace(layout, dcp, pmu)):
        pool = scheduler.kv_cache_manager.block_pool
        if step >= 20 and scheduler.running and len(_idle(pool)) > 2:
            return scheduler
    raise AssertionError("no step with running requests and idle held blocks")


def _idle(pool: BlockPool) -> list[KVCacheBlock]:
    return list(pool.iter_cached_idle_blocks())


@pytest.mark.parametrize(("layout", "dcp", "pmu"), CASES)
def test_every_counted_idle_block_can_be_allocated(
    layout: str, dcp: int, pmu: int | None
):
    """C-AVAILABLE: the free count includes the idle blocks snapshots hold,
    so all of it can be allocated at once, idle states that running requests'
    snapshots hold included."""
    scheduler = _mid_trace(layout, dcp, pmu)
    pool = scheduler.kv_cache_manager.block_pool
    num_free = pool.get_num_free_blocks()
    assert len(pool.get_new_blocks(num_free)) == num_free
    check_cache(_cache(scheduler))


@pytest.mark.parametrize(("layout", "dcp", "pmu"), CASES)
def test_eviction_progress_is_in_blocks(layout: str, dcp: int, pmu: int | None):
    """C-PROGRESS: `evict(1)` returns only once an idle block lost its last
    hold, whatever the snapshots it dropped freed, and each idle block it
    counts reaches the free queue."""
    scheduler = _mid_trace(layout, dcp, pmu)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    queue = pool.free_block_queue
    while num_idle := len(_idle(pool)):
        num_queued = queue.num_free_blocks
        pool.release_cache_held(cache.evict(1))
        freed = queue.num_free_blocks - num_queued
        assert freed >= 1 and len(_idle(pool)) == num_idle - freed
        check_cache(cache)


def test_rejected_commit_adds_no_key():
    """C-COVER: a state inside a full-attention block keys the request's
    block there (`_cover`) only for a snapshot the commit accepts. Here the
    snapshot's delta takes a block another snapshot holds, so the commit
    stops and the pool maps no new key."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=64, prefix_match_unit=8)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    _run(scheduler, _request(list(range(40)), hash_block_size=8))
    (held,) = [b for b in cache.nodes[next(iter(cache.nodes))].blocks[0]][:1]
    assert held.cache_ref_cnt and held.block_hash_num_tokens == BS
    request = _request(list(range(1000, 1030)), hash_block_size=8)
    (tail, state) = pool.get_new_blocks(2)
    num_keys = len(pool.cached_block_hash_to_block)

    released = cache.commit(
        request.request_id,
        prefix_hash=cache.layout.key(request.block_hashes, 24),
        position=24,
        block_tables=([held, tail], []),
        state_blocks=[state],
    )
    pool.release_cache_held(released)
    assert not cache.reqs[request.request_id].committing
    assert tail.block_hash is None
    assert len(pool.cached_block_hash_to_block) == num_keys
    pool.release_cache_held(cache.finish_request(request))
    pool.free_blocks([tail, state])
    check_cache(cache, quiescent=True)


class _TwoClassPool:
    """KV and states have separate queues and share one eviction policy."""

    def __init__(self, num_kv: int, num_states: int, hash_block_size: int):
        self.hash_block_size = hash_block_size
        self.blocks = [KVCacheBlock(i) for i in range(num_kv + num_states)]
        self.null_block = KVCacheBlock(-1)
        self.null_block.is_null = True
        self.num_gpu_blocks = len(self.blocks)
        self.num_kv = num_kv
        self.needed = 0
        self.queues = (
            FreeKVCacheBlockQueue(self.blocks[:num_kv]),
            FreeKVCacheBlockQueue(self.blocks[num_kv:]),
        )
        self.cached_block_hash_to_block = BlockHashToBlockMap(self.blocks)
        self.cached_block_hashes_by_block: dict = {}
        self.idle: dict[int, KVCacheBlock] = {}
        self.cache: SnapshotCache | None = None

    def _class(self, block: KVCacheBlock) -> int:
        return int(block.block_id >= self.num_kv)

    def block_keys(self, block):
        return [block.block_hash] if block.block_hash else []

    def cached_copies(self, key):
        return self.cached_block_hash_to_block.get_blocks(key)

    def get_cached_block(self, block_hash, kv_cache_group_ids):
        blocks = [
            self.cached_block_hash_to_block.get_one_block(
                make_block_hash_with_group_id(block_hash, gid)
            )
            for gid in kv_cache_group_ids
        ]
        return None if None in blocks else blocks

    def iter_cached_idle_blocks(self):
        return iter(self.idle.values())

    def allocate(self, cls: int, key, num_tokens: int) -> KVCacheBlock:
        queue = self.queues[cls]
        if not queue.num_free_blocks:
            assert self.cache is not None
            self.needed = cls
            self.release(self.cache.evict(1))
        block = queue.popleft()
        block.ref_cnt = 1
        block.set_block_hash(key, num_tokens=num_tokens)
        self.cached_block_hash_to_block.insert(key, block)
        return block

    def free(self, blocks: list[KVCacheBlock]) -> None:
        for block in blocks:
            block.ref_cnt -= 1
            assert block.cache_ref_cnt
            self.idle[block.block_id] = block

    def release(self, released: Released) -> None:
        for group in released:
            for block in group:
                assert block.cache_ref_cnt == 0
                if block.ref_cnt:
                    continue
                assert block.block_hash is not None
                self.cached_block_hash_to_block.pop(block.block_hash, block.block_id)
                block.reset_hash()
                del self.idle[block.block_id]
                self.queues[self._class(block)].append(block)


def test_cache_runs_on_a_two_class_pool():
    """The cache needs only the `SnapshotCachePool` surface: on a pool that
    allocates KV and states from separate classes, it commits a request's
    snapshots, and the pool evicts the snapshots holding the class it is
    short of."""
    pool = _TwoClassPool(num_kv=2, num_states=2, hash_block_size=BS)
    group = PrefixLookupGroup(_mamba_group().manager_config, BS, [1])
    layout = SnapshotLayout(
        pool,
        (BS, BS),
        [0],
        {1: group},
        scheduler_block_size=BS,
        allow_partial_hash_hits=False,
        pending_group_ids=[1],
        tail_groups={},
    )

    class ByClass(SnapshotLRU):
        def victim(self):
            for node in self.candidates():
                blocks = node.state if node.children else node.all_blocks()
                if any(
                    not b.ref_cnt and pool._class(b) == pool.needed
                    for b in blocks or ()
                ):
                    return node
            return None

    cache = SnapshotCache(layout, eviction=ByClass())
    pool.cache = cache
    request = _request(list(range(48)))
    keys = [
        [make_block_hash_with_group_id(h, gid) for h in request.block_hashes]
        for gid in (0, 1)
    ]
    kv = [pool.allocate(0, keys[0][i], (i + 1) * BS) for i in range(2)]
    states = {
        (1, (i + 1) * BS): pool.allocate(1, keys[1][i], (i + 1) * BS) for i in range(2)
    }
    for (_, pos), block in states.items():
        released = cache.commit(
            request.request_id,
            prefix_hash=layout.key(request.block_hashes, pos),
            position=pos,
            block_tables=(kv, []),
            state_blocks=[block],
        )
        pool.release(released)
    pool.release(cache.finish_request(request))
    pool.free([*kv, *states.values()])
    check_cache(cache, quiescent=True)
    first, second = sorted(cache.nodes.values(), key=lambda n: n.position)

    state = pool.allocate(1, keys[1][2], 3 * BS)
    assert first.state is None and second.state is not None
    assert state is not None and pool._class(state) == 1
    block = pool.allocate(0, keys[0][2], 3 * BS)
    assert not cache.nodes and pool._class(block) == 0
    check_cache(cache)
