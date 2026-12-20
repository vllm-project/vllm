# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot matching, recovery, eviction and block ownership."""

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
    new_kv_cache_group,
    new_kv_cache_layer,
    new_kv_cache_spec,
    new_mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit import utils as pd_utils
from vllm.config import KVTransferConfig
from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_manager import SnapshotHit
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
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
from vllm.v1.core.snapshot import Snapshot
from vllm.v1.core.snapshot_eviction import SnapshotLRU
from vllm.v1.core.snapshot_kv_cache_coordinator import SnapshotKVCacheCoordinator
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    prefix_lookup_groups,
)
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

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
    num_hash_lookahead_tokens: int = 0,
    mamba_shared_prefix_checkpoint: bool = False,
    **kwargs,
) -> Scheduler:
    """A scheduler over `groups`, built as the engine core builds one."""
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


def _hashed(scheduler: Scheduler) -> set[int]:
    pool = scheduler.kv_cache_manager.block_pool
    return {b.block_id for b in pool.blocks if b.block_hash is not None}


# Reuse across turns.


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_full_attention_past_a_coarse_state_is_kept(mode: str):
    """Full-attention KV past the last coarse Mamba state stays cached."""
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
    """Windows are saved at the last scheduler block, past the prompt end."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=400)
    prompt = list(range(40))
    _run(scheduler, _request(prompt, max_tokens=60))
    assert _hit(scheduler, prompt + [7] * 60 + list(range(1000, 1030))) == 96


# Eviction by snapshot.


def _pop_uncached(scheduler: Scheduler) -> list:
    """Hand out every uncached free block, so the next pop needs a victim."""
    pool = scheduler.kv_cache_manager.block_pool
    return pool.get_new_blocks(pool.free_block_queue.num_free_blocks)


def test_full_attention_evicts_leaves_in_lru_order():
    """Leaves go in LRU order; a parent that becomes a leaf goes next."""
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
    """A request ending on an inner snapshot makes it most recently used."""
    scheduler = _scheduler(LAYOUTS[layout](), num_blocks=num_blocks, mode=mode)
    a = list(range(64))
    b = list(range(5000, 5064))
    _run(scheduler, _request(a + list(range(1000, 1033))))
    _run(scheduler, _request(b + [1]))
    _run(scheduler, _request(a + [2]))
    _run(scheduler, _request(list(range(9000, 9177))))
    assert (_hit(scheduler, a + [3]), _hit(scheduler, b + [3])) == (64, 48)


def _eviction_order(scheduler: Scheduler, labels: dict[Snapshot, str]) -> list[str]:
    """Node labels in the order pressure takes what a request resumes from."""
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


def test_batch_eviction_skips_active_blocks_and_stops_at_budget():
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=48)
    roots = [_turn(scheduler, [i] * 17) for i in range(4)]
    cache = _cache(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    # The oldest snapshot cannot free anything until its reader is done.
    readers = roots[0].all_blocks()
    pool.touch(readers)
    assert cache.eviction.victims(3) == roots[1:3]
    pool.release_cache_held(cache.evict(3))
    assert list(cache.nodes.values()) == [roots[0], roots[3]]
    pool.free_blocks(readers)
    check_cache(cache, quiescent=True)


@pytest.mark.parametrize("decode_first", [False, True])
def test_decode_eviction_order(decode_first: bool):
    scheduler = _scheduler([_fa_group(), _mamba_group()], num_blocks=48)
    cache = _cache(scheduler)
    cache.eviction = SnapshotLRU(decode_first=decode_first)
    prompt = list(range(40))
    _run(scheduler, _request(prompt, max_tokens=30))
    labels = {n: str(n.position) for n in cache.nodes.values() if n.state is not None}
    assert sorted(labels.values()) == ["32", "64"]
    assert _eviction_order(scheduler, labels) == (
        ["64", "32"] if decode_first else ["32", "64"]
    )


@pytest.mark.parametrize("layout", ["mamba", "full", "swa"])
def test_superseded_turn_goes_first(layout: str):
    """Block mode's `_deprioritize_superseded_state`: a superseded state goes
    first; without a Mamba group, eviction is plain LRU."""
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
        assert isinstance(cache.eviction, SnapshotLRU)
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
    assert isinstance(cache.eviction, SnapshotLRU)
    assert not cache.eviction.deprioritized
    assert _eviction_order(scheduler, labels) == ["b", "a1", "y2", "x2", "x3"]


def test_preempted_prefill_resumes_from_its_state():
    """A request preempted between prefill chunks resumes from its state."""
    prompt = list(range(100))
    scheduler = _load_scheduler(
        True, "snapshot", num_blocks=64, max_num_batched_tokens=48
    )
    request = _request(prompt, max_tokens=4)
    scheduler.add_request(request)
    _step(scheduler)
    assert request.num_computed_tokens == 48
    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)
    check_cache(_cache(scheduler))
    assert _hit(scheduler, prompt) == 48


# Matches equal block mode's finder on the same pool.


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
    """Kimi-K3.1's layout at DCP: every hit is at least block mode's."""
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

    manager = scheduler.kv_cache_manager
    manager.enable_kv_cache_events = True
    retry = _request(list(range(49)))
    retry.kv_cache_report_mode = "full"
    hit, length, _ = manager.get_computed_blocks(retry)
    assert length == 48 and not manager.block_pool.take_events()
    _allocate(
        scheduler, retry, 1, new_computed_blocks=hit, num_new_computed_tokens=length
    )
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


def test_lookahead_leaves_no_key_for_final_kv_tail():
    scheduler = _scheduler(
        SPEC_LAYOUTS["mamba32+mtp"](),
        num_blocks=128,
        num_hash_lookahead_tokens=2,
        num_speculative_tokens=2,
    )
    _run(
        scheduler, _request(list(range(16)), max_tokens=1, num_hash_lookahead_tokens=2)
    )
    assert not _cache(scheduler).nodes


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_window_hit_from_blocks_two_requests_cached(mode: str):
    """A window hit combines blocks two requests cached, as block mode does."""
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=400, mode=mode)
    prompt = list(range(1000, 1080))
    _run(scheduler, _request(prompt))
    _run(scheduler, _request(prompt[:40]))
    assert _hit(scheduler, prompt[:48] + [1]) == 48


def test_window_probe_borrows_until_allocation():
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=400)
    prompt = list(range(1000, 1080))
    probe = prompt[:48] + [1]
    # An older, unheld copy must not hide the snapshot's window.
    pool = scheduler.kv_cache_manager.block_pool
    older = pool.get_new_blocks(3)
    pool.cache_full_blocks(_request(prompt), older, 0, 3, BS, 1)
    pool.free_blocks(older)
    _run(scheduler, _request(prompt))
    assert _hit(scheduler, probe) < 48
    _run(scheduler, _request(prompt[:40]))
    cache = _cache(scheduler)
    assert isinstance(cache.eviction, SnapshotLRU)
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


def test_waiting_request_probe_honors_prompt_scoring_limit():
    scheduler = _scheduler(LAYOUTS["dflash"](), num_blocks=128)
    manager = scheduler.kv_cache_manager
    prompt = list(range(97))
    _run(scheduler, _request(prompt))
    request = _request(prompt)
    assert manager.get_num_cached_tokens(request) == 96
    request.prefix_cache_hit_limit = 32
    assert (
        manager.get_num_cached_tokens(request)
        == manager.get_computed_blocks(request)[1]
        == 32
    )


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_drafter_blocks_under_an_existing_snapshot_are_kept(mode: str):
    """Drafter blocks cached below an existing snapshot are kept and hit."""
    scheduler = _scheduler(LAYOUTS["dflash"](), num_blocks=400, mode=mode)
    system = list(range(70))
    _run(scheduler, _request(system + list(range(1000, 1055))))
    assert _hit(scheduler, system + list(range(2000, 2026))) == 48
    _run(scheduler, _request(system + list(range(2000, 2026))))
    assert _hit(scheduler, system + list(range(3000, 3026))) == 64


# Eviction reaches pinned snapshots last.


def test_shared_window_blocks_are_reclaimed():
    """Window blocks shared by consecutive snapshots are reclaimed."""
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=64)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    prompt = list(range(100, 197))
    _run(scheduler, _request(prompt))
    _run(scheduler, _request(prompt[:96] + list(range(500, 533))))
    n96, n112, n128 = sorted(cache.nodes.values(), key=lambda n: n.position)
    assert isinstance(cache.eviction, SnapshotLRU)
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


@pytest.mark.parametrize("hybrid", [False, True])
def test_external_load_after_a_truncated_hit(hybrid: bool):
    """A connector load past a truncated local hit: full attention pins the cut
    and extends from it; a hybrid cut pins nothing and commits nothing."""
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
    """A same-step duplicate keeps its own copies; when the pool pops one, the
    node takes the other. KV events pair up per copy."""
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
    assert r2.num_computed_tokens == 64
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
    assert r1_copy.block_hash is not None
    key = (0, maybe_convert_block_hash(get_block_hash(r1_copy.block_hash)))
    removals = pool.take_events()
    assert _replay(removals)[key] == 0
    events.extend(removals)
    pool.free_blocks(held)
    _run(scheduler)

    stored = _replay(events)
    cached = Counter(
        (
            get_group_id(b.block_hash),
            maybe_convert_block_hash(get_block_hash(b.block_hash)),
        )
        for b in pool.blocks
        if b.block_hash is not None
    )
    assert (+stored).keys() == cached.keys()
    # Each group holds one copy. Extra copies can keep their hashes on
    # the free queue until the pool reuses them.
    owned = Counter(
        (
            get_group_id(b.block_hash),
            maybe_convert_block_hash(get_block_hash(b.block_hash)),
        )
        for b in pool.blocks
        if b.cache_ref_cnt and b.block_hash is not None
    )
    assert owned == Counter(dict.fromkeys(cached, 1))
    check_cache(cache, quiescent=True)
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert not _hashed(scheduler)
    events += pool.take_events()
    assert not any(_replay(events).values())


def _replay(events: list) -> Counter:
    """Per key, `BlockStored` minus `BlockRemoved` events."""
    stored: Counter = Counter()
    for event in events:
        if isinstance(event, BlockStored):
            stored.update((event.group_idx, h) for h in event.block_hashes)
        elif isinstance(event, BlockRemoved):
            stored.subtract((event.group_idx, h) for h in event.block_hashes)
    return stored


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_duplicate_copy_uncached_while_another_is_cached_is_not_removed(mode: str):
    """Uncaching a duplicate copy emits no `BlockRemoved` while a copy stays."""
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


@pytest.mark.parametrize("trim", [False, True])
def test_repair_skips_a_snapshot_its_eviction_already_removed(trim: bool):
    """With a prefix match unit of 8, block 7 holds N120's tail (key 120, no
    other copy) and N128's full block (key 128; B, mid-prefill, has a copy).
    Evicting it outside the cache removes N120 and its subtree, N128 too; the
    repair must not then move dead N128 onto B's copy, which would stay
    cached with no snapshot to resume it. If N120 already dropped its state
    and tail, only N128 needs the block, and B can repair it."""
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
    if trim:
        while any(n.state is not None for n in nodes.values() if n.position <= 128):
            scheduler.kv_cache_manager.block_pool.release_cache_held(cache.evict(1))
        assert block not in nodes[120].blocks[0]
    scheduler.max_num_scheduled_tokens = 136
    b = _request(
        shared + list(range(5000, 5200)),
        hash_block_size=hbs,
        skip_reading_prefix_cache=not trim,
    )
    scheduler.add_request(b)
    _step(scheduler)
    copy = scheduler.kv_cache_manager.coordinator.get_blocks(b.request_id)[0][7]
    assert copy.block_hash == block.block_hash and not copy.cache_ref_cnt
    scheduler.kv_cache_manager.evict_blocks({block.block_id})
    if trim:
        assert nodes[128].alive and nodes[128].blocks[0][-1] is copy
        assert copy.cache_ref_cnt == 1
    else:
        assert not nodes[128].alive and not copy.cache_ref_cnt
    check_cache(cache)
    _run(scheduler)


# Preemption inside the step that cached the blocks.


@pytest.mark.parametrize("mode", ["block", "snapshot"])
@pytest.mark.parametrize("layout", ["fa", "fa2"])
def test_in_step_preemption_rolls_back_unwritten_blocks(layout: str, mode: str):
    """Blocks of a chunk preempted before execution are never reused."""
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
    _step(scheduler)
    assert low.status == RequestStatus.PREEMPTED
    assert _hit(scheduler, prompt) == 96
    _run(scheduler)


# Stale states, accounting, reset.


@pytest.mark.parametrize(("layout", "dcp", "pmu"), CASES)
def test_free_count_tracks_physical_usage(layout: str, dcp: int, pmu: int | None):
    """The free count equals the blocks a fresh pool would hand out."""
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
    """A state saved inside a block this step does not delay admission."""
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
            num_scheduled = _step(scheduler).num_scheduled_tokens
            steps.append([num_scheduled.get(r.request_id, 0) for r in requests])
        scheduled[mode] = steps
    assert scheduled["snapshot"] == scheduled["block"]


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
    _run(scheduler)
    assert scheduler.reset_prefix_cache()
    assert isinstance(cache.eviction, SnapshotLRU)
    assert not cache.nodes and not cache.eviction.lru
    assert not any(
        b.cache_ref_cnt for b in scheduler.kv_cache_manager.block_pool.blocks
    )
    assert not _hashed(scheduler)
    _run(scheduler, _request(prompt))
    assert _hit(scheduler, prompt) == 48


# Supported and unsupported setups.


def test_single_group_connector_falls_back_only_in_auto():
    name = "ExampleConnector"
    vllm_config = pd_utils.create_vllm_config(kv_connector=name, kv_role="kv_both")
    vllm_config.cache_config.prefix_caching_mode = "auto"
    vllm_config._verify_prefix_caching_mode()
    assert vllm_config.cache_config.prefix_caching_mode == "block"
    vllm_config.cache_config.prefix_caching_mode = "snapshot"
    with pytest.raises(ValueError, match=f"KV connectors \\({name}\\).*#supported"):
        vllm_config._verify_prefix_caching_mode()


def test_prefill_context_parallel_is_rejected_and_disabled_caching_is_not():
    """PCP is rejected; without prefix caching the mode is ignored."""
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


# Connector loads. A request with an asynchronous load waits with its local
# hit allocated and caches the loaded blocks only when the load lands
# (`delay_cache_blocks`).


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
    return _scheduler(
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


def _start_load(scheduler: Scheduler, request: Request, num_tokens: int) -> None:
    """Admit `request`; the connector loads `num_tokens` past its local hit."""
    connector = scheduler.connector
    assert isinstance(connector, pd_utils.MockKVConnector)
    connector.config = pd_utils.MockKVConfig(matched_tokens=num_tokens, is_async=True)
    scheduler.add_request(request)
    _step(scheduler)
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    connector.config = pd_utils.MockKVConfig()


@pytest.mark.parametrize("abort", [False, True])
def test_unfinished_load_does_not_publish_windows(abort: bool):
    scheduler = _load_scheduler(False, "snapshot", "fail", groups=LAYOUTS["swa"]())
    request = _request(list(range(97)))
    _start_load(scheduler, request, 64)
    ids = {request.request_id}
    if abort:
        scheduler.finish_requests(ids, RequestStatus.FINISHED_ABORTED)
    _step(scheduler, finished_recving=ids, failed_recving=set() if abort else ids)
    assert request.is_finished() and not _hashed(scheduler)
    check_cache(_cache(scheduler), quiescent=True)


def test_abort_keeps_completed_decode_window():
    scheduler = _scheduler(LAYOUTS["swa+mamba"](), num_blocks=128)
    prompt = list(range(40))
    request = _request(prompt, max_tokens=120)
    scheduler.add_request(request)
    for _ in range(60):
        _step(scheduler)
    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
    assert _hit(scheduler, prompt + [7] * 60) == 96
    check_cache(_cache(scheduler), quiescent=True)


def test_failed_sync_load_does_not_republish_windows():
    scheduler = _load_scheduler(False, "snapshot", groups=LAYOUTS["swa"]())
    scheduler.connector.config = pd_utils.MockKVConfig(
        matched_tokens=64, is_async=False
    )
    request = _request(list(range(129)), max_tokens=3)
    scheduler.add_request(request)
    _step(scheduler, failed_sync_recving={request.request_id})
    assert request.status == RequestStatus.PREEMPTED and not _hashed(scheduler)
    _run(scheduler)


@pytest.mark.parametrize("load", [False, True])
def test_full_report_uses_only_the_adopted_prefix(load: bool):
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=128)
    manager = scheduler.kv_cache_manager
    tokens = list(range(113))
    for n in (33, 97):
        _run(scheduler, _request(tokens[:n]))
    node = next(n for n in _cache(scheduler).nodes.values() if n.position == 96)
    assert node.state
    manager.evict_blocks({node.state[0].block_id})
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
    _allocate(
        scheduler,
        request,
        0 if load else 1,
        new_computed_blocks=hit,
        num_new_computed_tokens=length,
        num_external_computed_tokens=16 if load else 0,
        delay_cache_blocks=load,
    )
    stored = [
        (e.group_idx, len(e.token_ids))
        for e in manager.take_events()
        if isinstance(e, BlockStored)
    ]
    assert stored == ([(0, 96)] if load else [(0, 32), (1, 16)])
    manager.free(request)


def test_loaded_checkpoint_shares_attention_without_a_fork_snapshot():
    groups = LAYOUTS["mamba"]() + [_swa_group(bounded_replay=True)]
    scheduler = _scheduler(groups, num_blocks=64)
    manager = scheduler.kv_cache_manager
    first = list(range(97))
    second = first[:64] + list(range(200, 217))
    _run(scheduler, _request(first))
    request = _request(second)
    request.kv_transfer_params = {"do_remote_prefill": True}
    request.kv_cache_report_mode = "full"
    manager.enable_kv_cache_events = manager.block_pool.enable_kv_cache_events = True
    blocks, local, _, diverged = manager.get_computed_blocks_for_connector(request)
    assert diverged and local == 64
    _allocate(
        scheduler,
        request,
        0,
        new_computed_blocks=blocks,
        num_new_computed_tokens=local,
        num_external_computed_tokens=16,
        delay_cache_blocks=True,
    )
    # Replay-only groups allocate scratch space, but never supply cached KV.
    assert [
        e.group_idx for e in manager.take_events() if isinstance(e, BlockStored)
    ] == [0]
    manager.cache_blocks(request, 80)
    manager.free(request)
    assert _hit(scheduler, first) == 96 and _hit(scheduler, second) == 80
    check_cache(_cache(scheduler), quiescent=True)


@pytest.mark.parametrize(("layout", "dcp"), [("kimi", 2), ("mamba32", 1)])
def test_load_past_a_cut_sub_block_hit_is_indexed(layout: str, dcp: int):
    """A connector load past a cut sub-block hit is indexed for the next turn."""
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
        _run(scheduler)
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
    """A failed load keeps the local hit cached, as in block mode."""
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
        output = _step(scheduler)
        (new_req,) = output.scheduled_new_reqs
        assert new_req.num_computed_tokens == resume
    _run(scheduler)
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
    """No cache call runs inside another."""
    trace = _pressure_trace(layout, dcp, pmu)
    scheduler = next(trace)
    cache = _cache(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    calls = set()
    active = None

    def guard(name, fn):
        def call(*args, **kwargs):
            nonlocal active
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
    monkeypatch.setattr(
        pool, "release_cache_held", guard("apply", pool.release_cache_held)
    )
    for _ in trace:
        pass
    assert {"on_uncached", "evict"} <= calls


@pytest.mark.parametrize(("layout", "dcp", "pmu"), CASES)
def test_every_counted_idle_block_can_be_allocated(
    layout: str, dcp: int, pmu: int | None
):
    """Every block in the free count can be allocated at once."""
    for step, scheduler in enumerate(_pressure_trace(layout, dcp, pmu)):
        pool = scheduler.kv_cache_manager.block_pool
        if (
            step >= 20
            and scheduler.running
            and len(list(pool.iter_cached_idle_blocks())) > 2
        ):
            break
    else:
        pytest.fail("no step with running requests and idle held blocks")
    num_free = pool.get_num_free_blocks()
    assert len(pool.get_new_blocks(num_free)) == num_free
    check_cache(_cache(scheduler))


def test_rejected_commit_adds_no_key():
    """A rejected commit maps no key."""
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
    pool.release_cache_held(cache.finish_request(request.request_id))
    pool.free_blocks([tail, state])
    check_cache(cache, quiescent=True)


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
    """A `FullAttentionManager` subclass snapshot mode does not classify."""
    return new_kv_cache_group(
        ["fa_subclass"],
        manager_cls.layer_config(
            new_kv_cache_spec(block_size=BS, num_kv_heads=1, head_size=1), **params
        ),
    )


ROUTING = {
    **{name: (make, 1) for name, make in LAYOUTS.items()},
    "fa+replay": (lambda: [_fa_group(), _swa_group(bounded_replay=True)], 1),
    "mamba-only": (lambda: [_mamba_group()], 1),
    "swa-dcp": (lambda: [_fa_group(), _swa_group()], 2),
    "sparse-swa": (lambda: [_fa_group(), _sparse_swa_group()], 1),
    "hisparse": (lambda: [_full_attention_subclass_group(HiSparseHostManager)], 1),
    "sink": (
        lambda: [_full_attention_subclass_group(SinkFullAttentionManager, sink_len=BS)],
        1,
    ),
}


@pytest.mark.parametrize(
    ("layout", "mode", "expected"),
    [
        ("mamba", None, "snapshot"),
        ("swa", None, "snapshot"),
        ("fa2", None, "block"),
        ("mamba", "block", "block"),
        ("fa", None, "block"),
        ("fa", "snapshot", "block"),
        ("fa+replay", "snapshot", "block"),
        ("mamba-only", None, "block"),
        ("mamba-only", "snapshot", "without full-attention"),
        ("swa-dcp", "snapshot", "decode context parallelism"),
        ("sparse-swa", "snapshot", "SparseSlidingWindowManager"),
        ("hisparse", "snapshot", "HiSparseHostManager"),
        ("sink", "snapshot", "SinkFullAttentionManager"),
    ],
)
def test_mode_selection(layout: str, mode: str | None, expected: str):
    """`auto` (None) picks snapshots where supported; `snapshot` rejects the
    rest; one cacheable full-attention group runs block mode."""
    groups, dcp = ROUTING[layout]
    if expected not in ("snapshot", "block"):
        with pytest.raises(ValueError, match=f"does not support.*{expected}"):
            _scheduler(groups(), num_blocks=32, mode=mode, dcp=dcp)
        return
    scheduler = _scheduler(groups(), num_blocks=64, mode=mode, dcp=dcp)
    snapshot_cache = scheduler.kv_cache_manager.snapshot_cache
    assert (snapshot_cache is not None) == (expected == "snapshot")
    if layout in LAYOUTS:
        tokens = list(range(49))
        _run(scheduler, _request(tokens))
        assert _hit(scheduler, tokens) == 48


def test_window_gap_skips_only_unindexed_blocks():
    scheduler = _scheduler(LAYOUTS["swa"](), num_blocks=128)
    tokens = list(range(161))
    _run(scheduler, _request(tokens[:81]))
    cache = _cache(scheduler)
    tables = [[], [cache.pool.null_block] * 10]
    hashes = _request(tokens).block_hashes

    def probe(position):
        return cache.layout.window_at(
            hashes, position, tables, indexed_through=cache.max_position
        )

    # The empty table can borrow the cached window at 80, but nothing later.
    assert probe(16)[1] <= 80
    assert probe(80)[0] is not None
    assert probe(96)[1] > 160


def test_long_request_skips_positions_beyond_the_index():
    """Capping snapshot search must still allow a longer request to reuse the tip."""
    scheduler = _scheduler(LAYOUTS["mamba"](), num_blocks=128)
    tokens = list(range(4097))
    _run(scheduler, _request(tokens[:65]))
    probes = []

    class Hashes(list):
        def __getitem__(self, index):
            probes.append(index)
            return super().__getitem__(index)

    request = _request(tokens)
    coordinator = scheduler.kv_cache_manager.coordinator
    _, hit, _ = coordinator.find_longest_cache_hit(Hashes(request.block_hashes), 4096)
    assert hit == 64
    # At most one extra full block is needed to discover a possible fork.
    assert max(probes) <= hit // BS


def test_dropped_partial_checkpoint_releases_tail_and_can_resume_again():
    scheduler = _scheduler(_kimi_groups(), num_blocks=64, dcp=4)
    pool = scheduler.kv_cache_manager.block_pool
    cache = _cache(scheduler)
    prompt = list(range(41))
    _run(scheduler, _request(prompt, max_tokens=30))
    parent, child = sorted(cache.nodes.values(), key=lambda n: n.position)
    (tail,) = parent.blocks[3]
    held = _pop_uncached(scheduler)
    held += pool.get_new_blocks(1)
    assert parent.state is None and not parent.blocks[3]
    assert child.blocks[3] == [tail] and tail.cache_ref_cnt == 1
    assert _hit(scheduler, prompt + [7] * 29 + [1]) == 64
    assert _hit(scheduler, prompt) == 0
    check_cache(cache)
    pool.free_blocks(held)
    _run(scheduler, _request(prompt))
    assert _hit(scheduler, prompt) == 32
    assert _hit(scheduler, prompt + [7] * 29 + [1]) == 64
    check_cache(cache, quiescent=True)


@pytest.mark.parametrize(
    ("draft_block_size", "num_evicted", "hit"), [(BS, 2, 112), (2 * BS, 3, 96)]
)
def test_full_attention_groups_evict_a_position_together(
    draft_block_size: int, num_evicted: int, hit: int
):
    """With only full-attention groups, block mode frees a request's blocks by
    position, so eviction takes the last position from every group, as
    dropping a snapshot would. Freeing group by group would evict only the
    first group's blocks and keep the other's, which cannot hit (96 and 64)."""
    groups = [_fa_group(), _fa_group(block_size=draft_block_size, name="draft")]
    scheduler = _scheduler(groups, num_blocks=64, mode=None)
    assert scheduler.kv_cache_manager.snapshot_cache is None
    pool = scheduler.kv_cache_manager.block_pool
    tokens = list(range(129))
    _run(scheduler, _request(tokens))
    held = pool.get_new_blocks(pool.get_num_free_blocks() - len(_hashed(scheduler)))
    held += pool.get_new_blocks(num_evicted)
    assert _hit(scheduler, tokens) == hit
    pool.free_blocks(held)


@pytest.mark.parametrize("mode", ["auto", "snapshot", "block"])
@pytest.mark.parametrize(
    "connector",
    [
        "OffloadingConnector",
        "SimpleCPUOffloadConnector",
        "MooncakeStoreConnector",
        "MooncakeConnector",
        "MooncakePullConnector",
        "NixlConnector",
        "NixlPullConnector",
        "NixlPushConnector",
    ],
)
def test_connector_keeps_local_cache_mode(mode, connector):
    config = pd_utils.create_vllm_config(kv_connector=connector, kv_role="kv_both")
    config.cache_config.prefix_caching_mode = mode
    config._verify_prefix_caching_mode()
    assert config.cache_config.prefix_caching_mode == mode


@pytest.mark.parametrize("lazy", [False, True])
def test_cpu_offload_restores_snapshot(lazy):
    from tests.v1.simple_kv_offload.test_scheduler import simulate_store_completion
    from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
        SimpleCPUOffloadConnector,
    )
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    config = pd_utils.create_vllm_config(
        block_size=BS,
        max_num_batched_tokens=512,
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"num_cpu_blocks": 64, "lazy_offload": lazy},
    )
    kv = pd_utils.make_kv_cache_config(
        BS, mamba_enabled=True, num_blocks=32, enable_prefix_caching=True
    )
    kv.prefix_cache_retention_interval = 0
    scheduler = pd_utils.create_scheduler(
        config, num_blocks=32, kv_cache_config=kv, hash_block_size=BS
    )
    tokens = list(range(65))
    req = _request(tokens)
    scheduler.add_request(req)
    assert isinstance(scheduler.connector, SimpleCPUOffloadConnector)
    offload = scheduler.connector.scheduler_manager
    assert offload is not None
    # Lazy offload sees idle blocks on the step after the request finishes.
    for _ in range(5):
        idle = req.is_finished()
        meta = _step(scheduler).kv_connector_metadata
        assert isinstance(meta, SimpleCPUOffloadMetadata)
        if meta.store_event >= 0:
            simulate_store_completion(offload, meta.store_event)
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


def test_remote_state_cannot_replace_missing_window():
    scheduler = _scheduler(LAYOUTS["swa+mamba"](), num_blocks=64)
    manager = scheduler.kv_cache_manager
    tokens = list(range(97))
    _run(scheduler, _request(tokens[:72]))
    node = next(n for n in _cache(scheduler).nodes.values() if n.position == 64)
    assert node.state
    manager.evict_blocks({node.state[0].block_id})
    req = _request(tokens)
    req.kv_transfer_params = {"do_remote_prefill": True}
    _, length, _, diverged = manager.get_computed_blocks_for_connector(req)
    assert not diverged and length == _hit(scheduler, tokens) < 64


@pytest.mark.parametrize("failed", [True, False])
def test_mooncake_load_extends_local_snapshot(monkeypatch, failed):
    from unittest.mock import Mock

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import scheduler
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
        MooncakeLookupResult,
    )

    client = Mock()
    monkeypatch.setattr(scheduler, "LookupKeyClient", lambda config: client)
    s = _scheduler(
        [_fa_group(), _mamba_group()],
        num_blocks=64,
        mode="auto",
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeStoreConnector",
            kv_role="kv_consumer",
            kv_load_failure_policy="recompute",
        ),
    )
    client.lookup.return_value = MooncakeLookupResult(0, ())
    _run(s, _request(list(range(40))))
    tokens = list(range(32)) + list(range(500, 569))
    client.lookup.return_value = MooncakeLookupResult(64, (64, 64))
    req = _request(tokens, max_tokens=2)
    s.add_request(req)
    _step(s)
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert _hit(s, tokens) == 32
    _step(
        s,
        finished_recving={req.request_id},
        failed_recving={req.request_id} if failed else set(),
    )
    output = _step(s)
    assert output.scheduled_new_reqs[0].num_computed_tokens == (32 if failed else 64)
    _run(s)
    check_cache(_cache(s), quiescent=True)
