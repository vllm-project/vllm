# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core planning of store loads: the hit rules run over the GPU prefix cache
and the store's answers, the planned keys reach the load job, and the
scheduler asks the store only about requests its connector loads nothing
for."""

from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.store import loads
from vllm.distributed.kv_transfer.kv_connector.store.loads import StoreLoadPlanner
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    HiSparseHostManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.request import RequestStatus

from .utils import (
    HeldKeysStore,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    make_kv_cache_group,
    make_store_load_planner,
)

pytestmark = pytest.mark.cpu_test


def _attention(block_size: int) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size, num_kv_heads=4, head_size=16, dtype=torch.float16
    )


def _planner(
    store: HeldKeysStore, kv_cache_config: KVCacheConfig, **config_kwargs
) -> StoreLoadPlanner:
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector", kv_role="kv_both"
    )
    for name, value in config_kwargs.items():
        setattr(vllm_config.cache_config, name, value)
    return make_store_load_planner(store, kv_cache_config, vllm_config)


def _blocks(*group_block_ids: list[int]) -> KVCacheBlocks:
    return KVCacheBlocks(
        tuple(
            [KVCacheBlock(block_id) for block_id in block_ids]
            for block_ids in group_block_ids
        )
    )


def _load_keys(planner: StoreLoadPlanner, request, blocks: KVCacheBlocks, num_tokens):
    assert planner.update_state_after_alloc(request, blocks, num_tokens)
    assert isinstance(planner.store, HeldKeysStore)
    (job,) = planner.store.take_loads()
    assert job.request_id == request.request_id
    return [(key.group_id, key.start, key.end) for key in job.keys], job.block_ids


def test_store_hit_loads_every_block_up_to_the_hit():
    store = HeldKeysStore({(0, end) for end in (16, 32, 48, 64)})
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=80, block_size=16)

    # The last token is recomputed, so the hit stops at 64 of 80 tokens.
    assert planner.get_num_new_matched_tokens(request, 0) == (64, True)
    keys, block_ids = _load_keys(
        planner, request, _blocks([11, 12, 13, 14, 15]), num_tokens=64
    )
    assert keys == [(0, 0, 16), (0, 16, 32), (0, 32, 48), (0, 48, 64)]
    assert block_ids == [11, 12, 13, 14]


def test_store_hole_ends_the_hit():
    store = HeldKeysStore({(0, end) for end in (16, 48, 64)})
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (16, True)


def test_local_hit_covers_a_hole_in_the_store():
    """A block within the scheduler's local hit need not be in the store: the
    hit continues into the store's blocks after it, which plain store lookups
    from token 0 miss."""
    store = HeldKeysStore({(0, end) for end in (16, 48, 64)})
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 32) == (32, True)
    keys, _ = _load_keys(planner, request, _blocks([1, 2, 3, 4, 5]), num_tokens=32)
    assert keys == [(0, 32, 48), (0, 48, 64)]


def test_store_is_asked_only_about_keys_past_the_local_hit():
    """A hit never loads a key within the local hit, so a long local hit with
    a short new input asks the store about the new blocks only."""
    store = HeldKeysStore({(0, end) for end in (16, 32, 48, 64)})
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 32) == (32, True)
    assert store.asked == [(0, 32, 48), (0, 48, 64)]


def test_a_prefetched_request_asks_about_every_key():
    """A prefetch asks about every key before the local hit is known; the
    request's lookup asks about the same keys, so the store answers from it."""
    store = HeldKeysStore({(0, end) for end in (16, 32, 48, 64)})
    store.prefetches = True
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=80, block_size=16)
    planner.on_new_request(request)

    assert planner.get_num_new_matched_tokens(request, 32) == (32, True)
    assert store.asked == [(0, 0, 16), (0, 16, 32), (0, 32, 48), (0, 48, 64)]


def test_groups_the_store_does_not_hold_do_not_limit_the_hit():
    """Groups outside external transfer are rebuilt after a load, so the store
    is asked only about the transferable ones."""
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["layer0"], _attention(16)),
            make_kv_cache_group(["layer1"], _attention(16), enable_kv_transfer=False),
        ],
    )
    store = HeldKeysStore({(0, 16), (0, 32)})
    planner = _planner(store, kv_cache_config)
    request = create_request(num_tokens=48, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)
    assert {group_id for group_id, _, _ in store.asked} == {0}


@pytest.mark.parametrize("extra_retained_tokens", [0, 16])
def test_sliding_window_loads_only_the_blocks_its_hit_restores(
    extra_retained_tokens,
):
    """A sliding-window group loads its window before the hit, extended by
    the re-prefill tail an external hit allocates below it."""
    window_group = make_kv_cache_group(
        ["layer1"],
        _attention(16),
        SlidingWindowManager,
        SlidingWindowManager.config(
            sliding_window=32, extra_retained_tokens=extra_retained_tokens
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(16)), window_group],
    )
    ends = (16, 32, 48, 64, 80)
    store = HeldKeysStore({(group_id, end) for group_id in (0, 1) for end in ends})
    planner = _planner(store, kv_cache_config)
    request = create_request(num_tokens=96, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (80, True)
    keys, _ = _load_keys(
        planner,
        request,
        _blocks([1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]),
        num_tokens=80,
    )
    window_ends = [end for group_id, _, end in keys if group_id == 1]
    # 31 tokens before the hit's end span two blocks; 16 more add a third.
    assert window_ends == ([48, 64, 80] if extra_retained_tokens else [64, 80])


def test_key_whose_block_the_allocation_skipped_is_not_loaded():
    """A group may not keep every block of a planned load (the allocation
    gives a sliding window's block the null block): that key is not loaded,
    and every other key keeps its GPU block."""
    kv_cache_config = make_kv_cache_config(16, swa_enabled=True, sw_size=32)
    ends = (16, 32, 48, 64)
    store = HeldKeysStore({(group_id, end) for group_id in (0, 1) for end in ends})
    planner = _planner(store, kv_cache_config)
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (64, True)
    keys, block_ids = _load_keys(
        planner, request, _blocks([1, 2, 3, 4], [0, 0, 0, 5]), num_tokens=64
    )
    assert keys == [(0, 0, 16), (0, 16, 32), (0, 32, 48), (0, 48, 64), (1, 48, 64)]
    assert block_ids == [1, 2, 3, 4, 5]


def test_pending_answer_waits_and_then_plans():
    store = HeldKeysStore({(0, 16), (0, 32)})
    store.pending = True
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=48, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (None, False)
    store.pending = False
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)


def test_load_waits_only_for_the_keys_being_secured():
    """A store may have dropped its lookup answer by the time it has secured
    the planned keys: the planner asks for those keys again, not for a new
    lookup that would start the wait over."""
    store = HeldKeysStore({(0, 16), (0, 32)})
    store.evictions = [None]
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=48, block_size=16)
    assert planner.get_num_new_matched_tokens(request, 0) == (None, False)

    store.pending = True
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)


def test_key_evicted_before_the_load_shortens_the_hit():
    """The planner plans again from the answers it has, in the same call: a
    later call would cost a scheduler step and, for a blocking store, another
    wait for a lookup."""
    store = HeldKeysStore({(0, end) for end in (16, 32, 48, 64)})
    store.evictions = [{(0, 64)}]
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (48, True)
    keys, _ = _load_keys(planner, request, _blocks([1, 2, 3, 4, 5]), num_tokens=48)
    assert keys == [(0, 0, 16), (0, 16, 32), (0, 32, 48)]


def test_keys_gone_at_every_reservation_make_the_request_recompute():
    store = HeldKeysStore({(0, end) for end in (16, 32, 48, 64)})
    store.evictions = [{(0, 64)}, {(0, 48)}]
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=80, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (0, False)


def test_waiting_request_searches_again_only_when_its_inputs_change(monkeypatch):
    """A request may wait many steps for its blocks, and a hit search walks
    all of its keys: the search runs again only when the store's answers, the
    local hit or the keys found gone change."""
    search = MagicMock(wraps=loads.find_prefix_cache_hit)
    monkeypatch.setattr(loads, "find_prefix_cache_hit", search)
    store = HeldKeysStore({(0, 16), (0, 32), (0, 48)})
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=64, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (48, True)
    assert planner.get_num_new_matched_tokens(request, 0) == (48, True)
    assert search.call_count == 1
    assert planner.get_num_new_matched_tokens(request, 16) == (32, True)
    store.held.discard((0, 48))
    assert planner.get_num_new_matched_tokens(request, 16) == (16, True)
    assert search.call_count == 3


def test_request_whose_load_failed_asks_the_store_nothing():
    """A store may keep holding a key whose read keeps failing, so a request
    with a failed load recomputes instead."""
    store = HeldKeysStore({(0, 16), (0, 32)})
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=48, block_size=16)
    request.has_failed_kv_load = True
    assert planner.get_num_new_matched_tokens(request, 0) == (0, False)
    assert store.asked == []


@pytest.mark.parametrize("num_tokens", [64, 65])
@pytest.mark.parametrize("hit_key_held", [True, False])
def test_hit_cut_short_inside_a_block_loads_the_shortest_key_holding_it(
    num_tokens, hit_key_held
):
    """The hit may end inside a block, whether another group or the last token
    ends it there; the load reads the shortest held key of that block reaching
    the hit, and a longer key's tokens past the hit are computed again."""
    kv_cache_config = make_kv_cache_config(
        32, mamba_enabled=True, enable_prefix_caching=True
    )
    kv_cache_config.cache_hit_alignment_tokens = 16
    held = {(0, 32), (0, 64), (1, 48)}
    store = HeldKeysStore(held | {(0, 48)} if hit_key_held else held)
    planner = _planner(store, kv_cache_config, prefix_match_unit=16)
    request = create_request(num_tokens=num_tokens, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (48, True)
    keys, block_ids = _load_keys(
        planner, request, _blocks([1, 2], [0, 3]), num_tokens=48
    )
    assert keys == [(0, 0, 32), (0, 32, 48 if hit_key_held else 64), (1, 32, 48)]
    assert block_ids == [1, 2, 3]


def test_group_keeping_a_longer_hit_loads_only_the_shared_hit():
    """A group whose hit search keeps a longer prefix (the HiSparse host
    tier) loads only the blocks of the hit every group shares."""
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["host"], _attention(16), HiSparseHostManager),
            make_kv_cache_group(["indexer"], _attention(16)),
        ],
    )
    store = HeldKeysStore({(0, 16), (0, 32), (0, 48), (0, 64), (1, 16), (1, 32)})
    planner = _planner(store, kv_cache_config)
    request = create_request(num_tokens=65, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)
    keys, block_ids = _load_keys(
        planner, request, _blocks([1, 2], [3, 4]), num_tokens=32
    )
    assert keys == [(0, 0, 16), (0, 16, 32), (1, 0, 16), (1, 16, 32)]
    assert block_ids == [1, 2, 3, 4]


def test_lookup_asks_only_for_blocks_a_hit_can_end_on():
    """A sliding window's blocks enter a hit only at the hit's end, which
    lands on the scheduler block size."""
    window_group = make_kv_cache_group(
        ["layer1"],
        _attention(8),
        SlidingWindowManager,
        SlidingWindowManager.config(sliding_window=8),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], _attention(32)), window_group],
    )
    store = HeldKeysStore({(0, 32), (1, 32)})
    planner = _planner(store, kv_cache_config)
    request = create_request(num_tokens=96, block_size=8)

    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)
    assert [key for key in store.asked if key[0] == 1] == [(1, 24, 32), (1, 56, 64)]


def test_drafter_lookup_asks_only_for_blocks_a_hit_reads():
    """A DFlash drafter's hit reads only the window before the request's last
    token, so its earlier blocks are not asked for (or leased)."""
    drafter = DFlashSlidingWindowManager.layer_config(
        _attention(16), sliding_window=16, num_speculative_tokens=1
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["layer0"], _attention(16)),
            make_kv_cache_group(["layer1"], drafter),
        ],
    )
    store = HeldKeysStore({(g, end) for g in (0, 1) for end in range(16, 97, 16)})
    planner = _planner(store, kv_cache_config)
    request = create_request(num_tokens=97, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (96, True)
    assert [key for key in store.asked if key[0] == 1] == [(1, 80, 96)]


@pytest.mark.parametrize(
    ("sliding_window", "window_keys"),
    [(16, [(1, 32, 48)]), (32, [(1, 16, 32), (1, 32, 48)])],
)
def test_partial_hash_hit_asks_for_the_window_blocks_it_ends_on(
    sliding_window, window_keys
):
    """With hits finer than the scheduler block, a sliding window's blocks
    before a hit that ends inside a scheduler block are asked for too."""
    window_group = make_kv_cache_group(
        ["layer1"],
        _attention(16),
        SlidingWindowManager,
        SlidingWindowManager.config(sliding_window=sliding_window),
    )
    mamba_group = make_kv_cache_group(
        ["mamba0"],
        MambaSpec(block_size=32, shapes=((16,),), dtypes=(torch.float16,)),
        MambaManager,
        MambaManager.config(enable_prefix_caching=True),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["layer0"], _attention(32)),
            window_group,
            mamba_group,
        ],
        cache_hit_alignment_tokens=16,
    )
    store = HeldKeysStore({(0, 32), (0, 48), (1, 16), (1, 32), (1, 48), (2, 48)})
    planner = _planner(store, kv_cache_config, prefix_match_unit=16)
    request = create_request(num_tokens=49, block_size=16)

    assert planner.get_num_new_matched_tokens(request, 0) == (48, True)
    keys, _ = _load_keys(
        planner, request, _blocks([1, 2], [3, 4, 5, 6], [0, 7]), num_tokens=48
    )
    assert keys == [(0, 0, 32), (0, 32, 48), *window_keys, (2, 32, 48)]


@pytest.mark.parametrize("discarded", [False, True])
def test_a_planned_load_the_scheduler_does_not_use_loads_nothing(discarded):
    """The scheduler may cut a planned load to 0 tokens at allocation (e.g. it
    keeps a local sub-block tail instead), or discard the plan when another
    source loads the request's tokens: then those tokens are not the store's."""
    store = HeldKeysStore({(0, 16), (0, 32)})
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=48, block_size=16)
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)

    if discarded:
        planner.discard(request.request_id)
        assert not planner.loads(request)
    num_tokens = 32 if discarded else 0
    blocks = _blocks([1, 2, 3])
    assert not planner.update_state_after_alloc(request, blocks, num_tokens)
    assert store.take_loads() == []


def test_store_discards_a_lookup_once_its_load_is_planned():
    store = HeldKeysStore({(0, 16), (0, 32)})
    planner = _planner(store, make_kv_cache_config(16))
    request = create_request(num_tokens=48, block_size=16)
    assert planner.get_num_new_matched_tokens(request, 0) == (32, True)
    assert store.discarded == []

    _load_keys(planner, request, _blocks([1, 2, 3]), num_tokens=32)

    assert store.discarded == [request.request_id]


def _scheduler_over_a_store(connector_tokens: int = 0, checksum: bool = False):
    """A scheduler over a MultiConnector whose connector loads
    `connector_tokens` of every request, as a P/D connector does, and whose
    store side holds the first two blocks of every prompt. `checksum` turns on
    KV checksums and MultiConnector's range-aware loads."""
    child = {
        "kv_connector": "MockStoreKVConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "matched_tokens": connector_tokens,
            "is_async": True,
        },
    }
    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [child],
            "load_policy": "range_aware" if checksum else None,
        },
    )
    vllm_config.kv_transfer_config.enable_kv_checksum = checksum
    scheduler = create_scheduler(vllm_config)
    store = scheduler.connector.store_load_backend
    assert isinstance(store, HeldKeysStore)
    store.held = {(0, 16), (0, 32)}
    return scheduler, store


@pytest.mark.parametrize("checksum", [False, True])
@pytest.mark.parametrize("connector_tokens", [0, 32])
def test_the_store_loads_only_what_the_connector_does_not(connector_tokens, checksum):
    """A request the connector loads never waits on a store lookup."""
    scheduler, store = _scheduler_over_a_store(connector_tokens, checksum)
    request = create_request(num_tokens=48, block_size=16, do_remote_prefill=checksum)
    scheduler.add_request(request)
    scheduler.schedule()

    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    loads = store.take_loads()
    if connector_tokens:
        assert (store.asked, loads) == ([], [])
    else:
        (job,) = loads
        block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        assert job.block_ids == block_ids[0][:2]


def test_a_finished_request_drops_its_store_lookup():
    scheduler, store = _scheduler_over_a_store()
    store.pending = True
    request = create_request(num_tokens=48, block_size=16)
    scheduler.add_request(request)
    scheduler.schedule()

    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert store.discarded == [request.request_id]
