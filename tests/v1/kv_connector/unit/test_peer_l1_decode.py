# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode owners lend within a shared budget and preserve eviction order."""

import sys
import threading
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from functools import partial
from uuid import uuid4

import numpy as np
import pytest

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.kv_connector.unit.peer_l1_utils import (
    _publish_blocks,
    wait_until,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    adaptive_peer as adaptive_peer,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    async_scheduler as async_scheduler,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    clock as clock,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    scheduler_resources as scheduler_resources,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    tcp_members as tcp_members,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.async_load import (
    AsyncReceives,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    PeerHandshake,
    PeerWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.decode import DecodeCacheOrder
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    RETIRE_UNPUBLISH_ONLY,
    CleanupQueue,
    NativeOwner,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import compatible
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.scheduler import PeerScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    OwnerDeferred,
    OwnerGated,
    make_peer_key,
    release_grant,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.stats import PeerL1Stats
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


class HintSource:
    def __init__(self):
        self.owners: list[set[bytes]] = [set(), set()]
        self.lock = threading.Lock()
        self.queries: list[list[bytes]] = []

    def query(self, peer_keys):
        self.queries.append(list(peer_keys))
        if not self.lock.acquire(blocking=False):
            return None
        try:
            return np.asarray(
                [
                    any(peer_key in owner for owner in self.owners)
                    for peer_key in peer_keys
                ],
                dtype=np.uint8,
            )
        finally:
            self.lock.release()


def order_pool(scan=2, num_blocks=9):
    init_none_hash(sha256)
    pool = BlockPool(num_blocks, enable_caching=True, hash_block_size=4)
    blocks = pool.get_new_blocks(8)
    request = make_request("order", list(range(32)), 4, sha256)
    pool.cache_full_blocks(request, blocks, 0, 8, 4, 0)
    source, stats = HintSource(), PeerL1Stats()
    source.owners[0].update(make_peer_key(b.block_hash) for b in blocks)
    order = DecodeCacheOrder(pool, source.query, stats, scan)
    pool.eviction_order_policy = order
    order.finish_step()
    return pool, blocks, source, order, stats


def cached(pool):
    return [b for b in pool.free_block_queue.iter_blocks_after(None) if b.block_hash]


def test_decode_order_starts_closed_until_the_first_maintenance_step():
    pool, blocks, source, _, stats = order_pool()
    order = DecodeCacheOrder(pool, source.query, stats, 2)
    pool.eviction_order_policy = order
    pool.free_blocks(blocks[:4])
    assert source.queries == []
    order.finish_step()
    pool.free_blocks(blocks[4:])
    assert cached(pool) == blocks[4:] + blocks[:4]
    assert list(map(len, source.queries)) == [4]


def test_decode_order_only_promotes_releases_after_pressure_begins():
    pool, blocks, source, order, _ = order_pool(scan=256, num_blocks=600)
    pool.free_blocks(blocks[:4])
    assert source.queries == []
    assert pool.free_block_queue.get_all_free_blocks() == [
        *pool.blocks[9:],
        *blocks[:4],
    ]
    pool.get_new_blocks(591)
    order.finish_step()
    pool.free_blocks(blocks[4:])
    assert cached(pool) == blocks[4:] + blocks[:4]
    assert list(map(len, source.queries)) == [4]
    source.owners[0].clear()
    order.finish_step()
    assert cached(pool) == blocks


def test_decode_pressure_gate_closes_when_empty_blocks_return_within_a_step():
    pool, blocks, _, order, _ = order_pool(scan=256, num_blocks=600)
    empty = pool.get_new_blocks(591)
    order.finish_step()
    pool.free_blocks(empty)
    pool.free_blocks(blocks[:4])
    pool.get_new_blocks(1)
    assert all(block.block_hash is not None for block in blocks[:4])


@pytest.mark.parametrize("empty", [0, 255, 256, 19991])
def test_decode_pressure_gate_inspects_at_most_k_queue_nodes(empty):
    pool, blocks, source, order, _ = order_pool(scan=256, num_blocks=20000)
    pool.get_new_blocks(19991 - empty)
    pool.free_blocks(blocks[:4])
    visited = []
    iterator_code = type(pool.free_block_queue).iter_blocks_after.__code__

    def profile(frame, event, value):
        if frame.f_code is iterator_code and event == "return" and value is not None:
            visited.append(value)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        order.finish_step()
    finally:
        sys.setprofile(previous)
    assert len(visited) == min(empty + 1, 256)
    pool.free_blocks(blocks[4:])
    assert list(map(len, source.queries)) == ([4] if empty < 256 else [])
    assert cached(pool) == (blocks[4:] + blocks[:4] if empty < 256 else blocks)


def test_decode_order_keeps_new_batches_first_and_reclassifies_local_hits():
    pool, blocks, source, order, _ = order_pool()
    pool.free_blocks(blocks[3::-1])
    pool.free_blocks(blocks[7:3:-1])
    expected = blocks[::-1]
    assert cached(pool) == expected
    assert pool.free_block_queue.get_all_free_blocks() == [
        *expected,
        *pool.blocks[9:],
    ]
    assert list(map(len, source.queries)) == [4, 4]
    pool.touch([blocks[1]])
    pool.free_blocks([blocks[1]])
    expected.remove(blocks[1])
    expected.insert(0, blocks[1])
    assert cached(pool) == expected
    for _ in range(12):
        order.finish_step()
        assert cached(pool) == expected
    assert pool.get_new_blocks(1) == expected[:1]
    source.owners[0].clear()
    for _ in range(4):
        order.finish_step()
    assert cached(pool) == expected[1:]


@pytest.mark.parametrize("unknown", [False, True])
def test_retirement_aggregates_owners_and_preserves_the_cursor_on_unknown_hints(
    unknown,
):
    pool, blocks, source, order, stats = order_pool()
    source.owners[1].update(source.owners[0])
    pool.free_blocks(blocks[::-1])
    expected = cached(pool)
    peer_key = make_peer_key(blocks[-1].block_hash)
    source.owners[0].remove(peer_key)
    order.finish_step()
    assert cached(pool) == expected
    if unknown:
        for owner in source.owners:
            owner.clear()
        with source.lock:
            order.finish_step()
            assert cached(pool) == expected
        order.finish_step()
        assert cached(pool) == expected[:2] + expected[4:] + expected[2:4]
        return
    source.owners[1].remove(peer_key)
    for _ in range(4):
        before = stats.data.get("counters", {}).get("decode_order_blocks,scanned", 0)
        order.finish_step()
        after = stats.data["counters"]["decode_order_blocks,scanned"]
        assert 0 < after - before <= 2
    expected.remove(blocks[-1])
    expected.append(blocks[-1])
    assert cached(pool) == expected
    for _ in range(16):
        order.finish_step()
        assert cached(pool) == expected


def test_retirement_candidates_survive_reuse_keep_last_and_invalidation():
    pool, blocks, source, order, _ = order_pool(scan=1)
    pool.free_blocks(blocks[::-1])
    order.finish_step()
    # Reinserted blocks with the same hash must not reuse an earlier free lifetime.
    pool.touch([blocks[-1]])
    pool.unpin_blocks([blocks[-1]], lambda block: None)
    source.owners[0].clear()
    for _ in range(24):
        order.finish_step()
    assert cached(pool) == blocks[-1:] + blocks[-2::-1]
    unchanged = cached(pool)
    for _ in range(16):
        order.finish_step()
    assert cached(pool) == unchanged
    before = pool.free_block_queue.get_all_free_blocks()
    pool.evict_blocks({blocks[2].block_id})
    assert pool.free_block_queue.get_all_free_blocks() == before
    allocated = pool.get_new_blocks(before.index(blocks[2]) + 1)
    assert allocated[-1] is blocks[2]
    for _ in range(12):
        order.finish_step()
    assert blocks[2] not in cached(pool)


def test_classification_contention_falls_back_without_waiting():
    pool, blocks, source, order, stats = order_pool()
    held, release, finished = threading.Event(), threading.Event(), threading.Event()

    def hold_snapshot():
        with source.lock:
            held.set()
            assert release.wait(10)

    def free():
        pool.free_blocks(blocks[::-1])
        finished.set()

    updater = threading.Thread(target=hold_snapshot)
    updater.start()
    assert held.wait(5)
    worker = threading.Thread(target=free)
    worker.start()
    try:
        assert finished.wait(5)
        assert cached(pool) == blocks[::-1]
    finally:
        release.set()
        updater.join(timeout=5)
        worker.join(timeout=5)
    assert len(source.queries) == 1
    order.finish_step()
    assert stats.data["counters"].get("decode_order_blocks,scanned", 0) == 0


@pytest.mark.parametrize("cap", [0, 5, 100])
def test_native_deferred_budget_includes_reserve_and_release_ack(cap):
    with ExitStack() as stack:
        owner = NativeOwner(
            f"vllm-peer-l1/budget/{uuid4().hex}",
            7,
            1024,
            pin_window=16,
            pin_cap=256,
            protected_cap=cap,
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue()
        stack.callback(cleanup.close)
        channel = NativeOwnerChannel(owner.endpoint, 7, 91, cleanup)
        peer_keys = [make_peer_key(str(i).encode()) for i in range(201)]
        owner.publish(peer_keys, list(range(1, 202)))
        demand = max(1, min(cap, 20))
        with pytest.raises(OwnerDeferred) as queued:
            channel.acquire_exact(peer_keys[:demand], defer=True)
        owner.deferred_block_ids()
        touched, _, _, _ = owner.absorb(num_free_blocks=1000)
        grant = channel.acquire_exact(
            peer_keys[:demand],
            defer=True,
            sequence=queued.value.sequence,
            acquired_before=queued.value.acquired_before,
        )
        assert owner.absorb_stats()["owner_protected_blocks"] <= cap
        if cap == 0:
            assert grant is None and not touched
            return
        assert grant is not None
        assert grant.block_ids == tuple(range(1, demand + 1))
        assert len(touched) == demand
        owner.complete_absorb(1000 - demand)
        channel.cancel_unsubmitted(grant.sequence)
        wait_until(lambda: not channel.cleanup.pending)
        _, freed, _, _ = owner.absorb(num_free_blocks=1000 - demand)
        assert len(freed) == demand
        # Pool references still exist until the scheduler acknowledges its actions.
        assert not owner.freeze()
        owner.thaw()
        assert owner.absorb_stats()["owner_protected_blocks"] >= demand
        owner.complete_absorb(1000)
        assert owner.freeze()
        owner.thaw()
        assert owner.absorb_stats()["owner_protected_high_water"] <= cap
        with pytest.raises(OwnerDeferred) as too_large:
            channel.acquire_exact(peer_keys[: cap + 1], defer=True)
        owner.deferred_block_ids()
        owner.absorb(num_free_blocks=1000)
        assert (
            channel.acquire_exact(
                peer_keys[: cap + 1],
                defer=True,
                sequence=too_large.value.sequence,
                acquired_before=too_large.value.acquired_before,
            )
            is None
        )
        assert owner.absorb_stats()["owner_deferred_reject_budget"] > 0


@pytest.mark.parametrize("free,pin_window,cap", [(90, 10, 20)])
@pytest.mark.parametrize("absorb_before_alloc", [False, True])
def test_decode_admission_loss_stays_bounded_across_pin_window_recomputation(
    adaptive_peer, free, pin_window, cap, absorb_before_alloc
):
    peer, manager, channel = adaptive_peer(
        free, pin_window, role="decode", protected_cap_blocks=cap
    )
    pool = manager.block_pool
    blocks, peer_keys = _publish_blocks(peer, pool, free - pin_window)
    pool.free_blocks(blocks)
    peer.build()
    grant = channel.acquire_exact(peer_keys[:pin_window])
    assert grant is not None
    if absorb_before_alloc:
        peer.build()
    assert (
        free - pool.free_block_queue.num_free_blocks + peer.admission_reserve() <= cap
    )
    available = pool.get_num_free_blocks()
    allocated = pool.get_new_blocks(available)
    assert pool.get_num_free_blocks() == 0
    channel.cancel_unsubmitted(grant.sequence)
    wait_until(lambda: not channel.cleanup.pending)
    peer.build()
    assert (free - available) - pool.get_num_free_blocks() <= cap
    pool.free_blocks(allocated)
    peer.build()
    assert free - pool.get_num_free_blocks() <= cap
    assert peer.get_stats().data["gauges"]["owner_protected_high_water"] <= cap


def test_decode_finishes_wake_once_per_maintenance_step(adaptive_peer):
    peer, _, _ = adaptive_peer(100, 10, role="decode")
    notifications: list[None] = []
    peer.set_engine_wakeup(lambda: notifications.append(None))
    peer.finished("first")
    peer.finished("second")
    assert peer.pending() and len(notifications) == 1
    peer.build()
    assert not peer.pending()
    peer.finished("third")
    assert peer.pending() and len(notifications) == 2


def test_decode_request_gates_block_new_grants_but_keep_existing_ones(adaptive_peer):
    peer, manager, channel = adaptive_peer(
        100, 10, role="decode", protected_cap_blocks=20
    )
    pool = manager.block_pool
    blocks, peer_keys = _publish_blocks(peer, pool, 1)
    pool.free_blocks(blocks)
    request = make_request("gate", list(range(17)), 16, sha256)
    peer.new_request(request)
    with pytest.raises(OwnerGated):
        channel.acquire_exact(peer_keys)
    request.status = RequestStatus.RUNNING
    peer.build()
    grant = channel.acquire_exact(peer_keys)
    assert grant is not None
    another = make_request("gate-2", list(range(17)), 16, sha256)
    another.status = RequestStatus.RUNNING
    peer.new_request(another)
    third = make_request("gate-3", list(range(17)), 16, sha256)
    third.status = RequestStatus.RUNNING
    peer.new_request(third)
    with pytest.raises(OwnerGated):
        channel.acquire_exact(peer_keys)
    assert (
        channel.acquire_exact(peer_keys, sequence=grant.sequence).block_ids
        == grant.block_ids
    )
    channel.cancel_unsubmitted(grant.sequence)
    assert peer.match(request, 0) == (0, False)
    assert peer.get_stats().data["gauges"]["decode_gate_open"] == 0

    wait_until(lambda: not channel.cleanup.pending)
    peer.build()
    assert not peer.pending()
    for pending in (request, another, third):
        peer.finished(pending.request_id)
    assert peer.pending()
    peer.build()
    assert not peer.pending()
    assert peer.get_stats().data["gauges"]["decode_gate_open"] == 1
    pd = make_request("pd-load", list(range(17)), 16, sha256)
    pd.kv_transfer_params = {"do_remote_prefill": True}
    peer.new_request(pd)
    pd.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    peer.build()
    grant = channel.acquire_exact(peer_keys)
    assert grant is not None
    channel.cancel_unsubmitted(grant.sequence)


def test_shared_blocks_charge_once_and_gated_deferred_plans_are_rejected():
    with ExitStack() as stack:
        owner = NativeOwner(
            f"vllm-peer-l1/shared-budget/{uuid4().hex}",
            7,
            128,
            pin_window=10,
            protected_cap=10,
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue()
        stack.callback(cleanup.close)
        channel = NativeOwnerChannel(owner.endpoint, 7, 91, cleanup)
        peer_keys = [make_peer_key(str(i).encode()) for i in range(12)]
        owner.publish(peer_keys, [1, 1, *range(2, 12)])
        first = channel.acquire_exact(peer_keys[:2])
        second = channel.acquire_exact(peer_keys[1:2])
        assert first is not None and second is not None
        assert first.block_ids == (1, 1) and second.block_ids == (1,)
        touched, _, _, _ = owner.absorb(num_free_blocks=100)
        assert touched == [1]
        owner.complete_absorb(99)
        assert (
            owner.absorb_stats()["owner_protected_blocks"]
            == 1 + owner.admission_reserve()
        )
        release_grant(cleanup, first)
        channel.cancel_unsubmitted(second.sequence)
        wait_until(lambda: not channel.cleanup.pending)
        assert owner.absorb(num_free_blocks=99) == ([], [], [], [1])
        assert not owner.freeze()
        owner.thaw()
        owner.complete_absorb(100)
        with pytest.raises(OwnerDeferred) as queued:
            channel.acquire_exact(peer_keys[2:10], defer=True)
        owner.set_gate(False)
        owner.deferred_block_ids()
        owner.absorb(num_free_blocks=100)
        assert owner.absorb_stats()["owner_deferred_reject_gate"] > 0
        assert (
            channel.acquire_exact(
                peer_keys[2:10],
                defer=True,
                sequence=queued.value.sequence,
                acquired_before=queued.value.acquired_before,
            )
            is None
        )
        assert owner.refs == 0


@pytest.mark.parametrize("scheduler_resources", [{"mtp": True}], indirect=True)
def test_prefill_accepts_decode_owners_and_reports_read_failures(
    async_scheduler, tcp_members
):
    scheduler, request, scheduled, owner, ipc = async_scheduler(remote_role="decode")
    job = scheduled.kv_connector_metadata.jobs[0]
    assert job.memory.role == "decode"
    stats = PeerL1Stats()
    channel = NativeOwnerChannel(
        job.grant.endpoint,
        job.grant.epoch,
        job.grant.reader,
        tcp_members[2],
        lease_s=30,
    )
    receives = AsyncReceives(partial(release_grant, channel.cleanup), stats)
    read = receives.add(job, 1.0)
    assert read.begin(4096)
    read.complete(False, drained=True)
    receives.poll()
    wait_until(lambda: owner.refs == 0)
    assert stats.data["counters"]["worker_copy_bytes,rdma,decode"] > 0
    assert stats.data["counters"]["worker_rdma_failures,exception,decode"] > 0
    assert (
        scheduler.connector.get_kv_connector_stats().data["counters"][
            "reader_tokens,rdma,decode"
        ]
        > 0
    )


@pytest.fixture
def decode_prefill_peer(scheduler_resources, tcp_members, monkeypatch, request):
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "deployment secret")
    base, _, _ = scheduler_resources
    cache = replace(base.kv_cache_config, num_blocks=getattr(request, "param", 32))
    create, publish, _, _, replace_member = tcp_members
    source, member = create(pin_window=512)
    reserved, local = create(epoch=991, pin_window=512)
    reserved.close()
    local = replace_member(local, instance_id="decode", role="decode")
    config = deepcopy(base.vllm_config)
    config.kv_transfer_config.kv_connector_extra_config.update(
        role="decode",
        instance_id="decode",
        kv_compatibility_id="weights",
        control_host="127.0.0.1",
        control_port=int(local.endpoint.rsplit(":", 1)[1]),
        peer_seeds=[member.endpoint],
        shared_secret_env="PEER_L1_TEST_SECRET",
        protected_cap_blocks=10,
    )
    manager = KVCacheManager(
        cache, max_model_len=256, scheduler_block_size=16, hash_block_size=4
    )
    peer = PeerScheduler(config, cache, (0, 1))
    try:
        peer.bind(manager)
        peer.handshake(PeerHandshake([local]))
        yield peer, manager, source, local, member
    finally:
        peer.close()


@pytest.mark.parametrize("decode_prefill_peer", [20000], indirect=True)
def test_decode_scheduler_keeps_lendable_blocks_with_empty_capacity(
    decode_prefill_peer, tcp_members
):
    """Redundant decode KV stays hittable while unused pool capacity remains."""
    peer, manager, source, local, member = decode_prefill_peer
    pool = manager.block_pool
    blocks = pool.get_new_blocks(4)
    request = make_request("spare-capacity", list(range(64)), 4, sha256)
    pool.cache_full_blocks(request, blocks, 0, 4, 16, 0)
    hashes = [b.block_hash for b in blocks]
    peer_keys = [make_peer_key(block_hash) for block_hash in hashes]
    source.publish(peer_keys, [1, 2, 3, 4])

    def ready():
        peer.build()
        result = peer._prefill_copies(peer_keys)
        return result is not None and result.all()

    wait_until(ready)
    peer.update(
        KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(peer.step))
    )
    pool.free_blocks(blocks)
    channel = NativeOwnerChannel(
        local.endpoint, local.epoch, member.epoch, tcp_members[2]
    )
    grant = channel.acquire_exact(peer_keys[:1])
    assert grant is not None
    peer.build()
    assert blocks[0].ref_cnt == 1
    release_grant(channel.cleanup, grant)
    wait_until(lambda: not channel.cleanup.pending)
    peer.build()
    assert cached(pool) == blocks[1:] + blocks[:1]
    pool.get_new_blocks(8)
    assert [b.block_hash for b in blocks] == hashes
    for block, peer_key in zip(blocks, hashes):
        assert pool.get_cached_block(get_block_hash(peer_key), [0]) == [block]


def test_decode_role_only_subscribes_prefill_members(decode_prefill_peer):
    peer, manager, source, local, member = decode_prefill_peer
    request = make_request("zero-match", list(range(64)), 4, sha256)
    assert manager.allocate_slots(request, 64) is not None
    blocks = [
        b for group in manager.get_blocks(request.request_id).blocks for b in group
    ]
    peer_keys = [make_peer_key(b.block_hash) for b in blocks]
    source.publish(peer_keys, list(range(1, len(peer_keys) + 1)))

    def ready():
        peer.build()
        result = peer._prefill_copies(peer_keys)
        return result is not None and result.all()

    wait_until(ready)
    assert peer.match(request, 0) == (0, False)
    assert source.refs == 0
    assert compatible(local, member)
    assert not compatible(local, replace(member, role="decode"))
    assert compatible(member, local)


@pytest.mark.parametrize("decode_prefill_peer", [600], indirect=True)
def test_decode_scheduler_orders_free_periods_and_clears_them_only_on_reset(
    decode_prefill_peer,
):
    """Exercise classification, bounded withdrawal and reset through the owner."""
    peer, manager, source, _, _ = decode_prefill_peer
    pool = manager.block_pool
    blocks = pool.get_new_blocks(4)
    spare = pool.get_new_blocks(pool.free_block_queue.num_free_blocks - 255)
    empty = pool.free_block_queue.get_all_free_blocks()
    request = make_request("order-owner", list(range(64)), 4, sha256)
    pool.cache_full_blocks(request, blocks, 0, 4, 16, 0)
    peer_keys = [make_peer_key(b.block_hash) for b in blocks]
    source.publish(peer_keys, [1, 2, 3, 4])

    def ready():
        peer.build()
        result = peer._prefill_copies(peer_keys)
        return result is not None and result.all()

    wait_until(ready)
    peer.update(
        KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(peer.step))
    )
    pool.free_blocks(blocks[1::-1])
    pool.free_blocks(blocks[3:1:-1])
    assert pool.free_block_queue.get_all_free_blocks() == [
        *blocks[::-1],
        *empty,
    ]
    allocated = pool.get_new_blocks(1)
    assert allocated == blocks[3:]
    before = pool.free_block_queue.get_all_free_blocks()
    assert not pool.reset_prefix_cache()
    assert pool.free_block_queue.get_all_free_blocks() == before
    for block_id in range(1, 5):
        source.retire(block_id, RETIRE_UNPUBLISH_ONLY)
    wait_until(
        lambda: (
            (hints := peer._prefill_copies(peer_keys)) is not None and not hints.any()
        )
    )
    peer.build()
    assert pool.free_block_queue.get_all_free_blocks() == before[3:] + before[:3]
    pool.free_blocks(allocated)
    pool.free_blocks(spare)
    before = pool.free_block_queue.get_all_free_blocks()
    assert pool.reset_prefix_cache()
    assert pool.free_block_queue.get_all_free_blocks() == before
    peer.get_stats()
    peer.build()
    assert (
        peer.get_stats().data.get("counters", {}).get("decode_order_blocks,scanned", 0)
        == 0
    )
    assert pool.free_block_queue.get_all_free_blocks() == before
    blocks = pool.get_new_blocks(4)
    pool.cache_full_blocks(request, blocks, 0, 4, 16, 0)
    source.publish(peer_keys, [1, 2, 3, 4])
    wait_until(ready)
    pool.free_blocks(blocks)
    assert pool.free_block_queue.get_all_free_blocks()[-4:] == blocks


@pytest.mark.parametrize(
    "options",
    [
        {"role": "unknown"},
        {"role": "decode", "protected_cap_blocks": -1},
        {"unexpected": 1},
        {"shared_secret": "plain-text-secret"},
        {"read_timeout_s": 0},
        {"read_timeout_s": float("inf")},
        {"rdma_transport": "missing"},
    ],
)
def test_peer_options_reject_unknown_keys_and_invalid_values(adaptive_peer, options):
    with pytest.raises(
        ValueError,
        match="role must be|must be nonnegative|unknown options|"
        "read_timeout_s must be|Unknown RDMA transport",
    ):
        adaptive_peer(100, 10, **options)


def test_explicit_evict_first_blocks_are_not_moved_after_prefill_retires():
    pool, blocks, source, order, _ = order_pool(scan=8)
    pool.free_blocks(blocks[:4])
    pool.free_blocks(blocks[4:], evict_first=True)
    source.owners[0].clear()
    order.finish_step()
    assert cached(pool) == blocks[4:] + blocks[:4]
    assert list(map(len, source.queries)) == [4, 4]


def test_prefill_placement_is_unknown_until_every_member_has_a_snapshot():
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
        PlacementReplica,
    )

    endpoint = f"vllm-peer-l1/no-snapshot/{uuid4().hex}"
    peer_key = make_peer_key(b"not-yet-connected")
    with ExitStack() as stack:
        replica = PlacementReplica([(endpoint, 7, 32)])
        stack.callback(replica.close)
        assert replica.try_query_any([peer_key]) is None
        owner = NativeOwner(endpoint, 7, 32, pin_window=10)
        stack.callback(owner.close)
        wait_until(lambda: replica.try_query_any([peer_key]) is not None)
        placement = replica.try_query_any([peer_key])
        assert placement is not None
        assert not placement.any()


@pytest.mark.parametrize("scheduler_resources", [{"mtp": True}], indirect=True)
def test_decode_capacity_shortens_a_remote_hit_instead_of_recomputing(async_scheduler):
    scheduler, request, step, owner, _ = async_scheduler(
        remote_role="decode", remote_cap=26, remote_tokens=1024, prompt_tokens=2048
    )
    assert request.num_computed_tokens == 1024
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert len(step.kv_connector_metadata.jobs[0].blocks) <= 26
    assert 0 < owner.refs <= 26


def test_default_decode_capacity_covers_a_long_multigroup_prefix(scheduler_resources):
    from tests.v1.kv_connector.unit.hybrid_cache_utils import hybrid_cache_config

    base, _, _ = scheduler_resources
    config = deepcopy(base.vllm_config)
    config.model_config.max_model_len = 131072
    config.kv_transfer_config.kv_connector_extra_config["role"] = "decode"
    cache = hybrid_cache_config(44000)
    peer = PeerScheduler(config, cache, tuple(range(5)))
    try:
        request = make_request("long-prefix", list(range(100003)), 4, sha256)
        length, hashes = peer._lookup.find_longest_cache_hit(
            request.block_hashes,
            99840,
            lambda h, g: True,
            num_request_tokens=request.num_tokens,
        )
        peer_keys = [
            make_peer_key(make_block_hash_with_group_id(h, g))
            for g, group in enumerate(hashes)
            for h in group
            if h is not None
        ]
        assert length == 99840 and len(peer_keys) > 400
        assert peer.protected_cap is not None
        assert peer.protected_cap >= 2 * len(peer_keys)
    finally:
        peer.close()


@pytest.mark.parametrize(
    "partial_local,missing_full", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "scheduler_resources", [{"max_model_len": 33024}], indirect=True
)
def test_decode_window_tail_budget_bounds_coordinator_calls(
    scheduler_resources, monkeypatch, partial_local, missing_full
):
    import torch

    from tests.v1.core.utils import new_kv_cache_group
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import PeerMemory
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.lookup import (
        ExternalKVCacheLookup,
    )
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

    base, _, _ = scheduler_resources
    size = 16
    cap, sliding_window, limit = (4, 64, 160) if partial_local else (128, 4096, 32768)
    if missing_full:
        cap = 8
    spec = AttentionSpec(
        block_size=size, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    groups = [
        new_kv_cache_group(
            ["swa"],
            SlidingWindowManager.layer_config(spec, sliding_window=sliding_window),
        )
    ]
    if partial_local:
        groups.append(new_kv_cache_group(["full"], spec))
    cache = KVCacheConfig(
        4096, [], groups, hash_block_size=size, cache_hit_alignment_tokens=size
    )
    request = make_request(
        "sliding-window-budget", list(range(limit + 1)), size, sha256
    )
    with ExitStack() as stack:
        auth = base.peer_config.credential
        source = NativeOwner(
            f"window-budget/{uuid4().hex}",
            1,
            cache.num_blocks,
            pin_window=cap,
            protected_cap=cap,
            credential=auth,
        )
        stack.callback(source.close)
        reader = PeerScheduler(
            base.vllm_config, cache, tuple(range(len(groups))), pin_window=512
        )
        stack.callback(reader.close)
        manager = KVCacheManager(
            cache,
            max_model_len=33024,
            enable_caching=True,
            scheduler_block_size=size,
            hash_block_size=size,
        )
        reader.bind(manager)
        local = PeerMemory(
            0,
            f"window-reader/{uuid4().hex}",
            2,
            "host",
            "same",
            cache.num_blocks,
            tuple(() for _ in groups),
            {},
        )
        remote = replace(
            local, rank=1, endpoint=source.endpoint, epoch=1, role="decode"
        )
        reader.handshake(PeerHandshake([local, remote], credential=auth))
        local_tokens = 0
        if partial_local:
            pool = manager.block_pool
            for group, mask in enumerate(
                ([False, False, True, False], [True, not missing_full, True, True])
            ):
                blocks = pool.get_new_blocks(4)
                pool.cache_full_blocks(
                    request, blocks, 0, 4, size, group, block_mask=mask
                )
            local_tokens = 64
        peer_keys = [
            make_peer_key(make_block_hash_with_group_id(h, group))
            for group in range(len(groups))
            for h in request.block_hashes[: limit // size]
            if not reader._local(h, group, local_tokens)
        ]
        source.publish(peer_keys, list(range(1, len(peer_keys) + 1)))
        assert reader._replica is not None
        wait_until(lambda: reader._replica.query(peer_keys).all())

        expected = 2048
        if partial_local:
            available = set(peer_keys)

            def present(h, group):
                return reader._local(h, group, local_tokens) or (
                    make_peer_key(make_block_hash_with_group_id(h, group)) in available
                )

            for boundary in range(limit, local_tokens, -size):
                hit, hashes = reader._lookup.find_longest_cache_hit(
                    request.block_hashes,
                    boundary,
                    present,
                    num_request_tokens=request.num_tokens,
                )
                needed = sum(
                    h is not None and not reader._local(h, group, local_tokens)
                    for group, positions in enumerate(hashes)
                    for h in positions
                )
                if needed <= cap and hit == boundary:
                    expected = hit
                    break
            assert expected == (112 if missing_full else 80)
            positions = tuple(
                (g, i)
                for g, group in enumerate(hashes)
                for i, h in enumerate(group)
                if h is not None and not reader._local(h, g, local_tokens)
            )

        lookups = []
        lookup = ExternalKVCacheLookup.find_longest_cache_hit

        def count(self, hashes, length, *args, **kwargs):
            lookups.append(length)
            return lookup(self, hashes, length, *args, **kwargs)

        monkeypatch.setattr(ExternalKVCacheLookup, "find_longest_cache_hit", count)
        assert reader.match(request, local_tokens) == (None, False)
        source.absorb(num_free_blocks=cache.num_blocks - 1)
        wait_until(
            lambda: (
                reader.match(request, local_tokens) == (expected - local_tokens, False)
            )
        )
        assert lookups == ([expected + size, expected] if missing_full else [expected])
        if partial_local:
            read = reader._reads[request.request_id]
            assert read.positions == positions
            assert read.grant.block_ids == tuple(
                peer_keys.index(
                    make_peer_key(make_block_hash_with_group_id(hashes[g][i], g))
                )
                + 1
                for g, i in positions
            )
        assert source.refs == cap


def test_decode_admission_trim_preserves_a_pin_acquired_after_absorb(adaptive_peer):
    peer, manager, channel = adaptive_peer(
        90, 10, max_model_len=80 * 16, role="decode", protected_cap_blocks=20
    )
    pool = manager.block_pool
    blocks, peer_keys = _publish_blocks(peer, pool, 6)
    pool.free_blocks(blocks, evict_first=True)
    peer.build()
    assert pool.free_block_queue.num_free_blocks == 90
    assert peer.admission_reserve() == 10
    # The RPC runs after the reserve observed at absorb. Its six new pins make
    # trimming to five unsafe even though the raw free list still has 90 blocks.
    raced = channel.acquire_exact(peer_keys)
    assert raced is not None
    request = make_request("trim-racing-pin", list(range(80 * 16)), 16, sha256)
    assert manager.allocate_slots(request, 80 * 16, reserved_blocks=5) is None
    assert peer.admission_reserve() == peer._owner.admission_reserve() == 10
    assert peer._owner.refs == 6

    channel.cancel_unsubmitted(raced.sequence)
    wait_until(lambda: not channel.cleanup.pending)
    peer.build()
    head = next(iter(pool.free_block_queue.iter_blocks_after(None)))
    head_index = blocks.index(head)
    pinned = channel.acquire_exact(peer_keys[head_index : head_index + 1])
    assert pinned is not None and pinned.block_ids == (head.block_id,)
    allocated = manager.allocate_slots(request, 80 * 16, reserved_blocks=5)
    assert allocated is not None and len(allocated.blocks[0]) == 80
    assert head not in allocated.blocks[0]
    assert head.block_hash is None and peer._owner.refs == 1
    assert peer.admission_reserve() == peer._owner.admission_reserve() == 4

    manager.free(request)
    channel.cancel_unsubmitted(pinned.sequence)
    wait_until(lambda: not channel.cleanup.pending)
    peer.build()
    assert pool.free_block_queue.num_free_blocks == 90
    assert peer.admission_reserve() == 10
