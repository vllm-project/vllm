# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode owners lend within a shared budget and preserve eviction order."""

import threading
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.hybrid_cache_utils import hybrid_cache_config
from tests.v1.kv_connector.unit.peer_l1.utils import (
    bound_scheduler,
    cached_prefix_hashes,
    collect_match,
    collect_reply,
    complete,
    make_member,
    publish_blocks,
    publish_for_reader,
    scheduler_of,
    wait_until,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    scheduler as peer_scheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.async_load import (
    AsyncReceives,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import PeerHandshake
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.decode import DecodeCacheOrder
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.placement import placement_key
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import compatible
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.scheduler import PeerScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    Gated,
    Granted,
    Missed,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.stats import PeerL1Stats
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    get_group_id,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


def hint_key(h):
    return placement_key(get_block_hash(h), get_group_id(h))


class HintSource:
    def __init__(self):
        self.clears = 0
        self.owners: list[set[int]] = [set(), set()]
        self.lock = threading.Lock()
        self.queries: list[list[int]] = []

    def query(self, peer_keys):
        self.queries.append(list(peer_keys))
        if not self.lock.acquire(blocking=False):
            return self.clears, None
        try:
            return self.clears, [
                any(peer_key in owner for owner in self.owners)
                for peer_key in peer_keys
            ]
        finally:
            self.lock.release()


def order_pool(scan=2, num_blocks=9):
    init_none_hash(sha256)
    pool = BlockPool(num_blocks, enable_caching=True, hash_block_size=4)
    blocks = pool.get_new_blocks(8)
    request = make_request("order", list(range(32)), 4, sha256)
    pool.cache_full_blocks(request, blocks, 0, 8, 4, 0)
    source, stats = HintSource(), PeerL1Stats()
    source.owners[0].update(hint_key(b.block_hash) for b in blocks)
    order = DecodeCacheOrder(pool, source.query, stats, scan, {0: 4, 1: 8})
    pool.eviction_order_policy = order
    order.finish_step()
    return pool, blocks, source, order, stats


def cached(pool):
    return [b for b in pool.free_block_queue.iter_blocks_after(None) if b.block_hash]


@pytest.mark.parametrize("empty", [0, 591])
def test_decode_promotes_new_releases_only_after_pressure_is_observed(empty):
    pool, blocks, source, _, stats = order_pool(scan=256, num_blocks=9 + empty)
    order = DecodeCacheOrder(pool, source.query, stats, 256, {0: 4, 1: 8})
    pool.eviction_order_policy = order
    pool.free_blocks(blocks[:4])
    assert not source.queries
    assert pool.free_block_queue.get_all_free_blocks() == [
        *pool.blocks[9:],
        *blocks[:4],
    ]
    pool.get_new_blocks(empty)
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


@pytest.mark.parametrize("empty", [255, 256])
def test_decode_pressure_gate_opens_below_the_scan_budget(empty):
    pool, blocks, source, order, _ = order_pool(scan=256, num_blocks=266)
    pool.get_new_blocks(257 - empty)
    pool.free_blocks(blocks[:4])
    order.finish_step()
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


def test_retirement_waits_for_the_last_owner():
    pool, blocks, source, order, stats = order_pool()
    source.owners[1].update(source.owners[0])
    pool.free_blocks(blocks[::-1])
    expected = cached(pool)
    peer_key = hint_key(blocks[-1].block_hash)
    source.owners[0].remove(peer_key)
    order.finish_step()
    assert cached(pool) == expected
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


def test_unknown_hints_preserve_the_retirement_cursor():
    pool, blocks, source, order, _ = order_pool()
    pool.free_blocks(blocks[::-1])
    expected = cached(pool)
    order.finish_step()
    for owner in source.owners:
        owner.clear()
    with source.lock:
        order.finish_step()
        assert cached(pool) == expected
    order.finish_step()
    assert cached(pool) == expected[:2] + expected[4:] + expected[2:4]

    source.clears += 1
    before = cached(pool)
    order.finish_step()
    assert cached(pool) == before
    block = before[3]
    source.owners[0].add(hint_key(block.block_hash))
    pool.touch([block])
    pool.free_blocks([block])
    assert cached(pool)[0] is block
    order.finish_step()
    source.owners[0].clear()
    order.finish_step()
    assert cached(pool) == [b for b in before if b is not block] + [block]


def test_partial_decode_block_keeps_its_queue_position():
    pool, blocks, source, _, _ = order_pool()
    block = blocks.pop()
    pool.evict_blocks({block.block_id})
    request = make_request("partial", list(range(16)), 4, sha256)
    h = pool.cache_partial_block(request, block, 4, 1, 8)
    assert h is not None
    source.owners[0].add(hint_key(h))
    pool.free_blocks([blocks[1]])
    pool.free_blocks([block])
    assert cached(pool) == [blocks[1], block]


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
    assert blocks[2] in allocated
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


def test_prefill_and_decode_members_are_compatible_in_both_directions(tcp_members):
    _, member = tcp_members.create()
    local = replace(member, role="decode", instance_id="decode")
    assert compatible(local, member)
    assert not compatible(local, replace(member, role="decode"))
    assert compatible(member, local)


def test_deprioritized_blocks_are_not_moved_after_prefill_retires():
    pool, blocks, source, order, _ = order_pool(scan=8)
    pool.free_blocks(blocks[:4])
    pool.free_blocks(blocks[4:])
    pool.deprioritize_blocks(blocks[4:])
    source.owners[0].clear()
    order.finish_step()
    assert cached(pool) == blocks[4:] + blocks[:4]


def test_default_decode_capacity_covers_a_long_multigroup_prefix(peer_config):
    config = deepcopy(peer_config.vllm_config)
    config.model_config.max_model_len = 131072
    config.kv_transfer_config.kv_connector_extra_config["role"] = "decode"
    cache = hybrid_cache_config(44000)
    peer = PeerScheduler(config, cache, tuple(range(5)))
    try:
        peer_keys = cached_prefix_hashes(cache, config, 99840)
        assert len(peer_keys) > 400
        assert peer.decode.protected_cap is not None
        assert peer.decode.protected_cap >= 2 * len(peer_keys)
    finally:
        peer.close()


@pytest.mark.parametrize(
    "partial_local,missing_full,expected",
    [(False, False, 2048), (True, False, 80), (True, True, 112)],
)
@pytest.mark.parametrize("peer_config", [{"max_model_len": 33024}], indirect=True)
def test_decode_window_budget_limits_the_remote_grant(
    peer_config, partial_local, missing_full, expected
):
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
        auth = peer_config.credential
        config = replace(peer_config, kv_cache_config=cache)
        source_config = deepcopy(config)
        source_config.vllm_config.kv_transfer_config.kv_connector_extra_config.update(
            role="decode", protected_cap_blocks=cap
        )
        source, _ = stack.enter_context(bound_scheduler(source_config))
        reader, manager = stack.enter_context(bound_scheduler(config, pin_window=512))
        local = make_member(epoch=2, num_blocks=cache.num_blocks)
        remote = make_member(epoch=1, num_blocks=cache.num_blocks, role="decode")
        source.handshake(PeerHandshake([remote, replace(remote, rank=1)], auth))
        assert not source._members
        reader.handshake(PeerHandshake([local, replace(remote, rank=1)], auth))
        cached_positions: set[tuple[int, int]] = set()
        local_tokens = 0
        if partial_local:
            pool = manager.block_pool
            for group, mask in enumerate(
                ([False, False, True, False], [True, not missing_full, True, True])
            ):
                cached_positions.update(
                    (group, i) for i, cached in enumerate(mask) if cached
                )
                blocks = pool.get_new_blocks(4)
                pool.cache_full_blocks(
                    request, blocks, 0, 4, size, group, block_mask=mask
                )
            local_tokens = 64
        hashes = [
            make_block_hash_with_group_id(h, group)
            for group in range(len(groups))
            for i, h in enumerate(request.block_hashes[: limit // size])
            if (group, i) not in cached_positions
        ]
        publish_for_reader(reader, source, hashes, list(range(1, len(hashes) + 1)))

        assert reader.match(request, local_tokens) == (None, False)
        assert collect_match(reader, request, local_tokens, source) == (
            expected - local_tokens,
            False,
        )
        if partial_local:
            assert manager.allocate_slots(
                request, 1, num_external_computed_tokens=expected
            )
            destinations = manager.get_blocks(request.request_id)
            reader.allocated(request, destinations, expected - local_tokens)
            (job,) = reader.build().jobs
            ids = destinations.get_block_ids()
            # Four sliding-window blocks end at the selected boundary. Full
            # attention also needs the hole at position one when it is absent.
            positions = (
                [(0, 3), (0, 4), (0, 5), (0, 6), (1, 1), (1, 4), (1, 5), (1, 6)]
                if missing_full
                else [(0, 1), (0, 3), (0, 4), (1, 4)]
            )
            assert job.blocks == tuple(
                (
                    g,
                    hashes.index(
                        make_block_hash_with_group_id(request.block_hashes[i], g)
                    )
                    + 1,
                    ids[g][i],
                )
                for g, i in positions
            )
        assert source.get_stats().data["gauges"]["owner_protected_blocks"] == cap


@pytest.mark.parametrize(
    "local_scheduler", [{"role": "decode", "protected_cap_blocks": 2}], indirect=True
)
def test_protected_blocks_and_pressure_are_checked_when_served(local_scheduler):
    peer, pool, ch = (
        local_scheduler.scheduler,
        local_scheduler.manager.block_pool,
        local_scheduler.channel,
    )
    blocks, keys = publish_blocks(peer, pool, 4)
    pool.free_blocks(blocks)

    def acquire(keys):
        return collect_reply(peer, ch, ch.acquire(keys))

    first = acquire([keys[0], keys[0]])
    shared = acquire(keys[:1])
    second = acquire(keys[1:2])
    assert first.block_ids == (blocks[0].block_id,) * 2
    assert isinstance(shared, Granted) and isinstance(second, Granted)
    assert acquire(keys[2:]).available_blocks == 0
    assert [b.ref_cnt for b in blocks] == [2, 1, 0, 0]
    ch.cleanup(second.sequence)
    wait_until(peer.owner.server.pending)
    peer.build()
    assert blocks[1].ref_cnt == 0
    assert acquire(keys[2:]).available_blocks == 1
    # A local request arrives after the I/O thread queued the acquire.
    seq = ch.acquire(keys[1:2])
    wait_until(peer.owner.server.pending)
    request = make_request("decode", list(range(17)), 4, sha256)
    peer.decode.new_request(request)
    assert isinstance(collect_reply(peer, ch, seq), Gated)
    assert blocks[0].ref_cnt == 2
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    spare = pool.get_new_blocks(pool.get_num_free_blocks())
    assert isinstance(acquire(keys[:1]), Gated)
    pool.free_blocks(spare)
    again = acquire(keys[:1])
    assert isinstance(again, Granted)
    assert peer.get_stats().data["gauges"]["owner_protected_high_water"] == 2


@pytest.mark.parametrize("local_scheduler", [{"role": "decode"}], indirect=True)
def test_consumed_decode_block_keeps_its_policy_order(local_scheduler):
    peer, pool, ch = (
        local_scheduler.scheduler,
        local_scheduler.manager.block_pool,
        local_scheduler.channel,
    )
    blocks, keys = publish_blocks(peer, pool, 2)
    pool.free_blocks(blocks)
    grant = collect_reply(peer, ch, ch.acquire(keys[:1]))
    assert isinstance(grant, Granted)
    ch.cleanup(grant.sequence)
    wait_until(peer.owner.server.pending)
    peer.build()
    assert cached(pool) == blocks[::-1]


@pytest.mark.parametrize("local_scheduler", [{"role": "decode"}], indirect=True)
def test_moriio_read_allocation_becomes_grantable_at_step_completion(
    local_scheduler, monkeypatch
):
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio import moriio_connector

    peer, manager, ch = (
        local_scheduler.scheduler,
        local_scheduler.manager,
        local_scheduler.channel,
    )
    config = deepcopy(peer.vllm_config)
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MoRIIOConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={
            "read_mode": True,
            "handshake_port": 10001,
            "notify_port": 10002,
        },
    )
    monkeypatch.setattr(moriio_connector, "set_role", lambda role: None)
    mori = moriio_connector.MoRIIOConnectorScheduler(
        config, "decode", peer.kv_cache_config
    )
    request = make_request("pd", list(range(17)), 4, sha256)
    request.kv_transfer_params = {"do_remote_prefill": True}
    peer.decode.new_request(request)
    assert peer.match(request, 0) == (0, False)
    tokens, delayed = mori.get_num_new_matched_tokens(request, 0)
    assert (tokens, delayed) == (16, False)
    assert manager.allocate_slots(
        request, 1, num_external_computed_tokens=tokens, delay_cache_blocks=delayed
    )
    expected = manager.get_blocks(request.request_id).blocks[0][0]
    keys = [(request.block_hashes[3], 0)]
    step = peer.build().step
    assert isinstance(collect_reply(peer, ch, ch.acquire(keys)), Missed)
    complete(peer, step)
    assert collect_reply(peer, ch, ch.acquire(keys)).block_ids == (expected.block_id,)


def take_capacity(peer, owner, count):
    keys = [(f"other-{i}".encode(), 0) for i in range(count)]
    publish_for_reader(
        peer,
        owner,
        [make_block_hash_with_group_id(h, g) for h, g in keys],
        list(range(100, 100 + count)),
    )
    ch = peer._channels[0]
    held = collect_reply(owner, ch, ch.acquire(keys))
    assert isinstance(held, Granted)
    return ch, held.sequence


@pytest.mark.parametrize("competing_reader", [False, True])
def test_capacity_reply_replans_once_within_original_deadline(
    async_scheduler, monkeypatch, clock, competing_reader
):
    # Exercise demand shortening with its original deadline.
    setup = async_scheduler(
        remote_cap=26, remote_tokens=1024, prompt_tokens=2048, enqueue=False
    )
    peer = scheduler_of(setup.scheduler.connector)
    clock.advance(peer_scheduler.monotonic())
    monkeypatch.setattr(peer_scheduler, "monotonic", clock)
    request = setup.request
    assert peer.match(request, 0) == (None, False)
    setup.scheduler.add_request(request)
    pending = peer._pending[request.request_id]
    clock.advance(0.1)
    if competing_reader:
        # Consume part of the budget after the first limit reply, before the retry.
        wait_until(setup.remote.owner.server.pending)
        setup.remote.build()
        take_capacity(peer, setup.remote, 8)

    def shortened():
        setup.remote.build()
        peer.build()
        assert peer.match(request, 0) == (None, False)
        return peer._pending[request.request_id].sequence != pending.sequence

    wait_until(shortened)
    retry = peer._pending[request.request_id]
    assert retry.sent_at > pending.sent_at and retry.deadline == pending.deadline
    assert retry.plan.length == 1024 < pending.plan.length
    assert len(retry.plan.keys) <= 26
    if competing_reader:
        assert setup.match(request) == (0, False)
        assert peer.match(request, 0) == (0, False)
        assert (
            setup.remote.get_stats().data["counters"]["owner_rejections,protected_cap"]
            == 2
        )
        return
    assert setup.match(request) == (1024, True)
    (job,) = setup.scheduler.schedule().kv_connector_metadata.jobs
    assert job.memory.role == "decode"
    stats = PeerL1Stats()
    receives = AsyncReceives(stats)
    read = receives.add(job, 1, clock())
    assert read.begin(4096)
    read.complete(False, drained=True)
    receives.poll()
    assert stats.data["counters"]["worker_copy_bytes,rdma,decode"] == 4096
    assert stats.data["counters"]["worker_rdma_failures,exception,decode"] == 1
    counters = peer.get_stats().data["counters"]
    assert counters["reader_truncations,protected_cap"] == 1
    assert counters["reader_tokens,rdma,decode"] == 1024


@pytest.mark.parametrize("gated", [False, True], ids=["zero-capacity", "closed-gate"])
def test_new_request_probes_again_after_hint_expires(
    async_scheduler, monkeypatch, clock, gated
):
    setup = async_scheduler(remote_cap=26, enqueue=False)
    owner = setup.remote
    peer = scheduler_of(setup.scheduler.connector)
    monkeypatch.setattr(peer_scheduler, "monotonic", clock)
    if gated:
        owner.decode.new_request(setup.request)
    else:
        peer.build()
        ch, sequence = take_capacity(peer, owner, 26)
    setup.scheduler.add_request(setup.request)
    assert setup.match(setup.request) == (0, False)
    if gated:
        owner.finished(setup.request.request_id)
    else:
        ch.cleanup(sequence)
        wait_until(owner.owner.server.pending)
        owner.build()
    second = deepcopy(setup.request)
    second.request_id = "second"
    clock.advance(0.049)
    assert peer.match(second, 0) == (0, False)
    clock.advance(0.001)
    assert setup.match(second) == (1024, True)
