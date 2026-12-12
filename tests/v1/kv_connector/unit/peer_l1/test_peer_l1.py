# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import datetime
import socket
import threading
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from types import SimpleNamespace
from uuid import uuid4

import msgspec
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from prometheus_client import REGISTRY

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.kv_connector.unit.peer_l1.utils import (
    COPY_BLOCKS,
    bound_scheduler,
    cached_prefix_keys,
    cleanup_of,
    copy_bytes,
    copy_example,
    drain,
    make_member,
    owner_of,
    publish_blocks,
    replica_of,
    scheduler_of,
    wait_published,
    wait_until,
)
from vllm import SamplingParams
from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorProm
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorHandshakeMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    native,
    transport,
    worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import scheduler as policy
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import PeerL1Config
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.connector import (
    PeerL1Connector,
    supported_groups,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    PeerHandshake,
    PeerMetadata,
    PeerWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.lookup import (
    ExternalKVCacheLookup,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    CleanupQueue,
    NativeOwner,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import ByteRanges
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    OwnerDeferred,
    make_peer_key,
    release_grant,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.stats import PeerL1Stats
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
    PeerWorker,
    StepEvents,
    exchange_handshake,
    memory_descriptor,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_group_id,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("peer_config", [{"compressed": True}], indirect=True)
def test_bounded_replay_peer_grant_needs_only_compressed_history(remote_scheduler):
    scheduler = remote_scheduler.scheduler
    manager = remote_scheduler.manager
    owner = remote_scheduler.owner
    request = make_request("history-only", list(range(1027)), 256, sha256)
    assert (
        supported_groups(scheduler.kv_cache_config)
        == scheduler.supported_group_ids
        == (2,)
    )
    peer_keys = [
        make_peer_key(make_block_hash_with_group_id(h, 2)) for h in request.block_hashes
    ]
    owner.publish(peer_keys, [1, 2, 3, 4])
    wait_published(scheduler, peer_keys, column=0)
    assert scheduler.match(request, 0) == (1024, False)
    assert owner.refs == 4
    blocks = manager.allocate_slots(request, 3, num_external_computed_tokens=1024)
    assert blocks is not None
    scheduler.allocated(request, manager.get_blocks(request.request_id), 1024)
    (job,) = scheduler.build().jobs
    assert job.grant.block_ids == (1, 2, 3, 4)
    assert job.blocks == tuple(
        (2, block_id, destination)
        for block_id, destination in zip(
            (1, 2, 3, 4), manager.get_block_ids(request.request_id)[2]
        )
    )
    release_grant(cleanup_of(scheduler), job.grant)
    wait_until(lambda: owner.refs == 0)
    scheduler.finished(request.request_id)
    assert owner.refs == 0


def test_completed_step_waits_for_delayed_drafter_and_survives_empty_output():
    step_events = StepEvents()
    first, second = threading.Event(), threading.Event()
    # post_forward can run before the drafter's final step event even exists.
    assert not step_events.advance()
    step_events.record(1, first.is_set)
    step_events.record(2, second.is_set)
    second.set()
    assert not step_events.advance()
    first.set()
    assert step_events.advance() and step_events.completed_step == 2
    meta = PeerWorkerMetadata(step_events.completed_step)
    output = KVConnectorOutput(kv_connector_worker_meta=meta)
    assert not output.is_empty()
    assert not step_events.advance()


def test_worker_rejects_per_process_hash_seed(peer_config, monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    config = peer_config.vllm_config
    config.cache_config.prefix_caching_hash_algo = "xxhash"
    with pytest.raises(ValueError, match="Set PYTHONHASHSEED"):
        PeerWorker(config, peer_config.kv_cache_config, peer_config=PeerL1Config())


@pytest.mark.parametrize("remote_scheduler", [1], indirect=True)
@pytest.mark.parametrize("peer_config", [{"compressed": True}], indirect=True)
def test_out_of_range_grant_recomputes_and_returns_pins(remote_scheduler):
    scheduler, owner = remote_scheduler.scheduler, remote_scheduler.owner
    request = make_request("invalid-block", list(range(1027)), 256, sha256)
    keys = [
        make_peer_key(make_block_hash_with_group_id(h, 2)) for h in request.block_hashes
    ]
    # The last physical block lies outside the geometry advertised at handshake.
    owner.publish(keys, [1, 2, 3, scheduler.kv_cache_config.num_blocks - 1])
    wait_published(scheduler, keys)
    assert scheduler.match(request, 0) == (0, False)
    wait_until(lambda: owner.refs == 0)


def test_worker_metadata_reports_the_newest_completed_step(peer_config, monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", torch.cpu.Event)
    monkeypatch.setattr(torch.cuda, "current_stream", torch.cpu.current_stream)
    worker = PeerWorker(
        peer_config.vllm_config, peer_config.kv_cache_config, peer_config=PeerL1Config()
    )
    worker.wait_for_save(PeerMetadata(step=1))
    worker.wait_for_save(PeerMetadata(step=2))

    assert worker.build_connector_worker_meta() == PeerWorkerMetadata(completed_step=2)
    assert worker.build_connector_worker_meta() is None


@dataclass
class ComposedMatch:
    connector: MultiConnector
    peer: PeerL1Connector
    manager: KVCacheManager
    owner: NativeOwner
    request: Request

    def allocate(self, tokens):
        assert self.connector.get_num_new_matched_tokens(self.request, 0) == (
            tokens,
            False,
        )
        assert self.owner.refs > 0
        blocks = self.manager.allocate_slots(self.request, 67, delay_cache_blocks=True)
        assert blocks is not None
        self.connector.update_state_after_alloc(self.request, blocks, tokens)
        return blocks


@contextmanager
def composed_match(peer_config, *, pd_tokens):
    config = deepcopy(peer_config.vllm_config)
    config.scheduler_config.disable_hybrid_kv_cache_manager = True
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "MockKVConnector",
                    "kv_role": "kv_both",
                    "kv_connector_module_path": "tests.v1.kv_connector.unit.utils",
                    "kv_connector_extra_config": {
                        "matched_tokens": pd_tokens,
                        "is_async": False,
                    },
                },
                {"kv_connector": "PeerL1Connector", "kv_role": "kv_both"},
            ]
        },
    )
    cache = replace(
        peer_config.kv_cache_config,
        kv_cache_groups=peer_config.kv_cache_config.kv_cache_groups[:1],
        hash_block_size=16,
    )
    manager = KVCacheManager(
        cache,
        max_model_len=256,
        enable_caching=True,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    connector = MultiConnector(config, KVConnectorRole.SCHEDULER, cache)
    connector.bind_kv_cache_manager(manager)
    credential = peer_config.credential
    with ExitStack() as stack:
        owner = NativeOwner(
            f"composed/{uuid4().hex}",
            7,
            cache.num_blocks,
            pin_window=10,
            credential=credential,
        )
        stack.callback(owner.close)
        local = make_member(
            endpoint=f"composed/{uuid4().hex}", epoch=88, num_blocks=cache.num_blocks
        )
        remote = replace(local, rank=1, endpoint=owner.endpoint, epoch=owner.epoch)
        connector.set_xfer_handshake_metadata(
            {
                0: MultiKVConnectorHandshakeMetadata(
                    (None, PeerHandshake([local, remote], credential=credential))
                )
            }
        )
        peer = connector.sub_connectors[1]
        assert isinstance(peer, PeerL1Connector)
        request = make_request("composed", list(range(67)), 16, sha256)
        peer_keys = [
            make_peer_key(make_block_hash_with_group_id(h, 0))
            for h in request.block_hashes
        ]
        owner.publish(peer_keys, list(range(1, len(peer_keys) + 1)))
        wait_published(scheduler_of(peer), peer_keys, column=0)
        try:
            yield ComposedMatch(connector, peer, manager, owner, request)
        finally:
            peer.request_finished(request, [])
            connector.shutdown()


@pytest.mark.parametrize("peer_config", [{"moe": True}], indirect=True)
def test_pd_selection_cancels_the_peer_grant(peer_config):
    with composed_match(peer_config, pd_tokens=16) as match:
        match.allocate(16)
        assert not match.peer.build_connector_meta(None).jobs
        wait_until(lambda: match.owner.refs == 0)
        assert match.peer.get_num_new_matched_tokens(match.request, 0) == (64, False)


@pytest.mark.parametrize("peer_config", [{"moe": True}], indirect=True)
def test_peer_rejects_allocation_for_a_different_prefix_length(peer_config):
    with composed_match(peer_config, pd_tokens=0) as match:
        assert match.peer.get_num_new_matched_tokens(match.request, 0) == (64, False)
        blocks = match.manager.allocate_slots(
            match.request, 67, delay_cache_blocks=True
        )
        assert blocks is not None
        with pytest.raises(RuntimeError, match="allocation differs"):
            match.peer.update_state_after_alloc(match.request, blocks, 16)


@pytest.mark.parametrize("peer_config", [{"moe": True}], indirect=True)
def test_peer_selected_without_a_pd_hit(peer_config):
    with composed_match(peer_config, pd_tokens=0) as match:
        match.allocate(64)
        assert match.peer.build_connector_meta(None).jobs


@pytest.mark.parametrize("peer_config", [{"moe": True}], indirect=True)
def test_busy_owner_blocks_composed_match(peer_config):
    with composed_match(peer_config, pd_tokens=16) as match, ExitStack() as stack:
        owner = match.owner
        other = [make_peer_key(f"other-{i}".encode()) for i in range(10)]
        owner.publish(other, list(range(20, 30)))
        cleanup = CleanupQueue(credential=peer_config.credential)
        stack.callback(cleanup.close)
        channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 91, cleanup)
        held = channel.acquire_exact(other)
        assert held is not None
        stack.callback(channel.cancel_unsubmitted, held.sequence)
        assert match.connector.get_num_new_matched_tokens(match.request, 0) == (
            None,
            False,
        )


def test_publication_waits_for_completed_step_and_ignores_partial_blocks(
    local_scheduler,
):
    scheduler = local_scheduler.scheduler
    manager = local_scheduler.manager
    channel = local_scheduler.channel
    init_none_hash(sha256)
    request = make_request("publish", list(range(32)), 4, sha256)
    pool = manager.block_pool
    block = pool.get_new_blocks(1)[0]
    pool.cache_partial_block(request, block, 12, 0, 16)
    partial = make_peer_key(make_block_hash_with_group_id(request.block_hashes[2], 0))
    scheduler.build()
    scheduler.update(KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(1)))
    assert channel.acquire_exact([partial]) is None
    pool.cache_full_blocks(request, [block], 0, 1, 16, 0)
    full = make_peer_key(make_block_hash_with_group_id(request.block_hashes[3], 0))
    scheduler.build()
    scheduler.update(KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(1)))
    assert channel.acquire_exact([partial]) is None
    assert channel.acquire_exact([full]) is None
    scheduler.update(KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(2)))
    assert channel.acquire_exact([partial]) is None
    grant = channel.acquire_exact([full])
    assert grant is not None
    channel.cancel_unsubmitted(grant.sequence)
    drain(channel.cleanup)
    scheduler.build()
    pool.free_blocks([block])
    assert pool.reset_prefix_cache()
    assert channel.acquire_exact([full]) is None


@pytest.mark.parametrize("intermediate", [False, True])
def test_publication_preserves_block_order_across_completed_steps(
    local_scheduler, intermediate
):
    peer = local_scheduler.scheduler
    manager = local_scheduler.manager
    channel = local_scheduler.channel
    first, second, discarded = manager.block_pool.get_new_blocks(3)
    a, b, c = [
        make_block_hash_with_group_id(BlockHash(bytes([i]) * 32), 0) for i in range(3)
    ]

    def complete(step):
        peer.update(
            KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(step))
        )

    peer.owner.on_cached(first, a, num_tokens=16)
    peer.owner.on_cached(second, b, num_tokens=16)
    peer.owner.on_cached(discarded, c, num_tokens=16)
    peer.build()
    peer.owner.on_cached(first, a, num_tokens=16)
    peer.owner.on_cached(first, b, num_tokens=16)
    peer.owner.on_uncached(discarded)
    peer.build()
    if intermediate:
        complete(1)
        assert channel.acquire_exact([make_peer_key(a)]) is None
    complete(2)
    assert channel.acquire_exact([make_peer_key(c)]) is None
    grant = channel.acquire_exact([make_peer_key(a), make_peer_key(b)])
    assert grant.block_ids == (
        first.block_id,
        second.block_id if intermediate else first.block_id,
    )
    channel.cancel_unsubmitted(grant.sequence)


@pytest.mark.parametrize("single_layer", [False, True])
@pytest.mark.parametrize(
    "layout_name", ["LHBNC", "BHLNC", "BLHNC", "LBNHC", "LBHNC", "BLNHC"]
)
def test_ipc_copy_preserves_unmapped_bytes_in_unequal_pools(
    layout_name, single_layer, peer_config, monkeypatch
):
    example = copy_example(
        peer_config, layout_name=layout_name, single_layer=single_layer
    )
    monkeypatch.setattr(worker.ops, "swap_blocks_batch", copy_bytes)
    ipc = example.plan.ranges(COPY_BLOCKS)
    worker.IpcCopier.copy(
        ByteRanges(
            ipc.source + example.src.data_ptr(),
            ipc.target + example.dst.data_ptr(),
            ipc.sizes,
        )
    )
    torch.testing.assert_close(example.dst, example.expected, rtol=0, atol=0)


@pytest.mark.parametrize("withhold", [None, "pop", "evict"])
def test_idle_owner_applies_late_cleanup_to_real_pool(local_scheduler, withhold):
    scheduler = local_scheduler.scheduler
    manager = local_scheduler.manager
    channel = local_scheduler.channel
    init_none_hash(sha256)
    request = make_request("idle", list(range(32)), 4, sha256)
    pool = manager.block_pool
    block = pool.get_new_blocks(1)[0]
    pool.cache_full_blocks(request, [block], 0, 1, 16, 0)
    scheduler.build()
    scheduler.update(KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(1)))
    pool.free_blocks([block], evict_first=True)
    peer_key = make_peer_key(make_block_hash_with_group_id(request.block_hashes[3], 0))
    woke = threading.Event()
    scheduler.owner.set_engine_wakeup(woke.set)
    grant = channel.acquire_exact([peer_key])
    assert woke.wait(timeout=5)
    allocated = []
    if withhold == "evict":
        pool.evict_blocks({block.block_id})
        assert block.block_hash is None
        assert pool.free_block_queue.num_free_blocks == 30
    elif withhold:
        allocated = pool.get_new_blocks(1)
        assert allocated[0] is not block
        assert block.ref_cnt == 0
    scheduler.build()
    assert not scheduler.owner.pending()
    assert block.ref_cnt == (0 if withhold else 1)
    woke.clear()
    # No local requests are running when the remote completion arrives.
    channel.cancel_unsubmitted(grant.sequence)
    assert woke.wait(timeout=5)
    scheduler.build()
    assert block.ref_cnt == 0
    assert not scheduler.owner.pending()
    if withhold:
        assert block.block_hash is None
    else:
        assert pool.get_cached_block(request.block_hashes[3], [0]) == [block]
    pool.free_blocks(allocated)
    assert pool.reset_prefix_cache()


@pytest.mark.parametrize(
    ("consumed", "local_ref"),
    [
        ((True,), False),
        ((False,), False),
        ((True,), True),
        ((True, False), False),
        ((False, True), False),
    ],
)
def test_peer_release_orders_only_newly_free_source_blocks(
    adaptive_peer, consumed, local_ref
):
    setup = adaptive_peer(32, 2)
    peer = setup.scheduler
    manager = setup.manager
    channel = setup.channel
    pool = manager.block_pool
    (block, ordinary), peer_keys = publish_blocks(peer, pool, 2)
    empty = pool.free_block_queue.get_all_free_blocks()
    pool.free_blocks([ordinary])
    if not local_ref:
        pool.free_blocks([block])
    grants = [channel.acquire_exact(peer_keys[:1]) for _ in consumed]
    peer.build()
    for grant, copied in zip(grants, consumed, strict=True):
        assert block.ref_cnt == 1 + local_ref
        if copied:
            release_grant(channel.cleanup, grant)
        else:
            channel.cancel_unsubmitted(grant.sequence)
        drain(channel.cleanup)
        peer.build()

    assert block.ref_cnt == local_ref
    if local_ref:
        assert block not in pool.free_block_queue.get_all_free_blocks()
        pool.free_blocks([block])
    assert pool.get_new_blocks(len(empty)) == empty
    assert block.block_hash is not None and ordinary.block_hash is not None
    peer.build()
    expected = (
        [block, ordinary] if any(consumed) and not local_ref else [ordinary, block]
    )
    assert pool.get_new_blocks(2) == expected


def prefix_keys(request, length):
    return [
        make_peer_key(
            make_block_hash_with_group_id(request.block_hashes[end // 4 - 1], group)
        )
        for group, size in ((0, 16), (1, 4))
        for end in range(size, length + 1, size)
    ]


@pytest.mark.parametrize("stalled", [False, True])
def test_fan_in_waits_for_owner_progress_with_a_fixed_deadline(
    peer_config, monkeypatch, clock, stalled
):
    monkeypatch.setattr(policy, "monotonic", clock)
    with ExitStack() as stack:
        owner = NativeOwner(
            f"vllm-peer-l1/fan-in/{uuid4().hex}",
            99,
            512,
            pin_window=10,
            credential=peer_config.credential,
        )
        stack.callback(owner.close)
        owner_member = make_member(
            rank=99, endpoint=owner.endpoint, epoch=99, num_blocks=512
        )
        readers = []
        for rank in range(2):
            reader, _ = stack.enter_context(bound_scheduler(peer_config, pin_window=10))
            member = make_member(
                endpoint=f"vllm-peer-l1/reader/{uuid4().hex}",
                epoch=rank + 1,
                num_blocks=32,
            )
            reader.handshake(
                PeerHandshake([member, owner_member], credential=peer_config.credential)
            )
            readers.append(reader)
        pending, peer_keys = [], []
        for index in range(3):
            request = make_request(
                f"burst-{index}", list(range(index * 100, index * 100 + 33)), 4, sha256
            )
            pending.append((readers[index % len(readers)], request))
            peer_keys.extend(prefix_keys(request, 32))
        owner.publish(peer_keys, list(range(1, len(peer_keys) + 1)))
        for reader in readers:
            wait_published(reader, peer_keys)
        first_reader, first_request = pending.pop(0)
        assert first_reader.match(first_request, 0) == (32, False)
        first_reader.finished(first_request.request_id)
        wait_until(lambda: owner.refs == 0)
        for _ in range(2):
            for reader, request in pending:
                assert reader.match(request, 0) == (None, False)
        for reader, request in pending:
            assert reader.match(request, 32) == (0, False)
        if stalled:
            clock.advance(1.001)
            for reader, request in pending:
                assert reader.match(request, 0) == (0, False)
                assert reader.match(request, 0) == (0, False)
        else:
            for reader, request in pending:
                owner.absorb()
                clock.advance(0.01)
                wait_until(lambda r=reader, req=request: r.match(req, 0) == (32, False))
                reader.finished(request.request_id)
                wait_until(lambda: owner.refs == 0)
        assert owner.refs == 0
        owner.absorb()
        assert owner.admission_reserve() == 10


@pytest.mark.parametrize("peer_config", [{"mtp": True}], indirect=True)
@pytest.mark.parametrize("prompt_length", [258, 10240])
def test_mtp_lookahead_peer_hit_matches_local_five_group_hit(
    remote_scheduler, prompt_length
):
    scheduler = remote_scheduler.scheduler
    manager = remote_scheduler.manager
    owner = remote_scheduler.owner
    assert scheduler.vllm_config.num_hash_lookahead_tokens == 2
    init_none_hash(sha256)
    request = make_request(
        "mtp-prefix",
        list(range(prompt_length)),
        4,
        sha256,
        num_hash_lookahead_tokens=2,
    )
    assert manager.allocate_slots(request, prompt_length) is not None
    _, local_tokens, _ = manager.get_computed_blocks(request)
    assert local_tokens == (prompt_length - 2) // 256 * 256
    peer_keys, block_ids = [], []
    for block in manager.block_pool.blocks:
        if block.block_hash is None or block.block_hash_num_tokens is None:
            continue
        group = scheduler.kv_cache_config.kv_cache_groups[
            get_group_id(block.block_hash)
        ]
        if block.block_hash_num_tokens % group.block_size == 0:
            peer_keys.append(make_peer_key(block.block_hash))
            block_ids.append(block.block_id)
    owner.publish(peer_keys, block_ids)
    wait_published(scheduler, peer_keys, column=0)
    assert scheduler.match(request, 0) == (local_tokens, False)
    scheduler.finished(request.request_id)
    drain(cleanup_of(scheduler))
    sibling = make_request(
        "mtp-different-lookahead",
        request.prompt_token_ids[:-2] + [prompt_length + 1, prompt_length + 2],
        4,
        sha256,
        num_hash_lookahead_tokens=2,
    )
    _, expected, _ = manager.get_computed_blocks(sibling)
    assert scheduler.match(sibling, 0) == (expected, False)
    if prompt_length == 258:
        assert expected == 0 < local_tokens
    scheduler.finished(sibling.request_id)


def test_peer_stats_survive_msgpack_and_reach_prometheus():
    stats = PeerL1Stats()
    stats.inc("worker_copy_bytes", 3072, transport="ipc", owner_role="full")
    output = EngineCoreOutputs(
        scheduler_stats=SchedulerStats(kv_connector_stats=stats.clone_and_reset().data)
    )
    data = (
        MsgpackDecoder(EngineCoreOutputs)
        .decode(MsgpackEncoder().encode(output))
        .scheduler_stats.kv_connector_stats
    )
    assert stats.is_empty()
    config = VllmConfig(
        device_config=DeviceConfig("cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="PeerL1Connector", kv_role="kv_both"
        ),
    )
    unregister_vllm_metrics()
    try:
        prom = KVConnectorProm(config, ["model_name", "engine"], {0: ["test", "0"]})
        prom.observe(data)
        assert (
            REGISTRY.get_sample_value(
                "vllm:peer_l1_worker_copy_bytes_total",
                {
                    "model_name": "test",
                    "engine": "0",
                    "transport": "ipc",
                    "owner_role": "full",
                },
            )
            == 3072
        )
    finally:
        unregister_vllm_metrics()


@pytest.mark.parametrize(
    "free,maximum,in_use", [(100, 100, False), (100, 100, True), (8, 10, False)]
)
def test_adaptive_pin_window_preserves_multigroup_allocation(
    adaptive_peer, free, maximum, in_use
):
    setup = adaptive_peer(free, maximum)
    peer = setup.scheduler
    manager = setup.manager
    channel = setup.channel
    pool = manager.block_pool
    effective = min(maximum, free // 9)
    assert peer.owner.admission_reserve() == effective
    # Publish before measuring eviction, then return blocks to the queue head.
    blocks, peer_keys = publish_blocks(
        peer, pool, min(effective, 9) if in_use else effective
    )
    if not in_use:
        pool.free_blocks(blocks, evict_first=True)
    peer.build()
    grant = channel.acquire_exact(peer_keys) if peer_keys else None
    if grant is not None:
        assert not pool.reset_prefix_cache()
    available = pool.get_num_free_blocks()
    first = pool.get_new_blocks(available // 2)
    assert not {b.block_id for b in blocks}.intersection(b.block_id for b in first)
    if not in_use:
        assert peer.owner.admission_reserve() == owner_of(peer).admission_reserve() == 0
    second = pool.get_new_blocks(available - len(first))
    assert len(first) + len(second) == available
    assert pool.get_num_free_blocks() == 0
    peer.build()
    assert all(block.ref_cnt == (2 if in_use else 0) for block in blocks)
    if in_use and blocks:
        assert peer.owner.admission_reserve() == 1
        assert pool.get_num_free_blocks() == 9
    pool.free_blocks(first + second)
    if in_use:
        pool.free_blocks(blocks)
    if grant is not None:
        channel.cancel_unsubmitted(grant.sequence)
        drain(channel.cleanup)
    peer.build()
    assert pool.free_block_queue.num_free_blocks == free
    assert owner_of(peer).absorb_stats()["owner_effective_pin_window"] == min(
        maximum, free // 9
    )
    assert pool.reset_prefix_cache()


def test_batch_eviction_withholds_only_pinned_blocks_in_pool_order(adaptive_peer):
    setup = adaptive_peer(300, 32)
    peer = setup.scheduler
    manager = setup.manager
    channel = setup.channel
    pool = manager.block_pool
    blocks, peer_keys = publish_blocks(peer, pool, 130)
    pool.free_blocks(blocks, evict_first=True)
    pinned = (0, 64, 129)
    grant = channel.acquire_exact([peer_keys[i] for i in pinned])
    reserve = peer.owner.admission_reserve()
    allocated = pool.get_new_blocks(len(blocks))
    reusable = [b for i, b in enumerate(blocks) if i not in pinned]
    assert allocated[: len(reusable)] == reusable
    assert all(blocks[i] not in allocated for i in pinned)
    assert all(b.block_hash is None for b in blocks)
    assert peer.owner.admission_reserve() == reserve - len(pinned)
    assert channel.acquire_exact([peer_keys[64]]) is None
    channel.cancel_unsubmitted(grant.sequence)
    drain(channel.cleanup)
    peer.build()
    assert pool.get_new_blocks(len(pinned)) == [blocks[i] for i in pinned]


def test_pinned_in_use_invalidation_adopts_a_pool_lease(adaptive_peer):
    setup = adaptive_peer(100, 10)
    peer = setup.scheduler
    manager = setup.manager
    channel = setup.channel
    pool = manager.block_pool
    blocks, peer_keys = publish_blocks(peer, pool, 1)
    block = blocks[0]
    grant = channel.acquire_exact(peer_keys)
    pool.evict_blocks({block.block_id})
    assert block.ref_cnt == 2
    pool.free_blocks([block], evict_first=True)
    allocated = pool.get_new_blocks(pool.get_num_free_blocks())
    assert block not in allocated
    peer.build()
    assert block.ref_cnt == 1
    channel.cancel_unsubmitted(grant.sequence)
    drain(channel.cleanup)
    peer.build()
    assert block.ref_cnt == 0
    pool.free_blocks(allocated)
    peer.build()
    assert pool.reset_prefix_cache()


@pytest.mark.parametrize(
    ("free", "maximum", "num_immediate_blocks"),
    [(8, 10, 0), (100, 10, 10)],
)
def test_deferred_free_blocks_keep_half_the_owner_headroom(
    adaptive_peer, free, maximum, num_immediate_blocks
):
    setup = adaptive_peer(free, maximum)
    source = setup.scheduler
    manager = setup.manager
    channel = setup.channel
    pool = manager.block_pool
    count = (free - num_immediate_blocks) // 2
    blocks, peer_keys = publish_blocks(source, pool, num_immediate_blocks + count + 1)
    pool.free_blocks(blocks)
    source.build()
    immediate = (
        channel.acquire_exact(peer_keys[:num_immediate_blocks])
        if num_immediate_blocks
        else None
    )
    peer_keys = peer_keys[num_immediate_blocks:]
    with pytest.raises(OwnerDeferred) as denied:
        channel.acquire_exact(peer_keys, defer=True)
    with pytest.raises(OwnerDeferred) as pending:
        channel.acquire_exact(peer_keys[:count], defer=True)
    source.build()
    grant = channel.acquire_exact(
        peer_keys[:count], defer=True, sequence=pending.value.sequence
    )
    assert len(grant.block_ids) == count
    assert (
        channel.acquire_exact(peer_keys, defer=True, sequence=denied.value.sequence)
        is None
    )
    assert pool.free_block_queue.num_free_blocks == free - count - num_immediate_blocks
    assert source.owner.admission_reserve() == min(
        maximum, (free - count - num_immediate_blocks) // 9
    )
    release_grant(channel.cleanup, grant)
    if immediate is not None:
        release_grant(channel.cleanup, immediate)
    wait_until(lambda: owner_of(source).refs == 0)
    source.build()
    assert pool.free_block_queue.num_free_blocks == free
    assert all(block.ref_cnt == 0 for block in blocks)


def test_deferred_queue_blocks_reset_until_cancelled(adaptive_peer):
    setup = adaptive_peer(100, 10)
    source = setup.scheduler
    manager = setup.manager
    channel = setup.channel
    pool = manager.block_pool
    blocks, peer_keys = publish_blocks(source, pool, 11)
    pool.free_blocks(blocks)
    source.build()
    with pytest.raises(OwnerDeferred) as pending:
        channel.acquire_exact(peer_keys, defer=True)
    assert all(block.ref_cnt == 0 for block in blocks)
    assert not pool.reset_prefix_cache()
    assert all(block.block_hash is not None for block in blocks)
    channel.cancel_unsubmitted(pending.value.sequence)
    drain(channel.cleanup)
    source.build()
    assert pool.reset_prefix_cache()
    assert all(block.block_hash is None for block in blocks)
    assert channel.acquire_exact(peer_keys) is None
    assert (
        channel.acquire_exact(peer_keys, defer=True, sequence=pending.value.sequence)
        is None
    )


def test_deferred_acquire_revalidates_keys_at_absorb(adaptive_peer):
    setup = adaptive_peer(100, 10)
    source = setup.scheduler
    manager = setup.manager
    channel = setup.channel
    pool = manager.block_pool
    blocks, peer_keys = publish_blocks(source, pool, 11)
    with pytest.raises(OwnerDeferred) as pending:
        channel.acquire_exact(peer_keys, defer=True)
    pool.evict_blocks([blocks[0].block_id])
    source.build()
    assert (
        channel.acquire_exact(peer_keys, defer=True, sequence=pending.value.sequence)
        is None
    )
    assert not owner_of(source).refs and all(block.ref_cnt == 1 for block in blocks)


def test_deferred_enqueue_wakes_and_revalidates_after_snapshot(adaptive_peer):
    setup = adaptive_peer(100, 10)
    source = setup.scheduler
    manager = setup.manager
    channel = setup.channel
    pool = manager.block_pool
    blocks, peer_keys = publish_blocks(source, pool, 11)
    wake = threading.Event()
    source.owner.set_engine_wakeup(wake.set)
    assert not source.owner.pending()
    assert owner_of(source).deferred_block_ids() == []
    with pytest.raises(OwnerDeferred) as pending:
        channel.acquire_exact(peer_keys, defer=True)
    assert wake.wait(5)
    # Interleave the RPC after the scheduler snapshot, before its native absorb.
    assert owner_of(source).absorb(
        num_free_blocks=pool.free_block_queue.num_free_blocks, in_use_block_ids=[]
    ) == ([], [], [], [])
    assert owner_of(source).pending() and owner_of(source).refs == 0
    source.build()
    grant = channel.acquire_exact(
        peer_keys, defer=True, sequence=pending.value.sequence
    )
    assert len(grant.block_ids) == 11
    assert all(block.ref_cnt == 2 for block in blocks)
    assert not source.owner.pending()
    channel.cancel_unsubmitted(grant.sequence)
    drain(channel.cleanup)
    source.build()
    assert all(block.ref_cnt == 1 for block in blocks)


def native_dp_credential_rank(rank, rendezvous, endpoint_prefix):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        member = make_member(
            rank=rank,
            endpoint=f"{endpoint_prefix}/{rank}",
            epoch=rank + 37,
            host=socket.gethostname(),
            compatibility="geometry",
            instance_id=f"engine_dp{rank}",
        )
        handshake = exchange_handshake(
            member,
            b"",
            derive_instance_id=True,
            group=dist.group.WORLD,
        )
        assert len(handshake.credential) == 32
        assert "credential=" not in repr(handshake)
        with ExitStack() as stack:
            owner = NativeOwner(
                member.endpoint,
                member.epoch,
                128,
                pin_window=10,
                credential=handshake.credential,
            )
            stack.callback(owner.close)
            cleanup = CleanupQueue(credential=handshake.credential)
            stack.callback(cleanup.close)
            peer_key = make_peer_key(b"default DP credential")
            owner.publish([peer_key], [1])
            owner.set_descriptors(msgspec.json.encode(member), b"members")
            dist.barrier()
            remote = handshake.members[1 - rank]
            public = native.fetch_descriptor(
                remote.endpoint,
                remote.epoch,
                credential=handshake.credential,
                timeout_ms=1000,
            )
            assert "credential" not in msgspec.json.decode(public)
            channel = NativeOwnerChannel(
                remote.endpoint,
                remote.epoch,
                rank + 91,
                cleanup,
                timeout_ms=1000,
            )
            grant = channel.acquire_exact([peer_key])
            assert grant is not None and grant.block_ids == (1,)
            dist.barrier()
            channel.cancel_unsubmitted(grant.sequence)
            wait_until(lambda: owner.refs == 0)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_dp_ranks_share_generated_credential(tmp_path):
    mp.spawn(
        native_dp_credential_rank,
        args=(f"file://{tmp_path}/gloo", f"dp-credential/{uuid4().hex}"),
        nprocs=2,
        join=True,
    )


def test_exchange_handshake_generates_fresh_credentials():
    member = make_member(
        endpoint="bootstrap", epoch=37, host="host", compatibility="geometry"
    )
    first = exchange_handshake(member, b"", derive_instance_id=True)
    second = exchange_handshake(member, b"", derive_instance_id=True)
    assert len(first.credential) == 32 and first.credential != second.credential
    configured = make_peer_key(b"configured secret")
    assert (
        exchange_handshake(member, configured, derive_instance_id=False).credential
        == configured
    )


@pytest.fixture
def handshake_peer(peer_config):
    with bound_scheduler(peer_config) as (peer, _):
        config, cache = peer_config.vllm_config, peer_config.kv_cache_config
        config.cache_config.kv_cache_layout = "BLHNC"
        cache = get_kv_cache_config_from_groups(
            config, cache.kv_cache_groups, cache.num_blocks
        )
        yield peer, memory_descriptor(config, cache, PeerL1Config())


def test_scheduler_requires_a_handshake_credential(handshake_peer):
    peer, local = handshake_peer
    with pytest.raises(ValueError, match="credential from its memory handshake"):
        peer.handshake(PeerHandshake([local]))


def test_scheduler_installs_handshake_credential(handshake_peer):
    peer, local = handshake_peer
    metadata = exchange_handshake(local, b"", derive_instance_id=True)
    peer.handshake(metadata)
    assert peer.peer_config.credential == metadata.credential
    public = native.fetch_descriptor(
        local.endpoint,
        local.epoch,
        credential=metadata.credential,
    )
    assert public and metadata.credential not in public
    owner = owner_of(peer)
    key = make_peer_key(b"cleanup")
    owner.publish([key], [1])
    channel = NativeOwnerChannel(local.endpoint, local.epoch, 91, cleanup_of(peer))
    grant = channel.acquire_exact([key])
    assert grant is not None and owner.refs == 1
    channel.cancel_unsubmitted(grant.sequence)
    wait_until(lambda: owner.refs == 0)


@pytest.mark.parametrize("peer_config", [{"mtp": True}], indirect=True)
def test_scheduler_close_drains_cancel_to_live_ipc_owner(remote_scheduler):
    reader = remote_scheduler.scheduler
    owner = remote_scheduler.owner
    channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 9, cleanup_of(reader))
    peer_key = make_peer_key(b"cancel before reader shutdown")
    owner.publish([peer_key], [1])
    grant = channel.acquire_exact([peer_key])
    assert grant is not None and owner.refs == 1
    channel.cancel_unsubmitted(grant.sequence)
    reader.close()
    assert owner.refs == 0


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize(
    "peer_config", [{"mtp": True, "max_model_len": 40000}], indirect=True
)
def test_cold_or_bypassed_match_avoids_owner_rpc(remote_scheduler, monkeypatch, skip):
    reader = remote_scheduler.scheduler
    source = remote_scheduler.owner
    request = make_request(
        "cold",
        list(range(36865)),
        reader.hash_block_size,
        sha256,
        sampling_params=SamplingParams(max_tokens=2, skip_reading_prefix_cache=skip),
        num_hash_lookahead_tokens=reader.vllm_config.num_hash_lookahead_tokens,
    )
    assert request.skip_reading_external_kv == skip
    if skip:
        peer_keys = cached_prefix_keys(reader.kv_cache_config, reader.vllm_config, 1024)
        source.publish(peer_keys, list(range(1, len(peer_keys) + 1)))
        wait_published(reader, peer_keys)
    else:
        wait_until(lambda: replica_of(reader).try_query_any([]) is not None)

    def unexpected(*args, **kwargs):
        pytest.fail("matching issued an acquire on a cold miss or explicit bypass")

    monkeypatch.setattr(NativeOwnerChannel, "_rpc", unexpected)
    assert reader.match(request, 0) == (0, False)


@pytest.mark.parametrize("peer_config", [{"bounded_replay": True}], indirect=True)
def test_peer_extends_local_prefix_with_only_the_missing_blocks(remote_scheduler):
    reader = remote_scheduler.scheduler
    manager = remote_scheduler.manager
    source = remote_scheduler.owner
    local_tokens = 128 * 192
    request = make_request(
        "mostly-local", list(range(local_tokens + 2 * 128 + 1)), 128, sha256
    )
    assert manager.allocate_slots(request, local_tokens) is not None
    manager.free(request)
    _, local_tokens_found, _ = manager.get_computed_blocks(request)
    assert local_tokens_found == local_tokens
    (group,) = reader.supported_group_ids
    peer_keys = [
        make_peer_key(make_block_hash_with_group_id(h, group))
        for h in request.block_hashes[192:194]
    ]
    source.publish(peer_keys, [1, 2])
    wait_published(reader, peer_keys)

    assert reader.match(request, local_tokens) == (256, False)
    assert source.refs == 2
    reader.finished(request.request_id)


@pytest.mark.parametrize("planning_delay", [0.0, 0.1])
@pytest.mark.parametrize("authorized", [False, True])
def test_match_shares_rpc_deadline_and_keeps_authorized_hits(
    peer_config, monkeypatch, clock, authorized, planning_delay
):
    monkeypatch.setattr(policy, "monotonic", clock)
    auth = peer_config.credential
    request = make_request("rpc-deadline", list(range(129)), 4, sha256)
    with ExitStack() as stack:
        sources = [
            NativeOwner(f"budget/{uuid4().hex}", epoch, 128, credential=auth)
            for epoch in (1, 2)
        ]
        for owner in sources:
            stack.callback(owner.close)
        reader, _ = stack.enter_context(bound_scheduler(peer_config))
        members = [
            make_member(
                endpoint=f"reader/{uuid4().hex}",
                epoch=37,
                host="local",
                num_blocks=32,
                geometry=((), ()),
            ),
            *(
                make_member(
                    rank=rank,
                    endpoint=owner.endpoint,
                    epoch=owner.epoch,
                    host=host,
                    geometry=((), ()),
                )
                for rank, owner, host in zip((1, 2), sources, ("local", "remote"))
            ),
        ]
        reader.handshake(PeerHandshake(members, credential=auth))
        for i, length in enumerate((32, 128)):
            peer_keys = prefix_keys(request, length)
            sources[i].publish(peer_keys, list(range(1, len(peer_keys) + 1)))
            wait_published(reader, peer_keys, column=i)
        planning = True
        rpc = NativeOwnerChannel._rpc
        lookup = ExternalKVCacheLookup.find_longest_cache_hit

        def plan(self, *args, **kwargs):
            result = lookup(self, *args, **kwargs)
            if planning:
                clock.advance(planning_delay)
            return result

        monkeypatch.setattr(ExternalKVCacheLookup, "find_longest_cache_hit", plan)

        def delayed(channel, op, seq, peer_keys, timeout_ms):
            nonlocal planning
            planning = False
            n, result = rpc(channel, op, seq, peer_keys, max(50, timeout_ms))
            assert n == len(peer_keys)
            if channel.endpoint == sources[1].endpoint:
                assert sources[1].refs > 0
                clock.advance(0.030)
                return (n if authorized or timeout_ms >= 30 else -1), result
            clock.advance(0.030)
            return n, result

        monkeypatch.setattr(NativeOwnerChannel, "_rpc", delayed)
        assert reader.match(request, 0) == ((128, True) if authorized else (32, False))
        loser = sources[0 if authorized else 1]
        winner = sources[1 if authorized else 0]
        wait_until(lambda: loser.refs == 0)
        assert winner.refs == (40 if authorized else 10)
        reader.finished(request.request_id)
        wait_until(lambda: winner.refs == 0)
        monkeypatch.setattr(NativeOwnerChannel, "_rpc", rpc)
        probe = make_request("after-rpc", request.prompt_token_ids, 4, sha256)
        assert reader.match(probe, 0) == ((128, True) if authorized else (32, False))
        reader.finished(probe.request_id)
        reader.close()
        assert winner.refs == 0


@pytest.mark.parametrize(
    "free,maximum,num_blocks,watermark,reserved,full_input,chunk",
    [
        (9000, 16384, 8500, 0, 0, True, 1),
        (90, 10, 80, 5, 0, True, 1),
        (90, 10, 80, 0, 5, False, 80),
    ],
)
def test_allocate_slots_reclaims_unused_peer_reserve(
    adaptive_peer, free, maximum, num_blocks, watermark, reserved, full_input, chunk
):
    setup = adaptive_peer(
        free, maximum, max_model_len=16 * num_blocks, watermark=watermark / (free + 1)
    )
    peer = setup.scheduler
    manager = setup.manager
    pool = manager.block_pool
    initial = min(maximum, free // 9)
    assert manager.watermark_blocks == watermark
    assert pool.get_num_free_blocks() == free - initial
    assert peer.owner.admission_reserve() == initial
    request = make_request("trim-reserve", list(range(16 * num_blocks)), 16, sha256)
    allocated = manager.allocate_slots(
        request,
        chunk * 16,
        reserved_blocks=reserved,
        full_sequence_must_fit=full_input,
    )
    assert allocated is not None
    assert len(allocated.blocks[0]) == chunk
    assert peer.owner.admission_reserve() == free - num_blocks - watermark - reserved
    assert owner_of(peer).admission_reserve() == peer.owner.admission_reserve()
    manager.free(request)
    peer.build()
    assert peer.owner.admission_reserve() == initial


def test_ipc_worker_registers_dp_caches_in_index_mode_without_rdma(
    peer_config, monkeypatch
):
    config = peer_config.vllm_config
    config.parallel_config.data_parallel_size = 2
    config.cache_config.kv_cache_layout = "BLHNC"
    cache = get_kv_cache_config_from_groups(
        config,
        peer_config.kv_cache_config.kv_cache_groups,
        peer_config.kv_cache_config.num_blocks,
    )
    monkeypatch.setenv("PEER_INDEX_TEST_SECRET", "local")
    options = dict(
        index_endpoint="tcp://127.0.0.1:25002",
        control_host="127.0.0.1",
        control_port=25010,
        shared_secret_env="PEER_INDEX_TEST_SECRET",
    )
    settings = PeerL1Config.from_options(options)
    for name in options.keys() - {"index_endpoint"}:
        with pytest.raises(ValueError):
            PeerL1Config.from_options({k: v for k, v in options.items() if k != name})
    monkeypatch.setattr(transport, "TRANSPORTS", {})
    storage = SimpleNamespace(
        device=torch.device("cuda"),
        data_ptr=lambda: 1,
        nbytes=lambda: max(t.size for t in cache.kv_cache_tensors),
        _share_cuda_=lambda: (0, b"ipc handle"),
    )
    monkeypatch.setattr(torch.UntypedStorage, "_new_shared_cuda", lambda *_: storage)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "Stream", lambda **_: SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setattr(worker, "IpcCopier", lambda *args: object())
    monkeypatch.setattr(
        worker, "get_dp_group", lambda: SimpleNamespace(cpu_group=object())
    )
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)

    def gather(output, value, group):
        local, secret = value
        other = replace(
            local,
            rank=1,
            endpoint=settings.endpoint(1),
            epoch=42,
            instance_id="other-engine",
            handles={0: (0, b"remote handle")},
        )
        output[:] = [value, (other, secret)]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    peer = PeerWorker(config, cache, peer_config=settings)
    try:
        peer.register_kv_caches(
            {"layer": SimpleNamespace(untyped_storage=lambda: storage)}
        )
        handshake = peer.get_handshake_metadata()
        assert handshake is not None
        a, b = handshake.members
        assert (a.endpoint, b.endpoint) == (settings.endpoint(0), settings.endpoint(1))
        assert (
            a.instance_id == b.instance_id
            and handshake.credential == settings.credential
        )
        assert not (a.rdma or b.rdma or a.handles or b.handles)
        assert peer._imported_storages == {1: storage}
        assert peer._rdma is None
    finally:
        peer.close()
