# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from types import SimpleNamespace

import msgspec
import pytest
import torch
import torch.distributed as dist
import zmq
from prometheus_client import REGISTRY

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.kv_connector.unit.peer_l1.utils import (
    COPY_BLOCKS,
    bound_scheduler,
    cached_prefix_hashes,
    collect_match,
    complete,
    copy_bytes,
    copy_example,
    make_member,
    publish_blocks,
    publish_for_reader,
    scheduler_of,
    wait_until,
)
from tests.v1.kv_connector.unit.utils import (
    allocate_kv_caches,
    create_model_runner_output,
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
    owner,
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
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import ByteRanges
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    Acquire,
    Busy,
    Granted,
    Header,
    Missed,
    Queued,
    ReaderChannel,
    Rejected,
    Release,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.stats import PeerL1Stats
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
    PeerWorker,
    StepEvents,
    exchange_handshake,
    memory_descriptor,
)
from vllm.utils.hashing import sha256
from vllm.utils.network_utils import get_open_port
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_group_id,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.structured_output import StructuredOutputManager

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
    hashes = [make_block_hash_with_group_id(h, 2) for h in request.block_hashes]
    publish_for_reader(scheduler, owner, hashes, [1, 2, 3, 4])
    assert scheduler.match(request, 0) == (None, False)
    assert collect_match(scheduler, request, 0, owner) == (1024, False)
    pool = owner.owner.pool
    assert all(b.ref_cnt == 1 for b in pool.blocks[1:5])
    blocks = manager.allocate_slots(request, 3, num_external_computed_tokens=1024)
    assert blocks is not None
    scheduler.allocated(request, manager.get_blocks(request.request_id), 1024)
    (job,) = scheduler.build().jobs
    assert job.blocks == tuple(
        (2, block_id, destination)
        for block_id, destination in zip(
            (1, 2, 3, 4), manager.get_block_ids(request.request_id)[2]
        )
    )
    step = scheduler.owner.step
    complete(scheduler, step - 1)
    assert scheduler.pending()
    owner.build()
    assert all(b.ref_cnt == 1 for b in pool.blocks[1:5])
    complete(scheduler, step)
    wait_until(owner.pending)
    owner.update(KVConnectorOutput())
    assert all(b.ref_cnt == 0 for b in pool.blocks[1:5])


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
        PeerWorker(config, peer_config.kv_cache_config)


@pytest.mark.parametrize("remote_scheduler", [1], indirect=True)
@pytest.mark.parametrize("peer_config", [{"compressed": True}], indirect=True)
def test_out_of_range_grant_recomputes_and_returns_pins(remote_scheduler):
    scheduler, owner = remote_scheduler.scheduler, remote_scheduler.owner
    request = make_request("invalid-block", list(range(1027)), 256, sha256)
    hashes = [make_block_hash_with_group_id(h, 2) for h in request.block_hashes]
    # The last physical block lies outside the geometry advertised at handshake.
    publish_for_reader(
        scheduler, owner, hashes, [1, 2, 3, scheduler.kv_cache_config.num_blocks - 1]
    )
    assert collect_match(scheduler, request, 0, owner) == (0, False)
    wait_until(owner.pending)
    owner.build()
    assert (
        owner.owner.pool.get_num_free_blocks()
        == scheduler.kv_cache_config.num_blocks - 1
    )


def test_worker_metadata_reports_the_newest_completed_step(peer_config, monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", torch.cpu.Event)
    monkeypatch.setattr(torch.cuda, "current_stream", torch.cpu.current_stream)
    worker = PeerWorker(peer_config.vllm_config, peer_config.kv_cache_config)
    worker.wait_for_save(PeerMetadata(step=1))
    worker.wait_for_save(PeerMetadata(step=2))

    assert worker.build_connector_worker_meta() == PeerWorkerMetadata(completed_step=2)
    assert worker.build_connector_worker_meta() is None


@dataclass
class ComposedMatch:
    connector: MultiConnector
    peer: PeerL1Connector
    manager: KVCacheManager
    owner: policy.PeerScheduler
    request: Request

    def allocate(self, tokens):
        def selected():
            self.owner.build()
            self.peer.build_connector_meta(None)
            return self.connector.get_num_new_matched_tokens(self.request, 0) == (
                tokens,
                False,
            )

        assert self.connector.get_num_new_matched_tokens(self.request, 0) == (
            None,
            False,
        )
        wait_until(selected)
        assert (
            self.owner.owner.pool.get_num_free_blocks()
            < self.owner.kv_cache_config.num_blocks - 1
        )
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
        owner, _ = stack.enter_context(
            bound_scheduler(replace(peer_config, kv_cache_config=cache))
        )
        member = make_member(epoch=7, num_blocks=cache.num_blocks)
        owner.handshake(PeerHandshake([member], credential))
        local = make_member(epoch=88, num_blocks=cache.num_blocks)
        remote = replace(member, rank=1)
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
        hashes = [make_block_hash_with_group_id(h, 0) for h in request.block_hashes]
        publish_for_reader(
            scheduler_of(peer), owner, hashes, list(range(1, len(hashes) + 1))
        )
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
        wait_until(match.owner.pending)
        match.owner.build()
        assert match.owner.owner.pool.get_num_free_blocks() == 31
        assert collect_match(
            scheduler_of(match.peer), match.request, 0, match.owner
        ) == (64, False)


@pytest.mark.parametrize("peer_config", [{"moe": True}], indirect=True)
def test_peer_rejects_allocation_for_a_different_prefix_length(peer_config):
    with composed_match(peer_config, pd_tokens=0) as match:
        assert collect_match(
            scheduler_of(match.peer), match.request, 0, match.owner
        ) == (64, False)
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
    hashes, block_ids = [], []
    for block in manager.block_pool.blocks:
        if block.block_hash is None or block.block_hash_num_tokens is None:
            continue
        group = scheduler.kv_cache_config.kv_cache_groups[
            get_group_id(block.block_hash)
        ]
        if block.block_hash_num_tokens % group.block_size == 0:
            hashes.append(block.block_hash)
            block_ids.append(block.block_id)
    publish_for_reader(scheduler, owner, hashes, block_ids)
    assert collect_match(scheduler, request, 0, owner) == (local_tokens, False)
    scheduler.finished(request.request_id)
    wait_until(owner.pending)
    owner.build()
    sibling = make_request(
        "mtp-different-lookahead",
        request.prompt_token_ids[:-2] + [prompt_length + 1, prompt_length + 2],
        4,
        sha256,
        num_hash_lookahead_tokens=2,
    )
    _, expected, _ = manager.get_computed_blocks(sibling)
    assert collect_match(scheduler, sibling, 0, owner) == (expected, False)
    if prompt_length == 258:
        assert expected == 0 < local_tokens
    scheduler.finished(sibling.request_id)


def test_peer_stats_survive_msgpack_and_reach_prometheus():
    stats = PeerL1Stats()
    stats.inc("worker_copy_bytes", 3072, transport="ipc")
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
                },
            )
            == 3072
        )
    finally:
        unregister_vllm_metrics()


def test_exchange_handshake_generates_fresh_credentials():
    member = make_member(
        endpoint="bootstrap", epoch=37, host="host", compatibility="geometry"
    )
    first = exchange_handshake(member)
    second = exchange_handshake(member)
    assert len(first.credential) == 32 and first.credential != second.credential


@pytest.fixture
def handshake_peer(peer_config):
    with bound_scheduler(peer_config) as (peer, _):
        config, cache = peer_config.vllm_config, peer_config.kv_cache_config
        config.cache_config.kv_cache_layout = "BLHNC"
        cache, views = allocate_kv_caches(
            config, cache.kv_cache_groups, cache.num_blocks, device="cpu"
        )
        yield peer, memory_descriptor(config, cache, views)


def test_scheduler_requires_a_handshake_credential(handshake_peer):
    peer, local = handshake_peer
    with pytest.raises(ValueError, match="handshake credential"):
        peer.handshake(PeerHandshake([local]))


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
        hashes = cached_prefix_hashes(reader.kv_cache_config, reader.vllm_config, 1024)
        publish_for_reader(reader, source, hashes, list(range(1, len(hashes) + 1)))

    def unexpected(*args, **kwargs):
        pytest.fail("matching issued an acquire on a cold miss or explicit bypass")

    monkeypatch.setattr(ReaderChannel, "acquire", unexpected)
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
    hashes = [
        make_block_hash_with_group_id(h, group) for h in request.block_hashes[192:194]
    ]
    publish_for_reader(reader, source, hashes, [1, 2])

    assert collect_match(reader, request, local_tokens, source) == (256, False)
    assert (
        source.owner.pool.get_num_free_blocks() == source.kv_cache_config.num_blocks - 3
    )
    reader.finished(request.request_id)


def collect_reply(peer, channel, seq):
    reply = None

    def received():
        nonlocal reply
        peer.build()
        channel.drain()
        reply = channel.collect(seq)
        return reply is not None

    wait_until(received)
    return reply


def test_publication_waits_for_watermark_on_every_insertion(
    local_scheduler, clock, monkeypatch
):
    monkeypatch.setattr(owner, "monotonic", clock)
    peer, pool, ch = (
        local_scheduler.scheduler,
        local_scheduler.manager.block_pool,
        local_scheduler.channel,
    )
    request = make_request("publication", list(range(33)), 4, sha256)
    (block,) = pool.get_new_blocks(1)
    partial, full = [(request.block_hashes[i], 0) for i in (2, 3)]
    pool.cache_partial_block(request, block, 12, 0, 16)
    pool.cache_full_blocks(request, [block], 0, 1, 16, 0)

    def acquire(key):
        seq = ch.acquire([key])
        return collect_reply(peer, ch, seq)

    first = peer.build().step
    assert peer.pending()
    cancelled = ch.acquire([full])
    kept = ch.acquire([full])
    wait_until(lambda: len(peer.owner.server._requests) == 2)
    peer.build()
    assert block.ref_cnt == 1
    assert not ch._socket.poll(0)
    ch.cleanup(cancelled)
    # Drain the cleanup acknowledgement before looking at the wire grant.
    assert ch._socket.poll(2000)
    ch.drain()
    clock.advance(owner._PARK_LIFETIME_S + 1)
    complete(peer, first)
    # The output hook alone grants the surviving acquire and pins exactly once.
    assert block.ref_cnt == 2
    assert ch._socket.poll(2000)
    granted = msgspec.msgpack.decode(ch._socket.recv(), type=Granted)
    assert (granted.sequence, granted.block_ids) == (kept, (block.block_id,))
    ch.cleanup(kept)
    wait_until(peer.owner.server.pending)
    peer.update(KVConnectorOutput())
    assert block.ref_cnt == 1
    assert not peer.pending()
    assert isinstance(acquire(partial), Missed)
    wake = threading.Event()
    peer.set_engine_wakeup(wake.set)
    seq = ch.acquire([full])
    assert wake.wait(2) and peer.pending()
    grant = collect_reply(peer, ch, seq)
    assert isinstance(grant, Granted) and not peer.pending()
    pool.free_blocks([block])
    assert not pool.reset_prefix_cache()
    pool.evict_blocks({block.block_id})
    available = pool.get_new_blocks(pool.get_num_free_blocks())
    assert block not in available
    pool.free_blocks(available)
    wake.clear()
    ch.cleanup(grant.sequence)
    assert wake.wait(2) and peer.pending()
    peer.update(KVConnectorOutput())
    assert pool.reset_prefix_cache()
    assert isinstance(acquire(full), Missed)
    # Put the same hash into the same physical block after reset.
    pool.touch([block])
    pool.cache_full_blocks(request, [block], 0, 1, 16, 0)
    seq = ch.acquire([full])
    wait_until(peer.owner.server.pending)
    step = peer.build().step
    assert block.ref_cnt == 1
    complete(peer, step)
    assert block.ref_cnt == 2
    assert collect_reply(peer, ch, seq).block_ids == (block.block_id,)


def test_overlapping_grants_pin_block_until_last_release(local_scheduler):
    peer, pool, ch = (
        local_scheduler.scheduler,
        local_scheduler.manager.block_pool,
        local_scheduler.channel,
    )
    (block,), keys = publish_blocks(peer, pool, 1)
    pool.free_blocks([block])
    sequences = [ch.acquire(keys) for _ in range(2)]
    for seq in sequences:
        assert collect_reply(peer, ch, seq).block_ids == (block.block_id,)
    for remaining, seq in zip((1, 0), sequences):
        ch.cleanup(seq)
        wait_until(peer.pending)
        peer.update(KVConnectorOutput())
        assert block.ref_cnt == remaining


def test_grants_share_one_batch_budget_and_count_in_use_references(local_scheduler):
    peer, pool, ch = (
        local_scheduler.scheduler,
        local_scheduler.manager.block_pool,
        local_scheduler.channel,
    )
    blocks, keys = publish_blocks(peer, pool, 5)
    pool.get_new_blocks(pool.get_num_free_blocks() - 1)
    pool.free_blocks(blocks[:3])
    assert pool.get_num_free_blocks() == 4
    first = ch.acquire(keys[:2])
    second = ch.acquire(keys[2:3])
    third = ch.acquire([keys[0], keys[3]])
    # Hold the scheduler until all three requests belong to the same serving batch.
    wait_until(lambda: len(peer.owner.server._requests) == 3)
    peer.build()
    assert isinstance(collect_reply(peer, ch, first), Granted)
    assert isinstance(collect_reply(peer, ch, second), Busy)
    assert isinstance(collect_reply(peer, ch, third), Granted)
    assert pool.get_num_free_blocks() == 2
    assert isinstance(collect_reply(peer, ch, ch.acquire(keys[4:])), Busy)
    assert [b.ref_cnt for b in blocks] == [2, 1, 0, 2, 1]


def test_output_update_grants_with_remaining_step_budget(local_scheduler):
    peer, pool, ch = (
        local_scheduler.scheduler,
        local_scheduler.manager.block_pool,
        local_scheduler.channel,
    )
    blocks, keys = publish_blocks(peer, pool, 4)
    pool.get_new_blocks(pool.get_num_free_blocks() - 2)
    pool.free_blocks(blocks)
    assert pool.get_num_free_blocks() == 6
    first = ch.acquire(keys[:2])
    wait_until(peer.pending)
    peer.build()
    second = ch.acquire(keys[2:3])
    third = ch.acquire(keys[3:])
    wait_until(lambda: len(peer.owner.server._requests) == 2)
    peer.update(KVConnectorOutput())
    assert [b.ref_cnt for b in blocks] == [1, 1, 1, 0]
    assert isinstance(collect_reply(peer, ch, first), Granted)
    assert isinstance(collect_reply(peer, ch, second), Granted)
    assert isinstance(collect_reply(peer, ch, third), Busy)


@pytest.mark.parametrize("peer_config", [{"sliding": True}], indirect=True)
@pytest.mark.parametrize(
    "change", ["local_tokens", "local_block", "preemption", "grow_shrink"]
)
def test_collection_revalidates_the_local_plan(remote_scheduler, change):
    reader, manager, source = (
        remote_scheduler.scheduler,
        remote_scheduler.manager,
        remote_scheduler.owner,
    )
    end_token = 48 if change == "grow_shrink" else 32
    request = make_request("revalidate", list(range(end_token + 1)), 4, sha256)
    assert manager.allocate_slots(request, 16) is not None
    manager.free(request)
    hashes = [
        make_block_hash_with_group_id(request.block_hashes[end // 4 - 1], g)
        for g, size in ((0, 16), (1, 4))
        for end in range(16 + size, end_token + 1, size)
    ]
    publish_for_reader(reader, source, hashes, list(range(1, len(hashes) + 1)))
    assert reader.match(request, 16) == (None, False)
    wait_until(source.pending)
    source.build()
    assert source.owner.pool.blocks[1].ref_cnt == 1
    if change == "grow_shrink":
        assert manager.allocate_slots(request, 32)
        manager.free(request)
        assert collect_match(reader, request, 32, source) == (16, False)
        assert not reader.build().jobs
        tail = manager.block_pool.get_cached_block(request.block_hashes[7], [0])
        manager.block_pool.evict_blocks({tail[0].block_id})
        local, tokens, _ = manager.get_computed_blocks(request)
        assert tokens == 16
        assert reader.match(request, tokens) == (32, False)
        assert manager.allocate_slots(
            request, 1, tokens, local, num_external_computed_tokens=32
        )
        reader.allocated(request, manager.get_blocks(request.request_id), 32)
        (job,) = reader.build().jobs
        assert [src for _, src, _ in job.blocks] == list(range(1, len(hashes) + 1))
        return
    tokens = 16
    if change == "local_tokens":
        tokens = 0
    elif change == "preemption":
        request.num_preemptions += 1
    else:
        (block,) = manager.block_pool.get_cached_block(request.block_hashes[0], [1])
        manager.block_pool.evict_blocks({block.block_id})
    reader.build()
    if change == "preemption":
        assert reader.match(request, tokens) == (None, False)
        assert collect_match(reader, request, tokens, source) == (16, False)
        assert source.owner.pool.blocks[1].ref_cnt == 1
        reader.finished(request.request_id)
    else:
        assert collect_match(reader, request, tokens, source) == (0, False)
    wait_until(source.pending)
    source.build()
    assert source.owner.pool.blocks[1].ref_cnt == 0


@pytest.mark.parametrize("peer_config", [{"sliding": True}], indirect=True)
@pytest.mark.parametrize(
    "outcome", ["shorter", "miss", "busy", "deadline", "prefetch_miss", "prefetch_busy"]
)
def test_fallback_plans_next_owner(peer_config, clock, monkeypatch, outcome):
    monkeypatch.setattr(policy, "monotonic", clock)
    with ExitStack() as stack:
        reader, _ = stack.enter_context(bound_scheduler(peer_config))
        sources = []
        members = [make_member(epoch=10, num_blocks=32)]
        for rank in (1, 2):
            cap = 1 if rank == 1 and outcome.endswith("busy") else 32
            peer, _ = stack.enter_context(bound_scheduler(peer_config, pin_cap=cap))
            member = make_member(epoch=rank, num_blocks=32)
            peer.handshake(PeerHandshake([member], peer_config.credential))
            members.append(replace(member, rank=rank))
            sources.append(peer)
        reader.handshake(PeerHandshake(members, peer_config.credential))
        request = make_request("fallback", list(range(33)), 4, sha256)
        hashes = [
            make_block_hash_with_group_id(request.block_hashes[end // 4 - 1], g)
            for g, size in ((0, 16), (1, 4))
            for end in range(size, 33, size)
        ]
        for slot, peer in enumerate(sources):
            keys = hashes[:-1] if slot == 0 and outcome == "shorter" else hashes
            publish_for_reader(reader, peer, keys, list(range(1, len(keys) + 1)), slot)
        if outcome == "shorter":
            # Only the second peer has the sliding window for the full prefix.
            assert reader.match(request, 0) == (None, False)
            wait_until(sources[1].pending)
            assert not sources[0].pending()
            assert collect_match(reader, request, 0, *sources) == (32, False)
            return
        if not outcome.endswith("busy"):
            sources[0].owner.pool.evict_blocks({1})
        if outcome.startswith("prefetch"):
            reader.on_new_request(request)
            reader.build()
            wait_until(sources[0].pending)
            sources[0].build()
            assert reader._channels[0]._socket.poll(2000)
            clock.advance(policy.BUSY_TIMEOUT_S + 0.1)
            reader.build()
            wait_until(sources[1].pending)
            sources[1].build()
            assert reader._channels[1]._socket.poll(2000)
            assert reader.match(request, 0) == (32, False)
            return
        assert reader.match(request, 0) == (None, False)
        wait_until(sources[0].pending)
        assert not sources[1].pending()
        clock.advance(0.7)
        sources[0].build()

        def sent_to_second():
            reader.build()
            assert reader.match(request, 0) == (None, False)
            return sources[1].pending()

        wait_until(sent_to_second)
        if outcome == "deadline":
            clock.advance(0.31)
            assert reader.match(request, 0) == (0, False)
            reader.build()
            assert reader.match(request, 0) == (0, False)
            assert reader.get_stats().reduce()["reader_deadline_fallbacks"] == 1
            wait_until(lambda: len(sources[1].owner.server._requests) == 2)
            sources[1].build()
            assert sources[1].owner.pool.blocks[1].ref_cnt == 0
        else:
            assert collect_match(reader, request, 0, *sources) == (32, False)
            assert sources[1].owner.pool.blocks[1].ref_cnt == 1


@pytest.mark.parametrize("allocate", [False, True])
def test_local_fallback_while_prefetch_retry_is_pending(
    remote_scheduler, clock, monkeypatch, allocate
):
    reader, source = remote_scheduler.scheduler, remote_scheduler.owner
    monkeypatch.setattr(policy, "monotonic", clock)
    request = make_request("retry", list(range(17)), 4, sha256)
    hashes = cached_prefix_hashes(reader.kv_cache_config, reader.vllm_config, 16)
    publish_for_reader(reader, source, hashes, list(range(1, 6)))
    reader.on_new_request(request)
    reader.build()
    wait_until(source.pending)
    clock.advance(policy.BUSY_TIMEOUT_S + 0.1)
    assert reader.match(request, 0) == (0, False)
    assert reader.match(request, 0) == (0, False)  # Retry is still queued.
    reader.build()
    assert reader.match(request, 0) == (0, False)  # Retry is in flight.
    if allocate:
        reader.allocated(request, remote_scheduler.manager.empty_kv_cache_blocks, 0)
    wait_until(lambda: len(source.owner.server._requests) == (4 if allocate else 3))
    source.build()
    if allocate:
        assert source.owner.pool.blocks[1].ref_cnt == 0
    else:

        def retry_granted():
            reader.build()
            return reader.match(request, 0) == (16, False)

        wait_until(retry_granted)


def test_arrival_sends_acquire_before_build(remote_scheduler):
    reader, source = remote_scheduler.scheduler, remote_scheduler.owner
    request = make_request("arrival", list(range(17)), 4, sha256)
    hashes = cached_prefix_hashes(reader.kv_cache_config, reader.vllm_config, 16)
    publish_for_reader(reader, source, hashes, list(range(1, 6)))
    reader.on_new_request(request)
    wait_until(source.pending)
    assert reader.match(request, 0) == (None, False)
    source.update(KVConnectorOutput())
    assert reader._channels[0]._socket.poll(2000)
    assert reader.match(request, 0) == (16, False)


@pytest.mark.parametrize("window", [5, 512])
def test_prefetch_uses_a_full_window_in_each_slot(
    remote_scheduler, clock, monkeypatch, window
):
    expected = 16
    reader, source = remote_scheduler.scheduler, remote_scheduler.owner
    monkeypatch.setattr(policy, "monotonic", clock)
    reader.pin_window = window
    hashes = cached_prefix_hashes(reader.kv_cache_config, reader.vllm_config, 16)
    publish_for_reader(reader, source, hashes, list(range(1, 6)))
    requests = [make_request(str(i), list(range(17)), 4, sha256) for i in range(17)]
    for request in requests:
        reader.on_new_request(request)
    wait_until(lambda: len(source.owner.server._requests) == expected)
    assert len(reader._pending) == expected
    reader.build()
    source.build()
    assert source.owner.pool.blocks[1].ref_cnt == expected
    # Collect every reply before advancing past the unanswered-acquire deadline.
    for request in requests[:expected]:
        assert collect_match(reader, request, 0, source) == (16, False)
    clock.advance(60)
    reader.build()
    assert list(reader._pending) == [r.request_id for r in requests[:expected]]
    reader.finished(requests[0].request_id)
    reader.build()
    assert list(reader._pending) == [r.request_id for r in requests[1 : expected + 1]]
    for name in ("cold-a", "cold-b"):
        reader.on_new_request(make_request(name, list(range(20, 37)), 4, sha256))
    reader.finished(requests[1].request_id)
    reader.build()
    assert list(reader._arrivals) == ["cold-b"]
    reader.build()
    assert not reader._arrivals


def test_unvisited_ipc_grant_stays_pinned(remote_scheduler, clock, monkeypatch):
    reader, source = remote_scheduler.scheduler, remote_scheduler.owner
    monkeypatch.setattr(policy, "monotonic", clock)
    request = make_request("late", list(range(17)), 4, sha256)
    hashes = cached_prefix_hashes(reader.kv_cache_config, reader.vllm_config, 16)
    publish_for_reader(reader, source, hashes, list(range(1, 6)))
    reader.on_new_request(request)
    reader.build()
    wait_until(source.pending)
    source.build()
    assert source.owner.pool.blocks[1].ref_cnt == 1
    assert reader._channels[0]._socket.poll(2000)
    clock.advance(policy.BUSY_TIMEOUT_S + 0.1)
    reader.build()
    clock.advance(60)
    assert not reader.pending()
    reader.build()
    assert source.owner.pool.blocks[1].ref_cnt == 1
    assert reader.match(request, 0) == (16, False)


@pytest.mark.parametrize("peer_config", [{"moe": True}], indirect=True)
def test_throttled_prefill_copies_prefetched_grant_on_release(peer_config):
    config, cache = peer_config.vllm_config, peer_config.kv_cache_config
    config.cache_config.num_gpu_blocks = cache.num_blocks
    config.kv_events_config.endpoint = f"tcp://*:{get_open_port()}"
    with ExitStack() as stack:
        source, _ = stack.enter_context(bound_scheduler(peer_config))
        remote = make_member(epoch=1, num_blocks=cache.num_blocks)
        source.handshake(PeerHandshake([remote], peer_config.credential))
        scheduler = Scheduler(
            config,
            cache,
            StructuredOutputManager(config),
            block_size=16,
            hash_block_size=4,
        )
        stack.callback(scheduler.shutdown)
        local = make_member(epoch=2, num_blocks=cache.num_blocks)
        scheduler.connector.set_xfer_handshake_metadata(
            {0: PeerHandshake([local, replace(remote, rank=1)], peer_config.credential)}
        )
        reader = scheduler_of(scheduler.connector)
        decode = make_request("decode", [100], 4, sha256)
        scheduler.add_request(decode)

        def step(throttle):
            output = scheduler.schedule(throttle_prefills=throttle)
            scheduler.update_from_output(
                output, create_model_runner_output([decode], token_id=42)
            )
            return output

        step(False)
        # A cold head stops the scan before it reaches the next arrival.
        head = make_request("cold", [87] * 5, 4, sha256)
        req = make_request("prefill", list(range(23)), 4, sha256)
        hashes = cached_prefix_hashes(cache, config, 16)
        publish_for_reader(reader, source, hashes, list(range(1, 6)))
        scheduler.add_request(head)
        scheduler.add_request(req)
        assert set(step(True).num_scheduled_tokens) == {"decode"}
        wait_until(source.pending)
        source.build()
        assert reader._channels[0]._socket.poll(2000)

        scheduler.finish_requests(head.request_id, RequestStatus.FINISHED_ABORTED)
        assert set(step(True).num_scheduled_tokens) == {"decode"}
        assert source.owner.pool.blocks[1].ref_cnt == 1
        release = scheduler.schedule()
        assert release.num_scheduled_tokens[req.request_id] == 7
        meta = release.kv_connector_metadata
        assert isinstance(meta, PeerMetadata)
        (job,) = meta.jobs
        assert [src for _, src, _ in job.blocks] == list(range(1, 6))
        assert not source.pending()
        complete(reader, meta.step)
        wait_until(source.pending)
        source.build()
        assert source.owner.pool.blocks[1].ref_cnt == 0


@pytest.mark.parametrize("dispatched", [False, True])
def test_reader_close_releases_grant(remote_scheduler, dispatched):
    reader, source = remote_scheduler.scheduler, remote_scheduler.owner
    request = make_request("close", list(range(17)), 4, sha256)
    hashes = [
        make_block_hash_with_group_id(request.block_hashes[end // 4 - 1], g)
        for g, size in ((0, 16), (1, 4))
        for end in range(size, 17, size)
    ]
    publish_for_reader(reader, source, hashes, list(range(1, len(hashes) + 1)))
    assert collect_match(reader, request, 0, source) == (16, False)
    if dispatched:
        manager = remote_scheduler.manager
        assert manager.allocate_slots(request, 1, num_external_computed_tokens=16)
        reader.allocated(request, manager.get_blocks(request.request_id), 16)
        assert reader.build().jobs
    reader.close()
    wait_until(source.pending)
    source.build()
    assert source.owner.pool.get_num_free_blocks() == 31


def test_cancel_before_acquire_does_not_create_a_pin(local_scheduler, peer_config):
    peer = local_scheduler.scheduler
    pool = local_scheduler.manager.block_pool
    blocks, keys = publish_blocks(peer, pool, 1)
    pool.free_blocks(blocks)
    channel = local_scheduler.channel
    with zmq.Context.instance().socket(zmq.DEALER) as dealer:
        dealer.connect(channel.endpoint)
        header = Header(peer_config.credential, ("reader", 0, 807), channel.epoch, 1)
        for request, kind in ((Release(), Queued), (Acquire(keys), Rejected)):
            dealer.send_multipart(
                [msgspec.msgpack.encode(header), msgspec.msgpack.encode(request)]
            )
            wait_until(peer.pending)
            peer.build()
            assert dealer.poll(2000)
            assert msgspec.msgpack.decode(dealer.recv(), type=kind).sequence == 1
        assert blocks[0].ref_cnt == 0


@pytest.mark.parametrize("peer_config", [{"moe": True}], indirect=True)
def test_connector_rejects_host_pinned_kv(peer_config):
    config = peer_config.vllm_config
    config.cache_config.kv_cache_host_pinned = True
    with pytest.raises(ValueError, match="host-pinned"):
        PeerL1Connector(config, KVConnectorRole.WORKER, peer_config.kv_cache_config)


def test_registration_rejects_partial_storage(peer_config):
    config, cache = peer_config.vllm_config, peer_config.kv_cache_config
    config.cache_config.kv_cache_layout = "BLHNC"
    cache, views = allocate_kv_caches(config, cache.kv_cache_groups, 8, device="cpu")
    (base,) = views.memory.base_tensors
    partial = base[1:]
    views.memory = replace(
        views.memory, base_tensors=(partial,), registration_tensors=((partial,),)
    )
    with pytest.raises(ValueError, match="one whole allocation"):
        PeerWorker(config, cache).register_kv_caches(views)


@pytest.mark.parametrize(
    "peer_config", [{"sliding": True, "extra_retained_tokens": 2}], indirect=True
)
def test_pin_budget_counts_retained_sliding_block(peer_config):
    with bound_scheduler(peer_config, pin_cap=11) as (peer, _):
        request = make_request("budget", list(range(49)), 4, sha256)
        counts = peer._local_sliding_counts(request, 0, lambda *_: False)
        # 48 tokens need three full blocks and nine sliding blocks.
        assert peer._full_budget(48, 0, peer.pin_cap, counts) == 32


def test_ipc_worker_registers_dp_caches_in_index_mode_without_rdma(
    peer_config, monkeypatch
):
    config = peer_config.vllm_config
    config.parallel_config.data_parallel_size = 2
    config.cache_config.kv_cache_layout = "BLHNC"
    cache, views = allocate_kv_caches(
        config,
        peer_config.kv_cache_config.kv_cache_groups,
        peer_config.kv_cache_config.num_blocks,
        device="cpu",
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
    (base,) = views.memory.base_tensors
    storage = base.untyped_storage()
    monkeypatch.setattr(torch.UntypedStorage, "device", torch.device("cuda"))
    monkeypatch.setattr(torch.UntypedStorage, "_share_cuda_", lambda _: (0, b"handle"))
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
        peer.register_kv_caches(views)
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
