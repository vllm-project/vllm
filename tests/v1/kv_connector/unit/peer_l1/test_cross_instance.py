# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
import time
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import partial
from uuid import uuid4

import msgspec
import pytest
import regex as re
import torch
import zmq

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.kv_connector.unit.peer_l1.utils import (
    COPY_BLOCKS,
    bind_control_pair,
    bound_scheduler,
    cleanup_of,
    copy_bytes,
    copy_example,
    drain,
    make_session,
    replica_of,
    scheduler_of,
    wait_remote_snapshot,
    wait_until,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    async_load,
    rdma,
    registry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import scheduler as policy
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.async_load import (
    AsyncReceives,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import PeerL1Config
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    CopyJob,
    PeerHandshake,
    PeerWorkerMetadata,
    TensorGeometry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.index import (
    IndexResolver,
    PlacementIndex,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    CleanupQueue,
    NativeOwner,
    Operation,
    fetch_descriptor,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import ByteRanges
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    Manifest,
    Resolver,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    Grant,
    NativeOwnerChannel,
    OwnerDeferred,
    OwnerTransportError,
    make_peer_key,
    release_grant,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.stats import PeerL1Stats
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.transport import ReadState
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.transports.mori import (
    MoRISession,
    MoRITransport,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
    memory_descriptor,
    validated_members,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.engine.utils import _apply_dp_identity_suffix
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


def test_rdma_reads_copy_mapped_bytes_across_post_boundaries(peer_config, monkeypatch):
    example = copy_example(peer_config, layout_name="BLHNC", single_layer=False)
    remote = example.remote

    class Provider:
        max_ranges_per_post = 64
        max_range_bytes = 101
        max_bytes_per_post = 64 << 20
        max_outstanding_posts = 4
        max_outstanding_bytes = 128 << 20

        def prepare(self, ranges):
            assert ranges.sizes.max() <= 101
            return Batch(*ranges)

        def post(self, ranges):
            copy_bytes(
                ranges.source + example.src.data_ptr(),
                ranges.target + example.dst.data_ptr(),
                ranges.sizes,
            )

    # Posting is synchronous in this fake provider.
    class Batch(ByteRanges):
        def state(self):
            return ReadState.SUCCEEDED

        def drained(self):
            return True

    monkeypatch.setattr(
        rdma, "fetch_descriptor", lambda *args, **kw: msgspec.json.encode(remote)
    )
    grant = Grant(remote.endpoint, remote.epoch, 1, 1, (), time.monotonic(), 30)
    receives = AsyncReceives(lambda grant, consumed: None)
    read = receives.add(CopyJob(1, grant, COPY_BLOCKS, "copy", remote), 1)
    session = make_session(
        Provider(), remote, credential=b"", transport=Provider, plan=example.plan
    )
    session.run(read, lambda: True, threading.Event())
    assert receives.poll().failed_recving == set()
    torch.testing.assert_close(example.dst, example.expected, rtol=0, atol=0)


@pytest.mark.parametrize("outcome", ["success", "before", "late", "abort", "step"])
def test_async_receives_keep_uncertain_dma_targets_and_grants(
    owner_resources, monkeypatch, outcome
):
    owner = owner_resources.owner
    cleanup = owner_resources.channel.cleanup
    channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 71, cleanup, lease_s=1.0)
    peer_key = make_peer_key(b"async")
    owner.publish([peer_key], [1])
    grant = channel.acquire_exact([peer_key])
    now = [time.monotonic()]
    assert grant is not None
    monkeypatch.setattr(async_load, "monotonic", lambda: now[0])
    receives = async_load.AsyncReceives(partial(release_grant, channel.cleanup))
    read = receives.add(
        CopyJob(0, grant, ((0, 1, 17),), "async-rid"),
        0.1 if outcome == "step" else 1.0,
    )
    assert read.deadline == pytest.approx(grant.acquired_before + 0.5)
    late_dma: Future[bytes] = Future()
    if outcome == "step":
        now[0] += 0.2
        assert not receives.poll().finished_recving
    if outcome in ("success", "late", "step"):
        assert read.begin()
    if outcome in ("success", "step"):
        read.complete(True, drained=True)
    elif outcome == "late":
        read.complete(False, drained=False, drain_query=late_dma.done)
    elif outcome == "before":
        now[0] += 1.0
    result = receives.poll({"async-rid"} if outcome == "abort" else set())
    assert result.finished_recving == {"async-rid"}
    assert result.failed_recving == (
        set() if outcome in ("success", "step") else {"async-rid"}
    )
    assert not receives.poll().finished_recving
    meta = receives.metadata(0)
    if outcome == "late":
        assert meta.quarantined == {read.read_id: (17,)}
        assert owner.refs == 1
        second = channel.acquire_exact([peer_key])
        retry = receives.add(CopyJob(0, second, ((0, 1, 18),), "async-rid"), 1.0)
        assert retry.begin()
        retry.complete(True, drained=True)
        assert receives.poll().finished_recving == {"async-rid"}
        assert read.read_id in receives.reads
        late_dma.set_result(b"late bytes")
        assert not receives.poll().finished_recving
        assert receives.metadata(0).drained == {read.read_id}
    else:
        assert not meta.quarantined
    assert not read.begin()
    wait_until(lambda: owner.refs == 0)


@pytest.mark.parametrize("timing", ["before", "after", "unleased"])
def test_deferred_decision_uses_the_original_lease_clock(
    owner_resources, clock, timing
):
    leased = timing != "unleased"
    cleanup = owner_resources.channel.cleanup
    owner = NativeOwner(
        f"vllm-peer-l1/clock/{uuid4().hex}",
        73,
        128,
        pin_window=10,
        initial_pin_window=0,
        lease_ms=20,
        clock=clock,
        credential=bytes(32),
    )
    try:
        peer_key = make_peer_key(b"pending")
        owner.publish([peer_key], [1])
        channel = NativeOwnerChannel(
            owner.endpoint, owner.epoch, 93, cleanup, lease_s=0.02 if leased else None
        )
        with pytest.raises(OwnerDeferred) as queued:
            channel.acquire_exact([peer_key], defer=True)
        if timing != "after":
            clock.advance(0.04)
        assert owner.pending() and owner.refs == 0
        assert not owner.freeze()
        owner.thaw()
        owner.absorb(num_free_blocks=100)
        grant = channel.acquire_exact(
            [peer_key],
            defer=True,
            sequence=queued.value.sequence,
            acquired_before=queued.value.acquired_before,
        )
        if timing == "before":
            assert grant is None and owner.refs == 0
        else:
            assert grant is not None
            assert grant.block_ids == (1,)
            assert grant.acquired_before == queued.value.acquired_before
            clock.advance(10)
            owner.absorb(num_free_blocks=100)
            if leased:
                wait_until(lambda: owner.refs == 0)
            else:
                assert owner.refs == 1
                channel.cancel_unsubmitted(grant.sequence)
                drain(channel.cleanup)
        owner.absorb()
        assert owner.freeze()
        owner.thaw(clear=True)
    finally:
        owner.close()


def test_members_snapshot_hello_authentication_and_tcp_subscription(tcp_members):
    cleanup = tcp_members.cleanup
    auth = tcp_members.credential
    first, a = tcp_members.create()
    second, b = tcp_members.create(rank=1, epoch=20)
    tcp_members.publish([(first, a), (second, b)])
    peer_key = make_peer_key(b"remote prefix")
    first.publish([peer_key], [1])
    local = replace(a, instance_id="reader")
    resolver = Resolver(
        PeerL1Config(instance_id="reader", seeds=(a.endpoint,), credential=auth), local
    )
    try:
        resolver.refresh()
        snapshot = resolver.snapshot()
        assert snapshot is not None
        assert snapshot.members == (a, b)
        wait_until(lambda: snapshot.instances[0].replica.query([peer_key])[0, 0])
        assert not snapshot.instances[0].replica.query([peer_key])[0, 1]
        assert (
            msgspec.json.decode(fetch_descriptor(a.endpoint, a.epoch, credential=auth))[
                "epoch"
            ]
            == a.epoch
        )
        with pytest.raises(ConnectionError, match="unauthorized"):
            fetch_descriptor(a.endpoint, 0, members=True, credential=bytes(32))
        unauthorized = NativeOwnerChannel(
            a.endpoint, a.epoch, 999, CleanupQueue(credential=bytes(32))
        )
        try:
            with pytest.raises(OwnerTransportError):
                unauthorized.acquire_exact([peer_key])
        finally:
            unauthorized.cleanup.close()
        grant = NativeOwnerChannel(
            a.endpoint, a.epoch, 7, cleanup, lease_s=1.0
        ).acquire_exact([peer_key])
        assert grant is not None
        assert grant.block_ids == (1,) and first.refs == 1
        cleanup.enqueue(
            cleanup.create(a.endpoint, a.epoch, grant.reader, grant.sequence)
        )
        wait_until(lambda: first.refs == 0)
    finally:
        resolver.close()


def test_first_tcp_acquire_succeeds_after_owner_restart(tcp_members):
    peer_key = make_peer_key(b"same-endpoint")

    def acquire(owner, member, block_id):
        owner.publish([peer_key], [block_id])
        channel = NativeOwnerChannel(
            member.endpoint, member.epoch, 9, tcp_members.cleanup, lease_s=1.0
        )
        grant = channel.acquire_exact([peer_key])
        assert grant is not None and grant.block_ids == (block_id,)

    old, member = tcp_members.create()
    acquire(old, member, 1)
    old.close()
    new, replacement = tcp_members.create(
        epoch=member.epoch + 1, endpoint=member.endpoint
    )
    acquire(new, replacement, 2)


def assert_undiscovered(member, local, credential):
    resolver = Resolver(
        PeerL1Config(
            instance_id="reader", seeds=(member.endpoint,), credential=credential
        ),
        local,
    )
    try:
        resolver.refresh()
        assert resolver.snapshot() is None
    finally:
        resolver.close()


@pytest.mark.parametrize("field", ["kv_compatibility_id", "hash_settings"])
def test_resolver_rejects_incompatible_members(tcp_members, field):
    _, member = tcp_members.create()
    local = replace(member, instance_id="reader", **{field: "incompatible"})
    assert_undiscovered(member, local, tcp_members.credential)


def test_resolver_rejects_incomplete_membership(tcp_members):
    owner, member = tcp_members.create()
    owner.set_descriptors(
        msgspec.json.encode(member),
        msgspec.json.encode(Manifest(1, "source", (member,), 2)),
    )
    assert_undiscovered(
        member, replace(member, instance_id="reader"), tcp_members.credential
    )


def test_resolver_replaces_epoch_without_releasing_the_new_owner_grant(
    tcp_members, monkeypatch
):
    cleanup = tcp_members.cleanup
    auth = tcp_members.credential
    old, member = tcp_members.create()
    now = [0.0]
    monkeypatch.setattr(registry, "monotonic", lambda: now[0])
    resolver = registry.Resolver(
        PeerL1Config(instance_id="reader", seeds=(member.endpoint,), credential=auth),
        replace(member, instance_id="reader"),
    )
    try:
        resolver.refresh()
        snapshot = resolver.snapshot()
        assert snapshot is not None and snapshot.members == (member,)
        peer_key = make_peer_key(b"restart-outstanding")
        old.publish([peer_key], [1])
        old_channel = NativeOwnerChannel(
            member.endpoint, member.epoch, 9, cleanup, lease_s=1.0
        )
        outstanding = old_channel.acquire_exact([peer_key])
        old.close()
        new, replacement = tcp_members.create(
            epoch=member.epoch + 1, endpoint=member.endpoint
        )
        new.publish([peer_key], [2])
        now[0] = 2.0
        resolver.refresh()
        snapshot = resolver.snapshot()
        assert snapshot is not None and snapshot.members == (replacement,)
        current = NativeOwnerChannel(
            replacement.endpoint, replacement.epoch, 9, cleanup, lease_s=1.0
        )
        grant = current.acquire_exact([peer_key])
        assert grant is not None
        release_grant(cleanup, outstanding)
        drain(cleanup)
        assert new.refs == 1
        current.cancel_unsubmitted(grant.sequence)
        wait_until(lambda: new.refs == 0)
    finally:
        resolver.close()


def deliver_receive_result(scheduler, step, result, metadata):
    return scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            req_ids=[],
            kv_connector_output=KVConnectorOutput(
                finished_recving=result.finished_recving,
                failed_recving=result.failed_recving,
                kv_connector_worker_meta=metadata,
            ),
        ),
    )


@pytest.mark.parametrize(
    "async_config,bounded_replay",
    [(False, False), (True, True)],
    indirect=["async_config"],
)
def test_scheduler_resumes_async_loads_for_both_five_group_layouts(
    async_scheduler, bounded_replay
):
    setup = async_scheduler()
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1024, True))
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.connector.get_loaded_kv_cache_group_ids(request) == (
        (4,) if bounded_replay else (0, 1, 2, 3, 4)
    )
    job = scheduled.kv_connector_metadata.jobs[0]
    released: list[tuple[Grant, bool]] = []
    receives = AsyncReceives(lambda grant, consumed: released.append((grant, consumed)))
    read = receives.add(job, 1.0)
    assert read.begin()
    read.complete(True, drained=True)
    results = receives.poll()
    deliver_receive_result(scheduler, scheduled, results, receives.metadata(0))
    resumed = scheduler.schedule()
    assert request.request_id in resumed.num_scheduled_tokens
    assert request.status == RequestStatus.RUNNING
    assert request.replay_start > 0 if bounded_replay else request.replay_start == 0
    assert released == [(job.grant, True)]


@pytest.mark.parametrize("finish", ["recompute", "abort", "finish"])
def test_real_scheduler_quarantines_late_dma_across_request_lifecycles(
    async_scheduler, finish
):
    setup = async_scheduler()
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1024, True))
    job = scheduled.kv_connector_metadata.jobs[0]
    targets = {target for _, _, target in job.blocks}
    released: list[tuple[Grant, bool]] = []
    receives = AsyncReceives(lambda grant, consumed: released.append((grant, consumed)))
    read = receives.add(job, 1.0)
    assert read.begin()
    late: Future[bool] = Future()
    read.complete(False, drained=False, drain_query=late.done)
    if finish != "recompute":
        scheduler.finish_requests(
            [request.request_id],
            RequestStatus.FINISHED_ABORTED
            if finish == "abort"
            else RequestStatus.FINISHED_STOPPED,
        )
    results = receives.poll()
    assert results.failed_recving == results.finished_recving == {request.request_id}
    deliver_receive_result(scheduler, scheduled, results, receives.metadata(0))
    if finish == "recompute":
        scheduler.schedule()
        recompute_block_ids = {
            block_id
            for group in scheduler.kv_cache_manager.get_blocks(
                request.request_id
            ).get_block_ids()
            for block_id in group
        }
        assert not targets.intersection(recompute_block_ids)
    else:
        assert request.request_id not in scheduler.requests
    assert all(
        scheduler.kv_cache_manager.block_pool.blocks[block_id].ref_cnt == 1
        for block_id in targets
    )
    assert not released
    late.set_result(True)
    receives.poll()
    scheduler.connector.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=receives.metadata(0))
    )
    assert all(
        scheduler.kv_cache_manager.block_pool.blocks[block_id].ref_cnt == 0
        for block_id in targets
    )
    assert released == [(job.grant, False)]


@pytest.mark.parametrize(
    ("ipc_tokens", "remote_tokens", "asynchronous"),
    [(1024, 1024, False), (256, 1024, False), (256, 1280, True)],
)
def test_source_tiering_requires_a_remote_gain(
    async_scheduler, ipc_tokens, remote_tokens, asynchronous
):
    setup = async_scheduler(
        ipc_tokens=ipc_tokens, remote_tokens=remote_tokens, prompt_tokens=remote_tokens
    )
    scheduled = setup.schedule(
        (remote_tokens, True) if asynchronous else (ipc_tokens, False)
    )
    remote = setup.remote
    ipc = setup.ipc
    job = scheduled.kv_connector_metadata.jobs[0]
    assert (job.grant.lease_s is not None) is asynchronous
    assert (remote.refs > 0) is asynchronous
    if asynchronous:
        wait_until(lambda: ipc.refs == 0)
    else:
        assert ipc.refs > 0


def test_async_read_starts_transfer_budget_after_the_step_event(
    async_scheduler, tcp_members, monkeypatch, mori_sdk
):
    setup = async_scheduler()
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1024, True))
    owner = setup.remote
    cleanup = tcp_members.cleanup
    credential = tcp_members.credential
    job = scheduled.kv_connector_metadata.jobs[0]
    assert {group for group, _, _ in job.blocks} == set(range(5))
    num_blocks = scheduler.kv_cache_config.num_blocks

    geometry = tuple(
        (TensorGeometry((0,), group * num_blocks, num_blocks, 1, ((0, 1),), 1),)
        for group in range(5)
    )
    memory = replace(
        job.memory,
        geometry=geometry,
        num_blocks=num_blocks,
        backing_bytes=5 * num_blocks,
    )
    tcp_members.publish([(owner, memory)])
    source = bytes(i % 251 for i in range(5 * num_blocks))
    target = bytearray(5 * num_blocks)
    engine = mori_sdk.IOEngine()
    wrapper = MoRIIOWrapper(engine)
    wrapper.register_local_tensor(torch.frombuffer(target, dtype=torch.uint8))
    remote = mori_sdk.MemoryDesc(torch.tensor(list(source), dtype=torch.uint8))

    channel = NativeOwnerChannel(
        memory.endpoint, memory.epoch, job.grant.reader, cleanup, lease_s=30.0
    )
    receives = async_load.AsyncReceives(partial(release_grant, channel.cleanup))
    now = [job.grant.acquired_before]
    monkeypatch.setattr(async_load, "monotonic", lambda: now[0])
    # save() hands this real admission and an incomplete step event to
    # the receive machinery. CPU time is controlled instead of running a GPU step.
    read = receives.add(replace(job, memory=memory), 1.0)
    ready, queried = threading.Event(), threading.Event()

    def query():
        queried.set()
        return ready.is_set()

    session = make_session(
        MoRISession(
            wrapper,
            engine.create_session(wrapper.local_memory_metadata, remote),
            remote,
        ),
        memory,
        credential=credential,
        transport=MoRITransport,
    )
    thread = threading.Thread(target=session.run, args=(read, query, threading.Event()))
    thread.start()
    assert queried.wait(5)
    now[0] += 2.0
    try:
        assert not receives.poll().finished_recving
    finally:
        ready.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    result = receives.poll()
    assert result.finished_recving == {request.request_id} and not result.failed_recving
    assert read.deadline == pytest.approx(job.grant.acquired_before + 3.0)
    for group, src, dst in job.blocks:
        assert target[group * num_blocks + dst] == source[group * num_blocks + src]
    scheduler.update_from_output(
        scheduled,
        ModelRunnerOutput(
            req_ids=[],
            kv_connector_output=KVConnectorOutput(
                finished_recving=result.finished_recving
            ),
        ),
    )
    assert request.request_id in scheduler.schedule().num_scheduled_tokens
    wait_until(lambda: owner.refs == 0)


def test_membership_refresh_keeps_grant_sequences_for_unchanged_owners(
    async_scheduler, tcp_members
):
    setup = async_scheduler()
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1024, True))
    owner = setup.remote
    original = scheduled.kv_connector_metadata.jobs[0]
    added, member = tcp_members.create(rank=1, epoch=20, pin_window=512, lease_ms=30000)
    tcp_members.publish([(owner, original.memory), (added, member)])
    scheduler.connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=PeerWorkerMetadata(
                0, failed_peers={original.memory.endpoint}
            )
        )
    )
    wait_remote_snapshot(
        scheduler_of(scheduler.connector), lambda view: len(view.members) == 2
    )
    newer = make_request(
        "second-outstanding",
        request.prompt_token_ids,
        4,
        sha256,
        num_hash_lookahead_tokens=2,
    )
    scheduler.add_request(newer)
    wait_until(
        lambda: scheduler.connector.get_num_new_matched_tokens(newer, 0) == (1024, True)
    )
    following = scheduler.schedule().kv_connector_metadata.jobs[0]
    assert following.grant.epoch == original.grant.epoch
    assert following.grant.sequence > original.grant.sequence
    assert owner.refs == 2 * len(set(original.grant.block_ids))


def test_failed_rdma_admission_retries_ipc_without_reusing_quarantined_blocks(
    async_scheduler, monkeypatch
):
    setup = async_scheduler(ipc_tokens=256, remote_tokens=1280, prompt_tokens=1280)
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1280, True))
    now = [time.monotonic()]
    monkeypatch.setattr(policy, "monotonic", lambda: now[0])
    first_job = scheduled.kv_connector_metadata.jobs[0]
    released: list[tuple[Grant, bool]] = []
    receives = AsyncReceives(lambda grant, consumed: released.append((grant, consumed)))
    first = receives.add(first_job, 1.0)
    assert first.begin()
    first.complete(False, drained=False)
    result = receives.poll()
    deliver_receive_result(scheduler, scheduled, result, receives.metadata(0))
    now[0] += 2.0
    retry = scheduler.schedule()
    assert retry.kv_connector_metadata.jobs
    for job in retry.kv_connector_metadata.jobs:
        assert job.grant.lease_s is None
        assert not {t for _, _, t in first_job.blocks}.intersection(
            t for _, _, t in job.blocks
        )
    assert request.request_id in retry.num_scheduled_tokens
    assert request.status == RequestStatus.RUNNING
    assert first.read_id in receives.reads and not released
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    # Admission memory is cleared on finish; late failure feedback cannot add it.
    scheduler.connector.update_connector_output(
        KVConnectorOutput(failed_recving={request.request_id})
    )
    now[0] += 2.0
    assert scheduler.connector.get_num_new_matched_tokens(request, 0) == (1280, True)
    scheduler.connector.request_finished(request, [])


def test_quarantine_budget_stops_rdma_but_preserves_ipc_and_recovers_on_drain(
    async_scheduler, monkeypatch
):
    setup = async_scheduler(
        ipc_tokens=256, remote_tokens=1280, prompt_tokens=1280, num_blocks=128
    )
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1280, True))
    now = [0.0]
    monkeypatch.setattr(policy, "monotonic", lambda: now[0])
    receives = AsyncReceives(lambda grant, consumed: None)
    read = receives.add(scheduled.kv_connector_metadata.jobs[0], 1.0)
    assert read.begin()
    late: Future[bool] = Future()
    read.complete(False, drained=False, drain_query=late.done)
    results = receives.poll()
    meta = receives.metadata(0)
    output = deliver_receive_result(scheduler, scheduled, results, meta)[0]

    assert (
        PeerL1Stats(output.scheduler_stats.kv_connector_stats).reduce()[
            "reader_rdma_quarantine_disabled"
        ]
        == 1
    )
    scheduler.connector.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=meta)
    )
    values = scheduler.connector.get_kv_connector_stats().reduce()
    assert values["reader_rdma_quarantine_disabled"] == 1
    assert all(
        job.grant.lease_s is None
        for job in scheduler.schedule().kv_connector_metadata.jobs
    )
    now[0] = 2.0
    probe = make_request(
        "budget-probe", request.prompt_token_ids, 4, sha256, num_hash_lookahead_tokens=2
    )
    assert scheduler.connector.get_num_new_matched_tokens(probe, 0) == (256, False)
    scheduler.connector.request_finished(probe, [])
    late.set_result(True)
    receives.poll()
    scheduler.connector.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=receives.metadata(0))
    )
    assert (
        scheduler.connector.get_kv_connector_stats().reduce()[
            "reader_rdma_quarantine_disabled"
        ]
        == 0
    )
    assert scheduler.connector.get_num_new_matched_tokens(probe, 0) == (1280, True)
    scheduler.connector.request_finished(probe, [])


def test_endpoint_cooldown_ignores_stale_success(async_scheduler, monkeypatch):
    setup = async_scheduler(ipc_tokens=256, remote_tokens=1280, prompt_tokens=1280)
    scheduler = setup.scheduler
    first = setup.schedule((1280, True))
    endpoint = first.kv_connector_metadata.jobs[0].grant.endpoint
    probe = make_request(
        "cooldown",
        setup.request.prompt_token_ids,
        4,
        sha256,
        num_hash_lookahead_tokens=2,
    )
    now = [2.0]
    monkeypatch.setattr(policy, "monotonic", lambda: now[0])

    def feedback(*, failed=False, success=None):
        scheduler.connector.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=PeerWorkerMetadata(
                    0,
                    failed_peers={endpoint} if failed else set(),
                    successful_peers={} if success is None else {endpoint: success},
                )
            )
        )

    feedback(success=2.0)
    for failed_at, retry_at, stale in (
        (2.0, 3.1, None),
        (3.1, 5.2, 2.0),
        (5.2, 6.3, None),
    ):
        now[0] = failed_at
        if failed_at == 5.2:
            feedback(success=failed_at)
        feedback(failed=True)
        assert scheduler.connector.get_num_new_matched_tokens(probe, 0) == (256, False)
        scheduler.connector.request_finished(probe, [])
        if stale is not None:
            now[0] = 4.2
            feedback(success=stale)
            assert scheduler.connector.get_num_new_matched_tokens(probe, 0) == (
                256,
                False,
            )
            scheduler.connector.request_finished(probe, [])
        now[0] = retry_at
        assert scheduler.connector.get_num_new_matched_tokens(probe, 0) == (1280, True)
        scheduler.connector.request_finished(probe, [])


def dp_members(peer_config, explicit, monkeypatch):
    peer_config.vllm_config.cache_config.kv_cache_layout = "BLHNC"
    cache = get_kv_cache_config_from_groups(
        peer_config.vllm_config,
        peer_config.kv_cache_config.kv_cache_groups,
        peer_config.kv_cache_config.num_blocks,
    )
    members = []
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "identity test secret")
    for rank in range(2):
        config = deepcopy(peer_config.vllm_config)
        config.parallel_config.data_parallel_size = 2
        config.parallel_config.data_parallel_rank = rank
        config.kv_transfer_config.engine_id = "engine_dp7"
        _apply_dp_identity_suffix(config, rank)
        assert config.kv_transfer_config.engine_id == f"engine_dp7_dp{rank}"
        options = (
            {}
            if not explicit
            else dict(
                instance_id="deployment_dp7",
                shared_secret_env="PEER_L1_TEST_SECRET",
                kv_compatibility_id="weights",
                control_host="127.0.0.1",
                control_port=28500,
            )
        )
        members.append(
            memory_descriptor(config, cache, PeerL1Config.from_options(options))
        )
    return members


@pytest.mark.parametrize("explicit", [False, True])
def test_dp_identity_agrees_with_rank_suffixed_engine_ids(
    peer_config, explicit, monkeypatch
):
    members = dp_members(peer_config, explicit, monkeypatch)
    assert members[0].endpoint != members[1].endpoint
    assert members[0].compatibility == members[1].compatibility
    assert members[0].hash_settings == members[1].hash_settings
    for rank in range(2):
        agreed = validated_members(members, rank=rank, derive_instance_id=not explicit)
        assert {m.instance_id for m in agreed} == {
            "deployment_dp7" if explicit else members[0].instance_id
        }
        assert [m.endpoint for m in agreed] == [m.endpoint for m in members]


@pytest.mark.parametrize(
    "explicit,field",
    [
        (False, "hash_settings"),
        (False, "compatibility"),
        (True, "instance_id"),
        (False, "kv_compatibility_id"),
        (False, "role"),
    ],
)
def test_dp_identity_rejects_mismatched_members(
    peer_config, explicit, field, monkeypatch
):
    members = dp_members(peer_config, explicit, monkeypatch)
    members[1] = replace(
        members[1], **{field: "decode" if field == "role" else "different"}
    )
    with pytest.raises(ValueError):
        validated_members(members, rank=0, derive_instance_id=not explicit)


@pytest.mark.parametrize(
    "failure,message",
    [
        (1, ".*bad_alloc.*"),
        (2, re.escape("Peer L1 native code raised an unknown exception.")),
    ],
)
def test_rpc_exceptions_are_reported_to_python(
    native_allocation_probe, failure, message
):
    lib = native_allocation_probe
    lib.fail_connection(failure)
    try:
        assert (
            lib.l1_owner_rpc(
                b"tcp://127.0.0.1:1",
                Operation.RELEASE,
                37,
                1,
                1,
                None,
                None,
                0,
                50,
                None,
            )
            == -1
        )
        error = lib.l1_owner_error().decode()
        assert re.fullmatch(message, error)
    finally:
        lib.fail_connection(0)


def test_resolver_keeps_unchanged_instance_subscribed(tcp_members):
    auth = tcp_members.credential
    first, old = tcp_members.create()
    stable, member = tcp_members.create()
    member = replace(member, instance_id="stable")
    stable.set_descriptors(
        msgspec.json.encode(member),
        msgspec.json.encode(Manifest(1, "stable", (member,), 1)),
    )
    local = replace(old, instance_id="reader")
    resolver = Resolver(
        PeerL1Config(
            instance_id="reader", seeds=(old.endpoint, member.endpoint), credential=auth
        ),
        local,
    )
    peer_key = make_peer_key(b"unchanged placement")
    stable.publish([peer_key], [1])
    try:
        resolver.refresh()
        before = resolver.snapshot()
        assert before is not None and len(before.instances) == 2
        stable_replica = before.instances[1].replica
        wait_until(lambda: stable_replica.query([peer_key]).all())
        stable.absorb()
        assert stable.absorb_stats()["owner_subscriptions"] == 1

        first.close()
        _, current = tcp_members.create(epoch=old.epoch + 1, endpoint=old.endpoint)
        resolver.invalidate(old.endpoint)

        def adopted():
            resolver.refresh()
            snapshot = resolver.snapshot()
            return snapshot is not None and snapshot.version > before.version

        wait_until(adopted)
        after = resolver.snapshot()
        assert after is not None and after.members == (current, member)
        assert after.instances[0].replica is not before.instances[0].replica
        assert after.instances[1].replica is stable_replica
        resolver.acknowledge(after.version)
        resolver.refresh()
        assert stable_replica.query([peer_key]).all()
        stable.absorb()
        assert stable.absorb_stats()["owner_subscriptions"] == 1
        with pytest.raises(RuntimeError, match="closed"):
            before.instances[0].replica.query([peer_key])
    finally:
        resolver.close()


@contextmanager
def running_index(auth, endpoint=None):
    index = (
        PlacementIndex(endpoint, auth)
        if endpoint
        else bind_control_pair(
            lambda port: PlacementIndex(f"tcp://127.0.0.1:{port}", auth)
        )
    )
    thread = threading.Thread(target=index.run)
    thread.start()
    try:
        yield index
    finally:
        index.stop()
        thread.join()
        index.close()


def test_index_reregisters_live_instances_and_versions_owner_epochs(tcp_members):
    auth = tcp_members.credential
    a, first = tcp_members.create()
    sibling, second = tcp_members.create(rank=1, epoch=20)
    tcp_members.publish([(sibling, second), (a, first)])
    b, other = tcp_members.create()
    other = replace(other, instance_id="another")
    b.set_descriptors(
        msgspec.json.encode(other),
        msgspec.json.encode(Manifest(1, "another", (other,), 1)),
    )
    keys = [make_peer_key(bytes([i])) for i in range(3)]
    for owner, key in zip((a, sibling, b), keys):
        owner.publish([key], [1])

    def hits(resolver):
        snapshot = resolver.snapshot()
        return snapshot.feed.query(keys).tolist() if snapshot and snapshot.feed else []

    with ExitStack() as readers:
        with running_index(auth) as index:
            config = PeerL1Config(index_endpoint=index.endpoint, credential=auth)
            local = IndexResolver(config, first, [second])
            remote = IndexResolver(config, other, [])
            observer = IndexResolver(
                config,
                replace(other, instance_id="observer", rank=1, hash_settings="other"),
                [],
            )
            for resolver in (local, remote, observer):
                resolver.start()
                readers.callback(resolver.close)
            expected = [[0, 0], [1, 0], [0, 1]]
            wait_until(lambda: hits(local) == expected)
            wait_until(lambda: hits(remote) == [[1, 0], [0, 1], [0, 0]])
            assert index.membership.owners == (other, first, second)
            before = index.membership

            def filtered():
                snapshot = observer.snapshot()
                return (
                    snapshot is not None
                    and snapshot.version == before.session
                    and not snapshot.members
                )

            wait_until(filtered)
            with zmq.Context.instance().socket(zmq.REQ) as sock:
                sock.linger = 0
                sock.rcvtimeo = 3000
                sock.connect(index.endpoint)
                query = msgspec.json.encode((before.session, first.endpoint))
                sock.send(auth + query)
                assert sock.recv() == b"="
                sock.send(bytes(32) + query)
                assert sock.recv() == b""
            assert index.membership == before
        wait_until(lambda: hits(local) == [[0, 0]] * 3)
        with running_index(auth, config.index_endpoint) as restarted:
            wait_until(lambda: hits(local) == expected)
            recovered = restarted.membership
            assert (
                recovered.owners == before.owners
                and recovered.session != before.session
            )
            sibling.close()
            replacement, new = tcp_members.create(
                rank=1, endpoint=second.endpoint, epoch=21
            )
            replacement.publish([keys[0]], [2])
            replacement.set_descriptors(
                msgspec.json.encode(new),
                msgspec.json.encode(Manifest(1, first.instance_id, (first, new), 2)),
            )
            wait_until(lambda: hits(remote) == [[1, 1], [0, 0], [0, 0]])
            assert restarted.membership.version > recovered.version
            assert restarted.membership.session != recovered.session
            # The DP worker still maps the old IPC incarnation.
            wait_until(lambda: hits(local) == [[0, 0], [0, 0], [0, 1]])


def test_index_outage_cancels_deferred_and_busy_waits_preserves_grant(
    peer_config, tcp_members, monkeypatch, clock
):
    monkeypatch.setattr(policy, "monotonic", clock)
    auth = tcp_members.credential
    owner, peer = tcp_members.create(rank=1, pin_window=5)
    with ExitStack() as stack:
        service = stack.enter_context(ExitStack())
        index = service.enter_context(running_index(auth))
        monkeypatch.setenv("PEER_INDEX_TEST_SECRET", "deployment secret")
        peer_config.vllm_config.kv_transfer_config.kv_connector_extra_config.update(
            index_endpoint=index.endpoint,
            control_host="127.0.0.1",
            control_port=23000,
            shared_secret_env="PEER_INDEX_TEST_SECRET",
        )
        reader, manager = stack.enter_context(bound_scheduler(peer_config))

        def bind(port):
            local = replace(peer, rank=0, endpoint=f"tcp://127.0.0.1:{port}", epoch=33)
            owner.set_descriptors(
                msgspec.json.encode(peer),
                msgspec.json.encode(Manifest(1, local.instance_id, (local, peer), 2)),
            )
            reader.handshake(PeerHandshake([local, peer], auth))

        bind_control_pair(bind)
        requests = []
        keys = []
        for n, blocks in enumerate((1, 1, 2)):
            req = make_request(
                str(n), list(range(100 * n, 100 * n + blocks * 16 + 1)), 4, sha256
            )
            requests.append(req)
            for group, size in enumerate((16, 4)):
                keys.extend(
                    make_peer_key(
                        make_block_hash_with_group_id(
                            req.block_hashes[end // 4 - 1], group
                        )
                    )
                    for end in range(size, blocks * 16 + 1, size)
                )
        owner.publish(keys, list(range(1, len(keys) + 1)))

        def ready():
            reader.build()
            return reader._replica is not None and replica_of(reader).query(keys).all()

        wait_until(ready)
        accepted, busy, deferred = requests
        assert reader.match(accepted, 0) == (16, False)
        assert reader.match(busy, 0) == (None, False)
        assert reader.match(deferred, 0) == (None, False)
        assert reader._waiting[busy.request_id].queued is None
        queued = reader._waiting[deferred.request_id].queued
        assert queued is not None and owner.refs == 5 and owner.pending()
        cleanup = cleanup_of(reader)
        create = cleanup.create
        cleanups = []

        def record(endpoint, epoch, rank, sequence, **kwargs):
            cleanups.append((endpoint, epoch, sequence, kwargs["consumed"]))
            return create(endpoint, epoch, rank, sequence, **kwargs)

        monkeypatch.setattr(cleanup, "create", record)
        cancellation = (peer.endpoint, peer.epoch, queued.sequence, False)

        service.close()
        wait_until(lambda: not replica_of(reader).query(keys).any())
        assert reader.match(busy, 0) == (0, False)
        assert not reader._waiting[deferred.request_id].generations
        assert reader.match(deferred, 0) == (0, False)
        assert cleanups == [cancellation]
        wait_until(lambda: not owner.deferred_block_ids())
        assert owner.refs == 5
        assert manager.allocate_slots(accepted, 1, num_external_computed_tokens=16)
        reader.allocated(accepted, manager.get_blocks(accepted.request_id), 16)
        (job,) = reader.build().jobs
        assert job.peer == 1 and job.grant.endpoint == peer.endpoint
        release_grant(cleanup, job.grant)
        reader.finished(accepted.request_id)
        assert not reader.build().jobs
        wait_until(lambda: owner.refs == 0)
        assert cleanups == [
            cancellation,
            (peer.endpoint, peer.epoch, job.grant.sequence, True),
        ]
