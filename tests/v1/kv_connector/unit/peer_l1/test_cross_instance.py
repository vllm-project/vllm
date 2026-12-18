# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
import time
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import replace

import msgspec
import pytest
import torch
import zmq

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.kv_connector.unit.peer_l1.utils import (
    COPY_BLOCKS,
    bind_control_pair,
    bound_scheduler,
    copy_bytes,
    copy_example,
    make_member,
    make_session,
    publish_blocks,
    scheduler_of,
    wait_remote_snapshot,
    wait_until,
)
from tests.v1.kv_connector.unit.utils import allocate_kv_caches
from vllm.distributed.kv_events import ZmqEventPublisher
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    async_load,
    rdma,
    session,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    owner as owner_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import scheduler as policy
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.async_load import (
    AsyncReceives,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import PeerL1Config
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    CopyJob,
    Grant,
    PeerHandshake,
    PeerWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.index import (
    IndexResolver,
    Membership,
    PlacementIndex,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.placement import (
    ForwardedPlacement,
    PlacementListener,
    PlacementReplica,
    PlacementSlot,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import ByteRanges
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    CandidateReplicas,
    Manifest,
    Resolver,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    Acquire,
    Granted,
    Header,
    Rejected,
    Release,
    fetch_descriptor,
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
from vllm.v1.engine.utils import _apply_dp_identity_suffix
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


def test_rdma_reads_copy_mapped_bytes_after_slow_hello(
    peer_config, tcp_members, monkeypatch
):
    example = copy_example(peer_config, layout_name="BLHNC", single_layer=False)
    owner, member = tcp_members.create()
    remote = replace(example.remote, endpoint=member.endpoint, epoch=member.epoch)
    tcp_members.publish([(owner, remote)])
    server = owner.owner.server
    receive = server._receive

    def slow_reply(*args):
        time.sleep(0.1)
        return receive(*args)

    monkeypatch.setattr(server, "_receive", slow_reply)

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

    grant = Grant(remote.endpoint, remote.epoch, 1, time.monotonic(), 15)
    receives = AsyncReceives()
    job = CopyJob(1, COPY_BLOCKS, grant, "copy", remote)
    read = receives.add(job, 1, time.monotonic())
    session = make_session(
        Provider(),
        remote,
        credential=tcp_members.credential,
        transport=Provider,
        plan=example.plan,
    )
    session.run(read, lambda: True, threading.Event())
    assert receives.poll().failed_recving == set()
    torch.testing.assert_close(example.dst, example.expected, rtol=0, atol=0)


@pytest.fixture
def listener():
    listener = PlacementListener((), (0,))
    yield listener
    listener.close()


def test_members_snapshot_hello_authentication_and_kv_events(tcp_members, listener):
    auth = tcp_members.credential
    first, a = tcp_members.create()
    second, b = tcp_members.create(rank=1, epoch=20)
    tcp_members.publish([(first, a), (second, b)])
    local = replace(a, instance_id="reader")
    resolver = Resolver(
        PeerL1Config(instance_id="reader", seeds=(a.endpoint,), credential=auth),
        local,
        listener,
    )
    try:
        resolver.refresh()
        snapshot = resolver.snapshot()
        assert snapshot is not None
        assert snapshot.members == (a, b)
        tcp_members.store(snapshot.slots[0], 7)
        other = snapshot.slots[1]
        assert 7 not in other.replica.slots[other.index]
        assert (
            msgspec.json.decode(fetch_descriptor(a.endpoint, a.epoch, credential=auth))[
                "epoch"
            ]
            == a.epoch
        )
        with pytest.raises(ConnectionError, match="unauthorized"):
            fetch_descriptor(a.endpoint, 0, members=True, credential=bytes(32))
    finally:
        resolver.close()


def assert_undiscovered(member, local, credential, listener):
    resolver = Resolver(
        PeerL1Config(
            instance_id="reader", seeds=(member.endpoint,), credential=credential
        ),
        local,
        listener,
    )
    try:
        resolver.refresh()
        assert resolver.snapshot() is None
    finally:
        resolver.close()


@pytest.mark.parametrize("field", ["kv_compatibility_id", "hash_settings"])
def test_resolver_rejects_incompatible_members(tcp_members, field, listener):
    _, member = tcp_members.create()
    local = replace(member, instance_id="reader", **{field: "incompatible"})
    assert_undiscovered(member, local, tcp_members.credential, listener)


def test_resolver_rejects_incomplete_membership(tcp_members, listener):
    owner, member = tcp_members.create()
    owner.owner.server.members = msgspec.json.encode(
        Manifest(1, "source", (member,), 2)
    )
    assert_undiscovered(
        member, replace(member, instance_id="reader"), tcp_members.credential, listener
    )


def wait_released(source):
    def released():
        source.build()
        return source.owner._refs == 0

    wait_until(released)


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
    receives = AsyncReceives()
    read = receives.add(job, 1.0, time.monotonic())
    assert read.begin()
    read.complete(True, drained=True)
    results = receives.poll()
    deliver_receive_result(scheduler, scheduled, results, receives.metadata(0))
    resumed = scheduler.schedule()
    assert request.request_id in resumed.num_scheduled_tokens
    assert request.status == RequestStatus.RUNNING
    assert request.replay_start > 0 if bounded_replay else request.replay_start == 0
    wait_released(setup.remote)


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
    receives = AsyncReceives()
    read = receives.add(job, 1.0, time.monotonic())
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
    assert setup.remote.owner._refs > 0
    late.set_result(True)
    receives.poll()
    scheduler.connector.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=receives.metadata(0))
    )
    assert all(
        scheduler.kv_cache_manager.block_pool.blocks[block_id].ref_cnt == 0
        for block_id in targets
    )
    wait_released(setup.remote)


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
    assert (job.grant is not None) is asynchronous
    assert (remote.owner._refs > 0) is asynchronous
    if asynchronous:
        wait_until(lambda: ipc.owner._refs == 0)
    else:
        assert ipc.owner._refs > 0


def test_async_read_starts_transfer_budget_after_the_step_event(
    async_scheduler, tcp_members, clock, monkeypatch, mori_sdk
):
    setup = async_scheduler()
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1024, True))
    owner = setup.remote
    credential = tcp_members.credential
    job = scheduled.kv_connector_metadata.jobs[0]
    assert {group for group, _, _ in job.blocks} == set(range(5))
    num_blocks = scheduler.kv_cache_config.num_blocks

    geometry = tuple((((group * num_blocks, 1, 1),),) for group in range(5))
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

    receives = AsyncReceives()
    monkeypatch.setattr(async_load, "monotonic", clock)
    monkeypatch.setattr(rdma, "monotonic", clock)
    read = receives.add(replace(job, memory=memory), 1.0, clock())
    assert read.lease_cutoff == pytest.approx(job.grant.remaining_s)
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
    clock.advance(2.0)
    try:
        assert not receives.poll().finished_recving
    finally:
        ready.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    result = receives.poll()
    assert result.finished_recving == {request.request_id} and not result.failed_recving
    assert read.deadline == pytest.approx(3.0)
    for group, src, dst in job.blocks:
        assert target[group * num_blocks + dst] == source[group * num_blocks + src]
    scheduler.update_from_output(
        scheduled,
        ModelRunnerOutput(
            req_ids=[],
            kv_connector_output=KVConnectorOutput(
                finished_recving=result.finished_recving,
                kv_connector_worker_meta=receives.metadata(0),
            ),
        ),
    )
    assert request.request_id in scheduler.schedule().num_scheduled_tokens
    wait_released(owner)


def test_membership_refresh_keeps_grant_sequences_for_unchanged_owners(
    async_scheduler, tcp_members
):
    setup = async_scheduler()
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1024, True))
    owner = setup.remote
    original = scheduled.kv_connector_metadata.jobs[0]
    added, member = tcp_members.create(rank=1, epoch=20)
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
    wait_until(lambda: not scheduler_of(scheduler.connector)._rdma_blocked(0))
    assert setup.match(newer) == (1024, True)
    following = scheduler.schedule().kv_connector_metadata.jobs[0]
    assert following.grant.epoch == original.grant.epoch
    assert following.grant.sequence > original.grant.sequence
    assert owner.owner._refs == 2 * len({src for _, src, _ in original.blocks})


def test_replacement_owner_is_adopted_while_an_ipc_grant_is_held(
    async_scheduler, tcp_members
):
    setup = async_scheduler(ipc_tokens=256, remote_tokens=1280, prompt_tokens=1280)
    reader = scheduler_of(setup.scheduler.connector)
    assert setup.match(setup.request) == (1280, True)
    short = make_request(
        "short", list(range(259)), 4, sha256, num_hash_lookahead_tokens=2
    )
    assert setup.match(short) == (256, False)
    old = reader._members[-1]
    setup.remote.owner.server.close()
    setup.remote.owner.server = None
    _, replacement = tcp_members.create(endpoint=old.endpoint, epoch=old.epoch + 1)
    reader._resolver.invalidate(old.endpoint)
    wait_remote_snapshot(reader, lambda view: view.members == (replacement,))
    reader.build()
    assert reader.match(short, 0) == (256, False)
    assert reader.match(setup.request, 0) == (None, False)
    assert setup.match(setup.request) == (256, False)


def test_failed_rdma_receive_recomputes_and_keeps_targets_out_of_other_reads(
    async_scheduler, monkeypatch
):
    remote_tokens = 2560
    setup = async_scheduler(
        ipc_tokens=256, remote_tokens=remote_tokens, prompt_tokens=1280
    )
    scheduler = setup.scheduler
    request = setup.request
    scheduled = setup.schedule((1280, True))
    now = [time.monotonic()]
    monkeypatch.setattr(policy, "monotonic", lambda: now[0])
    first_job = scheduled.kv_connector_metadata.jobs[0]
    receives = AsyncReceives()
    first = receives.add(first_job, 1.0, time.monotonic())
    assert first.begin()
    first.complete(False, drained=False)
    result = receives.poll()
    deliver_receive_result(scheduler, scheduled, result, receives.metadata(0))
    now[0] += 2.0
    retry = scheduler.schedule()
    assert not retry.kv_connector_metadata.jobs
    assert retry.num_scheduled_tokens[request.request_id] == request.num_prompt_tokens
    assert request.status == RequestStatus.RUNNING
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

    # The longer prefix still needs a peer read after the first prompt was cached.
    other = make_request(
        "other", list(range(remote_tokens + 3)), 4, sha256, num_hash_lookahead_tokens=2
    )
    scheduler.add_request(other)

    def scheduled_jobs():
        setup.remote.build()
        setup.ipc.build()
        jobs.extend(scheduler.schedule().kv_connector_metadata.jobs)
        return jobs

    jobs = []
    wait_until(scheduled_jobs)
    (job,) = jobs
    assert job.request_id == other.request_id
    targets = {target for _, _, target in first_job.blocks}
    assert targets.isdisjoint(target for _, _, target in job.blocks)
    pool = scheduler.kv_cache_manager.block_pool
    assert all(pool.blocks[target].ref_cnt == 1 for target in targets)
    assert first.read_id in receives.reads and setup.remote.owner._refs > 0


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
    receives = AsyncReceives()
    read = receives.add(scheduled.kv_connector_metadata.jobs[0], 1.0, time.monotonic())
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
        job.grant is None for job in scheduler.schedule().kv_connector_metadata.jobs
    )
    now[0] = 2.0
    probe = make_request(
        "budget-probe", request.prompt_token_ids, 4, sha256, num_hash_lookahead_tokens=2
    )
    assert setup.match(probe) == (256, False)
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
    assert setup.match(probe) == (1280, True)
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
        assert setup.match(probe) == (256, False)
        scheduler.connector.request_finished(probe, [])
        if stale is not None:
            now[0] = 4.2
            feedback(success=stale)
            assert setup.match(probe) == (
                256,
                False,
            )
            scheduler.connector.request_finished(probe, [])
        now[0] = retry_at
        assert setup.match(probe) == (1280, True)
        scheduler.connector.request_finished(probe, [])


def dp_members(peer_config, explicit, monkeypatch):
    peer_config.vllm_config.cache_config.kv_cache_layout = "BLHNC"
    cache, views = allocate_kv_caches(
        peer_config.vllm_config,
        peer_config.kv_cache_config.kv_cache_groups,
        peer_config.kv_cache_config.num_blocks,
        device="cpu",
    )
    members = []
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "identity test secret")
    for rank in range(2):
        config = deepcopy(peer_config.vllm_config)
        config.parallel_config.data_parallel_size = 2
        config.parallel_config.data_parallel_rank = rank
        config.parallel_config.data_parallel_index = rank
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
                control_host="192.0.2.10",
                control_port=28500,
            )
        )
        members.append(
            memory_descriptor(config, cache, views, PeerL1Config.from_options(options))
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
        host = "192.0.2.10" if explicit else "127.0.0.1"
        assert members[rank].kv_events_endpoint == f"tcp://{host}:{5557 + rank}"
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


def test_resolver_keeps_unchanged_members_placement(tcp_members, listener):
    auth = tcp_members.credential
    first, old = tcp_members.create()
    stable, member = tcp_members.create()
    member = replace(member, instance_id="stable")
    stable.owner.server.descriptor = msgspec.json.encode(member)
    stable.owner.server.members = msgspec.json.encode(
        Manifest(1, "stable", (member,), 1)
    )
    sibling, kept = tcp_members.create(rank=1)
    tcp_members.publish([(first, old), (sibling, kept)])
    local = replace(old, instance_id="reader")
    resolver = Resolver(
        PeerL1Config(
            instance_id="reader", seeds=(old.endpoint, member.endpoint), credential=auth
        ),
        local,
        listener,
    )
    try:
        resolver.refresh()
        before = resolver.snapshot()
        assert before is not None and before.members == (old, kept, member)
        for slot in before.slots:
            tcp_members.store(slot, 7)

        first.owner.server.close()
        first.owner.server = None
        new, current = tcp_members.create(epoch=old.epoch + 1, endpoint=old.endpoint)
        current = replace(current, kv_events_endpoint=old.kv_events_endpoint)
        tcp_members.publish([(new, current), (sibling, kept)])
        resolver.invalidate(old.endpoint)
        resolver.refresh()
        after = resolver.snapshot()
        assert after is not None and after.members == (current, kept, member)
        assert after.slots[1:] == before.slots[1:]
        for slot in after.slots[1:]:
            assert 7 in slot.replica.slots[slot.index]
        retired = before.slots[0]
        assert 7 not in retired.replica.slots[retired.index]
        replacement = after.slots[0]
        tcp_members.store(replacement, 8)
        assert 7 not in replacement.replica.slots[replacement.index]
        columns = CandidateReplicas(PlacementReplica(0), after.slots)
        assert columns.first_misses([8, 7], [0, 16], [1, 0, 2]) == [0, 16, 0]
    finally:
        resolver.close()


def test_remote_reader_identity_and_idle_lease_expiry(tcp_members, clock, monkeypatch):
    peer, member = tcp_members.create()
    monkeypatch.setattr(owner_module, "monotonic", clock)
    monkeypatch.setattr(session, "monotonic", clock)
    pool = peer.owner.pool
    blocks, keys = publish_blocks(peer, pool, 1)
    pool.free_blocks(blocks)
    woke = threading.Event()
    peer.owner.server.wakeup = woke.set
    with zmq.Context.instance().socket(zmq.DEALER) as dealer:
        dealer.connect(member.endpoint)
        dealer.send_multipart(
            [
                msgspec.msgpack.encode(Header(bytes(32), ("a", 0, 7), member.epoch, 1)),
                b"invalid",
            ]
        )
        assert dealer.poll(2000)
        assert (
            msgspec.msgpack.decode(dealer.recv(), type=Rejected).reason == "credential"
        )
        for reader in (("a", 0, 7), ("a", 0, 8), ("b", 0, 8), ("b", 1, 8)):
            header = Header(tcp_members.credential, reader, member.epoch, 1)
            dealer.send_multipart(
                [
                    msgspec.msgpack.encode(header),
                    msgspec.msgpack.encode(Acquire(keys, leased=True)),
                ]
            )
            assert woke.wait(2)
            peer.build()
            woke.clear()
            assert dealer.poll(2000)
            reply = msgspec.msgpack.decode(dealer.recv(), type=Granted)
            assert reply.block_ids == (blocks[0].block_id,)
        assert blocks[0].ref_cnt == 4
        clock.advance(29)
        assert not peer.pending()
        clock.advance(1)
        assert woke.wait(2) and peer.pending()
        peer.build()
        assert blocks[0].ref_cnt == 0 and not peer.pending()


def test_tcp_cleanup_cannot_release_a_replacement_owners_grant(tcp_members):
    peer, member = tcp_members.create()
    reader = ("reader", 0, 7)
    with zmq.Context.instance().socket(zmq.DEALER) as dealer:
        dealer.connect(member.endpoint)

        def acquire(source, epoch):
            pool = source.owner.pool
            blocks, keys = publish_blocks(source, pool, 1)
            pool.free_blocks(blocks)
            header = Header(tcp_members.credential, reader, epoch, 1)
            dealer.send_multipart(
                [
                    msgspec.msgpack.encode(header),
                    msgspec.msgpack.encode(Acquire(keys, leased=True)),
                ]
            )
            wait_until(source.pending)
            source.build()
            assert dealer.poll(2000)
            assert msgspec.msgpack.decode(dealer.recv(), type=Granted).block_ids == (
                blocks[0].block_id,
            )
            return header, blocks[0]

        old, _ = acquire(peer, member.epoch)
        peer.owner.server.close()
        peer.owner.server = None
        replacement, current = tcp_members.create(
            endpoint=member.endpoint, epoch=member.epoch + 1
        )
        _, block = acquire(replacement, current.epoch)
        dealer.send_multipart(
            [msgspec.msgpack.encode(old), msgspec.msgpack.encode(Release())]
        )
        assert dealer.poll(2000)
        assert msgspec.msgpack.decode(dealer.recv(), type=Rejected).reason == "epoch"
        replacement.build()
        assert block.ref_cnt == 1


def test_same_dp_handshake_uses_ipc_only_on_the_same_host(peer_config, tcp_members):
    source, remote = tcp_members.create(rank=1)
    remote = replace(remote, ipc_endpoint=f"ipc://{source.owner.server._path}")
    local = make_member(epoch=7, host=remote.host)
    for member, expected, leased in (
        (remote, remote.ipc_endpoint, False),
        (replace(remote, host="other"), remote.endpoint, True),
    ):
        with bound_scheduler(peer_config) as (peer, _):
            peer.handshake(PeerHandshake([local, member], tcp_members.credential))
            (channel,) = peer._channels
            assert channel.endpoint == expected
            assert (channel.lease_s is not None) == leased


@pytest.mark.parametrize("cutoff", [False, True], ids=["cooldown", "half-lease-margin"])
def test_rdma_grant_rechecked_before_use(async_scheduler, clock, monkeypatch, cutoff):
    monkeypatch.setattr(policy, "monotonic", clock)
    setup = async_scheduler(lease_s=14)
    peer = scheduler_of(setup.scheduler.connector)
    assert peer.match(setup.request, 0) == (None, False)
    wait_until(setup.remote.pending)
    setup.remote.build()
    assert setup.match(setup.request) == (1024, True)
    if cutoff:
        clock.advance(1.9)
        assert peer.match(setup.request, 0) == (1024, True)
        clock.advance(0.1)
    else:
        endpoint = peer._members[0].endpoint
        peer.update(
            KVConnectorOutput(
                kv_connector_worker_meta=PeerWorkerMetadata(0, failed_peers={endpoint})
            )
        )
    assert setup.match(setup.request) == (0, False)
    wait_released(setup.remote)


def test_idle_reader_wakes_each_pass_until_quarantine_drains(
    local_scheduler, clock, monkeypatch
):
    monkeypatch.setattr(session, "monotonic", clock)
    monkeypatch.setattr(policy, "monotonic", clock)
    peer = local_scheduler.scheduler
    woke = threading.Event()
    peer.set_engine_wakeup(woke.set)
    peer.update(
        KVConnectorOutput(
            kv_connector_worker_meta=PeerWorkerMetadata(0, quarantined={"read": (1,)})
        )
    )
    for _ in range(2):
        assert not peer.pending()
        clock.advance(0.1)
        assert woke.wait(2) and peer.pending()
        peer.build()
        woke.clear()
    peer.update(
        KVConnectorOutput(
            kv_connector_worker_meta=PeerWorkerMetadata(0, drained={"read"})
        )
    )
    clock.advance(1)
    assert not peer.pending()
    assert local_scheduler.manager.block_pool.blocks[1].ref_cnt == 0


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


def test_index_bounds_remote_members(tcp_members):
    _, member = tcp_members.create()
    owners = tuple(
        replace(member, endpoint=f"tcp://127.0.0.1:{20000 + i}", instance_id=str(i))
        for i in range(257)
    )
    local = replace(member, instance_id="reader")
    feed = ForwardedPlacement(member.kv_events_endpoint, (0,))
    try:
        resolver = IndexResolver(PeerL1Config(), local, [], feed, ())
        resolver._adopt(Membership(1, 1, owners))
        assert resolver.snapshot().members == owners[:256]
    finally:
        feed.close()


def test_index_reregisters_live_instances_after_restart(tcp_members):
    auth = tcp_members.credential
    a, first = tcp_members.create()
    sibling, second = tcp_members.create(rank=1, epoch=20)
    tcp_members.publish([(a, first), (sibling, second)])
    b, other = tcp_members.create()
    other = replace(other, instance_id="another")
    b.owner.server.descriptor = msgspec.json.encode(other)
    b.owner.server.members = msgspec.json.encode(Manifest(1, "another", (other,), 1))
    with ExitStack() as readers:
        with running_index(auth) as index:
            config = PeerL1Config(index_endpoint=index.endpoint, credential=auth)

            def reader(local, peers):
                table = PlacementReplica(len(peers))
                feed = ForwardedPlacement(index.feed, (0,))
                readers.callback(feed.close)
                slots = tuple(
                    PlacementSlot(m.kv_events_endpoint, table, i)
                    for i, m in enumerate(peers)
                )
                resolver = IndexResolver(config, local, peers, feed, slots)
                resolver.start()
                readers.callback(resolver.close)
                return resolver, slots

            local, (ipc,) = reader(first, [second])
            remote, _ = reader(other, [])
            reader_b, (rank_zero,) = reader(second, [first])
            observer, _ = reader(
                replace(other, rank=1, instance_id="observer", hash_settings="other"),
                [],
            )

            def snapshot(resolver, members):
                view = resolver.snapshot()
                return view if view and view.members == members else None

            wait_until(lambda: snapshot(remote, (first, second)))
            wait_until(lambda: snapshot(local, (other,)))
            wait_until(lambda: snapshot(observer, ()))
            before = index.membership
            assert before.owners == (other, first, second)
            with zmq.Context.instance().socket(zmq.REQ) as sock:
                sock.linger = 0
                sock.rcvtimeo = 3000
                sock.connect(index.endpoint)
                query = msgspec.json.encode(
                    (before.session, before.version, first.endpoint)
                )
                sock.send(auth + query)
                assert sock.recv() == b"="
                sock.send(bytes(32) + query)
                assert sock.recv() == b""

            # This rank reads from rank zero of each instance.
            wait_until(lambda: snapshot(reader_b, (other,)))
            (foreign_zero,) = snapshot(reader_b, (other,)).slots
            tcp_members.store(rank_zero, 7)
            tcp_members.store(foreign_zero, 9)
            assert 9 not in rank_zero.replica.slots[rank_zero.index]
            assert 7 not in foreign_zero.replica.slots[foreign_zero.index]

            original = snapshot(remote, (first, second))
            left, right = original.slots
            tcp_members.store(left, 11)
            tcp_members.store(right, 22)
            tcp_members.store(ipc, 22)
            assert 22 not in left.replica.slots[left.index]
            assert 11 not in right.replica.slots[right.index]

            endpoint = second.kv_events_endpoint
            tcp_members.publishers.pop(endpoint).shutdown()
            wait_until(lambda: 22 not in right.replica.slots[right.index])
            assert 11 in left.replica.slots[left.index]
            port = endpoint.rsplit(":", 1)[1]
            tcp_members.publishers[endpoint] = ZmqEventPublisher(
                0, endpoint=f"tcp://*:{port}"
            )
            tcp_members.store(right, 23)
            tcp_members.store(ipc, 23)
        wait_until(lambda: 23 not in ipc.replica.slots[ipc.index])
        with running_index(auth, config.index_endpoint) as restarted:
            wait_until(lambda: restarted.membership.owners == before.owners)
            assert restarted.membership.session != before.session
            wait_until(
                lambda: (
                    (view := snapshot(remote, (first, second)))
                    and view.version > original.version
                )
            )
            left, right = snapshot(remote, (first, second)).slots
            tcp_members.store(left, 33)
            tcp_members.store(right, 44)
            tcp_members.store(ipc, 44)
