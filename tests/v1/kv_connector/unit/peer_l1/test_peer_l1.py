# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer L1 matching, publication, and native owner protocols."""

import ctypes
import datetime
import os
import select
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from uuid import uuid4

import msgspec
import numpy as np
import pytest
import regex as re
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from prometheus_client import REGISTRY
from torch.utils.cpp_extension import get_cxx_compiler

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.peer_l1.utils import (
    bound_scheduler,
    cached_prefix_keys,
    cleanup_of,
    drain,
    make_member,
    make_session,
    owner_of,
    publish_blocks,
    replica_of,
    scheduler_of,
    wait_published,
    wait_remote_snapshot,
    wait_until,
)
from vllm import SamplingParams
from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorProm
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorHandshakeMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    async_load,
    native,
    rdma,
    registry,
    worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import scheduler as policy
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.async_load import (
    AsyncReceives,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import PeerL1Config
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.connector import (
    PeerL1Connector,
    supported_groups,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    CopyJob,
    PeerHandshake,
    PeerMemory,
    PeerMetadata,
    PeerWorkerMetadata,
    TensorGeometry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.lookup import (
    ExternalKVCacheLookup,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    RETIRE_UNPUBLISH_ONLY,
    RETIRE_WITHHOLD,
    CleanupQueue,
    NativeOwner,
    Operation,
    PlacementReplica,
    fetch_descriptor,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import (
    ByteRanges,
    RangePlan,
    Run,
    cache_geometry,
    expand_geometry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    Manifest,
    Resolver,
    compatible,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    Grant,
    NativeOwnerChannel,
    OwnerBusy,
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
    PeerWorker,
    StepEvents,
    exchange_handshake,
    memory_descriptor,
    validated_members,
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
from vllm.v1.engine.utils import _apply_dp_identity_suffix
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

REQUEST_MAGIC = 0x4C314F574E455233
SUBSCRIPTION_MAGIC = 0x4C31535542534337
pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "role,enabled",
    [("full", None), ("decode", False), ("full", True), ("decode", True)],
)
def test_peer_replay_opt_in_is_accepted_for_readers_and_decode_owners(role, enabled):
    options = {"role": role}
    if enabled is not None:
        options["rebuild_sliding_window"] = enabled
    config = KVTransferConfig(
        kv_connector="PeerL1Connector",
        kv_role="kv_both",
        kv_connector_extra_config=options,
    )
    assert PeerL1Config.from_options(options).role == role
    assert PeerL1Connector.requests_sliding_window_replay(config) is (enabled is True)


@pytest.mark.parametrize(
    "options,message",
    [
        (
            {"rebuild_sliding_window": "false"},
            "rebuild_sliding_window must be a JSON boolean",
        ),
        (
            {"rebuild_sliding_window": 1},
            "rebuild_sliding_window must be a JSON boolean",
        ),
        ({"role": "unknown"}, "role must be full or decode"),
        (
            {"role": "decode", "protected_cap_blocks": -1},
            "protected_cap_blocks must be nonnegative",
        ),
        ({"unexpected": 1}, "does not support the following options: unexpected"),
        (
            {"shared_secret": "plain-text-secret"},
            "does not support the following options: shared_secret",
        ),
        ({"read_timeout_s": 0}, "read_timeout_s must be finite and positive"),
        (
            {"read_timeout_s": float("inf")},
            "read_timeout_s must be finite and positive",
        ),
        ({"rdma_transport": "missing"}, "rdma_transport='missing' is unknown"),
        (
            {
                "instance_id": "instance",
                "kv_compatibility_id": "geometry",
                "control_host": "127.0.0.1",
                "control_port": 28500,
            },
            "control_host requires shared_secret_env",
        ),
    ],
)
def test_peer_options_reject_invalid_settings(options, message):
    with pytest.raises(ValueError, match=message):
        PeerL1Config.from_options(options)
    if "rebuild_sliding_window" in options:
        config = KVTransferConfig(
            kv_connector="PeerL1Connector",
            kv_role="kv_both",
            kv_connector_extra_config=options,
        )
        with pytest.raises(ValueError, match=message):
            PeerL1Connector.requests_sliding_window_replay(config)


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


def test_native_build_loads_changed_sources_with_older_mtimes(tmp_path, monkeypatch):
    module = tmp_path / "native.py"
    shutil.copyfile(native.__file__, module)
    sources = tmp_path / "native"
    sources.mkdir()
    exports = set(
        re.findall(
            r"\b(l1_\w+)\(",
            (Path(native.__file__).with_suffix("") / "c_api.cpp").read_text(),
        )
    )
    stubs = "\n".join(
        f'extern "C" long long {name}() {{ return 0; }}' for name in sorted(exports)
    )
    source = sources / "c_api.cpp"
    header = sources / "version.h"
    source.write_text(
        '#include "version.h"\n'
        'extern "C" int peer_l1_test_value() { return VALUE; }\n' + stubs
    )
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm_cache"))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "torch_cache"))
    for value in (1, 2, 3):
        header.write_text(f"#define VALUE {min(value, 2)}\n")
        if value == 3:
            source.write_text(source.read_text().replace("return VALUE;", "return 3;"))
        if value > 1:
            for path in (source, header):
                os.utime(path, (1, 1))
        output = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import runpy, sys; "
                    "lib = runpy.run_path(sys.argv[1])['library'](); "
                    "print(lib.peer_l1_test_value())"
                ),
                str(module),
            ],
            text=True,
            timeout=120,
        )
        assert int(output.strip().splitlines()[-1]) == value


@dataclass
class OwnerSession:
    owner: NativeOwner
    channel: NativeOwnerChannel


@pytest.fixture
def owner_resources(clock, request):
    num_blocks, pin_window, cap = getattr(request, "param", (128, 10, 64))
    with ExitStack() as stack:
        owner = NativeOwner(
            f"vllm-peer-l1/test/{uuid4().hex}",
            17,
            num_blocks,
            pin_window=pin_window,
            pin_cap=cap,
            log_capacity=16,
            clock=clock,
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue()
        stack.callback(cleanup.close)
        channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 1, cleanup)
        yield OwnerSession(owner, channel)


def test_multiple_block_hashes_share_one_pin(owner_resources):
    owner, channel = owner_resources.owner, owner_resources.channel
    a, b = [make_peer_key(b"x" * 32 + group.to_bytes(4, "little")) for group in (0, 1)]
    assert a != b
    owner.publish([a, b, a], [1, 1, 2])
    grant = channel.acquire_exact([a, b])
    assert grant.block_ids == (1, 1)
    assert owner.refs == 1
    assert owner.absorb() == ([1], [], [], [])
    channel.cancel_unsubmitted(grant.sequence)
    drain(channel.cleanup)
    assert owner.absorb() == ([], [1], [], [])
    assert not owner.retire(1, RETIRE_UNPUBLISH_ONLY)
    assert channel.acquire_exact([a]) is None
    assert channel.acquire_exact([b]) is None


def test_pin_window_absorb_release_and_wakeup(owner_resources):
    owner, channel = owner_resources.owner, owner_resources.channel
    cleanup = channel.cleanup
    peer_keys = [make_peer_key(bytes([i])) for i in range(11)]
    owner.publish(peer_keys, list(range(1, 12)))
    grant = channel.acquire_exact(peer_keys[:10])
    assert select.select([owner.wake_fd], [], [], 1)[0]
    with pytest.raises(OwnerBusy) as busy:
        channel.acquire_exact(peer_keys[10:])
    assert busy.value.generation >= 0
    assert busy.value.pin_window == 10
    for block_id in grant.block_ids:
        assert owner.retire(block_id, RETIRE_WITHHOLD)
    assert owner.admission_reserve() == 0
    assert owner.absorb() == ([], [], [], [])
    # A stable pin does not force endless empty engine steps.
    assert not owner.pending()
    release_grant(cleanup, grant)
    wait_until(owner.pending)
    touch, free, returned, served = owner.absorb()
    assert touch == free == served == []
    assert set(returned) == set(grant.block_ids)
    assert owner.refs == 0
    assert owner.admission_reserve() == 10


@pytest.mark.parametrize("count", [8, 320])
@pytest.mark.parametrize("owner_resources", [(321, 320, 320)], indirect=True)
def test_absorb_preserves_order_within_each_action(owner_resources, count):
    owner, channel = owner_resources.owner, owner_resources.channel
    peer_keys = [make_peer_key(str(i).encode()) for i in range(count)]
    owner.publish(peer_keys, list(range(1, count + 1)))
    batches = [channel.acquire_exact(peer_keys[i::4]) for i in (0, 1)]
    owner.absorb()
    served, free = batches
    withheld = channel.acquire_exact(peer_keys[2::4])
    assert owner.retire_popped(list(withheld.block_ids)) == set(withheld.block_ids)
    release_grant(channel.cleanup, served)
    channel.cancel_unsubmitted(free.sequence)
    channel.cancel_unsubmitted(withheld.sequence)
    drain(channel.cleanup)
    touch = channel.acquire_exact(peer_keys[3::4])
    assert owner.absorb() == (
        list(touch.block_ids),
        list(free.block_ids),
        list(withheld.block_ids),
        list(served.block_ids),
    )
    channel.cancel_unsubmitted(touch.sequence)


@pytest.mark.parametrize("action", ["acquire", "release", "cancel-queued"])
@pytest.mark.parametrize("before_absorb", [False, True])
def test_absorb_preserves_acquires_and_releases(owner_resources, action, before_absorb):
    owner, channel = owner_resources.owner, owner_resources.channel
    peer_key = make_peer_key(b"handoff")
    owner.publish([peer_key], [1])
    if action == "cancel-queued":
        owner.absorb(num_free_blocks=0)
        with pytest.raises(OwnerDeferred) as queued:
            channel.acquire_exact([peer_key], defer=True)
        sequence = queued.value.sequence
    elif action == "release":
        sequence = channel.acquire_exact([peer_key]).sequence

    def rpc():
        if action == "acquire":
            return channel.acquire_exact([peer_key])
        channel.cancel_unsubmitted(sequence)
        drain(channel.cleanup)

    if before_absorb:
        grant = rpc()
    first = owner.absorb(num_free_blocks=100)
    if not before_absorb:
        grant = rpc()
    second = owner.absorb()
    touched, freed, withheld, served = [a + b for a, b in zip(first, second)]
    assert not withheld and not served
    if action == "acquire":
        assert touched == [1] and not freed
        channel.cancel_unsubmitted(grant.sequence)
        drain(channel.cleanup)
        assert owner.absorb() == ([], [1], [], [])
    else:
        assert touched == freed
    assert not owner.refs


def test_replica_snapshot_deltas_and_authoritative_full_key(owner_resources):
    owner, channel = owner_resources.owner, owner_resources.channel
    peer_key = make_peer_key(b"replica")
    owner.publish([peer_key], [1])
    replica = PlacementReplica([(owner.endpoint, owner.epoch, 128)])
    try:
        wait_until(lambda: replica.query([peer_key])[0, 0] == 1)
        collision = peer_key[:8] + bytes(x ^ 0xFF for x in peer_key[8:])
        assert replica.query([collision])[0, 0]
        assert channel.acquire_exact([collision]) is None
        owner.retire(1, RETIRE_UNPUBLISH_ONLY)
        wait_until(lambda: replica.query([peer_key])[0, 0] == 0)
        owner.publish([peer_key], [2])
        wait_until(lambda: replica.query([peer_key])[0, 0] == 1)
        grant = channel.acquire_exact([peer_key])
        assert grant.block_ids == (2,)
        channel.cancel_unsubmitted(grant.sequence)
    finally:
        replica.close()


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


COPY_BLOCKS = ((0, 1, 3), (0, 2, 4), (0, 5, 7))


@dataclass
class CopyExample:
    remote: PeerMemory
    plan: RangePlan
    src: torch.Tensor
    dst: torch.Tensor
    expected: torch.Tensor


def copy_example(peer_config, *, layout_name, single_layer):
    layout = KVCacheLayout[layout_name]
    config = deepcopy(peer_config.vllm_config)
    config.cache_config.kv_cache_layout = layout_name
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=8, dtype=torch.uint8)
    large = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=16, dtype=torch.uint8
    )
    groups = [new_kv_cache_group(["a"] if single_layer else ["a", "b", "c"], spec)]
    if layout.is_block_compact and not single_layer:
        # The planner groups a and c into one tensor, with b stored after it.
        groups[0].kv_cache_specs["b"] = large
    group = groups[0]

    def allocate(num_blocks, tag):
        cache = get_kv_cache_config_from_groups(config, groups, num_blocks)
        cache.kv_cache_layout = layout_name
        size = cache.kv_cache_tensors[0].size
        backing = ((torch.arange(size) % 251 + tag) % 251).to(torch.uint8)
        return cache, backing

    def layers(cache, backing):
        return [
            view
            for tensor in cache.kv_cache_tensors
            for view in create_kv_cache_views(
                backing.view(torch.int8),
                group.kv_cache_specs[tensor.layers[0]],
                cache.num_blocks,
                layout,
                tensor,
            )
        ]

    source, src_backing = allocate(7, 11)
    target, dst_backing = allocate(10, 47)
    expected = dst_backing.clone()
    for src, dst in zip(layers(source, src_backing), layers(target, expected)):
        for _, src_block_id, dst_block_id in COPY_BLOCKS:
            dst[dst_block_id].copy_(src[src_block_id])

    domain = PeerL1Config(
        instance_id="test", kv_compatibility_id="weights", host="127.0.0.1", port=29000
    )

    def set_descriptors(cache, rank):
        config.parallel_config.data_parallel_rank = rank
        return replace(
            worker.memory_descriptor(config, cache, domain),
            rdma=b"test memory",
            rdma_transport="test",
        )

    remote, local = set_descriptors(source, 1), set_descriptors(target, 0)
    assert worker.validated_members([local, remote], rank=0, derive_instance_id=False)
    remote = msgspec.json.decode(msgspec.json.encode(remote), type=PeerMemory)
    assert compatible(local, remote)

    return CopyExample(
        remote, RangePlan.pair(remote, local), src_backing, dst_backing, expected
    )


def copy_bytes(src, dst, sizes):
    for origin, target, size in zip(
        src.tolist(), dst.tolist(), sizes.tolist(), strict=True
    ):
        ctypes.memmove(target, origin, size)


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


@pytest.mark.parametrize("block_first", [True, False])
def test_group_byte_regions_exclude_overlaid_group_padding(block_first):
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    page = spec.page_size_bytes
    layer_stride, block_stride = (page, page * 3) if block_first else (page * 8, page)
    tensors = [
        KVCacheTensor(page * 24, ["a", "b"], layer_stride, block_stride),
        KVCacheTensor(page * 24, ["c"], layer_stride, block_stride),
    ]
    cache = KVCacheConfig(
        8,
        tensors,
        [new_kv_cache_group(["a", "b"], spec), new_kv_cache_group(["c"], spec)],
    )
    layout = KVCacheLayout.BLHNC if block_first else KVCacheLayout.LBNHC
    geometry = cache_geometry(cache)
    assert expand_geometry(geometry, layout, 8, page * 24) == (
        (Run(0, 0, 0, block_stride, page), Run(1, 0, layer_stride, block_stride, page)),
        (Run(0, 0, 0, block_stride, page),),
    )
    with pytest.raises(ValueError, match="backing allocation"):
        expand_geometry(geometry, layout, 8, page)
    with pytest.raises(ValueError, match="layer ordinals must be dense and unique"):
        expand_geometry(((geometry[0][0], geometry[0][0]),), layout, 8, page * 24)


@pytest.mark.parametrize("queued", [False, True])
def test_owner_restart_clears_old_replica_epoch_and_rejects_old_grants(
    owner_resources, queued
):
    owner, channel = owner_resources.owner, owner_resources.channel
    cleanup = channel.cleanup
    peer_key = make_peer_key(b"incarnation")
    owner.publish([peer_key], [1])
    replica = PlacementReplica([(owner.endpoint, owner.epoch, 128)])
    try:
        wait_until(lambda: replica.query([peer_key])[0, 0])
        if queued:
            owner.absorb(num_free_blocks=0)
            with pytest.raises(OwnerDeferred) as pending:
                channel.acquire_exact([peer_key], defer=True)
            assert owner.pending() and not owner.refs
        owner.close()
        replacement = NativeOwner(owner.endpoint, owner.epoch + 1, 128, pin_window=10)
        try:
            replacement.publish([peer_key], [2])
            wait_until(lambda: not replica.query([peer_key])[0, 0])
            with pytest.raises(OwnerTransportError):
                channel.acquire_exact([peer_key])
            current = NativeOwnerChannel(
                replacement.endpoint, replacement.epoch, channel.reader, cleanup
            )
            grant = current.acquire_exact([peer_key])
            assert grant is not None
            if queued:
                with pytest.raises(OwnerTransportError):
                    channel.acquire_exact(
                        [peer_key], defer=True, sequence=pending.value.sequence
                    )
                channel.cancel_unsubmitted(pending.value.sequence)
            assert replacement.refs == 1
            current.cancel_unsubmitted(grant.sequence)
        finally:
            replacement.close()
    finally:
        replica.close()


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


@pytest.mark.parametrize("peer_count", [2, 64, 65])
def test_replica_owner_membership_survives_retirement_and_log_rotation(peer_count):
    """Bitmap bit 63 and list fallback retain other owners of a shared key."""
    peer_key = make_peer_key(b"shared")
    with ExitStack() as stack:
        owners = []
        for index in range(2):
            owner = NativeOwner(
                f"vllm-peer-l1/membership/{uuid4().hex}",
                index + 1,
                128,
                pin_window=10,
                log_capacity=16,
            )
            stack.callback(owner.close)
            owner.publish([peer_key], [1])
            owners.append(owner)
        # Repeated subscriptions exercise the highest owner ID with two servers.
        peers = [(owners[0].endpoint, 1, 128)] * (peer_count - 1) + [
            (owners[1].endpoint, 2, 128)
        ]
        replica = PlacementReplica(peers)
        stack.callback(replica.close)
        wait_until(lambda: replica.query([peer_key]).all())
        owners[0].retire(1, RETIRE_UNPUBLISH_ONLY)
        wait_until(lambda: not replica.query([peer_key])[0, :-1].any())
        assert replica.query([peer_key])[0, -1]
        for index in range(96):
            owners[1].publish([make_peer_key(index.to_bytes(4, "little"))], [2])
            owners[1].retire(2, RETIRE_UNPUBLISH_ONLY)
        owners[1].retire(1, RETIRE_UNPUBLISH_ONLY)
        wait_until(lambda: not replica.query([peer_key]).any())
        owners[1].publish([peer_key], [3])
        wait_until(lambda: replica.query([peer_key])[0, -1])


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
            fetch_descriptor(a.endpoint, 0, members=True)
        unauthorized = NativeOwnerChannel(a.endpoint, a.epoch, 999, CleanupQueue())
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
        # The first MEMBERS call consumes the old cached TCP connection's
        # failure. A refresh inside backoff must retain the last snapshot.
        snapshot = resolver.snapshot()
        assert snapshot is not None and snapshot.members == (member,)
        now[0] = 2.01
        resolver.refresh()
        snapshot = resolver.snapshot()
        assert snapshot is not None and snapshot.members == (member,)
        now[0] = 2.1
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
        (TensorGeometry((0,), group * num_blocks, num_blocks, 1, (1, 1, 1), 1),)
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
    "operation", ["owner.freeze()", "cleanup.pending", "replica.query([])"]
)
def test_native_closed_handles_raise_python_errors(operation):
    """Run in a child so an ABI regression reports a failure, not a pytest crash."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from uuid import uuid4\n"
                "from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native "
                "import NativeOwner, CleanupQueue, PlacementReplica\n"
                "owner = NativeOwner('closed/' + uuid4().hex, 1, 16)\n"
                "cleanup = CleanupQueue()\n"
                "replica = PlacementReplica([])\n"
                "owner.close(); cleanup.close(); replica.close()\n"
                "try:\n"
                f"    {operation}\n"
                "except RuntimeError as exc:\n"
                "    assert 'handle is closed' in str(exc), str(exc)\n"
                "else:\n"
                "    raise AssertionError('closed handle accepted')\n"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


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


def test_maintenance_clock_failure_reaches_owner(native_allocation_probe):
    lib = native_allocation_probe
    published = (ctypes.c_uint8 * 17)()
    handle = lib.l1_owner_start(
        f"maintenance/{uuid4().hex}".encode(),
        1,
        16,
        8,
        4,
        1000,
        16,
        4,
        ctypes.addressof(published),
        None,
        ctypes.cast(lib.failing_clock, ctypes.c_void_p),
        (1 << 64) - 1,
    )
    assert handle > 0
    try:

        def failed():
            result = lib.l1_owner_pending(handle)
            if result < 0:
                assert lib.l1_owner_error() == b"maintenance clock failed"
                return True
            return False

        wait_until(failed)
    finally:
        lib.l1_owner_stop(handle)


@dataclass
class ControlGrant(OwnerSession):
    key: bytes
    grant: Grant


@pytest.fixture
def native_control_owner():
    with ExitStack() as stack:
        auth = make_peer_key(b"native control plane credential")
        owner = NativeOwner(
            f"control/{uuid4().hex}",
            37,
            128,
            pin_cap=64,
            pin_window=10,
            credential=auth,
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue(credential=auth)
        stack.callback(cleanup.close)
        channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 91, cleanup)
        owner.set_descriptors(b"hello state", b"member state")
        peer_key = make_peer_key(b"native-control-block")
        owner.publish([peer_key], [1])
        grant = channel.acquire_exact([peer_key])
        assert grant is not None
        owner.absorb()
        yield ControlGrant(owner, channel, peer_key, grant)


def control_header(
    op, epoch, reader=0, sequence=0, n=0, credential=b"", magic=REQUEST_MAGIC
):
    return struct.pack("<6Q32s", magic, op, epoch, reader, sequence, n, credential)


def control_socket(endpoint):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(2)
    sock.connect("\0" + endpoint)
    return sock


def assert_control_closed(sock):
    try:
        reply = sock.recv(1)
    except ConnectionResetError:
        reply = b""
    assert reply == b"", f"Rejected request disclosed reply bytes: {reply!r}"


@pytest.mark.parametrize(
    "op,n",
    [
        (Operation.RELEASE, 0),
        (Operation.ACQUIRE_EXACT, 1),
        (Operation.HELLO, 16),
        (Operation.MEMBERS, 16),
        (Operation.SUBSCRIBE, 0),
    ],
)
def test_native_unauthenticated_operations_disclose_nothing(
    native_control_owner, op, n
):
    owner, channel = native_control_owner.owner, native_control_owner.channel
    grant, peer_key = native_control_owner.grant, native_control_owner.key
    body = peer_key if op == Operation.ACQUIRE_EXACT else b""
    endpoint = owner.endpoint + (".sub" if op == Operation.SUBSCRIBE else "")
    with control_socket(endpoint) as sock:
        sock.sendall(
            control_header(op, owner.epoch, grant.reader, grant.sequence, n) + body
        )
        assert_control_closed(sock)
    assert owner.refs == 1
    assert not owner.pending()
    # The authenticated grant survives an attempted forged release/cancel.
    retry = channel.acquire_exact([peer_key], sequence=grant.sequence)
    assert retry is not None and retry.block_ids == grant.block_ids


@pytest.mark.parametrize(
    "magic,count,send_bytes",
    [(0, 1, None), (REQUEST_MAGIC, 1, 17), (REQUEST_MAGIC, 2, None)],
    ids=["wrong_magic", "truncated_header", "truncated_body"],
)
def test_native_rejects_malformed_or_idle_connections(
    native_control_owner, magic, count, send_bytes
):
    owner, channel = native_control_owner.owner, native_control_owner.channel
    grant, peer_key = native_control_owner.grant, native_control_owner.key
    cleanup = channel.cleanup
    header = control_header(
        Operation.ACQUIRE_EXACT,
        owner.epoch,
        grant.reader,
        grant.sequence,
        count,
        cleanup.credential,
        magic=magic,
    )
    data = (header + peer_key)[:send_bytes]
    with control_socket(owner.endpoint) as sock:
        sock.sendall(data)
        assert_control_closed(sock)
    assert owner.refs == 1
    assert channel.acquire_exact([peer_key], sequence=grant.sequence).block_ids == (1,)


def test_native_accepts_largest_acquire_body_and_cleanup_batch():
    with ExitStack() as stack:
        owner = NativeOwner(
            f"limits/{uuid4().hex}",
            37,
            128,
            pin_cap=65536,
            pin_window=16384,
            credential=b"a" * 32,
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue(credential=b"a" * 32)
        stack.callback(cleanup.close)
        peer_key = make_peer_key(b"largest-request")
        owner.publish([peer_key], [1])
        channel = NativeOwnerChannel(
            owner.endpoint, owner.epoch, 91, cleanup, timeout_ms=1000
        )
        grant = channel.acquire_exact([peer_key] * 65536)
        assert grant is not None and grant.block_ids == (1,) * 65536
        assert owner.refs == 1
        assert owner.absorb()[0] == [1]
        with control_socket(owner.endpoint) as sock:
            sock.sendall(
                control_header(
                    Operation.CLEANUPS, owner.epoch, n=64, credential=cleanup.credential
                )
                + struct.pack("<4Q", grant.reader, grant.sequence, 0, 0) * 64
            )
            with sock.makefile("rb") as stream:
                reply = stream.read(16)
            assert struct.unpack("<2Q", reply) == (owner.epoch, 0)
        assert owner.refs == 0
        assert owner.absorb() == ([], [1], [], [])


@pytest.mark.parametrize("snapshot", [True, False])
def test_native_replica_rejects_frame_above_peer_bound(snapshot):
    endpoint = f"frame/{uuid4().hex}"
    peer_key = make_peer_key(b"frame-key")
    short_key = int.from_bytes(peer_key[:8], "little")
    with ExitStack() as stack:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stack.callback(listener.close)
        listener.settimeout(2)
        listener.bind("\0" + endpoint + ".sub")
        listener.listen()
        replica = PlacementReplica([(endpoint, 37, 128)])
        stack.callback(replica.close)
        peer, _ = listener.accept()
        stack.callback(peer.close)
        peer.settimeout(2)
        with peer.makefile("rb") as stream:
            assert len(stream.read(80)) == 80
        if not snapshot:
            peer.sendall(struct.pack("<8Q", SUBSCRIPTION_MAGIC, 37, 0, 0, 1, 1, 10, 64))
            wait_until(lambda: replica.generation(0) == 1)
        # One above the advertised key cap, or one above the native delta bound
        # (kMaxDeltaEvents); the replica rejects at the header, before the events.
        n = 129 if snapshot else (1 << 20) + 1
        frame = struct.pack(
            "<8Q",
            SUBSCRIPTION_MAGIC,
            37,
            0 if snapshot else n,
            n,
            int(snapshot),
            2,
            10,
            64,
        )
        events = b"".join(
            struct.pack("<3Q", i + 1, short_key, 1) for i in range(min(n, 129))
        )
        with suppress(BrokenPipeError):
            peer.sendall(frame + events)
        assert_control_closed(peer)
        assert replica.generation(0) == (0 if snapshot else 1)
        assert not replica.query([peer_key]).any()
        # A rejected stream must not prevent a legal boundary snapshot on reconnect.
        peer, _ = listener.accept()
        stack.callback(peer.close)
        peer.settimeout(2)
        with peer.makefile("rb") as stream:
            assert len(stream.read(80)) == 80
        peer.sendall(
            struct.pack("<8Q", SUBSCRIPTION_MAGIC, 37, 0, 128, 1, 3, 10, 64)
            + struct.pack("<3Q", 0, short_key, 1) * 128
        )
        wait_until(lambda: replica.generation(0) == 3)
        assert replica.query([peer_key]).all()


@pytest.fixture(scope="module")
def native_allocation_probe(tmp_path_factory):
    """Link the real server with an allocator probe, without replacing its classes."""
    directory = tmp_path_factory.mktemp("native-allocation")
    probe = directory / "allocation.cpp"
    probe.write_text(
        '#include "rpc.h"\n'
        "#include <atomic>\n#include <cstdlib>\n#include <new>\n#include <stdexcept>\n"
        "static std::atomic<size_t> largest{0};\n"
        "static std::atomic<int> failure{0};\n"
        "void* operator new(size_t n) {\n"
        "  if (n == sizeof(vllm::peer_l1::TcpConnection)) {\n"
        "    if (failure.load() == 1) throw std::bad_alloc();\n"
        "    if (failure.load() == 2) throw 7;\n"
        "  }\n"
        "  size_t old = largest.load();\n"
        "  while (old < n && !largest.compare_exchange_weak(old, n)) {}\n"
        "  if (auto* p = std::malloc(n ? n : 1)) return p;\n"
        "  throw std::bad_alloc();\n}\n"
        "void operator delete(void* p) noexcept { std::free(p); }\n"
        "void operator delete(void* p, size_t) noexcept { std::free(p); }\n"
        'extern "C" int64_t failing_clock() {\n'
        '  throw std::logic_error("maintenance clock failed");\n}\n'
        'extern "C" void reset_allocation() { largest.store(0); }\n'
        'extern "C" size_t largest_allocation() { return largest.load(); }\n'
        'extern "C" void fail_connection(int mode) { failure.store(mode); }\n'
    )
    with probe.open("a") as f:
        f.write(
            """
#include <thread>

static std::atomic<int> scan_permits{-1}, scan_timeout{-1};

extern "C" void snapshot_poll_step(int permits) {
  scan_timeout.store(-1);
  scan_permits.store(permits);
}
extern "C" int snapshot_poll_timeout() { return scan_timeout.load(); }
extern "C" int __real_poll(pollfd*, nfds_t, int);
extern "C" int __wrap_poll(pollfd* fds, nfds_t n, int timeout) {
  auto result = __real_poll(fds, n, timeout);
  if (scan_permits.load() < 0 || n != 2 || fds[1].events ||
      fds[1].revents) return result;
  sockaddr_un addr{};
  socklen_t length = sizeof(addr);
  if (getsockname(fds[0].fd, reinterpret_cast<sockaddr*>(&addr), &length) ||
      addr.sun_family != AF_UNIX || length < offsetof(sockaddr_un, sun_path) + 5 ||
      memcmp(reinterpret_cast<char*>(&addr) + length - 4, ".sub", 4))
    return result;
  scan_timeout.store(timeout);
  while (scan_permits.load() == 0) std::this_thread::yield();
  if (scan_permits.load() > 0) scan_permits.fetch_sub(1);
  return result;
}
"""
        )
    target = directory / "probe.so"
    sources = Path(native.__file__).with_suffix("")
    subprocess.run(
        [
            *shlex.split(get_cxx_compiler()),
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-pthread",
            "-O1",
            "-U_FORTIFY_SOURCE",
            "-Wl,-Bsymbolic,--wrap=poll",
            "-I",
            str(sources),
            *map(str, sorted(sources.glob("*.cpp"))),
            str(probe),
            "-o",
            str(target),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lib = ctypes.CDLL(str(target))
    for name in (
        "l1_owner_start",
        "l1_owner_stop",
        "l1_owner_pending",
        "l1_owner_rpc",
    ):
        function = getattr(lib, name)
        function.argtypes = getattr(native.library(), name).argtypes
        function.restype = ctypes.c_int64
    lib.snapshot_poll_step.argtypes = [ctypes.c_int]
    lib.snapshot_poll_step.restype = None
    lib.snapshot_poll_timeout.restype = ctypes.c_int
    lib.largest_allocation.restype = ctypes.c_size_t
    lib.l1_owner_error.restype = ctypes.c_char_p
    return lib


@pytest.mark.parametrize(
    "op,n,authenticated",
    [
        (Operation.ACQUIRE_EXACT, 64, False),
        (Operation.CLEANUPS, 65, True),
        (Operation.ACQUIRE_EXACT, 65, True),
        (Operation.HELLO, 65537, True),
        (Operation.RELEASE, 1, True),
    ],
    ids=[
        "unauthenticated",
        "cleanup-cap",
        "pin-cap",
        "description-cap",
        "release-body",
    ],
)
def test_native_rejects_unsafe_counts_before_body_allocation(
    native_allocation_probe, op, n, authenticated
):
    lib = native_allocation_probe
    endpoint = f"allocation/{uuid4().hex}"
    published = (ctypes.c_uint8 * 129)()
    auth = native.credential_array(b"a" * 32)
    handle = lib.l1_owner_start(
        endpoint.encode(),
        37,
        128,
        64,
        10,
        1000,
        16,
        10,
        ctypes.addressof(published),
        auth.ctypes.data,
        None,
        (1 << 64) - 1,
    )
    assert handle > 0
    try:
        lib.reset_allocation()
        with control_socket(endpoint) as sock:
            sock.sendall(
                control_header(
                    op,
                    37,
                    n=n,
                    credential=b"a" * 32 if authenticated else b"",
                )
                + (bytes(32) if op == Operation.RELEASE else b"")
            )
            assert_control_closed(sock)
        # Poll vectors and a client node fit; even 64 Key entries need 2048 bytes.
        assert lib.largest_allocation() < 1024
    finally:
        assert lib.l1_owner_stop(handle) == 0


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


def test_native_flat_map_wrapped_clusters_and_fixed_cardinality_churn(tmp_path):
    source = tmp_path / "directory.cpp"
    binary = tmp_path / "directory"
    source.write_text(
        """
#include "directory.h"
#include <cassert>
#include <unordered_map>

using namespace vllm::peer_l1;
struct IdentityHash {
  size_t operator()(uint64_t key) const { return key; }
};

int main() {
  FlatMap<uint64_t, int, IdentityHash> map(8);
  std::unordered_map<uint64_t, int> expected;
  auto insert = [&](uint64_t key, int value) {
    assert(map.insert(key, value) == expected.emplace(key, value).second);
  };
  auto erase = [&](uint64_t key) {
    assert(map.erase(key) == bool(expected.erase(key)));
    assert(!map.find(key));
  };
  auto check = [&]() {
    for (auto [key, value] : expected) {
      auto* actual = map.find(key);
      assert(actual && *actual == value);
    }
    size_t entries = 0;
    map.each([&](auto key, auto value) {
      assert(expected.at(key) == value);
      ++entries;
    });
    assert(entries == expected.size());
  };

  std::vector<uint64_t> keys;
  for (uint64_t i = 1; keys.size() < 8; ++i)
    if ((mix(i) & 15) == 14) keys.push_back(i);
  for (int i = 0; i < 8; ++i) insert(keys[i], i);
  auto builds = map.rebuilds();
  insert(keys[1], 99);
  erase(keys[0]);
  check();
  erase(keys[4]);
  check();
  insert(keys[0], 0);
  insert(keys[4], 4);
  const auto first = keys.back() + 1;
  for (uint64_t i = first; i < first + 10000; ++i) {
    auto index = i % keys.size();
    erase(keys[index]);
    insert(i, int(i));
    keys[index] = i;
    check();
  }
  assert(map.rebuilds() == builds);
  insert(0, 10);
  assert(map.rebuilds() == builds + 1);
  check();
}
"""
    )
    headers = Path(native.__file__).with_suffix("")
    subprocess.run(
        [
            *shlex.split(get_cxx_compiler()),
            "-std=c++17",
            "-I",
            str(headers),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run([str(binary)], check=True, timeout=60)


@pytest.fixture
def snapshot_poll_probe(native_allocation_probe, monkeypatch):
    """Observe native poll and pause at chunk boundaries to interleave updates."""
    lib = native_allocation_probe
    real = native.library()
    for name in ("publish", "retire", "absorb", "deferred_block_ids"):
        function = getattr(lib, f"l1_owner_{name}")
        function.argtypes = getattr(real, f"l1_owner_{name}").argtypes
        function.restype = ctypes.c_int64
    lib.l1_owner_stat_schema.restype = ctypes.c_char_p
    monkeypatch.setattr(native, "library", lambda: lib)
    return lib


def test_resume_at_sequence_zero_reports_unchanged_metadata():
    with ExitStack() as stack:
        owner = NativeOwner(f"resume-metadata/{uuid4().hex}", 37, 4, protected_cap=0)
        stack.callback(owner.close)
        sock = stack.enter_context(control_socket(owner.endpoint + ".sub"))
        sock.sendall(
            control_header(Operation.SUBSCRIBE, owner.epoch, reader=1, sequence=0)
        )
        stream = stack.enter_context(sock.makefile("rb"))
        assert struct.unpack("<8Q", stream.read(64))[1:] == (37, 0, 0, 0, 0, 0, 0)


def test_subscription_resumes_and_shares_reconciled_snapshot_after_gap(
    snapshot_poll_probe,
):
    count = 65536
    with ExitStack() as stack:
        owner = NativeOwner(
            f"resume/{uuid4().hex}", 37, count + 4, pin_window=10, log_capacity=16
        )
        stack.callback(owner.close)
        stack.callback(snapshot_poll_probe.snapshot_poll_step, -1)

        def stats():
            owner.absorb()
            return owner.absorb_stats()

        def connect(sequence=None):
            sock = stack.enter_context(control_socket(owner.endpoint + ".sub"))
            sock.sendall(
                control_header(
                    Operation.SUBSCRIBE,
                    owner.epoch,
                    reader=int(sequence is not None),
                    sequence=sequence or 0,
                )
            )
            return sock, stack.enter_context(sock.makefile("rb"))

        def frame(stream):
            magic, epoch, seq, n, snapshot, *_ = struct.unpack("<8Q", stream.read(64))
            assert magic == SUBSCRIPTION_MAGIC and epoch == owner.epoch
            return seq, snapshot, list(struct.iter_unpack("<3Q", stream.read(n * 24)))

        fresh_sock, fresh = connect()
        assert frame(fresh) == (0, 1, [])
        fresh.close()
        fresh_sock.close()
        peer_key = lambda value: struct.pack("<4Q", value, 0, 0, 0)
        owner.publish([peer_key(1)], [1])
        resume_sock, resumed = connect(0)
        assert frame(resumed) == (1, 0, [(1, 1, 1)])
        resumed.close()
        resume_sock.close()
        assert stats()["owner_snapshot_builds"] == 1

        owner.publish(
            [peer_key(i) for i in range(2, count + 1)], list(range(2, count + 1))
        )
        # Both readers' previous bases are beyond retention. Change one key
        # already scanned and add one below the scan cursor.
        snapshot_poll_probe.snapshot_poll_step(0)
        _, first = connect(1)
        wait_until(lambda: snapshot_poll_probe.snapshot_poll_timeout() >= 0)
        assert snapshot_poll_probe.snapshot_poll_timeout() == 0
        assert stats()["owner_snapshot_scans"] == 2
        owner.retire(1, RETIRE_UNPUBLISH_ONLY)
        owner.publish([peer_key(1)], [1])
        owner.retire(1, RETIRE_UNPUBLISH_ONLY)
        owner.publish([peer_key(0)], [count + 1])
        _, second = connect(0)
        snapshot_poll_probe.snapshot_poll_step(-1)
        seq, snapshot, payload = frame(first)
        assert snapshot == 1 and seq == count + 4
        assert payload == [(seq, i, 1) for i in (0, *range(2, count + 1))]
        assert frame(second) == (seq, snapshot, payload)
        assert stats()["owner_snapshot_builds"] == 2


def test_replica_resumes_only_fully_applied_delta_frames():
    endpoint = f"delta/{uuid4().hex}"
    peer_key = make_peer_key(b"first key in invalid delta")
    short = int.from_bytes(peer_key[:8], "little")
    with ExitStack() as stack:
        listener = stack.enter_context(
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        )
        listener.settimeout(3)
        listener.bind("\0" + endpoint + ".sub")
        listener.listen()
        replica = PlacementReplica([(endpoint, 37, 128)])
        stack.callback(replica.close)

        def accept():
            connection = stack.enter_context(listener.accept()[0])
            connection.settimeout(3)
            stream = stack.enter_context(connection.makefile("rb"))
            return connection, stream.read(80)

        peer, request = accept()
        assert request == control_header(Operation.SUBSCRIBE, 37)
        assert replica.try_query_any([peer_key]) is None
        magic = SUBSCRIPTION_MAGIC
        peer.sendall(struct.pack("<8Q", magic, 37, 0, 0, 1, 1, 10, 64))
        wait_until(lambda: replica.try_query_any([peer_key]) is not None)
        # The first event is legal in isolation. A bad final event must leave
        # the whole sequence-zero base available for resume.
        peer.sendall(
            struct.pack("<8Q", magic, 37, 2, 2, 0, 2, 10, 64)
            + struct.pack("<6Q", 1, short, 1, 3, short, 0)
        )
        assert_control_closed(peer)
        peer, request = accept()
        assert request == control_header(Operation.SUBSCRIBE, 37, reader=1, sequence=0)
        assert not replica.query([peer_key]).any()
        peer.sendall(
            struct.pack("<8Q", magic, 37, 1, 1, 0, 3, 10, 64)
            + struct.pack("<3Q", 1, short, 1)
        )
        wait_until(lambda: replica.query([peer_key]).all())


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


def test_snapshot_retries_then_falls_back_when_scan_outlives_log(snapshot_poll_probe):
    with ExitStack() as stack:
        count = 65536
        owner = NativeOwner(
            f"snapshot-fallback/{uuid4().hex}",
            37,
            count + 1,
            pin_window=10,
            log_capacity=1,
        )
        stack.callback(owner.close)
        stack.callback(snapshot_poll_probe.snapshot_poll_step, -1)
        peer_keys = [struct.pack("<4Q", i, 0, 0, 0) for i in range(1, count + 1)]
        owner.publish(peer_keys, list(range(1, count + 1)))
        client = stack.enter_context(control_socket(owner.endpoint + ".sub"))
        snapshot_poll_probe.snapshot_poll_step(0)
        client.sendall(control_header(Operation.SUBSCRIBE, owner.epoch))

        def attempts():
            owner.absorb()
            return owner.absorb_stats()["owner_snapshot_scans"]

        for index in range(2):
            wait_until(lambda: snapshot_poll_probe.snapshot_poll_timeout() >= 0)
            assert attempts() == index + 1
            owner.retire(2 * index + 1, RETIRE_UNPUBLISH_ONLY)
            owner.retire(2 * index + 2, RETIRE_UNPUBLISH_ONLY)
            snapshot_poll_probe.snapshot_poll_step(1 if index == 0 else -1)
        stream = stack.enter_context(client.makefile("rb"))
        _, _, seq, n, snapshot, *_ = struct.unpack("<8Q", stream.read(64))
        assert (seq, n, snapshot) == (count + 4, count - 4, 1)
        assert list(struct.iter_unpack("<3Q", stream.read(n * 24))) == [
            (seq, short, 1) for short in range(5, count + 1)
        ]
        assert attempts() == 2
        assert owner.absorb_stats()["owner_snapshot_builds"] == 1


def test_cleanup_drain_times_out_once_when_ipc_owner_never_replies(caplog):
    endpoint = f"cleanup-drain/{uuid4().hex}"
    cleanup = CleanupQueue(timeout_ms=20)
    done = threading.Event()
    worker = None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind("\0" + endpoint)
            listener.listen()
            listener.settimeout(5)
            cleanup.enqueue(cleanup.create(endpoint, 1, 1, 1))
            client, _ = listener.accept()
            with client:

                def drain():
                    cleanup.close(drain=True)
                    done.set()

                worker = threading.Thread(target=drain)
                worker.start()
                assert done.wait(5), "hung IPC owner blocked cleanup shutdown"
        warnings = [
            record.getMessage()
            for record in caplog.records
            if "Peer L1 cleanup drain timed out" in record.getMessage()
        ]
        assert warnings == ["Peer L1 cleanup drain timed out. outstanding_cleanups=1"]
    finally:
        if worker is not None:
            worker.join(timeout=5)
        else:
            cleanup.close()


def test_delayed_cancel_cannot_release_newer_grant(owner_resources):
    owner = owner_resources.owner
    endpoint = f"cleanup-blocker/{uuid4().hex}"
    with ExitStack() as stack:
        listener = stack.enter_context(
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        )
        listener.bind("\0" + endpoint)
        listener.listen()
        listener.settimeout(5)
        cleanup = CleanupQueue(timeout_ms=5000)
        stack.callback(cleanup.close)
        cleanup.enqueue(cleanup.create(endpoint, 1, 1, 1))
        blocked = stack.enter_context(listener.accept()[0])
        blocked.settimeout(5)
        stream = stack.enter_context(blocked.makefile("rb"))
        assert len(stream.read(80 + 32)) == 112

        channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 9, cleanup)
        peer_keys = [make_peer_key(b"old grant"), make_peer_key(b"new grant")]
        owner.publish(peer_keys, [1, 2])
        old = channel.acquire_exact(peer_keys[:1])
        assert old is not None
        channel.cancel_unsubmitted(old.sequence)
        new = channel.acquire_exact(peer_keys[1:])
        assert new is not None and new.sequence > old.sequence
        assert owner.refs == 2
        blocked.sendall(struct.pack("<2Q", 1, 0))
        drain(cleanup)
        assert owner.refs == 1
        retried = channel.acquire_exact(peer_keys[1:], sequence=new.sequence)
        assert retried is not None and retried.block_ids == new.block_ids
        channel.cancel_unsubmitted(new.sequence)
        cleanup.close(drain=True)
        assert owner.refs == 0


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


@pytest.mark.parametrize("peers", [2, 64, 65])
def test_first_misses_match_exhaustive_placement_across_group_starts(peers):
    with ExitStack() as stack:
        owners = [NativeOwner(f"bounds/{uuid4().hex}", epoch, 32) for epoch in (7, 8)]
        for owner in owners:
            stack.callback(owner.close)
        # Interleave full group starts for 16- and 4-token blocks.
        starts = np.array([0, 0, 4, 8, 12, 16, 16], dtype=np.int64)
        peer_keys = [
            make_peer_key(f"g{i % 2}/{i}/{start}".encode())
            for i, start in enumerate(starts)
        ]
        owners[0].publish(peer_keys[:5], list(range(1, 6)))
        owners[1].publish(peer_keys, list(range(1, 8)))
        members = [(owners[0].endpoint, 7, 32)] * (peers - 1) + [
            (owners[1].endpoint, 8, 32)
        ]
        replica = PlacementReplica(members)
        stack.callback(replica.close)
        wait_until(lambda: replica.try_query_any(peer_keys) is not None)
        selected = [peers - 1, 0]
        matrix = replica.query(peer_keys)[:, selected]
        expected = [
            next((start for start, hit in zip(starts, col) if not hit), -1)
            for col in matrix.T
        ]
        assert expected == [-1, 16]
        assert replica.first_misses(peer_keys, starts, selected).tolist() == expected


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
