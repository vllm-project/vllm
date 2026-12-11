# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import errno
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from secrets import randbelow
from uuid import uuid4

import msgspec
import pytest
import torch
import zmq

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.core.utils import new_kv_cache_group
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import worker
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import PeerL1Config
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.connector import (
    supported_groups,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    PeerMemory,
    PeerWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import NativeOwner
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import RangePlan
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.rdma import RdmaReadSession
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import compatible
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.scheduler import PeerScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    make_peer_key,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.kv_cache_utils import init_none_hash, make_block_hash_with_group_id
from vllm.v1.kv_cache_interface import AttentionSpec, create_kv_cache_views
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput


def wait_until(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("Peer L1 condition did not become true before deadline")
        time.sleep(0.001)


def publish_blocks(peer, pool, count):
    init_none_hash(sha256)
    request = make_request(
        f"publish-{uuid4().hex}", list(range(count * 16 + 1)), 16, sha256
    )
    blocks = pool.get_new_blocks(count)
    pool.cache_full_blocks(request, blocks, 0, count, 16, 0)
    peer.build()
    peer.update(
        KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(peer.owner.step))
    )
    peer_keys = [
        make_peer_key(make_block_hash_with_group_id(request.block_hashes[i], 0))
        for i in range(count)
    ]
    return blocks, peer_keys


def make_member(
    *,
    endpoint,
    epoch,
    rank=0,
    host="test",
    compatibility="same",
    num_blocks=128,
    geometry=((),),
    **fields,
):
    return PeerMemory(
        rank=rank,
        endpoint=endpoint,
        epoch=epoch,
        host=host,
        compatibility=compatibility,
        num_blocks=num_blocks,
        geometry=geometry,
        handles={},
        **fields,
    )


def replica_of(reader):
    replica = reader._replica
    assert replica is not None
    return replica


def wait_published(reader, keys, column=None):
    replica = replica_of(reader)

    def published():
        placement = replica.query(keys)
        return placement.all() if column is None else placement[:, column].all()

    wait_until(published)


def drain(cleanup):
    wait_until(lambda: not cleanup.pending)


def bind_control_pair(bind):
    for _ in range(100):
        port = 20000 + randbelow(12000)
        try:
            return bind(port)
        except (OSError, zmq.ZMQError) as error:
            if error.errno != errno.EADDRINUSE:
                raise
        except RuntimeError as error:
            if "Address already in use" not in str(error):
                raise
    pytest.fail("Could not bind a control/subscription port pair")


def make_session(backend, member, *, credential, transport, plan=None):
    return RdmaReadSession(
        session=backend,
        plan=plan if plan is not None else RangePlan.pair(member, member),
        remote=member,
        credential=credential,
        transport=transport,
    )


def owner_of(scheduler):
    # The scheduler exposes its cached reserve. Inspect the native owner to
    # distinguish an RPC-side pin from pool state observed at the last build.
    owner = scheduler.owner.native
    assert owner is not None
    return owner


def cached_prefix_keys(cache, config, span):
    lookahead = config.num_hash_lookahead_tokens
    source = KVCacheManager(
        cache,
        max_model_len=config.model_config.max_model_len,
        scheduler_block_size=cache.cache_hit_alignment_tokens,
        hash_block_size=cache.hash_block_size,
        num_hash_lookahead_tokens=lookahead,
    )
    request = make_request(
        "source",
        list(range(span + lookahead + 1)),
        cache.hash_block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    assert source.allocate_slots(request, request.num_tokens) is not None
    cached, hit, _ = source.get_computed_blocks(request, span)
    assert hit == span
    return [
        make_peer_key(block.block_hash)
        for group in cached.blocks
        for block in group
        if block.block_hash is not None
    ]


def cleanup_of(scheduler):
    cleanup = scheduler._cleanup
    assert cleanup is not None
    return cleanup


def scheduler_of(connector):
    scheduler = connector._scheduler
    assert scheduler is not None
    return scheduler


def wait_remote_snapshot(scheduler, condition):
    resolver = scheduler._resolver
    assert resolver is not None

    def ready():
        snapshot = resolver.snapshot()
        return snapshot is not None and condition(snapshot)

    wait_until(ready)


@contextmanager
def bound_scheduler(peer_config, **limits):
    config, cache = peer_config.vllm_config, peer_config.kv_cache_config
    manager = KVCacheManager(
        cache,
        max_model_len=config.model_config.max_model_len,
        enable_caching=True,
        scheduler_block_size=cache.cache_hit_alignment_tokens,
        hash_block_size=cache.hash_block_size,
        num_hash_lookahead_tokens=config.num_hash_lookahead_tokens,
    )
    scheduler = PeerScheduler(config, cache, supported_groups(cache), **limits)
    try:
        scheduler.bind(manager)
        yield scheduler, manager
    finally:
        scheduler.close()


@dataclass
class OwnerSession:
    owner: NativeOwner
    channel: NativeOwnerChannel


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
