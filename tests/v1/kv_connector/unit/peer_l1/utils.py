# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import errno
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from secrets import randbelow
from uuid import uuid4

import msgspec
import pytest
import torch
import zmq

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.utils import allocate_kv_caches
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import worker
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.connector import (
    supported_groups,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    PeerMemory,
    PeerWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.placement import placement_key
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import RangePlan
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.rdma import RdmaReadSession
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.scheduler import PeerScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import ipc_endpoint
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    get_group_id,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import KVConnectorOutput


def bind_control_pair(bind):
    for _ in range(100):
        try:
            return bind(20000 + randbelow(12000))
        except (OSError, zmq.ZMQError) as error:
            if error.errno != errno.EADDRINUSE:
                raise
    raise RuntimeError("No adjacent ports available for the placement index.")


def wait_until(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("Peer L1 condition did not become true before deadline")
        time.sleep(0.001)


def publish_blocks(peer, pool, count):
    init_none_hash(sha256)
    request = make_request(
        f"publish-{uuid4().hex}",
        list(range(count * 16 + 1)),
        pool.hash_block_size,
        sha256,
    )
    blocks = pool.get_new_blocks(count)
    pool.cache_full_blocks(request, blocks, 0, count, 16, 0)
    complete(peer, peer.build().step)
    peer_keys = [(get_block_hash(b.block_hash), 0) for b in blocks]
    return blocks, peer_keys


def make_member(
    *,
    endpoint=None,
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
        endpoint=endpoint or ipc_endpoint(),
        kv_events_endpoint=fields.pop("kv_events_endpoint", None)
        or f"inproc://{uuid4().hex}",
        epoch=epoch,
        host=host,
        compatibility=compatibility,
        num_blocks=num_blocks,
        geometry=geometry,
        handles={},
        **fields,
    )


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


def complete(peer, step):
    peer.update(KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(step)))


def publish_for_reader(reader, source, hashes, block_ids, slot=0):
    publish_to_column(reader._replica, source, hashes, block_ids, slot)


def publish_to_column(replica, source, hashes, block_ids, slot):
    pool = source.owner.pool
    for h, i in zip(hashes, block_ids, strict=True):
        group = get_group_id(h)
        size = source.kv_cache_config.kv_cache_groups[group].block_size
        block = pool.blocks[i]
        pool.touch([block])
        pool._insert_block_hash(h, block, num_tokens=size)
        pool.free_blocks([block])
        replica.slots[slot].add(placement_key(get_block_hash(h), group))
    complete(source, source.build().step)


def collect_match(reader, request, local_tokens, *sources):
    result = reader.match(request, local_tokens)

    def collect():
        nonlocal result
        if result[0] is None:
            for source in sources:
                source.build()
            reader.build()
            result = reader.match(request, local_tokens)
        return result[0] is not None

    wait_until(collect)
    return result


def make_session(backend, member, *, credential, transport, plan=None):
    return RdmaReadSession(
        session=backend,
        plan=plan if plan is not None else RangePlan.pair(member, member),
        remote=member,
        credential=credential,
        transport=transport,
    )


def wait_remote_snapshot(scheduler, condition):
    resolver = scheduler._resolver
    assert resolver is not None

    def ready():
        snapshot = resolver.snapshot()
        return snapshot is not None and condition(snapshot)

    wait_until(ready)


def cached_prefix_hashes(cache, config, span):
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
        block.block_hash
        for group in cached.blocks
        for block in group
        if block.block_hash is not None
    ]


def scheduler_of(connector):
    scheduler = connector._scheduler
    assert scheduler is not None
    return scheduler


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

    def allocate(num_blocks, rank, tag):
        config.parallel_config.data_parallel_rank = rank
        cache, views = allocate_kv_caches(config, groups, num_blocks, device="cpu")
        (backing,) = views.memory.base_tensors
        backing = backing.view(torch.uint8)
        backing.copy_((torch.arange(backing.numel()) + tag) % 251)
        return worker.memory_descriptor(config, cache, views), backing, views

    remote, src_backing, source = allocate(7, 1, 11)
    local, expected, target = allocate(10, 0, 47)
    dst_backing = expected.clone()
    for name in source:
        for _, src_block_id, dst_block_id in COPY_BLOCKS:
            target[name][dst_block_id].copy_(source[name][src_block_id])

    assert worker.validated_members([local, remote], rank=0)
    remote = msgspec.json.decode(msgspec.json.encode(remote), type=PeerMemory)

    return CopyExample(
        remote, RangePlan.pair(remote, local), src_backing, dst_backing, expected
    )


def copy_bytes(src, dst, sizes):
    for origin, target, size in zip(
        src.tolist(), dst.tolist(), sizes.tolist(), strict=True
    ):
        ctypes.memmove(target, origin, size)
