# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Three processes batch IPC reads from two owners and release their grants."""

from contextlib import ExitStack
from dataclasses import replace

import msgspec
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.v1.core.test_prefix_caching import make_request
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.peer_l1.utils import wait_until
from vllm.distributed.kv_events import BlockStored, KVEventBatch, ZmqEventPublisher
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import (
    PeerL1Config,
    feed_endpoint,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import PeerMemory
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.index import IndexResolver
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.owner import PeerOwner
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.placement import (
    ForwardedPlacement,
    PlacementReplica,
    PlacementSlot,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import (
    ByteRanges,
    RangePlan,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    MANIFEST_VERSION,
    Manifest,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    Granted,
    OwnerServer,
    ReaderChannel,
    ipc_endpoint,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.stats import PeerL1Stats
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
    IpcCopier,
    exchange_handshake,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig


def _copy_rank(rank, rendezvous, group_bytes, options):
    device = rank % 2
    torch.accelerator.set_device_index(device)
    world = 3
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    block_ids = torch.arange(32, dtype=torch.int64, device=f"cuda:{device}")[:, None]
    block_bytes = max(group_bytes)
    columns = torch.arange(block_bytes // 8, dtype=torch.int64, device=f"cuda:{device}")
    source = ((rank << 50) + (block_ids << 32) + columns).contiguous()
    torch.accelerator.synchronize()
    storage = source.untyped_storage()
    config = PeerL1Config.from_options(options)
    private = ipc_endpoint()
    local = PeerMemory(
        rank,
        config.endpoint(rank) if options else private,
        f"tcp://127.0.0.1:{config.port + world + rank}",
        rank + 1,
        "local",
        "ipc-test",
        32,
        tuple((((0, block_bytes, length),),) for length in group_bytes),
        {peer: storage._share_cuda_() for peer in range(world) if peer != rank},
        backing_bytes=storage.nbytes(),
        instance_id="ipc-test",
        ipc_endpoint=private if options else "",
    )
    handshake = exchange_handshake(local, config.credential, group=dist.group.WORLD)
    members = tuple(replace(m, handles={}, ipc_endpoint="") for m in handshake.members)
    group = new_kv_cache_group(
        ["kv"],
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16),
    )
    owner = PeerOwner(
        KVCacheConfig(32, [], [group]), (0,), pin_cap=16, stats=PeerL1Stats()
    )
    pool = BlockPool(32, enable_caching=True, hash_block_size=16)
    owner.bind(pool)
    owner.server = OwnerServer(
        private,
        local.epoch,
        handshake.credential,
        tcp_endpoint=local.endpoint if options else "",
        descriptor=msgspec.json.encode(members[rank]),
        members=msgspec.json.encode(
            Manifest(MANIFEST_VERSION, local.instance_id, members, world)
        ),
    )
    init_none_hash(sha256)
    request = make_request("source", list(range(129)), 16, sha256)
    blocks = pool.get_new_blocks(8)
    pool.cache_full_blocks(request, blocks, 0, 8, 16, 0)
    pool.free_blocks(blocks)
    owner.completed_step = 1
    peers = [(rank + offset) % world for offset in (1, 2)]
    imported = [
        torch.UntypedStorage._new_shared_cuda(
            device, *handshake.members[peer].handles[rank][1:]
        )
        for peer in peers
    ]
    stream = torch.cuda.Stream(priority=-1)
    mover = IpcCopier(stream)
    with ExitStack() as stack:
        stack.callback(dist.destroy_process_group)
        stack.callback(owner.close)
        if options:
            publisher = ZmqEventPublisher(
                rank, endpoint=f"tcp://*:{config.port + world}"
            )
            stack.callback(publisher.shutdown)
            table = PlacementReplica(len(peers))
            feed = ForwardedPlacement(feed_endpoint(config.index_endpoint), (0,))
            stack.callback(feed.close)
            sources = [members[p] for p in peers]
            slots = tuple(
                PlacementSlot(m.kv_events_endpoint, table, i)
                for i, m in enumerate(sources)
            )
            resolver = IndexResolver(config, members[rank], sources, feed, slots)
            resolver.start()
            stack.callback(resolver.close)
            event = BlockStored([rank], None, [], 1, None, "GPU", None, group_idx=0)

            def placed():
                publisher.publish(KVEventBatch(ts=0, events=[event]))
                ready = torch.tensor(
                    int(
                        all(
                            p in slot
                            for p, slot in zip(peers, table.slots, strict=True)
                        )
                    )
                )
                dist.all_reduce(ready, op=dist.ReduceOp.MIN)
                return ready.item()

            wait_until(placed, timeout=60)
        channels = []
        sequences = []
        replies = {}
        for i, peer in enumerate(peers):
            member = handshake.members[peer]
            channel = ReaderChannel(
                member.ipc_endpoint or member.endpoint,
                member.epoch,
                (local.instance_id, local.rank, local.epoch),
                handshake.credential,
                lambda: None,
            )
            stack.callback(channel.close)
            channels.append(channel)
            sequences.append(
                channel.acquire(
                    [(h, 0) for h in request.block_hashes[i * 4 : i * 4 + 4]]
                )
            )

        def granted():
            owner.serve()
            for i, (ch, seq) in enumerate(zip(channels, sequences)):
                ch.drain()
                if reply := ch.collect(seq):
                    assert isinstance(reply, Granted)
                    replies[i] = reply.block_ids
            return len(replies) == 2 and all(block.ref_cnt == 1 for block in blocks)

        wait_until(granted)
        assert replies == {0: (1, 2, 3, 4), 1: (5, 6, 7, 8)}
        dist.barrier()
        source[17:25].fill_(-1)
        copies = []
        for i, peer in enumerate(peers):
            plan = RangePlan.pair(handshake.members[peer], local)
            ranges = plan.ranges(
                [(b % len(group_bytes), b, b + 16) for b in replies[i]]
            )
            copies.append(
                ByteRanges(
                    ranges.source + imported[i].data_ptr(),
                    ranges.target + storage.data_ptr(),
                    ranges.sizes,
                )
            )
        transfer = mover.submit(ByteRanges.join(copies))
        for block_id in range(1, 9):
            peer = peers[(block_id - 1) // 4]
            words = group_bytes[block_id % len(group_bytes)] // 8
            expected = (peer << 50) + (block_id << 32) + columns[:words]
            assert torch.equal(source[block_id + 16, :words], expected)
            assert torch.all(source[block_id + 16, words:] == -1)
        wait_until(transfer.query)
        for ch, seq in zip(channels, sequences):
            ch.cleanup(seq)

        def released():
            owner.serve()
            return all(block.ref_cnt == 0 for block in blocks)

        wait_until(released)
        dist.barrier()
        stream.synchronize()


@pytest.mark.distributed
def test_three_rank_ipc_copies_and_release(tmp_path, peer_options):
    rendezvous = f"file://{tmp_path}/gloo"
    mp.spawn(
        _copy_rank,
        args=(
            rendezvous,
            (1160640, 1160640, 1315008, 1017792, 1244160),
            peer_options,
        ),
        nprocs=3,
        join=True,
    )


def _descriptor_rank(rank):
    torch.accelerator.set_device_index(rank)
    stream = torch.cuda.Stream(priority=-1)
    try:
        source = torch.arange(8193, device="cuda", dtype=torch.int64)
        target = torch.full_like(source, -1)
        mover = IpcCopier(stream)
        transfer = mover.submit(
            ByteRanges.from_ranges(
                [
                    (source.data_ptr() + i * 8, target.data_ptr() + i * 8, 8)
                    for i in range(source.numel())
                ]
            ),
        )
        assert torch.equal(source, target)
        wait_until(transfer.query)
    finally:
        stream.synchronize()


@pytest.mark.distributed
def test_descriptor_limit_splits_copy(monkeypatch):
    """Use a fresh process so CUDA and HIP resolve the cap before their first copy."""
    monkeypatch.setenv("VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS", "8192")
    mp.spawn(_descriptor_rank, nprocs=1, join=True)
