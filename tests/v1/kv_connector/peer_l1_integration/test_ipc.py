# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Three processes batch IPC reads from two owners and release their grants."""

import secrets
from dataclasses import replace
from uuid import uuid4

import msgspec
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.v1.kv_connector.unit.peer_l1.utils import wait_until
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import PeerL1Config
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import PeerMemory
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.index import IndexResolver
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    CleanupQueue,
    NativeOwner,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import ByteRanges
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    MANIFEST_VERSION,
    Manifest,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    OwnerTransportError,
    make_peer_key,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
    IpcCopier,
    exchange_handshake,
)


def _copy_rank(rank, rendezvous, endpoint_prefix, group_bytes, options):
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
    endpoint = config.endpoint(rank) if options else f"{endpoint_prefix}/{rank}"
    local = PeerMemory(
        rank,
        endpoint,
        rank + 1,
        "local",
        "ipc-test",
        32,
        ((),),
        {peer: storage._share_cuda_() for peer in range(world) if peer != rank},
        instance_id=endpoint_prefix,
    )
    handshake = exchange_handshake(
        local, config.credential, derive_instance_id=True, group=dist.group.WORLD
    )
    cleanup = CleanupQueue(credential=handshake.credential)
    owner = NativeOwner(
        local.endpoint, local.epoch, 32, pin_window=16, credential=handshake.credential
    )
    peers = [(rank + offset) % world for offset in (1, 2)]
    imported = [
        torch.UntypedStorage._new_shared_cuda(
            device, *handshake.members[peer].handles[rank][1:]
        )
        for peer in peers
    ]
    stream = torch.cuda.Stream(priority=-1)
    mover = IpcCopier(cleanup, stream)
    peer_keys = [make_peer_key(bytes([i])) for i in range(1, 9)]
    owner.publish(peer_keys, list(range(1, 9)))
    outsider = CleanupQueue(credential=bytes(32))
    try:
        with pytest.raises(OwnerTransportError):
            NativeOwnerChannel(
                owner.endpoint, owner.epoch, 999, outsider
            ).acquire_exact(peer_keys[:1])
        assert owner.refs == 0
    finally:
        outsider.close()
    dist.barrier()
    channels = [
        NativeOwnerChannel(
            handshake.members[peer].endpoint, peer + 1, rank + 10, cleanup
        )
        for peer in peers
    ]
    resolver = None
    try:
        if options:
            members = tuple(replace(m, handles={}) for m in handshake.members)
            owner.set_descriptors(
                msgspec.json.encode(members[rank]),
                msgspec.json.encode(
                    Manifest(
                        MANIFEST_VERSION, members[rank].instance_id, members, world
                    )
                ),
            )
            resolver = IndexResolver(config, members[rank], [members[p] for p in peers])
            resolver.start()

            def placed():
                view = resolver.snapshot()
                return (
                    view is not None
                    and view.feed is not None
                    and view.feed.query(peer_keys).all()
                    and view.feed.take_feed_frames() > 0
                )

            wait_until(placed, timeout=60)
        first = channels[0].acquire_exact(peer_keys[:4])
        second = channels[1].acquire_exact(peer_keys[4:])
        assert first is not None and second is not None
        grants = [first, second]
        source[17:25].fill_(-1)
        transfer = mover.submit(
            grants,
            ByteRanges.from_ranges(
                [
                    (
                        imported[(block_id - 1) // 4].data_ptr()
                        + block_id * block_bytes,
                        storage.data_ptr() + (block_id + 16) * block_bytes,
                        group_bytes[block_id % len(group_bytes)],
                    )
                    for block_id in range(1, 9)
                ]
            ),
        )
        for block_id in range(1, 9):
            peer = peers[(block_id - 1) // 4]
            words = group_bytes[block_id % len(group_bytes)] // 8
            expected = (peer << 50) + (block_id << 32) + columns[:words]
            assert torch.equal(source[block_id + 16, :words], expected)
            assert torch.all(source[block_id + 16, words:] == -1)
        wait_until(lambda: transfer.query() and not owner.refs and not cleanup.pending)
        dist.barrier()
    finally:
        if resolver is not None:
            resolver.close()
        stream.synchronize()
        cleanup.close()
        owner.close()
        del mover, imported
        dist.destroy_process_group()


@pytest.mark.distributed
def test_three_rank_ipc_copies_and_callback_release(tmp_path, peer_options):
    rendezvous = f"file://{tmp_path}/gloo"
    mp.spawn(
        _copy_rank,
        args=(
            rendezvous,
            f"vllm-peer-l1/bytes/{uuid4().hex}",
            (1160640, 1160640, 1315008, 1017792, 1244160),
            peer_options,
        ),
        nprocs=3,
        join=True,
    )


def _descriptor_rank(rank):
    torch.accelerator.set_device_index(rank)
    credential = secrets.token_bytes(32)
    cleanup = CleanupQueue(credential=credential)
    owner = NativeOwner(
        f"vllm-peer-l1/chunks/{uuid4().hex}", 1, 8, pin_window=4, credential=credential
    )
    stream = torch.cuda.Stream(priority=-1)
    try:
        peer_key = make_peer_key(b"chunked")
        owner.publish([peer_key], [1])
        channel = NativeOwnerChannel(owner.endpoint, 1, 42, cleanup)
        grant = channel.acquire_exact([peer_key])
        assert grant is not None
        assert owner.absorb()[0] == [1]
        source = torch.arange(8193, device="cuda", dtype=torch.int64)
        target = torch.full_like(source, -1)
        mover = IpcCopier(cleanup, stream)
        transfer = mover.submit(
            [grant],
            ByteRanges.from_ranges(
                [
                    (source.data_ptr() + i * 8, target.data_ptr() + i * 8, 8)
                    for i in range(source.numel())
                ]
            ),
        )
        assert torch.equal(source, target)
        wait_until(lambda: transfer.query() and not owner.refs and not cleanup.pending)
        assert owner.absorb() == ([], [], [], [1])
    finally:
        stream.synchronize()
        cleanup.close()
        owner.close()


@pytest.mark.distributed
def test_descriptor_limit_splits_copy_and_releases_grant(monkeypatch):
    """Use a fresh process so CUDA and HIP resolve the cap before their first copy."""
    monkeypatch.setenv("VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS", "8192")
    mp.spawn(_descriptor_rank, nprocs=1, join=True)
