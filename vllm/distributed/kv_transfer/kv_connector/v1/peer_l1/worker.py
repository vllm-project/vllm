# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy peer KV blocks and report completed steps to the scheduler."""

import hashlib
import os
import secrets
import socket
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.distributed import get_dp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import (
    resolve_kv_cache_block_sizes,
    resolve_none_hash_seed,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.simple_kv_offload.cuda_mem_ops import _resolve_max_batch_descriptors

from .async_load import AsyncReceives
from .config import PeerL1Config, kv_events_endpoint
from .data import PeerHandshake, PeerMemory, PeerMetadata, PeerWorkerMetadata
from .ranges import GEOMETRY_VERSION, ByteRanges, RangePlan, expand_geometry
from .session import CREDENTIAL_BYTES, ipc_endpoint
from .stats import PeerL1Stats

logger = init_logger(__name__)
_DEFAULT_CONFIG = PeerL1Config()

if TYPE_CHECKING:
    from .rdma import RdmaReadMover


def _digest(*parts: object) -> str:
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def memory_descriptor(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    kv_caches: KVCacheViews,
    peer_config: PeerL1Config = _DEFAULT_CONFIG,
) -> PeerMemory:
    transfer = vllm_config.kv_transfer_config
    assert transfer is not None and transfer.engine_id is not None
    rank = vllm_config.parallel_config.data_parallel_rank
    layout = (
        KVCacheLayout[kv_cache_config.kv_cache_layout]
        if kv_cache_config.kv_cache_layout is not None
        else vllm_config.cache_config.get_resolved_kv_cache_layout()
    )
    spans = kv_caches.memory.layer_spans
    geometry = tuple(
        tuple(
            tuple((s.offset, s.block_stride, s.length) for s in spans[name])
            for name in group.kv_cache_specs
        )
        if group.enable_kv_transfer and group.prefix_cacheable
        else ()
        for group in kv_cache_config.kv_cache_groups
    )
    backing_bytes = kv_caches.memory.base_tensors[0].nbytes
    runs = expand_geometry(geometry, layout, kv_cache_config.num_blocks, backing_bytes)
    compatibility = _digest(
        peer_config.kv_compatibility_id or vllm_config.model_config.model,
        vllm_config.model_config.revision,
        vllm_config.model_config.dtype,
        layout.name,
        [(g.manager_config, g.kv_cache_specs) for g in kv_cache_config.kv_cache_groups],
        GEOMETRY_VERSION,
        kv_caches.kernel_block_sizes,
        tuple(tuple((r.layer, r.run_index, r.size) for r in group) for group in runs),
    )
    epoch = secrets.randbits(63) + 1
    algo = vllm_config.cache_config.prefix_caching_hash_algo
    hash_settings = _digest(
        algo,
        resolve_none_hash_seed(get_hash_fn_by_name(algo)),
        resolve_kv_cache_block_sizes(kv_cache_config, vllm_config),
        kv_cache_config.cache_hit_alignment_tokens,
        vllm_config.num_hash_lookahead_tokens,
        vllm_config.num_reprefillable_tokens,
    )
    return PeerMemory(
        rank=rank,
        endpoint=peer_config.endpoint(rank) if peer_config.host else ipc_endpoint(),
        ipc_endpoint=ipc_endpoint() if peer_config.host else "",
        kv_events_endpoint=kv_events_endpoint(vllm_config, peer_config.host),
        epoch=epoch,
        host=socket.gethostname(),
        compatibility=compatibility,
        num_blocks=kv_cache_config.num_blocks,
        geometry=geometry,
        handles={},
        instance_id=peer_config.instance_id or transfer.engine_id,
        kv_compatibility_id=peer_config.kv_compatibility_id,
        role=peer_config.role,
        layout=layout.name,
        backing_bytes=backing_bytes,
        hash_settings=hash_settings,
    )


def validated_members(
    gathered: list[PeerMemory | None], *, rank: int, derive_instance_id: bool = False
) -> list[PeerMemory]:
    members = []
    for member in gathered:
        if not isinstance(member, PeerMemory):
            raise RuntimeError(
                "Peer L1 DP handshake contains an invalid member description."
            )
        members.append(member)
    if {m.rank for m in members} != set(range(len(members))) or not 0 <= rank < len(
        members
    ):
        raise ValueError("Peer L1 DP handshake must include every rank exactly once.")
    if derive_instance_id:
        if any(m.kv_compatibility_id for m in members):
            raise ValueError(
                "Peer L1 ranks disagree on whether to derive the instance ID."
            )
        # The gather defines this instance; engine IDs intentionally differ by DP rank.
        instance = next(m.instance_id for m in members if m.rank == 0)
        members = [replace(m, instance_id=instance) for m in members]
    local = next(m for m in members if m.rank == rank)
    for member in members:
        if member.compatibility != local.compatibility:
            raise ValueError(
                "Peer L1 KV geometry or model compatibility differs across ranks."
            )
        if (
            member.instance_id != local.instance_id
            or member.hash_settings != local.hash_settings
        ):
            raise ValueError(
                "Peer L1 instance IDs or prefix hash settings differ across ranks."
            )
        if member.role != local.role:
            raise ValueError("role must be the same on all ranks in an instance.")
    return members


def exchange_handshake(
    local: PeerMemory,
    credential: bytes = b"",
    *,
    derive_instance_id: bool = False,
    group: dist.ProcessGroup | None = None,
) -> PeerHandshake:
    proposed = credential or (
        secrets.token_bytes(CREDENTIAL_BYTES) if local.rank == 0 else b""
    )
    world = dist.get_world_size(group) if group is not None else 1
    gathered: list[tuple[PeerMemory, bytes] | None] = [None] * world
    if world > 1:
        dist.all_gather_object(gathered, (local, proposed), group=group)
    else:
        gathered = [(local, proposed)]
    entries = [item for item in gathered if item is not None]
    if len(entries) != world:
        raise RuntimeError("Peer L1 memory handshake is missing a DP rank.")
    members = validated_members(
        [member for member, _ in entries],
        rank=local.rank,
        derive_instance_id=derive_instance_id,
    )
    secret = next(value for member, value in entries if member.rank == 0)
    if len(secret) != CREDENTIAL_BYTES or any(
        value and value != secret for _, value in entries
    ):
        raise ValueError("Peer L1 credentials differ across DP ranks.")
    return PeerHandshake(members, secret)


class StepEvents:
    """Track the last consecutive step whose GPU writes have completed."""

    def __init__(self):
        self._events: deque[tuple[int, Callable[[], bool]]] = deque()
        self.completed_step = 0

    def record(self, step: int, query: Callable[[], bool]) -> None:
        self._events.append((step, query))

    def advance(self) -> bool:
        completed = self.completed_step
        while self._events and self._events[0][1]():
            completed = self._events.popleft()[0]
        if completed <= self.completed_step:
            return False
        self.completed_step = completed
        return True


class IpcCopier:
    """Submit IPC copies on a dedicated stream."""

    def __init__(self, stream: torch.cuda.Stream):
        if current_platform.is_rocm():
            _warn_if_rocm_copy_queue_shared()
        self.stream = stream

    def submit(self, copies: ByteRanges) -> torch.cuda.Event:
        # A recycled target can still have speculative writes queued on the
        # model stream. Finish them before the copy stream overwrites that memory.
        previous = torch.cuda.Event()
        previous.record(torch.cuda.current_stream())
        done = torch.cuda.Event()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(previous)
            self.copy(copies)
            done.record(self.stream)
        torch.cuda.current_stream().wait_event(done)
        return done

    @staticmethod
    def copy(copies: ByteRanges) -> None:
        count = len(copies.sizes)
        max_batch = _resolve_max_batch_descriptors() or max(1, count)
        for start in range(0, count, max_batch):
            ops.swap_blocks_batch(
                *(
                    torch.from_numpy(col)
                    for col in copies.slice(start, start + max_batch)
                )
            )


def _warn_if_rocm_copy_queue_shared() -> None:
    if os.environ.get("DEBUG_HIP_IGNORE_STREAM_PRIORITY") == "0" and (
        os.environ.get("ROCPROFILER_QUEUE_INTERPOSITION") == "1"
        or os.environ.get("HSA_TOOLS_DISABLE_REGISTER") == "1"
    ):
        return
    logger.warning(
        "Peer L1 copies can delay streams sharing a normal-priority HIP queue. Legacy "
        "profiler interception drops hardware queue priority. Set "
        "DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 and ROCPROFILER_QUEUE_INTERPOSITION=1 "
        "before HIP initialization."
    )


class PeerWorker:
    """The model thread submits IPC copies and checks receive results.

    A separate I/O thread posts RDMA reads once the target writes finish.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        *,
        peer_config: PeerL1Config = _DEFAULT_CONFIG,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.peer_config = peer_config
        if (
            vllm_config.cache_config.prefix_caching_hash_algo.startswith("xxhash")
            and "PYTHONHASHSEED" not in os.environ
        ):
            raise ValueError(
                "Peer L1 ranks cannot share blocks with per-process xxhash seeds. "
                "Set PYTHONHASHSEED to the same value on every rank or use sha256."
            )
        self.rank = vllm_config.parallel_config.data_parallel_rank
        self._stats = PeerL1Stats()
        self._receives = AsyncReceives(self._stats, self._retire)
        self._rdma: RdmaReadMover | None = None
        self._received_at: float | None = None
        self._async_step = 0
        # Raw copy pointers do not retain imported IPC mappings. Keep them
        # alive until close() has synchronized the copy stream.
        self._imported_storages: dict[int, torch.UntypedStorage] = {}
        self._ipc_plans: dict[int, RangePlan] = {}
        self._step_events = StepEvents()
        self._handshake: PeerHandshake | None = None
        self._stream: torch.cuda.Stream | None = None
        self._storage: torch.UntypedStorage | None = None
        self._mover: IpcCopier | None = None

    def register_kv_caches(self, kv_caches: KVCacheViews) -> None:
        memory = kv_caches.memory
        if len(memory.base_tensors) != 1:
            raise ValueError("PeerL1Connector requires one device KV pool.")
        (base,) = memory.base_tensors
        (regions,) = memory.registration_tensors
        storage = base.untyped_storage()
        # IPC exports and RDMA registers the storage, and offsets count from its start.
        if (
            len(regions) != 1
            or regions[0] is not base
            or base.storage_offset() != 0
            or base.nbytes != storage.nbytes()
        ):
            raise ValueError(
                "PeerL1Connector requires a KV pool backed by one whole allocation."
            )
        if storage.device.type != "cuda":
            raise ValueError(
                "PeerL1Connector requires CUDA or ROCm device memory for IPC."
            )
        device = torch.accelerator.current_device_index()
        world = self.vllm_config.parallel_config.data_parallel_size
        local = memory_descriptor(
            self.vllm_config, self.kv_cache_config, kv_caches, self.peer_config
        )
        self._storage = storage
        if self.peer_config.instance_id:
            from .rdma import RdmaReadMover

            self._rdma = RdmaReadMover(self.peer_config, storage, local)
        handles = {
            rank: storage._share_cuda_() for rank in range(world) if rank != self.rank
        }
        local = replace(local, handles=handles)
        if self._rdma is not None:
            local = replace(
                local,
                rdma=self._rdma.advertisement,
                rdma_transport=self._rdma.transport.name,
            )
        handshake = exchange_handshake(
            local,
            self.peer_config.credential,
            derive_instance_id=not self.peer_config.instance_id,
            group=get_dp_group().cpu_group if world > 1 else None,
        )
        members = handshake.members
        local = next(m for m in members if m.rank == self.rank)
        self._stream = torch.cuda.Stream(device=device, priority=-1)
        self._mover = IpcCopier(self._stream)
        for member in members:
            self._import_peer(member, local, device)
        self._handshake = PeerHandshake(
            [replace(m, handles={}) for m in members], handshake.credential
        )

    def _import_peer(self, member: PeerMemory, local: PeerMemory, device: int) -> None:
        if member.host != local.host and self._rdma is None:
            raise ValueError(
                "PeerL1Connector requires RDMA when DP workers run on different hosts."
            )
        if member.rank == self.rank:
            return
        if member.host != local.host:
            if not member.rdma:
                raise ValueError("Peer L1 remote DP worker has no RDMA memory session.")
            return
        self._ipc_plans[member.rank] = RangePlan.pair(member, local)
        handle = member.handles[self.rank]
        storage = torch.UntypedStorage._new_shared_cuda(device, *handle[1:])
        if member.backing_bytes > storage.nbytes():
            raise ValueError("Peer L1 KV geometry exceeds the imported storage.")
        self._imported_storages[member.rank] = storage

    def get_handshake_metadata(self) -> PeerHandshake | None:
        return self._handshake

    def bind(self, meta: PeerMetadata) -> None:
        # A leased read's deadline starts when its step arrives, before the forward.
        if meta.step > self._async_step and any(j.grant is not None for j in meta.jobs):
            self._async_step = meta.step
            self._received_at = monotonic()

    def start_load_kv(self, meta: PeerMetadata) -> None:
        assert self._storage is not None
        local_base = self._storage.data_ptr()
        copies: list[ByteRanges] = []
        for job in meta.jobs:
            if job.grant is not None:
                assert self._rdma is not None
                continue
            source_base = self._imported_storages[job.peer].data_ptr()
            ranges = self._ipc_plans[job.peer].ranges(job.blocks)
            copies.append(
                ByteRanges(
                    ranges.source + source_base,
                    ranges.target + local_base,
                    ranges.sizes,
                )
            )
            self._stats.inc(
                "worker_copy_bytes",
                int(ranges.sizes.sum()),
                transport="ipc",
                owner_role="full",
            )
        if copies:
            assert self._mover is not None
            self._mover.submit(ByteRanges.join(copies).coalesce())

    def wait_for_save(self, meta: PeerMetadata) -> None:
        # Record after all step writers, including speculative draft writes.
        step_event = torch.cuda.Event()
        step_event.record(torch.cuda.current_stream())
        self._step_events.record(meta.step, step_event.query)
        if self._received_at is not None and meta.step == self._async_step:
            assert self._rdma is not None
            for job in meta.jobs:
                if job.grant is not None:
                    read = self._receives.add(
                        job, self.peer_config.timeout_s, self._received_at
                    )
                    self._rdma.submit(read, step_event.query)
            self._received_at = None

    def build_connector_worker_meta(self) -> PeerWorkerMetadata | None:
        advanced = self._step_events.advance()
        meta = self._receives.metadata(self._step_events.completed_step)
        if (
            advanced
            or meta.quarantined
            or meta.retired
            or meta.drained
            or meta.failed_peers
            or meta.successful_peers
        ):
            return meta
        return None

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        return self._receives.poll(finished_req_ids)

    def _retire(self, read_id: str) -> None:
        if self._rdma is not None:
            self._rdma.retire(read_id)

    def get_stats(self) -> PeerL1Stats:
        return self._stats.clone_and_reset()

    def close(self) -> None:
        if self._rdma is not None:
            self._rdma.close()
        if self._stream is not None:
            self._stream.synchronize()
        self._imported_storages.clear()
