# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-process IPC copies, RDMA dispatch and GPU write-completion reporting."""

import ctypes
import hashlib
import os
import secrets
import socket
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.distributed import get_dp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.simple_kv_offload.cuda_mem_ops import _resolve_max_batch_descriptors

from .async_load import AsyncReceives
from .data import CopyJob, PeerHandshake, PeerMemory, PeerMetadata, PeerWorkerMetadata
from .native import CREDENTIAL_BYTES, CleanupQueue
from .ranges import (
    GEOMETRY_VERSION,
    ByteRanges,
    RangePlan,
    cache_geometry,
    expand_geometry,
)
from .registry import PeerL1Config
from .session import Grant, release_grant
from .stats import PeerL1Stats

logger = init_logger(__name__)

if TYPE_CHECKING:
    from .rdma import RdmaReadMover


def _digest(*parts: object) -> str:
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def memory_description(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, peer_config: PeerL1Config
) -> PeerMemory:
    """Describe rank-local memory without opening or importing device handles."""
    transfer = vllm_config.kv_transfer_config
    assert transfer is not None and transfer.engine_id is not None
    rank = vllm_config.parallel_config.data_parallel_rank
    instance = hashlib.sha256(transfer.engine_id.encode()).hexdigest()[:24]
    layout = (
        KVCacheLayout[kv_cache_config.kv_cache_layout]
        if kv_cache_config.kv_cache_layout is not None
        else vllm_config.cache_config.get_resolved_kv_cache_layout()
    )
    geometry = cache_geometry(kv_cache_config)
    backing_bytes = max(
        (tensor.size for tensor in kv_cache_config.kv_cache_tensors), default=0
    )
    runs = expand_geometry(geometry, layout, kv_cache_config.num_blocks, backing_bytes)
    compatibility = _digest(
        peer_config.kv_compatibility_id or vllm_config.model_config.model,
        vllm_config.model_config.revision,
        vllm_config.model_config.dtype,
        layout.name,
        [(g.manager_config, g.kv_cache_specs) for g in kv_cache_config.kv_cache_groups],
        GEOMETRY_VERSION,
        tuple(tuple((r.layer, r.run_index, r.size) for r in group) for group in runs),
    )
    endpoint = (
        peer_config.endpoint(rank)
        if peer_config.instance_id
        else f"vllm-peer-l1/{instance}/{rank}"
    )
    epoch = secrets.randbits(63) + 1
    hash_settings = _digest(
        vllm_config.cache_config.prefix_caching_hash_algo,
        os.environ.get("PYTHONHASHSEED", "fixed"),
        resolve_kv_cache_block_sizes(kv_cache_config, vllm_config),
        kv_cache_config.cache_hit_alignment_tokens,
        vllm_config.num_hash_lookahead_tokens,
        vllm_config.num_reprefillable_tokens,
    )
    return PeerMemory(
        rank=rank,
        endpoint=endpoint,
        epoch=epoch,
        host=socket.gethostname(),
        compatibility=compatibility,
        num_blocks=kv_cache_config.num_blocks,
        geometry=geometry,
        handles={},
        instance_id=peer_config.instance_id or instance,
        kv_compatibility_id=peer_config.kv_compatibility_id,
        role=peer_config.role,
        layout=layout.name,
        backing_bytes=backing_bytes,
        hash_settings=hash_settings,
        lease_s=peer_config.lease_ms / 1000,
    )


def validated_members(
    gathered: list[PeerMemory | None], *, rank: int, derive_instance_id: bool
) -> list[PeerMemory]:
    """Validate the descriptions exchanged by one DP group."""
    members = []
    for member in gathered:
        if not isinstance(member, PeerMemory):
            raise RuntimeError("Peer L1 received an invalid member description")
        members.append(member)
    if {m.rank for m in members} != set(range(len(members))) or not 0 <= rank < len(
        members
    ):
        raise ValueError("Peer L1 requires a complete DP membership")
    if derive_instance_id:
        if any(m.kv_compatibility_id for m in members):
            raise ValueError("Peer ranks disagree on whether to derive the instance ID")
        # The gather defines this instance; engine IDs intentionally differ by DP rank.
        instance = next(m.instance_id for m in members if m.rank == 0)
        members = [replace(m, instance_id=instance) for m in members]
    local = next(m for m in members if m.rank == rank)
    for member in members:
        if member.compatibility != local.compatibility:
            raise ValueError(
                "Peer L1 KV geometry or model compatibility differs across ranks"
            )
        if (
            member.instance_id != local.instance_id
            or member.hash_settings != local.hash_settings
        ):
            raise ValueError(
                "Peer instance identity or prefix hash settings differ across ranks"
            )
        if member.role != local.role:
            raise ValueError(
                "Peer roles differ across ranks; use one role per instance"
            )
    return members


def exchange_handshake(
    local: PeerMemory,
    credential: bytes,
    *,
    derive_instance_id: bool,
    group: dist.ProcessGroup | None = None,
) -> PeerHandshake:
    """Exchange a credential only on the trusted memory-handle bootstrap."""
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
        raise RuntimeError("Peer L1 received an incomplete memory handshake")
    members = validated_members(
        [member for member, _ in entries],
        rank=local.rank,
        derive_instance_id=derive_instance_id,
    )
    secret = next(value for member, value in entries if member.rank == 0)
    if len(secret) != CREDENTIAL_BYTES or any(
        value and value != secret for _, value in entries
    ):
        raise ValueError("Peer L1 credentials differ across DP ranks")
    return PeerHandshake(members, secret)


class CompletionWatermark:
    """Track consecutive completed steps on the worker's model execution thread."""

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
    """Submit IPC copies from the model thread onto a dedicated copy stream.

    A native host callback releases source grants only after the copies finish;
    stream waits order GPU work without blocking the model thread.
    """

    def __init__(
        self,
        cleanup: CleanupQueue,
        stream: torch.cuda.Stream,
    ):
        if current_platform.is_rocm():
            _warn_if_rocm_copy_queue_shared()
        self.cleanup = cleanup
        self.stream = stream
        runtime = ctypes.CDLL(torch._C.__file__)
        name = (
            "hipLaunchHostFunc" if current_platform.is_rocm() else "cudaLaunchHostFunc"
        )
        function = getattr(runtime, name)
        function.argtypes = [ctypes.c_void_p] * 3
        function.restype = ctypes.c_int
        self._launch_host = function

    def submit(
        self,
        grants: list[Grant],
        copies: ByteRanges,
    ) -> torch.cuda.Event:
        """Order target reuse, copies and grant release; return a completion event.

        The current stream must cover all prior writers to the targets. Grants
        and imported source mappings must remain valid through completion.
        """
        node = 0
        for g in reversed(grants):
            node = self.cleanup.create(
                g.endpoint, g.epoch, g.reader, g.sequence, consumed=True, next_node=node
            )
        # A recycled target can still have speculative writes queued on the
        # model stream. Finish them before the copy stream overwrites that memory.
        previous = torch.cuda.Event()
        previous.record(torch.cuda.current_stream())
        done = torch.cuda.Event()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(previous)
            self.copy(copies)
            done.record(self.stream)
            if node:
                result = self._launch_host(
                    self.stream.cuda_stream, self.cleanup.callback_address, node
                )
                if result != 0:
                    raise RuntimeError(f"Peer L1 completion callback failed: {result}")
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
    """Warn unless the copy stream can get a high-priority hardware queue."""
    if os.environ.get("DEBUG_HIP_IGNORE_STREAM_PRIORITY") == "0" and (
        os.environ.get("ROCPROFILER_QUEUE_INTERPOSITION") == "1"
        or os.environ.get("HSA_TOOLS_DISABLE_REGISTER") == "1"
    ):
        return
    logger.warning(
        "Peer L1 copies may share a normal-priority HIP queue with other "
        "streams and delay them. Launch with DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 "
        "and ROCPROFILER_QUEUE_INTERPOSITION=1 before HIP initialization; "
        "legacy profiler interception drops hardware queue priority."
    )


class PeerWorker:
    """Own rank-local KV mappings and copy dispatch in the GPU worker process.

    Model-thread hooks submit IPC work and poll receive results. The RDMA I/O
    thread posts reads only after the model thread's target-write fence.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        *,
        peer_config: PeerL1Config,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.peer_config = peer_config
        if (
            self.peer_config.instance_id
            and vllm_config.cache_config.prefix_caching_hash_algo.startswith("xxhash")
            and not os.environ.get("PYTHONHASHSEED")
        ):
            raise ValueError("Cross-instance xxhash requires a shared PYTHONHASHSEED")
        self.rank = vllm_config.parallel_config.data_parallel_rank
        self._cleanup: CleanupQueue | None = None
        self._stats = PeerL1Stats()
        self._receives = AsyncReceives(self._release, self._stats, self._retire)
        self._rdma: RdmaReadMover | None = None
        self._async_jobs: list[CopyJob] = []
        self._async_step_submitted = 0
        # Raw copy pointers do not retain imported IPC mappings. Keep them
        # alive until close() has synchronized the copy stream.
        self._imported_storages: dict[int, torch.UntypedStorage] = {}
        self._members: dict[int, PeerMemory] = {}
        self._ipc_plans: dict[int, RangePlan] = {}
        self._watermark = CompletionWatermark()
        self._handshake: PeerHandshake | None = None
        self._stream: torch.cuda.Stream | None = None
        self._storage: torch.UntypedStorage | None = None
        self._mover: IpcCopier | None = None

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Register backing storage and exchange handles on the worker startup thread.

        This can block on the native build, RDMA setup and the DP collective.
        All participating ranks must call with compatible KV allocations.
        """
        if not kv_caches:
            raise ValueError("Peer L1 requires a device KV cache")
        storages = {
            tensor.untyped_storage().data_ptr(): tensor.untyped_storage()
            for tensor in kv_caches.values()
        }
        if len(storages) != 1:
            raise ValueError("Peer L1 requires one shared device backing allocation")
        self._storage = next(iter(storages.values()))
        if self._storage.device.type != "cuda":
            raise ValueError("Peer L1 IPC requires CUDA or ROCm device memory")
        device = torch.accelerator.current_device_index()
        world = self.vllm_config.parallel_config.data_parallel_size
        local = memory_description(
            self.vllm_config, self.kv_cache_config, self.peer_config
        )
        if local.backing_bytes > self._storage.nbytes():
            raise ValueError("Peer L1 KV geometry exceeds the actual storage")
        if self.peer_config.instance_id:
            from .rdma import RdmaReadMover

            self._rdma = RdmaReadMover(
                self.peer_config,
                self._storage,
                local,
            )
        handles = {
            rank: self._storage._share_cuda_()
            for rank in range(world)
            if rank != self.rank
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
        self.peer_config = replace(self.peer_config, credential=handshake.credential)
        self._cleanup = CleanupQueue(credential=handshake.credential)
        local = next(m for m in members if m.rank == self.rank)
        self._stream = torch.cuda.Stream(device=device, priority=-1)
        self._mover = IpcCopier(self._cleanup, self._stream)
        for member in members:
            self._import_peer(member, local, device)
        self._handshake = PeerHandshake(
            [replace(m, handles={}) for m in members], handshake.credential
        )

    def _import_peer(self, member: PeerMemory, local: PeerMemory, device: int) -> None:
        if member.host != local.host and self._rdma is None:
            raise ValueError(
                "Peer L1 requires all DP workers on the same host "
                "unless RDMA is configured"
            )
        self._members[member.rank] = member
        if member.rank == self.rank:
            return
        if member.host != local.host:
            if not member.rdma:
                raise ValueError("Remote DP worker has no RDMA memory session")
            return
        self._ipc_plans[member.rank] = RangePlan.pair(member, local)
        handle = member.handles[self.rank]
        storage = torch.UntypedStorage._new_shared_cuda(device, *handle[1:])
        if member.backing_bytes > storage.nbytes():
            raise ValueError("Peer L1 KV geometry exceeds the imported storage")
        self._imported_storages[member.rank] = storage

    def get_handshake_metadata(self) -> PeerHandshake | None:
        return self._handshake

    def start_load_kv(self, meta: PeerMetadata) -> None:
        """Enqueue IPC copies and save RDMA jobs on the model execution thread.

        Targets must already be allocated. IPC inserts a current-stream wait;
        RDMA submission waits until `wait_for_save` records the step's last writer.
        """
        assert self._storage is not None
        local_base = self._storage.data_ptr()
        copies: list[ByteRanges] = []
        ipc_jobs = []
        self._async_jobs = []
        for job in meta.jobs:
            # Leased grants are submitted to RDMA after the step fence.
            if job.grant.lease_s is None:
                ipc_jobs.append(job)
            else:
                self._async_jobs.append(job)
        for job in ipc_jobs:
            assert isinstance(job.peer, int)
            remote = self._members[job.peer]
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
                owner_role=remote.role,
            )
        if ipc_jobs:
            assert self._mover is not None
            self._mover.submit(
                [job.grant for job in ipc_jobs], ByteRanges.join(copies).coalesce()
            )

    def wait_for_save(self, meta: PeerMetadata) -> None:
        """Fence all step writers and queue RDMA reads."""
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        self._watermark.record(meta.step, event.query)
        # A repeated hook for the same step must not resubmit its RDMA jobs.
        if self._async_jobs and meta.step > self._async_step_submitted:
            assert self._rdma is not None
            for job in self._async_jobs:
                read = self._receives.add(job, self.peer_config.timeout_s)
                self._rdma.submit(read, event.query)
        self._async_jobs.clear()
        self._async_step_submitted = max(self._async_step_submitted, meta.step)

    def build_connector_worker_meta(self) -> PeerWorkerMetadata | None:
        """Poll fences and return publication/quarantine updates without waiting."""
        advanced = self._watermark.advance()
        meta = self._receives.metadata(self._watermark.completed_step)
        if (
            advanced
            or meta.quarantined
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

    def _release(self, grant: Grant, consumed: bool) -> None:
        assert self._cleanup is not None
        release_grant(self._cleanup, grant, consumed)

    def _retire(self, identity: str) -> None:
        if self._rdma is not None:
            self._rdma.retire(identity)

    def get_stats(self) -> PeerL1Stats:
        return self._stats.clone_and_reset()

    def close(self) -> None:
        """Stop dispatch, synchronize IPC copies and release imported mappings.

        Call after model hooks stop. RDMA registrations and uncertain DMA
        resources may remain alive until process exit.
        """
        if self._rdma is not None:
            self._rdma.close()
        if self._stream is not None:
            self._stream.synchronize()
        if self._cleanup is not None:
            self._cleanup.close()
        self._imported_storages.clear()
