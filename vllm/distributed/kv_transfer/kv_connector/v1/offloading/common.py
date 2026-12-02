# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.core.kv_cache_utils import (
    partial_hash_hits_enabled,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import LoadStoreSpec, OffloadKey, StoreTrigger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

ReqId = str


def model_runner_writes_before_store(
    kv_cache_config: KVCacheConfig,
    vllm_config: "VllmConfig",
) -> bool:
    """Whether the model runner writes a reused block before a store reads it.

    It writes a new block when the KV cache needs zeroing, and it copies a
    block at a prefix-cache hit that ends inside it (CoW). Both run on the
    compute stream, before a store copy of that block is submitted.

    Args:
        kv_cache_config: the KV cache layout of this engine.
        vllm_config: the engine config.

    Returns:
        True when a store copy of a reused block must wait for the compute
        stream's current position.

    """
    if kv_cache_config.needs_kv_cache_zeroing:
        return True
    hash_block_size = kv_cache_config.hash_block_size
    if hash_block_size is None:
        _, hash_block_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    # The coordinator decides partial hash hits, and with them copy-on-write,
    # over every group (`HybridKVCacheCoordinator.enable_partial_hash_hits`).
    # An enabled hit can land on any prefix-cacheable group, and the
    # coordinator also requires every group's manager to support fine-grained
    # lookups, so ask the same question with the same manager classes.
    return partial_hash_hits_enabled(
        kv_cache_config.kv_cache_groups,
        hash_block_size,
        vllm_config.parallel_config.decode_context_parallel_size,
        [group.manager_cls for group in kv_cache_config.kv_cache_groups],
    )


def store_lag(vllm_config: "VllmConfig") -> int:
    """How many steps old a step's data must be to copy without a fence.

    The engine queue holds `max_concurrent_batches` steps: when it schedules
    step K, it already received the output of step K - lag, so the forward that
    wrote that step's data is done. A drafter runs after that output, so its KV
    writes need one more step.
    """
    lag = vllm_config.max_concurrent_batches
    if vllm_config.speculative_config is not None:
        lag += 1
    return lag


@dataclass(slots=True)
class DirectionalTransferStats:
    bytes: int = 0
    time: float = 0.0
    sizes: list[int | float] = field(default_factory=list)

    def aggregate(
        self, other: "DirectionalTransferStats"
    ) -> "DirectionalTransferStats":
        return DirectionalTransferStats(
            bytes=self.bytes + other.bytes,
            time=self.time + other.time,
            sizes=[*self.sizes, *other.sizes],
        )

    def record(self, num_bytes: int, time: float) -> None:
        self.bytes += num_bytes
        self.time += time
        self.sizes.append(num_bytes)

    def is_empty(self) -> bool:
        return self.bytes == 0 and self.time == 0.0 and not self.sizes


@dataclass(slots=True)
class TransferStats:
    load: DirectionalTransferStats = field(default_factory=DirectionalTransferStats)
    store: DirectionalTransferStats = field(default_factory=DirectionalTransferStats)

    def aggregate(self, other: "TransferStats") -> "TransferStats":
        return TransferStats(
            load=self.load.aggregate(other.load),
            store=self.store.aggregate(other.store),
        )

    def is_empty(self) -> bool:
        return self.load.is_empty() and self.store.is_empty()


@dataclass(slots=True)
class TransferJob:
    """A transfer job bundling request context with transfer spec.

    Used for both loads and stores, keyed by scheduler-assigned job ID.
    The worker reports the job ID back when the transfer finishes,
    and the scheduler processes the completion.
    """

    req_id: ReqId
    src_spec: LoadStoreSpec
    dst_spec: LoadStoreSpec
    # Store only: the scheduler step that wrote the data this job copies, or
    # `None` when the data was written outside this engine (a completed load).
    record_step: int | None
    # Load only: completed before this step's forward pass.
    sync: bool = False


@dataclass(slots=True)
class TransferJobStatus:
    """Tracks scheduler-side state for a single transfer job."""

    req_id: ReqId
    # Number of workers still pending. Starts at num_workers,
    # decremented as each worker reports completion. Job is done at 0.
    pending_count: int
    # Offload keys this job covers, in prefix order; passed to
    # manager.complete_*().
    keys: tuple[OffloadKey, ...]
    is_store: bool
    # Unlike an async load, store jobs may be created next to it.
    is_sync_load: bool = False
    failed: bool = False
    # Store source blocks fenced after the request finishes.
    deferred_fence_block_ids: list[int] | None = None
    # Store source blocks fenced when the transfer is created.
    fenced_block_ids: list[int] | None = None
    # The trigger of the handler that made a store job. The scheduler sets it.
    trigger: StoreTrigger | None = None


@dataclass
class OffloadingConnectorMetadata(KVConnectorMetadata):
    # Keyed by scheduler-assigned job IDs.
    load_jobs: dict[int, TransferJob]
    store_jobs: dict[int, TransferJob]
    jobs_to_flush: set[int] | None = None
    # False until every worker reported ready under async_init.
    offloading_enabled: bool = True
    # The engine step this metadata was built for, counting engine steps.
    # 0 when the metadata was not built by a scheduler step.
    current_step: int = 0


@dataclass
class OffloadingWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> Scheduler metadata for completed transfer jobs.

    Each worker reports {job_id: 1} for newly completed transfer jobs
    (load or store). aggregate() sums counts across workers within a step.
    The scheduler accumulates across steps and processes
    a transfer completion only when count reaches num_workers.
    """

    completed_jobs: dict[int, int] = field(default_factory=dict)
    failed_jobs: set[int] = field(default_factory=set)
    transfer_stats: TransferStats = field(default_factory=TransferStats)
    # Ranks of workers that became ready, under async_init. Each reports once.
    ready_ranks: set[int] = field(default_factory=set)

    def mark_completed(self, job_id: int, success: bool = True) -> None:
        """Record a transfer job completion from this worker."""
        self.completed_jobs[job_id] = 1
        if not success:
            self.failed_jobs.add(job_id)

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        assert isinstance(other, OffloadingWorkerMetadata)

        merged = dict(self.completed_jobs)
        for job_id, v in other.completed_jobs.items():
            merged[job_id] = merged.get(job_id, 0) + v

        return OffloadingWorkerMetadata(
            completed_jobs=merged,
            failed_jobs=self.failed_jobs | other.failed_jobs,
            transfer_stats=self.transfer_stats.aggregate(other.transfer_stats),
            ready_ranks=self.ready_ranks | other.ready_ranks,
        )
