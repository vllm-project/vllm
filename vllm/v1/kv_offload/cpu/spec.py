# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import mmap
from typing import Any

import psutil
import torch
from typing_extensions import override

from vllm.distributed.device_communicators.shm_broadcast import check_shm_free_space
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadingHistogramMetadata,
    OffloadingManager,
    OffloadingMetricMetadata,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.common import CPUOffloadingInfo, CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.gpu_worker import (
    MIN_HOST_REGISTER_SAVED_BYTES,
    CPUOffloadingWorker,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    SharedOffloadRegion,
)

logger = init_logger(__name__)

_CHUNK_AGE_BUCKETS = (1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600, 14400, 86400)

# AMDGPU_RESERVE_MEM_LIMIT in drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c
_KFD_RESERVE_MEM_LIMIT = 3 << 29
_KFD_NO_SYSTEM_MEM_LIMIT = "/sys/module/amdgpu/parameters/no_system_mem_limit"
# Left for each worker's other amdkfd-charged host memory. With GLM-5.3 FP8 at TP8 on
# MI308X, those allocations held about 62 GiB of the limit, or 7.8 GiB per worker.
_KFD_WORKER_HEADROOM = 10 << 30


def _rocm_kfd_system_mem_limit() -> int | None:
    """The amdkfd node-wide limit on system memory mapped for GPU access, in
    bytes, or None when `amdgpu.no_system_mem_limit` lifts it.

    Mirrors amdgpu_amdkfd_gpuvm_init_mem_limits(). Every host registration is
    charged its full length against this one limit, per registering process."""
    try:
        with open(_KFD_NO_SYSTEM_MEM_LIMIT) as f:
            if f.read().strip() in ("Y", "1"):
                return None
    except OSError:
        pass
    mem = psutil.virtual_memory().total
    limit = mem - (mem >> 6)
    if limit < 2 * _KFD_RESERVE_MEM_LIMIT:
        return limit >> 1
    return limit - _KFD_RESERVE_MEM_LIMIT


def _all_workers_group():
    from vllm.distributed.parallel_state import (
        get_inner_dp_world_group,
        get_world_group,
    )

    try:
        return get_inner_dp_world_group()
    except AssertionError:
        return get_world_group()


def _all_workers_barrier() -> None:
    """Block until every worker rank has reached this point (gloo cpu group).

    A superset of the node-local mmap openers suffices: once the barrier
    releases, every worker sharing the region file has mapped it."""
    _all_workers_group().barrier()


def _all_workers_min_max(value: int) -> tuple[int, int]:
    """The smallest and largest `value` over every worker rank (gloo cpu group)."""
    values = torch.tensor([-value, value], dtype=torch.int64)
    torch.distributed.all_reduce(
        values,
        op=torch.distributed.ReduceOp.MAX,
        group=_all_workers_group().cpu_group,
    )
    return -int(values[0]), int(values[1])


class CPUOffloadingSpec(OffloadingSpec):
    BLOCK_SIZE_ALIGNMENT = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    SHARED_REGION_PER_RANK = True

    @classmethod
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        definitions: dict[str, OffloadingMetricMetadata] = {
            CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC: OffloadingGaugeMetadata(
                documentation=(
                    "Fraction of CPU KV-cache space currently pinned by active "
                    "transfers (0.0 = idle, 1.0 = saturated). Sustained high "
                    "values indicate transfers (stores or promotions) may be "
                    "dropped due to insufficient capacity."
                ),
            ),
            CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC: OffloadingGaugeMetadata(
                documentation=(
                    "Fraction of CPU KV-cache space currently pinned by "
                    "in-flight stores that have not yet "
                    "completed (0.0 = idle, 1.0 = saturated)."
                ),
            ),
            CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC: OffloadingGaugeMetadata(
                documentation=(
                    "Fraction of CPU KV-cache space currently pinned by "
                    "in-flight loads that have not yet "
                    "completed (0.0 = idle, 1.0 = saturated)."
                ),
            ),
            CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC: OffloadingGaugeMetadata(
                documentation=(
                    "Fraction of the CPU KV-cache pool whose chunks carry a "
                    "live retention lease (0.0 = nothing retained, 1.0 = the "
                    "whole pool is). Subtract it from "
                    "vllm:kv_offload_cpu_cache_resident_perc to get the share "
                    "a hinted store can still claim. Unlike "
                    "CPU_CACHE_USAGE_PERC, it counts resident chunks rather "
                    "than chunks pinned by active transfers."
                ),
            ),
            CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC: OffloadingGaugeMetadata(
                documentation=(
                    "Fraction of the CPU KV-cache pool that holds KV at all: "
                    "allocated chunks minus the free ones, whether they are "
                    "leased or idle (0.0 = empty, 1.0 = the pool is full). A "
                    "full pool with a falling "
                    "vllm:kv_offload_cpu_cache_retained_perc means leased KV "
                    "is being evicted to make room."
                ),
            ),
            CPUOffloadingMetrics.CPU_ALLOCATION_SIZE: OffloadingHistogramMetadata(
                documentation=(
                    "Histogram of the number of CPU chunks requested by each "
                    "KV offload prepare_store call."
                ),
                buckets=(1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144),
            ),
            CPUOffloadingMetrics.CPU_CHUNK_IDLE_BEFORE_EVICT: (
                OffloadingHistogramMetadata(
                    documentation=(
                        "Seconds from the last demand of a CPU chunk to its "
                        "capacity eviction. Not observed for unused chunks."
                    ),
                    buckets=_CHUNK_AGE_BUCKETS,
                )
            ),
            CPUOffloadingMetrics.CPU_CHUNK_LIFETIME: OffloadingHistogramMetadata(
                documentation="Seconds from CPU chunk readiness to capacity eviction.",
                buckets=_CHUNK_AGE_BUCKETS,
            ),
            CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS: OffloadingCounterMetadata(
                documentation=(
                    "Capacity evictions by whether a GPU load or a peer ever "
                    "demanded the chunk."
                ),
                labelnames=("ever_used",),
            ),
            CPUOffloadingMetrics.CPU_CHUNK_TIME_TO_FIRST_DEMAND: (
                OffloadingHistogramMetadata(
                    documentation=(
                        "Seconds from CPU chunk readiness to its first demand."
                    ),
                    buckets=(0.1, 0.5, 1, 5, 15, 60, 300, 1800, 3600, 14400),
                )
            ),
        }
        store_threshold = int(extra_config.get("store_threshold", 0))
        if store_threshold >= 2:
            definitions[CPUOffloadingMetrics.STORES_SKIPPED] = (
                OffloadingCounterMetadata(
                    documentation=(
                        "Number of KV offload stores skipped because the reuse "
                        "threshold was not reached."
                    ),
                )
            )
        return definitions

    def __init__(self, config: OffloadingConfig):
        super().__init__(config)

        # Pre-fault and pin the region in the background; the engine serves
        # without offloading until every worker is ready.
        self.async_init = bool(self.extra_config.get("async_init", False))
        if self.async_init and not (
            current_platform.is_cuda() or current_platform.is_xpu()
        ):
            # Pinning would race graph capture without a capture-mode guard.
            logger.warning("async_init needs CUDA or XPU; setting the CPU tier up now")
            self.async_init = False
        # Pause between background pin calls, as a multiple of each call's time.
        self.async_init_pin_pace = float(
            self.extra_config.get("async_init_pin_pace", 2.0)
        )
        if not 0 <= self.async_init_pin_pace < float("inf"):
            raise ValueError("async_init_pin_pace must be a finite number >= 0")

        cpu_bytes_to_use = self.extra_config.get("cpu_bytes_to_use")
        if not cpu_bytes_to_use:
            raise Exception(
                "cpu_bytes_to_use must be specified in kv_connector_extra_config"
            )

        world_size = config.parallel.world_size
        self.num_chunks = 0
        self.kv_bytes_per_chunk = 0
        self.cpu_page_size_per_worker = 0
        self.replicated_layout = config.replicated_layout and self._uses_shared_region()
        region_copies = 1
        if config.worker_kv_bytes_per_block > 0 and world_size > 0:
            # Replicated workers share one row per host. The configured budget
            # covers every host in the engine, including each row's padding.
            if self.replicated_layout:
                region_copies = world_size // config.parallel.local_world_size
            region_budget = int(cpu_bytes_to_use) // region_copies
            num_copies = self._num_kv_copies()
            kv_bytes_per_block = config.worker_kv_bytes_per_block * num_copies
            kv_bytes_per_chunk = kv_bytes_per_block * self.blocks_per_chunk

            # calculate cpu_page_size_per_worker
            self.cpu_page_size_per_worker = kv_bytes_per_chunk // num_copies

            # calculate num_chunks
            aligned_kv_bytes_per_chunk = round_up(
                kv_bytes_per_chunk, self.BLOCK_SIZE_ALIGNMENT
            )
            shared_row_chunks = region_budget // aligned_kv_bytes_per_chunk
            if (
                self.SHARED_REGION_PER_RANK
                and self._uses_shared_region()
                and not self.replicated_layout
            ):
                aligned_kv_bytes_per_chunk = world_size * round_up(
                    self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT
                )
            self.num_chunks = region_budget // aligned_kv_bytes_per_chunk
            if self.num_chunks < shared_row_chunks and config.parallel.rank == 0:
                logger.info(
                    "Per-rank CPU offload regions page-align each rank's slot: "
                    "%d chunks fit in cpu_bytes_to_use, %d fewer than with one "
                    "shared row per chunk.",
                    self.num_chunks,
                    shared_row_chunks - self.num_chunks,
                )

            # Expose aligned_kv_bytes_per_chunk as
            # kv_bytes_per_chunk. Note that this might contain
            # some padding. i.e. each offloaded chunk is of the form,
            # |--- W0-C0---|---- W1-C0---| ... |---- Wn-C0---| *** maybe-pad *** |
            # or |--- C0 (single copy) ---| *** maybe-pad *** |
            self.kv_bytes_per_chunk = aligned_kv_bytes_per_chunk

        self.cpu_info = CPUOffloadingInfo.from_config(
            config, self.num_chunks, self.kv_bytes_per_chunk * region_copies
        )

        # scheduler-side
        self._manager: OffloadingManager | None = None

        # worker-side
        self._worker: CPUOffloadingWorker | None = None

        self.eviction_policy: str = self.extra_config.get("eviction_policy", "lru")
        self.cache_policy_module_path: str | None = self.extra_config.get(
            "cache_policy_module_path"
        )

    @classmethod
    @override
    def config_info_keys(cls, extra_config: dict[str, Any]) -> tuple[str, ...]:
        """Return the label names CPUOffloadingManager.config_info() fills."""
        return CPUOffloadingInfo.config_info_keys()

    @override
    def get_manager(self) -> OffloadingManager:
        if not self._manager:
            # store_threshold: how many times a chunk must be offered for
            # storage before it is eligible for CPU offloading.  Values < 2
            # disable filtering (a threshold of 1 equals no filter; 0 is the
            # default).
            store_threshold = int(self.extra_config.get("store_threshold", 0))

            # Maximum entries in the internal tracker's LRU table.
            max_tracker_size = int(self.extra_config.get("max_tracker_size", 64_000))

            self._manager = CPUOffloadingManager(
                num_chunks=self.num_chunks,
                cache_policy=self.eviction_policy,
                cache_policy_module_path=self.cache_policy_module_path,
                enable_events=self.kv_events_config.enable_kv_cache_events,
                store_threshold=store_threshold,
                max_tracker_size=max_tracker_size,
                info=self.cpu_info,
            )
        return self._manager

    def _num_kv_copies(self) -> int:
        return 1 if self.replicated_layout else self.config.parallel.world_size

    def _uses_shared_region(self) -> bool:
        """Whether the worker CPU buffer is the shared mmap region (vs a private
        per-rank tensor); replicated-layout dedup is gated on this being True."""
        if current_platform.is_rocm():
            # Count every DP engine as if on this node: overcounting only keeps
            # the private buffers.
            reason = self._rocm_shared_region_over_kfd_limit(
                whole_region=False,
                num_engines=self.config.parallel.data_parallel_size,
            )
            if reason is not None and self.config.parallel.rank == 0:
                logger.warning_once(
                    "CPU KV offload on ROCm: %s. Falling back to a private "
                    "buffer per worker, without replicated-layout deduplication.",
                    reason,
                )
            return reason is None
        return current_platform.is_cuda_alike() or current_platform.is_xpu()

    def _rocm_shared_region_over_kfd_limit(
        self, whole_region: bool, num_engines: int
    ) -> str | None:
        """Why the shared regions of `num_engines` DP engines would exceed the
        amdkfd system memory limit when host-registered, or None when they fit.

        amdkfd charges each registration, per process, against one node-wide
        limit, which each local worker's other host allocations share; the check
        leaves _KFD_WORKER_HEADROOM per local worker for them. Replicated
        workers share one region per host (`world_size // local_world_size`
        copies total). Outside the replicated layout, CPUOffloadingSpec gives
        each rank its own region. Otherwise each worker registers its slots, or
        the whole region when `whole_region` is set or slot-only registration
        saves too little (see pin_mmap_region()); in the replicated layout, a
        slot is the whole row.
        Past the limit some registrations fail, and the GPU allocations that
        later need the same limit fail with them."""
        config = self.config
        world_size = config.parallel.world_size
        local_world_size = config.parallel.local_world_size
        if (
            config.worker_kv_bytes_per_block <= 0
            or world_size <= 0
            or local_world_size <= 0
        ):
            return None
        cpu_bytes_to_use = int(self.extra_config["cpu_bytes_to_use"])
        # Same sizing as __init__, assuming the shared region.
        region_copies = (
            world_size // local_world_size if config.replicated_layout else 1
        )
        region_budget = cpu_bytes_to_use // region_copies
        num_copies = 1 if config.replicated_layout else world_size
        slot = config.worker_kv_bytes_per_block * self.blocks_per_chunk
        row = round_up(slot * num_copies, self.BLOCK_SIZE_ALIGNMENT)
        num_rows = region_budget // row
        page = mmap.PAGESIZE
        if self.SHARED_REGION_PER_RANK and not config.replicated_layout:
            # Each local rank registers only its own region.
            rank_row = round_up(slot, self.BLOCK_SIZE_ALIGNMENT)
            num_rows = region_budget // (world_size * rank_row)
            row_bytes = local_world_size * rank_row
        elif whole_region or row - slot < max(page, MIN_HOST_REGISTER_SAVED_BYTES):
            row_bytes = local_world_size * row
        else:
            row_bytes = max(
                sum(
                    round_up(rank * slot % page + slot, page)
                    for rank in range(start, min(start + local_world_size, world_size))
                )
                for start in range(0, world_size, local_world_size)
            )
        charged = num_rows * row_bytes * num_engines
        limit = _rocm_kfd_system_mem_limit()
        if limit is None or charged == 0:
            return None
        budget = limit - num_engines * local_world_size * _KFD_WORKER_HEADROOM
        if charged <= budget:
            return None
        fits = (
            f"cpu_bytes_to_use up to about "
            f"{cpu_bytes_to_use * budget / charged / GiB_bytes:.1f} GiB fits, or "
            if budget > 0
            else "no cpu_bytes_to_use fits; "
        )
        return (
            f"host-registering cpu_bytes_to_use={cpu_bytes_to_use / GiB_bytes:.1f} "
            f"GiB charges {charged / GiB_bytes:.1f} GiB per host against "
            f"the amdkfd system memory limit of {limit / GiB_bytes:.1f} GiB, "
            f"{budget / GiB_bytes:.1f} GiB after "
            f"{_KFD_WORKER_HEADROOM / GiB_bytes:.0f} GiB per worker for other host "
            f"allocations; {fits}boot with amdgpu.no_system_mem_limit=1"
        )

    @property
    def _replicated_prefault_shard(self) -> tuple[int, int] | None:
        if not self.replicated_layout:
            return None
        parallel = self.config.parallel
        return parallel.rank % parallel.local_world_size, parallel.local_world_size

    def create_worker(self, kv_caches: CanonicalKVCaches) -> CPUOffloadingWorker:
        parallel = self.config.parallel
        if (
            current_platform.is_rocm()
            and parallel.local_world_size < parallel.world_size
        ):
            # Each node checks its own amdkfd limit, so nodes that differ in RAM or
            # amdgpu.no_system_mem_limit can size the CPU tier differently from the
            # scheduler, which sized it on the first node.
            fewest, most = _all_workers_min_max(self.num_chunks)
            if fewest != most:
                raise RuntimeError(
                    f"CPU KV offload on ROCm: nodes sized the CPU tier from "
                    f"{fewest} to {most} chunks (this node: {self.num_chunks}) "
                    "because their amdkfd system memory limits differ. Use the "
                    "same RAM and amdgpu.no_system_mem_limit on every node, or a "
                    "cpu_bytes_to_use that fits the shared region on all of them."
                )
        mmap_region: SharedOffloadRegion | None = None
        prefault_shard: tuple[int, int] | None = None
        # num_chunks == 0 would size the region to zero bytes, which cannot be
        # mmap'd; fall back to the tensor path (empty tensors) as before.
        if self._uses_shared_region() and self.num_chunks > 0:
            # Replicated workers share one region per host. Otherwise they use
            # independent regions keyed by their logical rank.
            engine_id = self.config.engine_id
            row_bytes = self.kv_bytes_per_chunk
            prefault_shard = self._replicated_prefault_shard
            if not self.replicated_layout:
                engine_id += f"_{self.config.parallel.rank}"
                row_bytes = round_up(
                    self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT
                )
                # Every rank checks its node's aggregate before any pre-faults.
                try:
                    check_shm_free_space(
                        self.num_chunks
                        * row_bytes
                        * self.config.parallel.local_world_size,
                        allocation_name="CPU KV offload regions in /dev/shm",
                    )
                finally:
                    _all_workers_barrier()

            mmap_region = SharedOffloadRegion(
                engine_id=engine_id,
                num_chunks=self.num_chunks,
                rank=0,
                kv_bytes_per_chunk=row_bytes,
                cpu_page_size=self.cpu_page_size_per_worker,
                barrier=_all_workers_barrier if self.replicated_layout else None,
                num_segments=REGION_SEGMENTS,
                private=not self.replicated_layout,
                populate_shard=None if self.async_init else prefault_shard,
                populate=not self.async_init,
            )
        try:
            return CPUOffloadingWorker(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_chunks=self.num_chunks,
                mmap_region=mmap_region,
                defer_host_setup=self.async_init,
                prefault_shard=prefault_shard,
                pin_pace=self.async_init_pin_pace,
            )
        except Exception:
            if mmap_region is not None:
                mmap_region.cleanup()
            raise

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if not self._worker:
            if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
                raise Exception(
                    "CPU Offloading is currently only supported on CUDA-alike "
                    "and XPU GPUs"
                )
            self._worker = self.create_worker(kv_caches)

        assert self._worker is not None
        return self._worker
