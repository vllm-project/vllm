# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import shutil
from collections.abc import Mapping
from typing import Any

from typing_extensions import override

from vllm import envs
from vllm.distributed.device_communicators.shm_broadcast import (
    SHM_PATH,
    check_shm_free_space,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadingHistogramMetadata,
    OffloadingManager,
    OffloadingMetricMetadata,
    OffloadingParent,
    OffloadingSpec,
    OffloadingWorker,
    StoreTrigger,
)
from vllm.v1.kv_offload.config import OffloadingConfig, get_bool_option
from vllm.v1.kv_offload.cpu.common import CPUOffloadingInfo, CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.endpoints.local import (
    LocalCPUEndpoint,
    registers_worker_slots,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    SharedOffloadRegion,
)
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

logger = init_logger(__name__)

_CHUNK_AGE_BUCKETS = (1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600, 14400, 86400)


def _all_workers_barrier() -> None:
    """Wait for the workers sharing an offload region during startup."""
    from vllm.distributed.parallel_state import (
        get_inner_dp_world_group,
        get_pcp_group,
        get_tp_group,
        get_world_group,
    )

    if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
        # Serving replicas never enter this barrier. With PP=1, TP x PCP
        # covers every worker in the joining replica.
        for group in (get_tp_group(), get_pcp_group()):
            if group.world_size > 1:
                group.barrier()
        return

    try:
        group = get_inner_dp_world_group()
    except AssertionError:
        group = get_world_group()
    group.barrier()


class CPUOffloadingSpec(OffloadingSpec):
    BLOCK_SIZE_ALIGNMENT = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    SHARED_REGION_PER_RANK = True
    _shared_region_barrier = staticmethod(_all_workers_barrier)
    STORE_TRIGGERS_ALLOWED = (
        StoreTrigger.ON_COMPUTE,
        StoreTrigger.ON_PREEMPTION,
    )
    extra_config_keys = OffloadingSpec.extra_config_keys | {
        "async_init",
        "async_init_pin_pace",
        "cache_policy_module_path",
        "cpu_bytes_to_use",
        "eviction_policy",
        "max_tracker_size",
        "store_threshold",
    }

    @staticmethod
    def _store_threshold(extra_config: Mapping[str, Any]) -> int:
        """Read the `store_threshold` option."""
        return int(extra_config.get("store_threshold", 0))

    @classmethod
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        definitions: dict[str, OffloadingMetricMetadata] = {
            CPUOffloadingMetrics.HINT_ACTIONS: OffloadingCounterMetadata(
                documentation=(
                    "KV hint actions the CPU offloading tier acted on, labeled "
                    "by action type and outcome (applied, ignored, rejected)."
                ),
                labelnames=("action_type", "outcome"),
            ),
            CPUOffloadingMetrics.HINT_KEYS: OffloadingCounterMetadata(
                documentation=(
                    "Keys targeted by applied KV hint actions, labeled by "
                    "action type and outcome (applied, not_cached, "
                    "lease_limit, retained)."
                ),
                labelnames=("action_type", "outcome"),
            ),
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
                    "allocated chunks minus free and quarantined ones, whether "
                    "they are leased or idle (0.0 = empty, 1.0 = the pool is "
                    "full). A full pool with a falling "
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
                documentation=(
                    "Seconds from CPU chunk readiness to its removal, by whether "
                    "a capacity eviction or a cpu.invalidate hint removed it."
                ),
                buckets=_CHUNK_AGE_BUCKETS,
                labelnames=("reason",),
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
        if cls._store_threshold(extra_config) >= 2:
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
        self._runtime = get_device_runtime()

        # Pre-fault and pin the region in the background; the engine serves
        # without offloading until every worker is ready.
        self.async_init = get_bool_option(self.extra_config, "async_init", False)
        if self.async_init and not self._runtime.capabilities.async_init:
            # Pinning would race graph capture without a capture-mode guard.
            logger.warning(
                "async_init is not supported on this platform; "
                "setting the CPU tier up now"
            )
            self.async_init = False
        # Pause between background pin calls, as a multiple of each call's time.
        self.async_init_pin_pace = float(
            self.extra_config.get("async_init_pin_pace", 2.0)
        )
        if not 0 <= self.async_init_pin_pace < float("inf"):
            raise ValueError("async_init_pin_pace must be a finite number >= 0")

        cpu_bytes_to_use = int(self.extra_config.get("cpu_bytes_to_use") or 0)
        if cpu_bytes_to_use < 0:
            raise ValueError(f"cpu_bytes_to_use must be >= 0, got {cpu_bytes_to_use}")
        if not cpu_bytes_to_use and config.default_num_blocks is None:
            raise Exception(
                "cpu_bytes_to_use must be specified in kv_connector_extra_config"
            )

        # Cleared when the shared region cannot be used; the CPU tier is then
        # re-sized for private buffers.
        self._shared_region_fits = True
        region_copies, shared_row_chunks = self._size_cpu_tier(cpu_bytes_to_use)
        if self._uses_shared_region() and not self._check_shared_region_fits():
            self._shared_region_fits = False
            if not cpu_bytes_to_use:
                # default_num_blocks comes from a host memory budget planned for
                # the shared region: keep its bytes, not its block count.
                cpu_bytes_to_use = (
                    self.num_chunks * self.kv_bytes_per_chunk * region_copies
                )
            region_copies, shared_row_chunks = self._size_cpu_tier(cpu_bytes_to_use)
        if self.num_chunks < shared_row_chunks and config.parallel.rank == 0:
            logger.info(
                "Per-rank CPU offload regions page-align each rank's slot: "
                "%d chunks fit in cpu_bytes_to_use, %d fewer than with one "
                "shared row per chunk.",
                self.num_chunks,
                shared_row_chunks - self.num_chunks,
            )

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
        # How many times a chunk must be offered before it is eligible
        # for offloading. Values < 2 disable filtering (0 is the default).
        self.store_threshold = self._store_threshold(self.extra_config)
        # Maximum entries in the internal tracker's LRU table.
        self.max_tracker_size = int(self.extra_config.get("max_tracker_size", 64_000))
        if self.store_threshold >= 2 and self.max_tracker_size < 1:
            raise ValueError(
                f"max_tracker_size must be >= 1 when store_threshold >= 2, "
                f"got {self.max_tracker_size}"
            )

    def _size_cpu_tier(self, cpu_bytes_to_use: int) -> tuple[int, int]:
        """Size the CPU tier for the current buffer kind, shared region or
        private; returns the region copies and the chunks of one shared row."""
        config = self.config
        world_size = config.parallel.world_size
        self.num_chunks = 0
        self.kv_bytes_per_chunk = 0
        self.cpu_page_size_per_worker = 0
        self.replicated_layout = config.replicated_layout and self._uses_shared_region()
        self._region_row_bytes = 0
        region_copies = 1
        shared_row_chunks = 0
        if config.worker_kv_bytes_per_block > 0 and world_size > 0:
            # Replicated workers share one row per host. The configured budget
            # covers every host in the engine, including each row's padding.
            if self.replicated_layout:
                region_copies = world_size // config.parallel.local_world_size
            region_budget = cpu_bytes_to_use // region_copies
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
            self._region_row_bytes = aligned_kv_bytes_per_chunk
            if (
                self.SHARED_REGION_PER_RANK
                and self._uses_shared_region()
                and not self.replicated_layout
            ):
                # Each rank's own region holds its page-aligned slot per row.
                self._region_row_bytes = round_up(
                    self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT
                )
                aligned_kv_bytes_per_chunk = world_size * self._region_row_bytes
            self.num_chunks = region_budget // aligned_kv_bytes_per_chunk
            if not cpu_bytes_to_use:
                assert config.default_num_blocks is not None
                self.num_chunks = cdiv(config.default_num_blocks, self.blocks_per_chunk)

            # Expose aligned_kv_bytes_per_chunk as
            # kv_bytes_per_chunk. Note that this might contain
            # some padding. i.e. each offloaded chunk is of the form,
            # |--- W0-C0---|---- W1-C0---| ... |---- Wn-C0---| *** maybe-pad *** |
            # or |--- C0 (single copy) ---| *** maybe-pad *** |
            self.kv_bytes_per_chunk = aligned_kv_bytes_per_chunk
        return region_copies, shared_row_chunks

    @classmethod
    @override
    def config_info_keys(cls, extra_config: dict[str, Any]) -> tuple[str, ...]:
        """Return the label names CPUOffloadingManager.config_info() fills."""
        return CPUOffloadingInfo.config_info_keys()

    def _cpu_manager_kwargs(self) -> dict[str, Any]:
        """CPUOffloadingManager arguments derived from extra_config."""
        return {
            "cache_policy": self.eviction_policy,
            "cache_policy_module_path": self.cache_policy_module_path,
            "enable_events": self.kv_events_config.enable_kv_cache_events,
            "store_threshold": self.store_threshold,
            "max_tracker_size": self.max_tracker_size,
            "info": self.cpu_info,
        }

    @override
    def get_manager(
        self, offloading_parent: OffloadingParent | None
    ) -> OffloadingManager:
        if not self._manager:
            self._manager = CPUOffloadingManager(
                num_chunks=self.num_chunks, **self._cpu_manager_kwargs()
            )
        return self._manager

    def _num_kv_copies(self) -> int:
        return 1 if self.replicated_layout else self.config.parallel.world_size

    def _uses_shared_region(self) -> bool:
        """Whether the worker CPU buffer is the shared mmap region (vs a private
        per-rank tensor); replicated-layout dedup is gated on this being True."""
        return self._runtime.capabilities.shared_region and self._shared_region_fits

    def _check_shared_region_fits(self) -> bool:
        """Whether the shared region sized by _size_cpu_tier() may be used; logs
        why when not. A subclass without a private-buffer fallback overrides
        this to fail instead."""
        parallel = self.config.parallel
        reason: str | None
        log = logger.warning
        if self._runtime.capabilities.host_registration_limit and (
            parallel.local_world_size < parallel.world_size or parallel.ray_workers
        ):
            # Each node has its own limit and /dev/shm, so nodes could choose
            # differently. Ray can place workers on nodes vLLM sees as one.
            # Nothing for the user to fix.
            reason = "workers may span nodes with node-local limits"
            log = logger.info
        else:
            # Count every DP engine as if on this node: overcounting only keeps
            # the private buffers. Dense models run each engine with DP 1, and
            # external_launcher already counts every DP rank in world_size.
            num_engines = (
                1
                if parallel.per_rank_engine
                else max(parallel.data_parallel_size, parallel.node_data_parallel_size)
            )
            reason = self._shared_region_over_limit(num_engines)
            if reason is None and self._runtime.capabilities.host_registration_limit:
                # Private buffers need no /dev/shm; keep them where it cannot
                # hold the regions.
                reason = self._shared_region_over_shm(num_engines)
        if reason is None:
            return True
        if parallel.rank == 0:
            log("CPU KV offload: %s. Using a private buffer per worker.", reason)
        return False

    def _host_registered_bytes(self) -> int:
        """Upper bound on the bytes one host's workers register for the shared
        region, following pin_mmap_region()."""
        stride, slot = self._region_row_bytes, self.cpu_page_size_per_worker
        page = self.BLOCK_SIZE_ALIGNMENT
        per_worker = stride
        if not self.config.canonical_layout and registers_worker_slots(
            stride, slot, page
        ):
            # Page-rounded slots. Rows are page aligned, so only a slot that
            # is not a page multiple can start inside a page.
            per_worker = round_up(slot, page) + (page if slot % page else 0)
        return self.num_chunks * self.config.parallel.local_world_size * per_worker

    def _shared_region_over_shm(self, num_engines: int) -> str | None:
        """Why the shared regions of `num_engines` engines on one host do not fit
        in /dev/shm, or None when they do."""
        regions = 1 if self.replicated_layout else self.config.parallel.local_world_size
        needed = self.num_chunks * self._region_row_bytes * regions * num_engines
        if not os.path.isdir(SHM_PATH):
            return None
        capacity = shutil.disk_usage(SHM_PATH).total
        if needed <= capacity:
            return None
        return (
            f"the shared regions need {needed / GiB_bytes:.1f} GiB per host in "
            f"{SHM_PATH}, which holds {capacity / GiB_bytes:.1f} GiB (raise it "
            "with e.g. --shm-size)"
        )

    def _shared_region_over_limit(self, num_engines: int) -> str | None:
        """Why the shared regions of `num_engines` engines on one host exceed the
        platform's host registration budget, or None when they fit."""
        registered = self._host_registered_bytes() * num_engines
        budget = self._runtime.host_registration_budget(
            num_engines * self.config.parallel.local_world_size
        )
        if budget is None:
            return None
        budget = max(budget, 0)
        if registered <= budget:
            return None
        # The tier is allocated in whole chunks.
        max_chunks = budget // (registered // self.num_chunks)
        cpu_bytes = int(self.extra_config.get("cpu_bytes_to_use") or 0)
        if cpu_bytes:
            size = f"cpu_bytes_to_use={cpu_bytes / GiB_bytes:.1f} GiB registers"
            # Sizes exactly max_chunks chunks: the remainder past the last
            # whole chunk scales down with them.
            fit_bytes = cpu_bytes * max_chunks // self.num_chunks
            fits = (
                f"cpu_bytes_to_use={fit_bytes} "
                f"({fit_bytes * 10 // GiB_bytes / 10:.1f} GiB) fits"
            )
        else:
            # Sized by default_num_blocks.
            blocks = self.num_chunks * self.blocks_per_chunk
            size = f"{blocks} offloaded blocks register"
            fits = f"at most {max_chunks * self.blocks_per_chunk} blocks fit"
        if max_chunks == 0:
            fits = "not even one chunk fits"
        return (
            f"{size} {registered / GiB_bytes:.1f} GiB per host, over the "
            f"host registration budget of {budget / GiB_bytes:.1f} GiB; "
            f"{fits} (see "
            "https://docs.vllm.ai/en/latest/features/kv_offloading_usage/"
            "#rocm-host-memory-limit)"
        )

    @property
    def _workers_per_engine(self) -> int:
        parallel = self.config.parallel
        return parallel.tp_size * parallel.pp_size * parallel.pcp_size

    @property
    def worker_rank(self) -> int:
        """Return this worker's rank within its local engine topology."""
        from vllm.distributed.parallel_state import get_world_group

        try:
            local_rank = get_world_group().local_rank
        except AssertionError:
            local_rank = self.config.parallel.rank
        return local_rank % self._workers_per_engine

    @property
    def _replicated_prefault_shard(self) -> tuple[int, int] | None:
        if not self.replicated_layout:
            return None
        local_size = min(
            self.config.parallel.local_world_size, self._workers_per_engine
        )
        return self.worker_rank % local_size, local_size

    def create_worker(self, kv_caches: CanonicalKVCaches) -> CPUOffloadingWorker:
        runtime = self._runtime
        mmap_region: SharedOffloadRegion | None = None
        prefault_shard: tuple[int, int] | None = None
        # num_chunks == 0 would size the region to zero bytes, which cannot be
        # mmap'd; fall back to the tensor path (empty tensors) as before.
        if self._uses_shared_region() and self.num_chunks > 0:
            engine_id = self.config.engine_id
            row_bytes = self._region_row_bytes
            prefault_shard = self._replicated_prefault_shard
            if not self.replicated_layout:
                engine_id += f"_{self.worker_rank}"
                # Every rank checks its node's aggregate before any pre-faults.
                try:
                    check_shm_free_space(
                        self.num_chunks
                        * row_bytes
                        * self.config.parallel.local_world_size,
                        allocation_name="CPU KV offload regions in /dev/shm",
                    )
                finally:
                    self._shared_region_barrier()

            mmap_region = SharedOffloadRegion(
                engine_id=engine_id,
                num_chunks=self.num_chunks,
                rank=0,
                kv_bytes_per_chunk=row_bytes,
                cpu_page_size=self.cpu_page_size_per_worker,
                barrier=self._shared_region_barrier if self.replicated_layout else None,
                num_segments=REGION_SEGMENTS,
                private=not self.replicated_layout,
                unlink_owner=prefault_shard is None or prefault_shard[0] == 0,
                populate_shard=None if self.async_init else prefault_shard,
                populate=not self.async_init,
                registrar=runtime,
            )
        endpoint = LocalCPUEndpoint(
            kv_caches=kv_caches,
            blocks_per_chunk=self.blocks_per_chunk,
            num_cpu_chunks=self.num_chunks,
            mmap_region=mmap_region,
            defer_host_setup=self.async_init,
            prefault_shard=prefault_shard,
            pin_pace=self.async_init_pin_pace,
            runtime=runtime,
        )
        try:
            return CPUOffloadingWorker(endpoint=endpoint)
        except Exception:
            endpoint.abort_startup_cleanup()
            raise

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if not self._worker:
            if not self._runtime.capabilities.cpu_offload:
                raise Exception(
                    "CPU offloading is not supported on this platform "
                    "(no device runtime is registered)"
                )
            self._worker = self.create_worker(kv_caches)

        assert self._worker is not None
        return self._worker
