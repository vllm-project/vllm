# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Mapping
from typing import Any

from typing_extensions import override

from vllm import envs
from vllm.distributed.device_communicators.shm_broadcast import check_shm_free_space
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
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
from vllm.v1.kv_offload.config import (
    OffloadingConfig,
    get_bool_option,
)
from vllm.v1.kv_offload.cpu.common import (
    CPUOffloadingInfo,
    CPUOffloadingMetrics,
    get_group_slot_layouts,
)
from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
from vllm.v1.kv_offload.cpu.hints import DEFAULT_RETENTION_TTL_S, MAX_RETENTION_TTL_S
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    SharedOffloadRegion,
)
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

logger = init_logger(__name__)

_CHUNK_AGE_BUCKETS = (1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600, 14400, 86400)
# The tracker sees about four new entries for each chunk the tier stores.
_TRACKER_ENTRIES_PER_CHUNK = 4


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
    supports_per_group_layout = True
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
        "default_retention_ttl_s",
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
                    "Histogram of physical CPU slots requested by each "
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
                    "Physical CPU slots removed by capacity eviction, by whether "
                    "a GPU load or a peer ever demanded the owning key."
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
        # Lease TTL of a cpu.retain KV hint that sets no ttl_s.
        self.default_retention_ttl_s = float(
            self.extra_config.get("default_retention_ttl_s", DEFAULT_RETENTION_TTL_S)
        )
        if not 0 < self.default_retention_ttl_s <= MAX_RETENTION_TTL_S:
            raise ValueError(
                f"default_retention_ttl_s must be in (0, {MAX_RETENTION_TTL_S:g}], "
                f"got {self.default_retention_ttl_s}"
            )

        cpu_bytes = self.extra_config.get("cpu_bytes_to_use")
        if cpu_bytes is None:
            cpu_bytes = 0
        # bool is an int subclass; fractions >= 1 byte are floored
        # (--kv-offloading-size in GiB can yield a fractional byte count),
        # while sub-byte fractions would truncate to 0 (unset) and are rejected.
        if (
            isinstance(cpu_bytes, bool)
            or not isinstance(cpu_bytes, (int, float))
            or not (cpu_bytes <= 0 or 1 <= cpu_bytes < float("inf"))
        ):
            raise ValueError(
                "cpu_bytes_to_use must be a whole number of bytes "
                f"(fractions >= 1 byte are floored), got {cpu_bytes!r}"
            )
        if cpu_bytes < 0:
            raise ValueError(f"cpu_bytes_to_use must be >= 0, got {cpu_bytes!r}")
        cpu_bytes_to_use = int(cpu_bytes)
        if not cpu_bytes_to_use and config.default_num_blocks is None:
            raise Exception(
                "cpu_bytes_to_use must be specified in kv_connector_extra_config"
            )

        world_size = config.parallel.world_size
        self.num_chunks = 0
        self.kv_bytes_per_chunk = 0
        self.cpu_page_size_per_worker = 0
        has_replicated_group = any(g.replicated_layout for g in config.groups)
        mixed_layout = (
            not config.replicated_layout
            and has_replicated_group
            and any(not g.replicated_layout for g in config.groups)
        )
        self.replicated_layout = (
            config.replicated_layout or has_replicated_group
        ) and self._uses_shared_region()
        use_mixed_layout = self.replicated_layout and mixed_layout
        region_copies = 1
        if config.worker_kv_bytes_per_block > 0 and world_size > 0:
            # Replicated workers share one row per host at PP=1, or one per PP
            # stage when TP is node-local. The configured budget covers every
            # shared region in the engine, including each row's padding.
            if self.replicated_layout:
                region_copies = (
                    config.parallel.pp_size
                    if config.parallel.pp_size > 1
                    else world_size // config.parallel.local_world_size
                )
            region_budget = cpu_bytes_to_use // region_copies
            num_copies = self._num_kv_copies()
            kv_bytes_per_block = config.worker_kv_bytes_per_block * num_copies
            if use_mixed_layout:
                kv_bytes_per_block = max(g.kv_bytes_per_block for g in config.groups)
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
            if not cpu_bytes_to_use:
                assert config.default_num_blocks is not None
                self.num_chunks = cdiv(config.default_num_blocks, self.blocks_per_chunk)
            elif self.num_chunks == 0:
                raise ValueError(
                    "cpu_bytes_to_use must fit at least one chunk "
                    f"({aligned_kv_bytes_per_chunk * region_copies} bytes), "
                    f"got {cpu_bytes!r}"
                )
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
            if use_mixed_layout:
                # Split slices can use the padding of the aligned slot.
                self.cpu_page_size_per_worker = self.kv_bytes_per_chunk

        self._group_slot_layouts = (
            get_group_slot_layouts(
                config.groups,
                config.parallel.tp_size,
                self.kv_bytes_per_chunk,
                self.blocks_per_chunk,
            )
            if use_mixed_layout
            else {}
        )
        self.cpu_info = CPUOffloadingInfo.from_config(
            config,
            self.num_chunks,
            self.kv_bytes_per_chunk * region_copies,
            group_slot_layouts=self._group_slot_layouts,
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
        self.max_tracker_size = int(
            self.extra_config.get(
                "max_tracker_size",
                max(64_000, _TRACKER_ENTRIES_PER_CHUNK * self.num_chunks),
            )
        )
        if self.store_threshold >= 2 and self.max_tracker_size < 1:
            raise ValueError(
                f"max_tracker_size must be >= 1 when store_threshold >= 2, "
                f"got {self.max_tracker_size}"
            )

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
            "default_retention_ttl_s": self.default_retention_ttl_s,
        }

    @override
    def get_manager(
        self, offloading_parent: OffloadingParent | None
    ) -> OffloadingManager:
        if not self._manager:
            self._manager = CPUOffloadingManager(
                num_chunks=self.num_chunks,
                group_slot_layouts=self._group_slot_layouts,
                **self._cpu_manager_kwargs(),
            )
        return self._manager

    def _num_kv_copies(self) -> int:
        return 1 if self.replicated_layout else self.config.parallel.world_size

    def _uses_shared_region(self) -> bool:
        """Whether the worker CPU buffer is the shared mmap region (vs a private
        per-rank tensor); replicated-layout dedup is gated on this being True."""
        return self._runtime.capabilities.shared_region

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
        if (self.SHARED_REGION_PER_RANK and not self.replicated_layout) or (
            self._num_kv_copies() != 1
        ):
            return None
        region_workers = (
            self.config.parallel.tp_size
            if self.replicated_layout and self.config.parallel.pp_size > 1
            else self._workers_per_engine
        )
        local_size = min(self.config.parallel.local_world_size, region_workers)
        if local_size <= 1:
            return None
        return self.worker_rank % local_size, local_size

    def create_worker(self, kv_caches: CanonicalKVCaches) -> CPUOffloadingWorker:
        runtime = self._runtime
        mmap_region: SharedOffloadRegion | None = None
        prefault_shard: tuple[int, int] | None = None
        # num_chunks == 0 would size the region to zero bytes, which cannot be
        # mmap'd; fall back to the tensor path (empty tensors) as before.
        if self._uses_shared_region() and self.num_chunks > 0:
            engine_id = self.config.engine_id
            row_bytes = self.kv_bytes_per_chunk
            prefault_shard = self._replicated_prefault_shard
            creator_memory_check: Callable[[int], None] | None = None
            if not self.replicated_layout:
                engine_id += f"_{self.worker_rank}"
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
                    self._shared_region_barrier()
            elif self.config.parallel.pp_size > 1:
                pp_rank = self.config.parallel.rank // self.config.parallel.tp_size
                engine_id += f"_pp{pp_rank}"
                local_regions = (
                    min(
                        self.config.parallel.local_world_size,
                        self._workers_per_engine,
                    )
                    // self.config.parallel.tp_size
                )
                if local_regions > 1:
                    # Run inside SharedOffloadRegion so a node capacity failure
                    # unlinks its stub and releases peers at the mmap barriers.
                    def _check_local_regions_shm(region_bytes: int) -> None:
                        check_shm_free_space(
                            region_bytes * local_regions,
                            allocation_name="CPU KV offload regions in /dev/shm",
                        )

                    creator_memory_check = _check_local_regions_shm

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
                creator_memory_check=creator_memory_check,
                populate_shard=None if self.async_init else prefault_shard,
                populate=not self.async_init,
                registrar=runtime,
                # Mixed groups use explicit offsets within shared chunk rows.
                layer_major=not self._group_slot_layouts,
                tensor_page_sizes=[
                    t.page_size_bytes * self.blocks_per_chunk for t in kv_caches.tensors
                ],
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
            # With no CPU chunks there is no shared region; keep empty tensors.
            groups=self.config.groups
            if self._group_slot_layouts and mmap_region is not None
            else (),
            rank=(
                self.config.parallel.rank % self.config.parallel.tp_size
                if self._group_slot_layouts
                else self.config.parallel.rank
            ),
            slot_layouts=self._group_slot_layouts,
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
