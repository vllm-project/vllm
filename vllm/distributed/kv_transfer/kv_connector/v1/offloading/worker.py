# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from collections import defaultdict
from dataclasses import replace
from typing import NamedTuple

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.lazy_pipeline import (
    LazyPipeline,
    LazyPipelineConfig,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    group_kernel_blocks,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.kv_offload.tiering import manager as tiering_manager


class _StoreJob(NamedTuple):
    job_id: int
    src_spec: GPULoadStoreSpec
    dst_spec: LoadStoreSpec


class OffloadingConnectorWorker:
    """Implementation of Worker side methods."""

    def __init__(
        self,
        spec: OffloadingSpec,
        vllm_config: "VllmConfig",
        kv_cache_config: KVCacheConfig,
    ):
        self.spec = spec
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.worker: OffloadingWorker | None = None
        # In the direct replicated layout the first mp rank on each host writes
        # its shared copy. Other ranks still ack since pending_count is world_size.
        parallel = self.spec.config.parallel
        self._is_store_writer = (
            not self.spec.replicated_layout
            or self.spec.config.canonical_layout
            or parallel.rank == 0
            or (
                self.spec.config.replicated_layout
                and parallel.rank % parallel.local_world_size == 0
            )
        )

        # job_id -> req_id for in-flight loads (None for sync loads).
        self._load_jobs: dict[int, ReqId | None] = {}
        self._failed_recving: set[ReqId] = set()
        # Loads rejected at submit time, reported on the next get_finished().
        self._rejected_loads: set[ReqId] = set()
        self._unsubmitted_store_jobs: list[_StoreJob] = []
        self._connector_worker_meta = OffloadingWorkerMetadata()
        # Under async_init, report readiness once.
        self._report_ready = self.spec.async_init
        # lazy_store / lazy_load: a pipeline thread shares self.worker, so every
        # call into it holds this lock.
        self._worker_lock = threading.RLock()
        self._lazy: LazyPipeline | None = None

    def _lazy_pipeline(self) -> LazyPipeline:
        if self._lazy is None:
            manager = tiering_manager.ACTIVE_MANAGER
            if manager is None:
                raise RuntimeError(
                    "lazy_store and lazy_load need the scheduler and the worker "
                    "in one process (the uniproc executor)"
                )
            assert self.worker is not None
            extra = self.spec.extra_config
            defaults = LazyPipelineConfig()
            self._lazy = LazyPipeline(
                self.worker,
                self._kv_caches,
                self._worker_lock,
                manager,
                LazyPipelineConfig(
                    load_max_slots=extra.get(
                        "lazy_load_max_slots", defaults.load_max_slots
                    ),
                    load_copy_batch=extra.get(
                        "lazy_load_copy_batch", defaults.load_copy_batch
                    ),
                    load_retries=extra.get("lazy_load_retries", defaults.load_retries),
                    store_stall_timeout_s=extra.get(
                        "lazy_store_stall_timeout_s", defaults.store_stall_timeout_s
                    ),
                ),
            )
        return self._lazy

    def _flush_lazy(self, job_ids: set[int]) -> set[int]:
        """Wait for the lazy jobs among `job_ids`; return the other ones."""
        if self._lazy is None:
            return job_ids
        lazy_ids = {j for j in job_ids if self._lazy.pending([j])}
        self._lazy.flush(lazy_ids)
        return job_ids - lazy_ids

    def _init_worker(self, kv_caches: CanonicalKVCaches) -> None:
        self._kv_caches = kv_caches
        self.worker = self.spec.get_worker(kv_caches)
        self.worker.start_deferred_setup()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        kv_cache_config = self.kv_cache_config
        selected_group_ids = get_offloading_group_ids(kv_cache_config)
        selected_groups = tuple(
            kv_cache_config.kv_cache_groups[group_id] for group_id in selected_group_ids
        )
        mappings = derive_canonical_mappings(
            self.vllm_config, kv_cache_config, kv_caches
        )

        # layer_name -> (num_blocks, page_size_bytes) tensor
        tensors_per_block: dict[str, tuple[torch.Tensor, ...]] = {}
        # layer_name -> size of (un-padded) page in bytes
        unpadded_page_size_bytes: dict[str, int] = {}
        # layer_name -> size of page in bytes
        page_size_bytes: dict[str, int] = {}
        for kv_cache_group in selected_groups:
            assert not kv_cache_group.host_resident
            num_blocks = kv_cache_config.num_blocks
            per_layer_specs = kv_cache_group.kv_cache_specs
            for layer_name, layer_kv_cache_spec in per_layer_specs.items():
                ref = group_kernel_blocks(kv_caches[layer_name], num_blocks)
                page = layer_kv_cache_spec.page_size_bytes
                # A padded page split into kernel blocks spreads its padding
                # over them, but offloading copies the payload from page start.
                if (
                    isinstance(layer_kv_cache_spec, AttentionSpec)
                    and page > layer_kv_cache_spec.unpadded_page_size_bytes
                    and kv_caches[layer_name].shape[0] != num_blocks
                ):
                    raise NotImplementedError(
                        "KV offloading does not support padded KV pages split "
                        f"into kernel blocks (layer {layer_name}). Use an "
                        "attention backend that takes the full block size."
                    )
                elem_size = ref.element_size()
                byte_offset = ref.storage_offset() * elem_size
                # Packed layouts (e.g. DSv4) interleave layers per block, so the
                # attention tensor's stride(0) (the manager-block stride) exceeds
                # page_size_bytes; other layouts have stride(0) == page_size_bytes.
                block_stride_bytes = (
                    ref.stride(0) * elem_size
                    if isinstance(layer_kv_cache_spec, AttentionSpec)
                    else page
                )
                # LHBNC keeps the head dim outside the block dim, so a block is
                # contiguous only within a head: register one tensor per head.
                num_heads = 1
                head_stride_bytes = 0
                if block_stride_bytes < page:
                    num_heads = kv_caches[layer_name].shape[1]
                    head_stride_bytes = kv_caches[layer_name].stride(1) * elem_size
                    assert block_stride_bytes * num_heads == page
                tensors_per_block[layer_name] = tuple(
                    torch.tensor([], dtype=torch.int8, device=ref.device).set_(
                        ref.untyped_storage(),
                        byte_offset + head * head_stride_bytes,
                        (num_blocks, page // num_heads),
                        (block_stride_bytes, 1),
                    )
                    for head in range(num_heads)
                )
                page_size_bytes[layer_name] = page // num_heads

                if isinstance(layer_kv_cache_spec, AttentionSpec):
                    unpadded_page_size_bytes[layer_name] = (
                        layer_kv_cache_spec.unpadded_page_size_bytes // num_heads
                    )
                elif isinstance(layer_kv_cache_spec, MambaSpec):
                    unpadded_page_size_bytes[layer_name] = replace(
                        layer_kv_cache_spec, page_size_padded=None
                    ).page_size_bytes
                else:
                    raise NotImplementedError

        # Packed layouts (e.g. DSv4) interleave all layers within each manager
        # block: a layer view's block stride exceeds its page size. Offload the
        # whole packed block as a single transfer region.
        packed_layer_name = next(
            (
                layer_name
                for layer_name, tensors in tensors_per_block.items()
                if tensors[0].stride(0) != tensors[0].shape[1]
            ),
            None,
        )
        if (
            packed_layer_name is not None
            and kv_cache_config.hisparse_host_num_blocks is None
        ):
            (tensor,) = tensors_per_block[packed_layer_name]
            num_blocks = tensor.shape[0]
            block_stride = tensor.stride(0)
            packed_tensor = tensor.as_strided(
                (num_blocks, block_stride),
                (block_stride, 1),
                storage_offset=0,
            )
            self._init_worker(
                CanonicalKVCaches(
                    [CanonicalKVCacheTensor(packed_tensor, block_stride)],
                    [[CanonicalKVCacheRef(0, block_stride)] for _ in selected_groups],
                )
            )
            return

        block_tensors: list[CanonicalKVCacheTensor] = []
        block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)
        # Layers that alias the same bytes (cache groups overlay each other) share
        # one transfer region: exactly the views with equal address and strides.
        aliased_layers: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
        for layer_name, layer_tensors in tensors_per_block.items():
            view = layer_tensors[0]
            aliased_layers[(view.data_ptr(), view.stride())].append(layer_name)

        for tensor_layer_names in aliased_layers.values():
            assert len({len(tensors_per_block[n]) for n in tensor_layer_names}) == 1

            first_layer_name = tensor_layer_names[0]
            for tensor in tensors_per_block[first_layer_name]:
                block_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=page_size_bytes[first_layer_name],
                    )
                )

                curr_tensor_idx = len(block_tensors) - 1
                for layer_name in tensor_layer_names:
                    mapping = (
                        mappings.get(layer_name)
                        if len(tensors_per_block[first_layer_name]) == 1
                        else None
                    )
                    assert (
                        mapping is None
                        or mapping.local_page_size_bytes
                        == unpadded_page_size_bytes[layer_name]
                    )
                    block_data_refs[layer_name].append(
                        CanonicalKVCacheRef(
                            tensor_idx=curr_tensor_idx,
                            page_size_bytes=(unpadded_page_size_bytes[layer_name]),
                            mapping=mapping,
                        )
                    )

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for kv_cache_group in selected_groups:
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_group.layer_names:
                group_refs += block_data_refs[layer_name]
            group_data_refs.append(group_refs)

        canonical_kv_caches = CanonicalKVCaches(
            tensors=block_tensors,
            group_data_refs=group_data_refs,
        )

        self._init_worker(canonical_kv_caches)

    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata):
        assert self.worker is not None
        jobs_to_flush = kv_connector_metadata.jobs_to_flush or set()

        # Pop the flushed jobs out of store_jobs: their copies come first, and
        # prepare_store_kv must not defer them to a later step.
        flushed: list[_StoreJob] = []
        for job_id in jobs_to_flush:
            entry = kv_connector_metadata.store_jobs.pop(job_id, None)
            if entry is None:
                continue
            if not self._is_store_writer:
                self._connector_worker_meta.mark_completed(job_id)
                continue
            assert isinstance(entry.src_spec, GPULoadStoreSpec)
            flushed.append(_StoreJob(job_id, entry.src_spec, entry.dst_spec))

        deferred, self._unsubmitted_store_jobs = self._unsubmitted_store_jobs, []
        if jobs_to_flush:
            flushed_deferred: list[_StoreJob] = []
            unflushed_deferred: list[_StoreJob] = []
            for job in deferred:
                if job.job_id in jobs_to_flush:
                    flushed_deferred.append(job)
                else:
                    unflushed_deferred.append(job)

            # Submit the flush copies before the unflushed ones, so they do not
            # queue behind transfers that may overlap this step's forward.
            for job in flushed + flushed_deferred:
                self._submit_store(job)
            # This step's forward waits for the copies on the device, so the
            # host does not sleep here. A lazy job is waited for on the host.
            with self._worker_lock:
                self.worker.make_compute_wait(self._flush_lazy(set(jobs_to_flush)))
            for job in unflushed_deferred:
                self._submit_store(job)
        else:
            for job in deferred:
                self._submit_store(job)

    def _submit_store(self, job: _StoreJob) -> None:
        assert self.worker is not None
        if isinstance(job.dst_spec, tiering_manager.LazyStoreSpec):
            self._lazy_pipeline().add_store(job.job_id, job.src_spec, job.dst_spec)
            return
        device_ptrs = resolve_device_pointers(job.src_spec, self._kv_caches)
        with self._worker_lock:
            submitted = self.worker.submit_store(job.job_id, device_ptrs, job.dst_spec)
        if not submitted:
            self._connector_worker_meta.mark_completed(job.job_id, success=False)

    def start_kv_transfers(self, metadata: OffloadingConnectorMetadata):
        assert self.worker is not None
        if not metadata.offloading_enabled:
            assert not metadata.store_jobs and not metadata.load_jobs
        for job in self._unsubmitted_store_jobs:
            self._submit_store(job)
        self._unsubmitted_store_jobs.clear()

        sync_job_ids: set[int] = set()
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            if isinstance(entry.src_spec, tiering_manager.LazyLoadSpec):
                # The pipeline fetches and copies it in waves.
                if entry.sync:
                    sync_job_ids.add(job_id)
                self._load_jobs[job_id] = None if entry.sync else entry.req_id
                self._lazy_pipeline().add_load(job_id, entry.src_spec, entry.dst_spec)
                continue
            device_ptrs = resolve_device_pointers(entry.dst_spec, self._kv_caches)
            if entry.sync:
                # Its request already runs this step: no finished_recving.
                sync_job_ids.add(job_id)
                self._load_jobs[job_id] = None
                with self._worker_lock:
                    success = self.worker.submit_load(
                        job_id, entry.src_spec, device_ptrs, expedited=True
                    )
            else:
                self._load_jobs[job_id] = entry.req_id
                with self._worker_lock:
                    success = self.worker.submit_load(
                        job_id, entry.src_spec, device_ptrs
                    )
            if success:
                continue
            self._load_jobs.pop(job_id, None)
            self._connector_worker_meta.mark_completed(job_id, success=False)
            if entry.sync:
                # Its request runs this step on unloaded KV; fail loudly.
                raise RuntimeError(f"KV offload sync load job {job_id} failed")
            assert entry.req_id is not None
            self._failed_recving.add(entry.req_id)
            self._rejected_loads.add(entry.req_id)
        if sync_job_ids:
            sync_job_ids = self._flush_lazy(sync_job_ids)
            with self._worker_lock:
                self.worker.wait(sync_job_ids)

    def prepare_store_kv(self, metadata: OffloadingConnectorMetadata):
        for job_id, entry in metadata.store_jobs.items():
            if not self._is_store_writer:
                # Gate before queueing: no _unsubmitted_store_jobs entry.
                self._connector_worker_meta.mark_completed(job_id)
                continue
            # NOTE(orozery): defer the store to the beginning of the next
            # engine step, so that offloading starts AFTER transfers related
            # to token sampling, thereby avoiding delays to token generation.
            assert isinstance(entry.src_spec, GPULoadStoreSpec)
            self._unsubmitted_store_jobs.append(
                _StoreJob(job_id, entry.src_spec, entry.dst_spec)
            )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Returns:
        tuple of (finished_sending, finished_recving). Stores never
        emit finished_sending — the scheduler tracks store completion
        via kv_connector_worker_meta.completed_jobs and fences any
        block reuse via jobs_to_flush. Loads still emit
        finished_recving so the base scheduler can resume requests
        blocked on remote KV (and free aborted-during-load reqs).

        """
        assert self.worker is not None
        finished_recving: set[str] = set(self._rejected_loads)
        self._rejected_loads.clear()
        if self._lazy is not None:
            # The pipeline thread polls the worker and hands back what is not
            # its own.
            results = self._lazy.drain()
        else:
            with self._worker_lock:
                results = self.worker.get_finished()
        for transfer_result in results:
            job_id = transfer_result.job_id
            is_load = job_id in self._load_jobs
            if transfer_result.fatal and is_load:
                # The copy may still write the load's destination blocks.
                raise RuntimeError(f"KV offload load job {job_id} failed fatally")
            if not transfer_result.success:
                self._connector_worker_meta.mark_completed(
                    job_id, success=False, fatal=transfer_result.fatal
                )
                req_id = self._load_jobs.pop(job_id, None)
                if is_load and req_id is None:
                    # Its request already ran this step on the unloaded KV,
                    # which failed_recving cannot undo.
                    raise RuntimeError(f"KV offload sync load job {job_id} failed")
                if req_id is not None:
                    self._failed_recving.add(req_id)
                    finished_recving.add(req_id)
                continue
            if (
                transfer_result.transfer_time is not None
                and transfer_result.transfer_size is not None
            ):
                if is_load:
                    stats = self._connector_worker_meta.transfer_stats.load
                else:
                    stats = self._connector_worker_meta.transfer_stats.store
                stats.record(
                    transfer_result.transfer_size,
                    transfer_result.transfer_time,
                )

            self._connector_worker_meta.mark_completed(job_id)
            req_id = self._load_jobs.pop(job_id, None)
            if req_id is not None:
                finished_recving.add(req_id)

        return set(), finished_recving

    def take_load_error_blocks(self) -> set[int]:
        """Drain the device blocks whose offloaded data could not be loaded."""
        return self._lazy.take_load_errors() if self._lazy is not None else set()

    def take_failed_recving(self) -> set[ReqId]:
        """Drain the requests whose load failed since the last call."""
        failed_recving, self._failed_recving = self._failed_recving, set()
        return failed_recving

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        """Return job completions, and readiness under async_init, since the
        last call."""
        if self._report_ready and self.worker is not None and self.worker.is_ready():
            self._connector_worker_meta.ready_ranks = {self.spec.config.parallel.rank}
            self._report_ready = False
        if (
            not self._connector_worker_meta.completed_jobs
            and not self._connector_worker_meta.ready_ranks
        ):
            return None
        meta = self._connector_worker_meta
        self._connector_worker_meta = OffloadingWorkerMetadata()
        return meta

    def shutdown(self) -> None:
        if self._lazy is not None:
            self._lazy.shutdown()
        self._unsubmitted_store_jobs.clear()
        self._load_jobs.clear()
        self._failed_recving.clear()
        self._connector_worker_meta = OffloadingWorkerMetadata()
        if self.worker is not None:
            self.worker.shutdown()
