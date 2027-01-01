# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import Counter, defaultdict
from contextlib import suppress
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
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    _TransferMetricName,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.core.kv_cache_utils import is_mamba_prefix_caching_group
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheBlockSpan,
    KVCacheConfig,
    KVCacheViews,
    MambaSpec,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingSpec,
    OffloadingWorker,
    StoreTrigger,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers


class _StoreJob(NamedTuple):
    job_id: int
    src_spec: GPULoadStoreSpec
    dst_spec: LoadStoreSpec


class _LoadJob(NamedTuple):
    # None for a sync load, whose request runs in the same step.
    req_id: ReqId | None
    dst_spec: GPULoadStoreSpec


def _supports_block_error_recovery(kv_cache_config: KVCacheConfig) -> bool:
    """Whether rewinding to failed block ids is safe for every group."""
    groups = kv_cache_config.kv_cache_groups
    if len(groups) != 1:
        return False
    group = groups[0]
    if isinstance(group.manager_config.params, SlidingWindowManager.Params):
        return False
    return not is_mamba_prefix_caching_group(group)


def _joined_span(
    spans: list[KVCacheBlockSpan],
    sizes: list[int],
    *,
    preserve_order: bool = False,
    exact_sizes: bool = False,
) -> KVCacheBlockSpan | None:
    """One span for pages that sit back to back in each block, or None."""
    if not spans:
        return None
    order = (
        range(len(spans))
        if preserve_order
        else sorted(range(len(spans)), key=lambda i: spans[i].offset)
    )
    first = spans[order[0]]
    end = first.offset
    for i in order:
        span = spans[i]
        if (span.pool, span.block_stride, span.offset) != (
            first.pool,
            first.block_stride,
            end,
        ) or (exact_sizes and span.length != sizes[i]):
            return None
        end += sizes[i]
    length = end - first.offset
    if length > first.block_stride:
        return None
    return KVCacheBlockSpan(first.pool, first.offset, first.block_stride, length)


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
            or (
                not self.spec.config.replicated_layout
                and any(g.replicated_layout for g in self.spec.config.groups)
            )
            or self.spec.config.canonical_layout
            or parallel.rank == 0
            or (
                self.spec.config.replicated_layout
                and parallel.rank % parallel.local_world_size == 0
            )
        )

        # job_id -> the load's request and destination spec.
        self._load_jobs: dict[int, _LoadJob] = {}
        self._load_error_block_ids: set[int] = set()
        # Invalid-block recovery needs a single full-attention group.
        self._block_error_recovery = _supports_block_error_recovery(kv_cache_config)
        self._failed_recving: set[ReqId] = set()
        # Loads rejected at submit time, reported on the next get_finished().
        self._rejected_loads: set[ReqId] = set()
        self._unsubmitted_store_jobs: list[_StoreJob] = []
        self._connector_worker_meta = OffloadingWorkerMetadata()
        # Under async_init, report readiness once.
        self._report_ready = self.spec.async_init

    def _init_worker(self, kv_caches: CanonicalKVCaches) -> None:
        self._kv_caches = kv_caches
        self.worker = self.spec.get_worker(kv_caches)
        self.worker.start_deferred_setup()

    def register_kv_caches(self, kv_caches: KVCacheViews):
        kv_cache_config = self.kv_cache_config
        memory = kv_caches.memory
        selected_group_ids = get_offloading_group_ids(kv_cache_config)
        mappings = derive_canonical_mappings(
            self.vllm_config, kv_cache_config, kv_caches
        )

        # layer_name -> each span of its page, as a (num_blocks, bytes) tensor
        tensors_per_block: dict[str, tuple[torch.Tensor, ...]] = {}
        # layer_name -> size of the (un-padded) page in bytes, per span
        unpadded_page_size_bytes: dict[str, int] = {}
        for group_id in selected_group_ids:
            kv_cache_group = kv_cache_config.kv_cache_groups[group_id]
            assert not kv_cache_group.host_resident
            split = kv_caches.kernel_block_sizes[group_id] != kv_cache_group.block_size
            for layer_name, spec in kv_cache_group.kv_cache_specs.items():
                if not isinstance(spec, (AttentionSpec, MambaSpec)):
                    raise NotImplementedError
                unpadded = spec.unpadded_page_size_bytes
                # A padded page split into kernel blocks spreads its padding
                # over them, but offloading copies the payload from page start.
                if split and spec.page_size_bytes > unpadded:
                    raise NotImplementedError(
                        "KV offloading does not support padded KV pages split "
                        f"into kernel blocks (layer {layer_name}). Use an "
                        "attention backend that takes the full block size."
                    )
                spans = memory.layer_spans[layer_name]
                tensors_per_block[layer_name] = tuple(
                    memory.span_view(span, kv_cache_config.pool_num_blocks(span.pool))
                    for span in spans
                )
                unpadded_page_size_bytes[layer_name] = unpadded // len(spans)

        # Packed layouts (e.g. DSv4) place several layers' pages in the block
        # slots of the only segment. In direct mode, offload the whole slot as
        # one transfer region, unless groups need separate CPU offsets;
        # canonical mode keeps per-layer refs so each layer maps into its own
        # canonical page.
        canonical_layout = self.spec.config.canonical_layout
        per_group_layout = (
            self.spec.replicated_layout and not self.spec.config.replicated_layout
        )
        pages = {s for n in tensors_per_block for s in memory.layer_spans[n]}
        segments = memory.segments
        is_packed = len(segments) == 1 and len(pages) > 1
        if is_packed and not canonical_layout and not per_group_layout:
            (segment,) = segments
            stride = segment.block_stride
            packed = memory.span_view(
                segment, kv_cache_config.pool_num_blocks(segment.pool)
            )
            self._init_worker(
                CanonicalKVCaches(
                    [CanonicalKVCacheTensor(packed, stride)],
                    [[CanonicalKVCacheRef(0, stride)] for _ in selected_group_ids],
                )
            )
            return

        # Copy a group's pages as one region when they sit back to back in each
        # block. Direct non-packed layouts (e.g. HiSparse, whose host pool adds
        # extra segments) join unshared, unpadded groups in layer order when
        # blocks_per_chunk == 1 so CPU row and persisted file layouts stay
        # bit-identical.
        join_direct_groups = (
            not canonical_layout
            and not per_group_layout
            and self.spec.config.cache.blocks_per_chunk == 1
        )
        joined_spans: dict[int, KVCacheBlockSpan] = {}
        if per_group_layout or join_direct_groups:
            span_counts = (
                Counter(
                    s
                    for group_id in selected_group_ids
                    for n in kv_cache_config.kv_cache_groups[group_id].layer_names
                    for s in memory.layer_spans[n]
                )
                if join_direct_groups
                else None
            )
            for group_id in selected_group_ids:
                names = kv_cache_config.kv_cache_groups[group_id].layer_names
                if (join_direct_groups and len(names) <= 1) or any(
                    len(memory.layer_spans[n]) != 1 for n in names
                ):
                    continue
                spans = [memory.layer_spans[n][0] for n in names]
                if span_counts is not None and any(span_counts[s] != 1 for s in spans):
                    continue
                span = _joined_span(
                    spans,
                    [unpadded_page_size_bytes[n] for n in names],
                    preserve_order=join_direct_groups,
                    exact_sizes=join_direct_groups,
                )
                if span is not None:
                    joined_spans[group_id] = span

        joined_layers = {
            n
            for group_id in joined_spans
            for n in kv_cache_config.kv_cache_groups[group_id].layer_names
        }
        # Keep per-layer tensors for packed canonical caches so groups with
        # different page sizes can reset row offsets independently. Non-packed
        # layouts keep aliased tensors so existing canonical row offsets stay
        # unchanged.
        aliased_layers: dict[tuple[KVCacheBlockSpan, ...], list[str]] = defaultdict(
            list
        )
        if not (is_packed and canonical_layout):
            # Layers that alias the same bytes (cache groups overlay each other)
            # have equal spans and share one transfer region.
            for layer_name in tensors_per_block:
                if layer_name not in joined_layers:
                    aliased_layers[memory.layer_spans[layer_name]].append(layer_name)

        block_tensors: list[CanonicalKVCacheTensor] = []
        block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)
        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for group_id in selected_group_ids:
            if (span := joined_spans.get(group_id)) is not None:
                num_blocks = kv_cache_config.pool_num_blocks(span.pool)
                block_tensors.append(
                    CanonicalKVCacheTensor(
                        memory.span_view(span, num_blocks), span.length
                    )
                )
                group_data_refs.append(
                    [CanonicalKVCacheRef(len(block_tensors) - 1, span.length)]
                )
                continue

            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:
                if layer_name not in block_data_refs:
                    tensor_layer_names = (
                        [layer_name]
                        if is_packed and canonical_layout
                        else aliased_layers[memory.layer_spans[layer_name]]
                    )
                    for tensor in tensors_per_block[layer_name]:
                        block_tensors.append(
                            CanonicalKVCacheTensor(tensor, tensor.shape[1])
                        )
                        curr_tensor_idx = len(block_tensors) - 1
                        for aliased_name in tensor_layer_names:
                            mapping = (
                                mappings.get(aliased_name)
                                if len(tensors_per_block[layer_name]) == 1
                                else None
                            )
                            assert (
                                mapping is None
                                or mapping.local_page_size_bytes
                                == unpadded_page_size_bytes[aliased_name]
                            )
                            block_data_refs[aliased_name].append(
                                CanonicalKVCacheRef(
                                    tensor_idx=curr_tensor_idx,
                                    page_size_bytes=(
                                        unpadded_page_size_bytes[aliased_name]
                                    ),
                                    mapping=mapping,
                                )
                            )
                group_refs += block_data_refs[layer_name]
            group_data_refs.append(group_refs)

        canonical_kv_caches = CanonicalKVCaches(
            tensors=block_tensors,
            group_data_refs=group_data_refs,
            packed=is_packed,
        )

        self._init_worker(canonical_kv_caches)

    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata):
        assert self.worker is not None
        jobs_to_flush = kv_connector_metadata.jobs_to_flush or set()

        # Pop the flushed jobs out of store_jobs so they run in this step
        # ahead of background stores, and prepare_store_kv must not defer them.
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

        if (
            kv_connector_metadata.store_jobs
            and StoreTrigger.ON_PREEMPTION in self.spec.store_triggers
        ):
            # Remaining preemption stores already have computed KV; queue them
            # so the drain below submits them after any compute waits.
            self.prepare_store_kv(kv_connector_metadata)
            kv_connector_metadata.store_jobs.clear()

        deferred, self._unsubmitted_store_jobs = self._unsubmitted_store_jobs, []
        if jobs_to_flush:
            unflushed_deferred: list[_StoreJob] = []
            for job in deferred:
                if job.job_id in jobs_to_flush:
                    self._submit_store(job)
                else:
                    unflushed_deferred.append(job)

            # Loads may still be reading chunks that stores reuse after a reset.
            flushed_loads = jobs_to_flush & self._load_jobs.keys()
            if flushed_loads:
                self.worker.make_compute_wait(flushed_loads)
            for job in flushed:
                self._submit_store(job)
            if remaining := jobs_to_flush - flushed_loads:
                self.worker.make_compute_wait(remaining)

            if jobs_to_wait := kv_connector_metadata.jobs_to_wait:
                # The filesystem worker drains all I/O before raising a store
                # failure. get_finished() reports it to the cache manager.
                with suppress(OSError, RuntimeError):
                    self.worker.wait(jobs_to_wait)
                # A single Push registration can authorize writes to every TP
                # shard. Even ranks without a local copy must join this fence.
                if self.vllm_config.parallel_config.tensor_parallel_size > 1:
                    get_tp_group().barrier()

            for job in unflushed_deferred:
                self._submit_store(job)
        else:
            for job in deferred:
                self._submit_store(job)

    def _submit_store(self, job: _StoreJob) -> None:
        assert self.worker is not None
        device_ptrs = resolve_device_pointers(job.src_spec, self._kv_caches)
        if not self.worker.submit_store(job.job_id, device_ptrs, job.dst_spec):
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
            load = _LoadJob(None if entry.sync else entry.req_id, entry.dst_spec)
            self._load_jobs[job_id] = load
            device_ptrs = resolve_device_pointers(entry.dst_spec, self._kv_caches)
            if entry.sync:
                sync_job_ids.add(job_id)
                success = self.worker.submit_load(
                    job_id, entry.src_spec, device_ptrs, expedited=True
                )
            else:
                success = self.worker.submit_load(job_id, entry.src_spec, device_ptrs)
            if success:
                continue
            self._load_jobs.pop(job_id, None)
            self._connector_worker_meta.mark_completed(job_id, success=False)
            self._rejected_loads.add(self._finish_failed_load(job_id, load))
        if sync_job_ids:
            self.worker.wait(sync_job_ids)

    def prepare_store_kv(self, metadata: OffloadingConnectorMetadata):
        for job_id, entry in metadata.store_jobs.items():
            if not self._is_store_writer:
                # Gate before queueing: no _unsubmitted_store_jobs entry.
                self._connector_worker_meta.mark_completed(job_id)
                continue
            # NOTE(orozery): ON_COMPUTE stores are deferred to the beginning of
            # the next engine step so offloading starts AFTER transfers related
            # to token sampling; ON_PREEMPTION stores queued from
            # handle_preemptions() drain in the same step after compute waits.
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
        for transfer_result in self.worker.get_finished():
            job_id = transfer_result.job_id
            is_load = job_id in self._load_jobs
            if transfer_result.fatal and is_load:
                # The copy may still write the load's destination blocks.
                raise RuntimeError(f"KV offload load job {job_id} failed fatally")
            if not transfer_result.success:
                self._connector_worker_meta.mark_completed(
                    job_id, success=False, fatal=transfer_result.fatal
                )
                load = self._load_jobs.pop(job_id, None)
                if load is not None:
                    finished_recving.add(self._finish_failed_load(job_id, load))
                continue
            size = transfer_result.transfer_size
            elapsed = transfer_result.transfer_time
            if size is not None and elapsed is not None:
                stats = self._connector_worker_meta.transfer_stats
                if is_load:
                    stats.increase_counter(_TransferMetricName.LOAD_BYTES, size)
                    stats.increase_counter(_TransferMetricName.LOAD_TIME, elapsed)
                    stats.observe_histogram(_TransferMetricName.LOAD_SIZE, size)
                else:
                    stats.increase_counter(_TransferMetricName.STORE_BYTES, size)
                    stats.increase_counter(_TransferMetricName.STORE_TIME, elapsed)
                    stats.observe_histogram(_TransferMetricName.STORE_SIZE, size)

            self._connector_worker_meta.mark_completed(job_id)
            load = self._load_jobs.pop(job_id, None)
            if load is not None and load.req_id is not None:
                finished_recving.add(load.req_id)

        return set(), finished_recving

    def _finish_failed_load(self, job_id: int, load: _LoadJob) -> ReqId:
        """Record a failed load; return the request to report finished."""
        if load.req_id is None:
            # Its request already ran this step on the unloaded KV.
            raise RuntimeError(f"KV offload sync load job {job_id} failed")
        if self._block_error_recovery:
            self._load_error_block_ids.update(int(b) for b in load.dst_spec.block_ids)
        else:
            self._failed_recving.add(load.req_id)
        return load.req_id

    def take_failed_recving(self) -> set[ReqId]:
        """Drain the requests whose load failed since the last call."""
        failed_recving, self._failed_recving = self._failed_recving, set()
        return failed_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Drain the destination blocks that failed to load."""
        block_ids, self._load_error_block_ids = self._load_error_block_ids, set()
        return block_ids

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
        self._unsubmitted_store_jobs.clear()
        self._load_jobs.clear()
        self._load_error_block_ids.clear()
        self._failed_recving.clear()
        self._connector_worker_meta = OffloadingWorkerMetadata()
        if self.worker is not None:
            self.worker.shutdown()
