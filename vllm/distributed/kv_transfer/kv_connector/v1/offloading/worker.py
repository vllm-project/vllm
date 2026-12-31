# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict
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
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.load_submitter import (
    LoadJob,
    LoadReport,
    LoadSubmitter,
)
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
    TransferResult,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers


class _StoreJob(NamedTuple):
    job_id: int
    src_spec: GPULoadStoreSpec
    dst_spec: LoadStoreSpec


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
    spans: list[KVCacheBlockSpan], sizes: list[int]
) -> KVCacheBlockSpan | None:
    """One span for pages that sit back to back in each block, or None."""
    order = sorted(range(len(spans)), key=lambda i: spans[i].offset)
    first = spans[order[0]]
    end = first.offset
    for i in order:
        span = spans[i]
        if (span.pool, span.block_stride, span.offset) != (
            first.pool,
            first.block_stride,
            end,
        ):
            return None
        end += sizes[i]
    return KVCacheBlockSpan(
        first.pool, first.offset, first.block_stride, end - first.offset
    )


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

        self._load_error_block_ids: set[int] = set()
        # Invalid-block recovery needs a single full-attention group.
        self._block_error_recovery = _supports_block_error_recovery(kv_cache_config)
        self._failed_recving: set[ReqId] = set()
        # Failed loads re-recorded on the next get_finished().
        self._failed_loads: dict[ReqId, LoadJob] = {}
        self._finished_recving: set[str] = set()
        self._unsubmitted_store_jobs: list[_StoreJob] = []
        self._connector_worker_meta = OffloadingWorkerMetadata()
        # Under async_init, report readiness once.
        self._report_ready = self.spec.async_init
        self._load_submitter: LoadSubmitter | None = None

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

        block_tensors: list[CanonicalKVCacheTensor] = []
        block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)
        # Groups with their own CPU offsets: copy a group's pages as one region
        # when they sit back to back, so each block is one copy, not one per layer.
        joined_refs: dict[int, CanonicalKVCacheRef] = {}
        if per_group_layout:
            for group_id in selected_group_ids:
                names = kv_cache_config.kv_cache_groups[group_id].layer_names
                if any(len(memory.layer_spans[n]) != 1 for n in names):
                    continue
                span = _joined_span(
                    [memory.layer_spans[n][0] for n in names],
                    [unpadded_page_size_bytes[n] for n in names],
                )
                if span is None:
                    continue
                num_blocks = kv_cache_config.pool_num_blocks(span.pool)
                block_tensors.append(
                    CanonicalKVCacheTensor(
                        memory.span_view(span, num_blocks), span.length
                    )
                )
                joined_refs[group_id] = CanonicalKVCacheRef(
                    len(block_tensors) - 1, span.length
                )
        joined_layers = {
            n
            for group_id in joined_refs
            for n in kv_cache_config.kv_cache_groups[group_id].layer_names
        }
        # Keep per-layer tensors for packed canonical caches so groups with
        # different page sizes can reset row offsets independently. Non-packed
        # layouts keep aliased tensors so existing canonical row offsets stay
        # unchanged.
        if is_packed and canonical_layout:
            tensor_groups = [[layer_name] for layer_name in tensors_per_block]
        else:
            # Layers that alias the same bytes (cache groups overlay each other)
            # have equal spans and share one transfer region.
            aliased_layers: dict[tuple[KVCacheBlockSpan, ...], list[str]] = defaultdict(
                list
            )
            for layer_name in tensors_per_block:
                if layer_name not in joined_layers:
                    aliased_layers[memory.layer_spans[layer_name]].append(layer_name)
            tensor_groups = list(aliased_layers.values())

        for tensor_layer_names in tensor_groups:
            first_layer_name = tensor_layer_names[0]
            for tensor in tensors_per_block[first_layer_name]:
                block_tensors.append(CanonicalKVCacheTensor(tensor, tensor.shape[1]))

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
        for group_id in selected_group_ids:
            if group_id in joined_refs:
                group_data_refs.append([joined_refs[group_id]])
                continue
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:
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
            self._apply_load_reports()
            submitter = self._load_submitter
            flushed_loads = (
                jobs_to_flush & submitter.outstanding_job_ids
                if submitter is not None
                else set()
            )
            if flushed_loads:
                # Fencing waits only for this batch, not for later submits.
                assert submitter is not None
                submitter.fence(flushed_loads)
            for job in flushed:
                self._submit_store(job)
            if remaining := jobs_to_flush - flushed_loads:
                self.worker.make_compute_wait_stores(remaining)

            for job in unflushed_deferred:
                self._submit_store(job)
        else:
            for job in deferred:
                self._submit_store(job)

    def _submit_store(self, job: _StoreJob) -> None:
        assert self.worker is not None
        device_ptrs = resolve_device_pointers(job.src_spec, self._kv_caches)
        submitted = self.worker.submit_store(job.job_id, device_ptrs, job.dst_spec)
        if not submitted:
            self._connector_worker_meta.mark_completed(job.job_id, success=False)

    def submit_deferred_stores(self) -> None:
        assert self.worker is not None
        for job in self._unsubmitted_store_jobs:
            self._submit_store(job)
        self._unsubmitted_store_jobs.clear()

    def _ensure_load_submitter(self) -> LoadSubmitter:
        assert self.worker is not None
        if self._load_submitter is None:
            self._load_submitter = LoadSubmitter(self.worker, self._kv_caches)
        return self._load_submitter

    def submit_loads_in_background(self, metadata: OffloadingConnectorMetadata) -> None:
        """Queue loads for the submit thread. Sync loads wait until submitted."""
        self._ensure_load_submitter().submit(metadata)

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
        if self._load_submitter is not None:
            self._load_submitter.raise_error()
            self._load_submitter.reap_if_idle()
        self._apply_load_reports()
        for req_id, load in self._failed_loads.items():
            # A failure drained by another call must still ride its completion.
            self._record_failed_load(load)
            self._finished_recving.add(req_id)
        self._failed_loads.clear()
        finished_recving, self._finished_recving = self._finished_recving, set()
        self._apply_store_results(self.worker.get_finished_stores())
        return set(), finished_recving

    def _apply_load_reports(self) -> None:
        if self._load_submitter is None:
            return
        self._load_submitter.raise_error()
        for report in self._load_submitter.take_reports():
            self._apply_load_report(report)

    def _apply_load_report(self, report: LoadReport) -> None:
        self._connector_worker_meta.mark_completed(
            report.job_id, success=report.success, fatal=report.fatal
        )
        if (
            report.success
            and report.transfer_time is not None
            and report.transfer_size is not None
        ):
            self._connector_worker_meta.transfer_stats.load.record(
                report.transfer_size, report.transfer_time
            )
        if not report.success:
            if report.load.req_id is None:
                # Its request already ran this step on the unloaded KV.
                raise RuntimeError(f"KV offload sync load job {report.job_id} failed")
            self._record_failed_load(report.load)
            self._failed_loads[report.load.req_id] = report.load
        if report.load.req_id is not None:
            self._finished_recving.add(report.load.req_id)

    def _apply_store_results(self, transfer_results: list[TransferResult]) -> None:
        for transfer_result in transfer_results:
            job_id = transfer_result.job_id
            if not transfer_result.success:
                self._connector_worker_meta.mark_completed(
                    job_id, success=False, fatal=transfer_result.fatal
                )
                continue
            if (
                transfer_result.transfer_time is not None
                and transfer_result.transfer_size is not None
            ):
                self._connector_worker_meta.transfer_stats.store.record(
                    transfer_result.transfer_size,
                    transfer_result.transfer_time,
                )
            self._connector_worker_meta.mark_completed(job_id)

    def _record_failed_load(self, load: LoadJob) -> None:
        if load.req_id is None:
            return
        if self._block_error_recovery:
            self._load_error_block_ids.update(int(b) for b in load.dst_spec.block_ids)
        else:
            self._failed_recving.add(load.req_id)

    def take_failed_recving(self) -> set[ReqId]:
        """Drain the requests whose load failed since the last call."""
        self._apply_load_reports()
        failed_recving, self._failed_recving = self._failed_recving, set()
        return failed_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Drain the destination blocks that failed to load."""
        self._apply_load_reports()
        block_ids, self._load_error_block_ids = self._load_error_block_ids, set()
        return block_ids

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        """Return job completions, and readiness under async_init, since the
        last call."""
        self._apply_load_reports()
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
        submitter = self._load_submitter
        try:
            if submitter is not None:
                submitter.stop()
                submitter.raise_error()
        finally:
            self._load_submitter = None
            self._unsubmitted_store_jobs.clear()
            self._finished_recving.clear()
            self._failed_loads.clear()
            self._load_error_block_ids.clear()
            self._failed_recving.clear()
            self._connector_worker_meta = OffloadingWorkerMetadata()
            if self.worker is not None:
                self.worker.shutdown()
