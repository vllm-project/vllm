# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import queue
import threading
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


class _LoadJob(NamedTuple):
    # None for a sync load, whose request runs in the same step.
    req_id: ReqId | None
    dst_spec: GPULoadStoreSpec


class _LoadFence(NamedTuple):
    job_ids: set[int]
    done: threading.Event


class _LoadReap(NamedTuple):
    done: threading.Event


_WAKE_LOAD_THREAD = object()


def _supports_block_error_recovery(kv_cache_config: KVCacheConfig) -> bool:
    """Whether rewinding to failed block ids is safe for every group."""
    groups = kv_cache_config.kv_cache_groups
    if len(groups) != 1:
        return False
    group = groups[0]
    if isinstance(group.manager_config.params, SlidingWindowManager.Params):
        return False
    return not is_mamba_prefix_caching_group(group)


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

        # job_id -> the load's request and destination spec.
        self._load_jobs: dict[int, _LoadJob] = {}
        self._load_error_block_ids: set[int] = set()
        # Invalid-block recovery needs a single full-attention group.
        self._block_error_recovery = _supports_block_error_recovery(kv_cache_config)
        self._failed_recving: set[ReqId] = set()
        # Loads rejected at submit time, reported on the next get_finished().
        self._rejected_loads: dict[ReqId, _LoadJob] = {}
        # Load completions polled by the submit thread for the next get_finished().
        self._finished_load_results: list[TransferResult] = []
        self._unsubmitted_store_jobs: list[_StoreJob] = []
        self._connector_worker_meta = OffloadingWorkerMetadata()
        # Under async_init, report readiness once.
        self._report_ready = self.spec.async_init
        self._load_submit_thread: threading.Thread | None = None
        self._load_submit_error: BaseException | None = None
        # Job maps and completion metadata shared with the submit thread.
        self._connector_state_lock = threading.Lock()
        # Store-direction calls, and worker methods that still touch store state.
        self._store_worker_lock = threading.Lock()
        self._load_submit_ready = threading.Event()
        self._load_submit_queue: queue.SimpleQueue[
            OffloadingConnectorMetadata | _LoadReap | object | None
        ] = queue.SimpleQueue()
        self._load_submit_pending = 0
        self._load_submit_idle = threading.Event()
        self._load_submit_idle.set()
        # Load job ids queued for the submit thread and not yet submitted.
        self._unsubmitted_load_ids: set[int] = set()
        self._load_submit_waiters: list[tuple[set[int], threading.Event]] = []
        self._load_fence: _LoadFence | None = None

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
        # slots of the only segment. Offload the whole slot as one transfer region.
        pages = {s for n in tensors_per_block for s in memory.layer_spans[n]}
        segments = memory.segments
        if len(segments) == 1 and len(pages) > 1:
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
        # Layers that alias the same bytes (cache groups overlay each other) have
        # equal spans and share one transfer region.
        aliased_layers: dict[tuple[KVCacheBlockSpan, ...], list[str]] = defaultdict(
            list
        )
        for layer_name in tensors_per_block:
            aliased_layers[memory.layer_spans[layer_name]].append(layer_name)

        for tensor_layer_names in aliased_layers.values():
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
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:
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
        if jobs_to_flush:
            # A flushed load must be submitted before compute can wait on it.
            # Store-only flushes do not wait for unrelated load batches.
            self._wait_for_flushed_load_submits(jobs_to_flush)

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
            with self._connector_state_lock:
                flushed_loads = jobs_to_flush & self._load_jobs.keys()
            if flushed_loads:
                self._fence_loads(flushed_loads)
            for job in flushed:
                self._submit_store(job)
            if remaining := jobs_to_flush - flushed_loads:
                with self._store_worker_lock:
                    self.worker.make_compute_wait(remaining)

            for job in unflushed_deferred:
                self._submit_store(job)
        else:
            for job in deferred:
                self._submit_store(job)

    def _submit_store(self, job: _StoreJob) -> None:
        assert self.worker is not None
        device_ptrs = resolve_device_pointers(job.src_spec, self._kv_caches)
        with self._store_worker_lock:
            submitted = self.worker.submit_store(job.job_id, device_ptrs, job.dst_spec)
        if not submitted:
            with self._connector_state_lock:
                self._connector_worker_meta.mark_completed(job.job_id, success=False)

    def submit_deferred_stores(self) -> None:
        assert self.worker is not None
        for job in self._unsubmitted_store_jobs:
            self._submit_store(job)
        self._unsubmitted_store_jobs.clear()

    def _raise_load_submit_error(self) -> None:
        if self._load_submit_error is not None:
            error, self._load_submit_error = self._load_submit_error, None
            raise error

    def _ensure_load_submit_thread(self) -> None:
        thread = self._load_submit_thread
        if thread is not None and thread.is_alive():
            return
        device_index = (
            torch.accelerator.current_device_index()
            if torch.cuda.is_available()
            else None
        )
        self._load_submit_ready.clear()
        self._load_submit_thread = threading.Thread(
            target=self._load_submit_loop,
            args=(device_index,),
            name="kv-load-submit",
            daemon=True,
        )
        self._load_submit_thread.start()
        self._load_submit_ready.wait()
        self._raise_load_submit_error()

    def _load_submit_loop(self, device_index: int | None) -> None:
        setup_failed = False
        try:
            if device_index is not None:
                torch.accelerator.set_device_index(device_index)
        except BaseException as error:
            self._load_submit_error = error
            setup_failed = True
        finally:
            self._load_submit_ready.set()
        if setup_failed:
            return
        while True:
            item = self._load_submit_queue.get()
            if item is None:
                self._run_load_fence()
                return
            if item is _WAKE_LOAD_THREAD:
                self._notify_load_submit_waiters()
                self._run_load_fence()
                continue
            if isinstance(item, _LoadReap):
                try:
                    self._stash_finished_loads()
                except BaseException as error:
                    self._load_submit_error = error
                finally:
                    item.done.set()
                continue
            assert isinstance(item, OffloadingConnectorMetadata)
            try:
                self._submit_loads(item)
            except BaseException as error:
                self._load_submit_error = error
            finally:
                with self._connector_state_lock:
                    self._unsubmitted_load_ids.difference_update(item.load_jobs)
                    self._load_submit_pending -= 1
                    if self._load_submit_pending == 0:
                        self._load_submit_idle.set()
                self._notify_load_submit_waiters()
                self._run_load_fence()

    def _wait_for_load_submit(self) -> None:
        self._load_submit_idle.wait()
        self._raise_load_submit_error()

    def _wait_for_flushed_load_submits(self, job_ids: set[int]) -> None:
        done = threading.Event()
        with self._connector_state_lock:
            waiting = bool(job_ids & self._unsubmitted_load_ids)
            if waiting:
                self._load_submit_waiters.append((job_ids, done))
        if waiting:
            done.wait()
        self._raise_load_submit_error()

    def _notify_load_submit_waiters(self) -> None:
        with self._connector_state_lock:
            pending = self._unsubmitted_load_ids
            ready = [
                waiter
                for waiter in self._load_submit_waiters
                if not (waiter[0] & pending)
            ]
            self._load_submit_waiters = [
                waiter for waiter in self._load_submit_waiters if waiter[0] & pending
            ]
        for _, done in ready:
            done.set()

    def _fence_loads(self, job_ids: set[int]) -> None:
        fence = _LoadFence(job_ids, threading.Event())
        with self._connector_state_lock:
            self._load_fence = fence
        self._ensure_load_submit_thread()
        self._load_submit_queue.put(_WAKE_LOAD_THREAD)
        fence.done.wait()
        self._raise_load_submit_error()

    def _run_load_fence(self) -> None:
        assert self.worker is not None
        with self._connector_state_lock:
            fence = self._load_fence
            if fence is None or fence.job_ids & self._unsubmitted_load_ids:
                return
            active = fence.job_ids & self._load_jobs.keys()
            self._load_fence = None
        try:
            if active:
                # make_compute_wait still looks up store jobs on some backends.
                with self._store_worker_lock:
                    self.worker.make_compute_wait(active)
                self._stash_finished_loads()
        finally:
            fence.done.set()

    def _stop_load_submit_thread(self) -> None:
        thread = self._load_submit_thread
        if thread is None:
            return
        self._load_submit_queue.put(None)
        thread.join()
        self._load_submit_thread = None

    def submit_loads_in_background(self, metadata: OffloadingConnectorMetadata) -> None:
        """Queue loads for the submit thread. Sync loads wait until submitted."""
        self._raise_load_submit_error()
        sync = any(entry.sync for entry in metadata.load_jobs.values())
        if sync:
            self._wait_for_load_submit()
        self._ensure_load_submit_thread()
        with self._connector_state_lock:
            self._unsubmitted_load_ids.update(metadata.load_jobs)
            self._load_submit_pending += 1
            self._load_submit_idle.clear()
        self._load_submit_queue.put(metadata)
        if sync:
            self._wait_for_load_submit()

    def _submit_loads(self, metadata: OffloadingConnectorMetadata) -> None:
        assert self.worker is not None
        sync_job_ids: set[int] = set()
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            load = _LoadJob(None if entry.sync else entry.req_id, entry.dst_spec)
            device_ptrs = resolve_device_pointers(entry.dst_spec, self._kv_caches)
            with self._connector_state_lock:
                self._load_jobs[job_id] = load
            if entry.sync:
                sync_job_ids.add(job_id)
            success = self.worker.submit_load(
                job_id,
                entry.src_spec,
                device_ptrs,
                expedited=entry.sync,
            )
            self._stash_finished_loads()
            with self._connector_state_lock:
                self._unsubmitted_load_ids.discard(job_id)
            self._notify_load_submit_waiters()
            self._run_load_fence()
            if success:
                continue
            with self._connector_state_lock:
                self._load_jobs.pop(job_id, None)
                self._connector_worker_meta.mark_completed(job_id, success=False)
                req_id = self._finish_failed_load(job_id, load)
                self._rejected_loads[req_id] = load
        if sync_job_ids:
            # wait() still looks up store jobs on some backends.
            with self._store_worker_lock:
                self.worker.wait(sync_job_ids)

    def prepare_store_kv(self, metadata: OffloadingConnectorMetadata):
        for job_id, entry in metadata.store_jobs.items():
            if not self._is_store_writer:
                # Gate before queueing: no _unsubmitted_store_jobs entry.
                with self._connector_state_lock:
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
        self._raise_load_submit_error()
        self._reap_idle_loads()
        with self._connector_state_lock:
            finished_recving: set[str] = set()
            for req_id, load in self._rejected_loads.items():
                # take_failed_recving() may already have drained this rejection.
                if self._block_error_recovery:
                    self._load_error_block_ids.update(
                        int(b) for b in load.dst_spec.block_ids
                    )
                else:
                    self._failed_recving.add(req_id)
                finished_recving.add(req_id)
            self._rejected_loads.clear()
            load_results = self._finished_load_results
            self._finished_load_results = []
        self._apply_transfer_results(load_results, finished_recving)
        if self._store_worker_lock.acquire(blocking=False):
            try:
                store_results = self.worker.get_finished_stores()
            finally:
                self._store_worker_lock.release()
            self._apply_transfer_results(store_results, finished_recving)
        return set(), finished_recving

    def _reap_idle_loads(self) -> None:
        """Ask the submit thread to poll loads, unless a submit is in flight."""
        thread = self._load_submit_thread
        if thread is None or not thread.is_alive():
            return
        with self._connector_state_lock:
            idle = self._load_submit_pending == 0
        if not idle:
            return
        reap = _LoadReap(threading.Event())
        self._load_submit_queue.put(reap)
        reap.done.wait()
        self._raise_load_submit_error()

    def _stash_finished_loads(self) -> None:
        """Poll load completions on the submit thread."""
        assert self.worker is not None
        transfer_results = self.worker.get_finished_loads()
        if not transfer_results:
            return
        with self._connector_state_lock:
            self._finished_load_results.extend(transfer_results)

    def _apply_transfer_results(
        self,
        transfer_results: list[TransferResult],
        finished_recving: set[str],
    ) -> None:
        for transfer_result in transfer_results:
            job_id = transfer_result.job_id
            with self._connector_state_lock:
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
                load = self._load_jobs.pop(job_id, None)
                if load is not None and load.req_id is not None:
                    finished_recving.add(load.req_id)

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
        with self._connector_state_lock:
            failed_recving, self._failed_recving = self._failed_recving, set()
        return failed_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Drain the destination blocks that failed to load."""
        with self._connector_state_lock:
            block_ids, self._load_error_block_ids = self._load_error_block_ids, set()
        return block_ids

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        """Return job completions, and readiness under async_init, since the
        last call."""
        with self._connector_state_lock:
            if (
                self._report_ready
                and self.worker is not None
                and self.worker.is_ready()
            ):
                self._connector_worker_meta.ready_ranks = {
                    self.spec.config.parallel.rank
                }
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
        try:
            self._wait_for_load_submit()
        finally:
            try:
                self._stop_load_submit_thread()
            finally:
                self._unsubmitted_store_jobs.clear()
                self._load_jobs.clear()
                self._finished_load_results.clear()
                self._load_error_block_ids.clear()
                self._failed_recving.clear()
                self._connector_worker_meta = OffloadingWorkerMetadata()
                if self.worker is not None:
                    self.worker.shutdown()
