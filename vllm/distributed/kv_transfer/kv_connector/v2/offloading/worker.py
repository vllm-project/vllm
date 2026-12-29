# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native V2 worker half of OffloadingConnector (CPU tier)."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    build_canonical_kv_caches,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
    is_direct_store_writer,
)
from vllm.distributed.kv_transfer.kv_connector.v2.base import KVConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    GPUBlocks,
    GroupBlocks,
    JobResult,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v2.offloading.config import (
    create_validated_cpu_spec,
    decode_cpu_end,
)
from vllm.distributed.kv_transfer.kv_connector.v2.worker import EventWaiter
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews


# Loaded by name from the V2 connector registry.
class OffloadingConnectorWorker(KVConnectorWorker):  # unref: ignore[unused-class]
    """Native V2 worker half of OffloadingConnector (CPU tier)."""

    def __init__(
        self,
        name: str,
        rank: int,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
        complete: Callable[[Sequence[JobResult]], None],
        request_poll: Callable[[], None],
        on_error: Callable[[Exception], None],
    ):
        super().__init__(
            name,
            rank,
            vllm_config,
            kv_cache_config,
            kv_caches,
            complete,
            request_poll,
            on_error,
        )
        self._spec = create_validated_cpu_spec(vllm_config, kv_cache_config)
        self._group_ids = get_offloading_group_ids(kv_cache_config)
        self._group_index = {gid: idx for idx, gid in enumerate(self._group_ids)}
        self._is_store_writer = is_direct_store_writer(self._spec)
        self._kv_caches = build_canonical_kv_caches(
            vllm_config,
            kv_cache_config,
            kv_caches,
            self._group_ids,
            canonical_layout=self._spec.config.canonical_layout,
        )
        self._worker = self._spec.get_worker(self._kv_caches)
        self._worker.start_deferred_setup()
        # Transfers of one direction run in order: a waiter per direction asks
        # for a poll as each completes and forwards any CUDA error to runtime.
        self._waiters = {
            is_load: EventWaiter(
                "KVOffloadCompletions", lambda *_: self.request_poll(), self.on_error
            )
            for is_load in (True, False)
        }

    def _to_gpu_spec(self, gpu_blocks: GPUBlocks) -> GPULoadStoreSpec:
        """Normalize incoming `GroupBlocks` by `group_id` into the worker's
        exact registered group order, filling omitted groups as empty and
        rejecting unknown or duplicate group IDs."""
        ordered: list[GroupBlocks | None] = [None] * len(self._group_ids)
        for g in gpu_blocks.groups:
            pos = self._group_index.get(g.group_id)
            if pos is None:
                raise ValueError(
                    f"Unknown KV cache group_id {g.group_id} for "
                    f"OffloadingConnector (registered: {self._group_ids})"
                )
            if ordered[pos] is not None:
                raise ValueError(f"Duplicate KV cache group_id {g.group_id} in job")
            ordered[pos] = g

        block_ids: list[int] = []
        group_sizes: list[int] = []
        block_indices: list[int] = []
        for g in ordered:
            if g is None or not g.block_ids:
                group_sizes.append(0)
                block_indices.append(0)
            else:
                block_ids.extend(g.block_ids)
                group_sizes.append(len(g.block_ids))
                block_indices.append(g.first_block)
        return GPULoadStoreSpec(
            block_ids,
            group_sizes=group_sizes,
            block_indices=block_indices,
        )

    def submit(self, jobs: Sequence[TransferJob]) -> None:
        results: list[JobResult] = []
        for job in jobs:
            if not job.is_load and not self._is_store_writer:
                results.append(JobResult(job.job_id, True))
                continue
            gpu_spec = self._to_gpu_spec(job.gpu_blocks)
            cpu_spec = CPULoadStoreSpec(
                decode_cpu_end(job.connector_end.metadata).chunk_ids
            )
            device_ptrs = resolve_device_pointers(gpu_spec, self._kv_caches)
            if job.is_load:
                submitted = self._worker.submit_load(job.job_id, cpu_spec, device_ptrs)
            else:
                submitted = self._worker.submit_store(job.job_id, device_ptrs, cpu_spec)
            if submitted:
                event = self._worker.completion_event(job.job_id)
                assert event is not None, (
                    "V2 OffloadingConnectorWorker requires completion_event()"
                )
                self._waiters[job.is_load].put(event, None)
            else:
                results.append(JobResult(job.job_id, False))
        if results:
            self.complete(results)

    def poll(self) -> None:
        results: list[JobResult] = []
        for transfer in self._worker.get_finished():
            if transfer.fatal:
                # A fatal load or store may still touch GPU or CPU memory;
                # fail the worker rather than releasing pins or reusing chunks.
                raise RuntimeError(f"KV offload job {transfer.job_id} failed fatally")
            results.append(JobResult(transfer.job_id, transfer.success))
        if results:
            self.complete(results)

    def shutdown(self) -> None:
        stopped = [waiter.close() for waiter in self._waiters.values()]
        if not all(stopped):
            raise RuntimeError(
                "KV offload completion waiter thread did not stop before shutdown"
            )
        self._worker.shutdown()
