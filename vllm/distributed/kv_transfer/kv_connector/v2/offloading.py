# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OffloadingConnector (CPU tier) on KV connector API V2.

The scheduler half is the V1 connector's: it decides what to load and store,
and its load and store jobs run as V2 transfer jobs. Core pins every block a
job reads or writes until all workers report it, so the V1 flushes that kept
a reused block from being overwritten before its store finished are not
needed; a finished request the connector still stores from is held until the
connector drops it. Only the `on_compute` store trigger is supported: other
triggers create stores from blocks core has already freed.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import msgspec

from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_offloading_group_ids,
    validate_extra_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler as V1Scheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker as V1Worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    JobSpec,
    KVConnectorScheduler,
    KVConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    ConnectorEnd,
    GPUBlocks,
    GroupBlocks,
    JobResult,
    TransferJob,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec, StoreTrigger
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
    from vllm.v1.request import Request


class _CPUEnd(msgspec.Struct, array_like=True, frozen=True):
    """The CPU end of a job: the scheduler half's job id and the chunks."""

    offload_job_id: int
    chunk_ids: list[int]


_encode = msgspec.msgpack.Encoder().encode
_decode_cpu_end = msgspec.msgpack.Decoder(_CPUEnd).decode


def _create_spec(vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"):
    offloading_config = build_offloading_config(vllm_config, kv_cache_config)
    validate_extra_config(offloading_config)
    spec = OffloadingSpecFactory.create_spec(offloading_config)
    if spec.async_init or spec.store_triggers != (StoreTrigger.ON_COMPUTE,):
        raise ValueError(
            "KV connector API V2 supports OffloadingConnector only with "
            "store_trigger='on_compute' and without async_init"
        )
    return spec


class _HoldingScheduler(V1Scheduler):
    """Reports the requests it stops tracking."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.removed_req_ids: set[ReqId] = set()

    def is_tracked(self, req_id: ReqId) -> bool:
        return req_id in self._req_status

    def _remove_request(self, req_id: ReqId) -> None:
        super()._remove_request(req_id)
        self.removed_req_ids.add(req_id)


# Loaded by name from the V2 connector registry.
class OffloadingConnectorScheduler(  # unref: ignore[unused-class]
    OffloadingConnector, KVConnectorScheduler
):
    def __init__(self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"):
        KVConnectorBase_V1.__init__(
            self, vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
        )
        spec = _create_spec(vllm_config, kv_cache_config)
        self.connector_worker = None
        self.connector_scheduler = self._v1 = _HoldingScheduler(
            spec, vllm_config, kv_cache_config
        )
        # Index into a GPULoadStoreSpec's groups -> KV cache group id.
        self._group_ids = get_offloading_group_ids(kv_cache_config)
        self._held: set[ReqId] = set()

    def has_pending_push_work(self) -> bool:
        return False

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        # Job results arrive through on_transfer_done.
        pass

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        _, params = super().request_finished_all_groups(request, block_ids)
        # Its last stores are made on the next step, from these blocks.
        hold = self._v1.is_tracked(request.request_id)
        if hold:
            self._held.add(request.request_id)
        return hold, params

    def take_released_requests(self) -> set[str]:
        removed, self._v1.removed_req_ids = self._v1.removed_req_ids, set()
        released = removed & self._held
        self._held -= released
        return released

    def take_jobs(self, scheduler_output: "SchedulerOutput") -> list[JobSpec]:
        meta = self._v1.build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        specs: list[JobSpec] = []
        for job_id, job in meta.load_jobs.items():
            assert not job.sync and isinstance(job.dst_spec, GPULoadStoreSpec)
            specs.append(
                JobSpec(
                    job.req_id,
                    self._cpu_end(job_id, job.src_spec),
                    self._gpu_blocks(job.dst_spec),
                )
            )
        for job_id, job in meta.store_jobs.items():
            assert isinstance(job.src_spec, GPULoadStoreSpec)
            specs.append(
                JobSpec(
                    job.req_id,
                    self._gpu_blocks(job.src_spec),
                    self._cpu_end(job_id, job.dst_spec),
                )
            )
        return specs

    def on_transfer_done(
        self, job: TransferJob, ok: bool, failed_blocks: Sequence[GroupBlocks]
    ) -> None:
        offload_job_id = _decode_cpu_end(job.connector_end.metadata).offload_job_id
        meta = OffloadingWorkerMetadata(
            completed_jobs={offload_job_id: self._v1.config.num_workers}
        )
        if not ok:
            meta.failed_jobs.add(offload_job_id)
        self._v1.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=meta)
        )

    def _gpu_blocks(self, spec: GPULoadStoreSpec) -> GPUBlocks:
        block_ids = spec.block_ids.tolist()
        groups: list[GroupBlocks] = []
        start = 0
        for i, (size, first) in enumerate(zip(spec.group_sizes, spec.block_indices)):
            groups.append(
                GroupBlocks(self._group_ids[i], block_ids[start : start + size], first)
            )
            start += size
        return GPUBlocks(groups)

    @staticmethod
    def _cpu_end(job_id: int, spec: Any) -> ConnectorEnd:
        assert isinstance(spec, CPULoadStoreSpec)
        return ConnectorEnd(_encode(_CPUEnd(job_id, spec.block_ids.tolist())))


# Loaded by name from the V2 connector registry.
class OffloadingConnectorWorker(KVConnectorWorker):  # unref: ignore[unused-class]
    def __init__(
        self,
        name: str,
        rank: int,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
        complete: "Callable[[Sequence[JobResult]], None]",
        send: "Callable[[bytes], None]",
    ):
        super().__init__(
            name, rank, vllm_config, kv_cache_config, kv_caches, complete, send
        )
        # Reuse the V1 worker half's registration of the KV caches.
        self._v1 = V1Worker(
            _create_spec(vllm_config, kv_cache_config), vllm_config, kv_cache_config
        )
        self._v1.register_kv_caches(kv_caches)
        assert self._v1.worker is not None
        self._worker = self._v1.worker
        self._loads: set[int] = set()
        self._in_flight: set[int] = set()

    def submit(self, jobs: Sequence[TransferJob]) -> None:
        results: list[JobResult] = []
        for job in jobs:
            groups = job.gpu_blocks.groups
            gpu_spec = GPULoadStoreSpec(
                [block_id for g in groups for block_id in g.block_ids],
                group_sizes=[len(g.block_ids) for g in groups],
                block_indices=[g.first_block_index for g in groups],
            )
            cpu_spec = CPULoadStoreSpec(
                _decode_cpu_end(job.connector_end.metadata).chunk_ids
            )
            device_ptrs = resolve_device_pointers(gpu_spec, self._v1._kv_caches)
            if job.is_load:
                submitted = self._worker.submit_load(job.job_id, cpu_spec, device_ptrs)
                self._loads.add(job.job_id)
            elif self._v1._is_store_writer:
                submitted = self._worker.submit_store(job.job_id, device_ptrs, cpu_spec)
            else:
                results.append(JobResult(job.job_id, True))
                continue
            if submitted:
                self._in_flight.add(job.job_id)
            else:
                self._loads.discard(job.job_id)
                results.append(JobResult(job.job_id, False))
        if results:
            self.complete(results)

    def has_pending(self) -> bool:
        return bool(self._in_flight)

    def poll(self) -> None:
        results: list[JobResult] = []
        for transfer in self._worker.get_finished():
            self._in_flight.discard(transfer.job_id)
            if transfer.fatal and transfer.job_id in self._loads:
                # The copy may still write the load's destination blocks.
                raise RuntimeError(
                    f"KV offload load job {transfer.job_id} failed fatally"
                )
            self._loads.discard(transfer.job_id)
            results.append(JobResult(transfer.job_id, transfer.success))
        if results:
            self.complete(results)

    def shutdown(self) -> None:
        self._v1.shutdown()
