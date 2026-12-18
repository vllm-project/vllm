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

import queue
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import msgspec
import torch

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
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.candidates import (  # noqa: E501
    select_store_candidates,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.on_compute import (  # noqa: E501
    OnComputeStoreHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker as V1Worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    FinishedJob,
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
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import GPULoadStoreSpec, StoreTrigger
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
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
    def must_hold(self, req_id: ReqId) -> bool:
        """Whether stores still to be made read this finished request's blocks:
        its first step after finishing offers the rest of its KV, and a drain
        the tier declined is offered again. Stores already made pin their own
        blocks."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return False
        handler = self._store_handlers[StoreTrigger.ON_COMPUTE]
        assert isinstance(handler, OnComputeStoreHandler)
        if req_id in handler.draining_req_ids():
            return True
        if req_status.finished_signaled:
            return False
        if req_status.finished_boundary_state_offloads:
            return True
        # A finished request's candidates do not depend on the step.
        candidates = select_store_candidates(
            self.config,
            SchedulerOutput.make_empty(),
            req_status,
            handler._next_idxs(req_status),
        )
        return bool(candidates.keys)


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
        # Job results arrive through on_transfers_done.
        pass

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        _, params = super().request_finished_all_groups(request, block_ids)
        hold = self._v1.must_hold(request.request_id)
        if hold:
            self._held.add(request.request_id)
        return hold, params

    def take_released_requests(self) -> set[str]:
        released = {r for r in self._held if not self._v1.must_hold(r)}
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

    def on_transfers_done(self, finished: Sequence[FinishedJob]) -> None:
        # One update of the V1 scheduler half per batch, as V1 does per step.
        meta = OffloadingWorkerMetadata()
        for done in finished:
            end = _decode_cpu_end(done.job.connector_end.metadata)
            meta.completed_jobs[end.offload_job_id] = self._v1.config.num_workers
            if not done.ok:
                meta.failed_jobs.add(end.offload_job_id)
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
        request_poll: "Callable[[], None]",
    ):
        super().__init__(
            name,
            rank,
            vllm_config,
            kv_cache_config,
            kv_caches,
            complete,
            send,
            request_poll,
        )
        # Reuse the V1 worker half's registration of the KV caches.
        self._v1 = V1Worker(
            _create_spec(vllm_config, kv_cache_config), vllm_config, kv_cache_config
        )
        self._v1.register_kv_caches(kv_caches)
        assert self._v1.worker is not None
        self._worker = self._v1.worker
        self._loads: set[int] = set()
        # Transfers of one direction run in order: a thread per direction
        # waits for their completion events in order and asks for a poll.
        device = torch.accelerator.current_device_index()
        self._completions = {
            is_load: queue.SimpleQueue[torch.Event | None]()
            for is_load in (True, False)
        }
        self._waiters = [
            threading.Thread(
                target=self._wait_for_completions,
                args=(device, completions),
                daemon=True,
                name="KVOffloadCompletions",
            )
            for completions in self._completions.values()
        ]
        for waiter in self._waiters:
            waiter.start()

    def _wait_for_completions(
        self, device: int, completions: "queue.SimpleQueue[torch.Event | None]"
    ) -> None:
        torch.accelerator.set_device_index(device)
        while (event := completions.get()) is not None:
            event.synchronize()
            self.request_poll()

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
                event = self._worker.completion_event(job.job_id)
                assert event is not None
                self._completions[job.is_load].put(event)
            else:
                self._loads.discard(job.job_id)
                results.append(JobResult(job.job_id, False))
        if results:
            self.complete(results)

    def poll(self) -> None:
        results: list[JobResult] = []
        for transfer in self._worker.get_finished():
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
        for completions in self._completions.values():
            completions.put(None)
        for waiter in self._waiters:
            waiter.join(timeout=5)
        self._v1.shutdown()
