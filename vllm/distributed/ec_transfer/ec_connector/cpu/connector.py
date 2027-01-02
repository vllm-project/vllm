# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ECCPUConnector — CPU encoder-cache offloading.

A role-routed shell: one instance per process. The scheduler delegate owns the
mmap region and offload bookkeeping; the worker delegate owns the mmap view and
GPU copy plumbing. An ec_both instance reuses encoder outputs it has already
offloaded to CPU instead of recomputing them.
"""

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
    ECConnectorWorkerMetadata,
    ECLookupResult,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import (
    ECCPUConnectorProm,
    ECCPUConnectorStats,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.metrics import (
        ECConnectorPromMetrics,
        ECConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.distributed.ec_transfer.ec_events import ECCacheEvent
    from vllm.outputs import RequestError
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request


class ECCPUConnector(ECConnectorBase):
    """EC connector that offloads encoder cache to a shared CPU mmap region."""

    def __init__(self, vllm_config: "VllmConfig", role: ECConnectorRole) -> None:
        super().__init__(vllm_config=vllm_config, role=role)

        self.connector_worker = None
        self.connector_scheduler = None

        if role == ECConnectorRole.WORKER:
            self.connector_worker = self._make_worker(vllm_config)
        elif role == ECConnectorRole.SCHEDULER:
            self.connector_scheduler = self._make_scheduler(vllm_config)
        else:
            raise ValueError(f"Unknown ECConnectorRole: {role}")

    # Construction seams.
    def _make_worker(self, vllm_config: "VllmConfig"):
        # Deferred import: the worker module touches torch/CUDA at import time
        # via the region, so keep that cost off the scheduler path.
        from vllm.distributed.ec_transfer.ec_connector.cpu.worker import (
            ECCPUWorker,
        )

        return ECCPUWorker(vllm_config)

    def _make_scheduler(self, vllm_config: "VllmConfig"):
        from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import (
            ECCPUScheduler,
        )

        return ECCPUScheduler(vllm_config)

    # Worker-side forwarders.
    def bind_connector_metadata(self, connector_metadata: ECConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if self.connector_worker is not None and isinstance(
            connector_metadata, ECCPUConnectorMetadata
        ):
            self.connector_worker.set_collect_stats(connector_metadata.collect_stats)

    def start_save_caches(
        self, encoder_cache: dict[str, torch.Tensor] | None = None, **kwargs
    ) -> None:
        if encoder_cache is None:
            return
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECCPUConnectorMetadata)
        for mm_hash in metadata.saves:
            if mm_hash in encoder_cache:
                self.save_caches(encoder_cache, mm_hash)

    def start_load_caches(
        self, encoder_cache: dict[str, torch.Tensor], **kwargs
    ) -> None:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECCPUConnectorMetadata)
        self.connector_worker.start_load_caches(
            encoder_cache, connector_metadata=metadata
        )

    def save_caches(
        self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs
    ) -> None:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECCPUConnectorMetadata)
        self.connector_worker.save_caches(
            encoder_cache, mm_hash, connector_metadata=metadata
        )

    # Scheduler-side forwarders.
    def set_collect_stats(self, collect_stats: bool) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.set_collect_stats(collect_stats)
        if self.connector_worker is not None:
            self.connector_worker.set_collect_stats(collect_stats)

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def bind_encoder_cache_query(
        self, query: Callable[["Request", int], int | None]
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_encoder_cache_query(query)

    def set_waiting_lora_blocked(self, is_blocked: Callable[["Request"], bool]) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_waiting_lora_blocked(is_blocked)

    def set_waiting_kv_lookup_blocked(self, request: "Request", blocked: bool) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_waiting_kv_lookup_blocked(request, blocked)

    def has_cache_item(self, identifier: str) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.has_cache_item(identifier)

    def lookup_cache_item(self, identifier: str) -> ECLookupResult:
        """Distinguish pending saves from misses for the scheduler."""
        assert self.connector_scheduler is not None
        return self.connector_scheduler.lookup_cache_item(identifier)

    def get_cache_publication_rows(
        self, request: "Request", input_id: int
    ) -> int | None:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_cache_publication_rows(request, input_id)

    def commit_cache_publication(
        self, request: "Request", input_ids: list[int], start: int, end: int
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.commit_cache_publication(
            request, input_ids, start, end
        )

    def ensure_cache_available(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.ensure_cache_available(
            request, num_computed_tokens
        )

    def requires_encoder_cache_readmission(
        self, request: "Request", input_id: int
    ) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.requires_encoder_cache_readmission(
            request, input_id
        )

    def take_unavailable_requests(self) -> set[str]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_unavailable_requests()

    def take_unavailable_request_errors(self) -> "dict[str, RequestError]":
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_unavailable_request_errors()

    def update_state_after_alloc(self, request: "Request", index: int) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_state_after_alloc(request, index)

    def on_encoder_cache_allocated(
        self, request: "Request", index: int, *, external_load: bool
    ) -> None:
        assert self.connector_scheduler is not None
        if external_load:
            self.connector_scheduler.reserve_load(request, index)

    def commit_local_encode(self, request: "Request", index: int) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.prepare_local_save(request, index)

    def cancel_pending_load(self, identifier: str) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.cancel_pending_load(identifier)

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> ECCPUConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self, request: "Request"
    ) -> tuple[bool, "dict[str, Any] | None"]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        if self.connector_worker is not None:
            self.connector_worker.flush_saves()
        return None, None

    def build_connector_worker_meta(self) -> ECConnectorWorkerMetadata | None:
        if self.connector_worker is not None:
            return self.connector_worker.build_connector_worker_meta()
        return None

    def update_connector_output(self, connector_output: "ECConnectorOutput") -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.update_connector_output(connector_output)

    def has_pending_push_work(self) -> bool:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.has_pending_push_work()
        return False

    def time_encoder_forward(self) -> AbstractContextManager[None]:
        assert self.connector_worker is not None
        return self.connector_worker.time_encoder_forward()

    def get_ec_connector_stats(self) -> "ECConnectorStats | None":
        if self.connector_worker is not None:
            return self.connector_worker.get_ec_connector_stats()
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_ec_connector_stats()

    @classmethod
    def build_ec_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> "ECConnectorStats | None":
        if data is not None:
            return ECCPUConnectorStats(data=data)
        return ECCPUConnectorStats()

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: "dict[type[PromMetric], type[PromMetricT]]",
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> "ECConnectorPromMetrics":
        return ECCPUConnectorProm(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )

    def request_shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.request_shutdown()

    def take_events(self) -> Iterable["ECCacheEvent"]:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.take_events()
        return ()

    # Shared.
    def reset(self) -> None:
        # The scheduler delegate owns the region's bookkeeping; the worker
        # keeps no residency state of its own.
        if self.connector_scheduler is not None:
            self.connector_scheduler.reset()

    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
