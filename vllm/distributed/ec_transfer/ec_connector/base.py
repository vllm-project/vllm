# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ECConnectorBase Class for Distributed Encoder Cache &
P2P Encoder cache communication in V1

The class provides the following primitives:
    Scheduler-side: runs in the scheduler, binds metadata, which
    is used by the worker-side to load/save Encoder cache.
        check_caches_exist() - Check whether Encoder cache of requests exist
        update_state_after_alloc() - update ECConnector state after
        allocate. This will decide to load the cache or not
        request_finished() - called when a request is finished,
        free the cache with the requests

    Worker-side: runs in each worker, loads/saves Encoder Cache to/from
    the Connector based on the metadata.
        start_load_ec() - starts loading all ECs (maybe async)
        wait_for_save() - blocks until all saves are done

        get_finished() - called with ids of finished requests, returns
            ids of requests that have completed async sending/recving.
        build_connector_worker_meta() - builds metadata to be sent
            back to the scheduler-side connector
"""

import enum
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.ec_transfer.ec_connector.utils import make_ec_unavailable_error
from vllm.outputs import RequestError
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.async_loading import (
        ECAsyncLoadScheduler,
    )
    from vllm.distributed.ec_transfer.ec_connector.metrics import (
        ECConnectorPromMetrics,
        ECConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.distributed.ec_transfer.ec_events import ECCacheEvent
    from vllm.v1.request import Request


EncoderCacheReservation = Callable[
    ["Request", list[int]], dict[str, Callable[[bool], None]] | None
]


class ECConnectorRole(enum.Enum):
    # Connector running in the scheduler process
    SCHEDULER = 0

    # Connector running in the worker process
    WORKER = 1


class ECLookupResult(enum.Enum):
    """Availability of an encoder embedding after a GPU cache miss."""

    MISS = enum.auto()
    HIT = enum.auto()
    HIT_PENDING = enum.auto()


class ECConnectorMetadata(ABC):  # noqa: B024
    """Abstract Metadata used to communicate between the
    Scheduler ECConnector and Worker ECConnector.
    """

    pass


class ECConnectorWorkerMetadata(ABC):
    """Abstract Metadata used to communicate back
    Worker ECConnector -> Scheduler ECConnector.

    Each worker can output its own metadata.
    For a single engine step, all metadata objects returned by workers
    will be aggregated using the `aggregate` method below, before
    being passed to the Scheduler ECConnector.
    """

    @abstractmethod
    def aggregate(
        self, other: "ECConnectorWorkerMetadata"
    ) -> "ECConnectorWorkerMetadata":
        """Aggregate metadata with another `ECConnectorWorkerMetadata` object."""
        pass


class ECConnectorBase(ABC):
    def __init__(self, vllm_config: "VllmConfig", role: ECConnectorRole):
        self._connector_metadata: ECConnectorMetadata | None = None
        self._encoder_cache_reservation: EncoderCacheReservation | None = None
        self._vllm_config = vllm_config
        self._role = role
        if vllm_config.ec_transfer_config is not None:
            self._is_producer = vllm_config.ec_transfer_config.is_ec_producer
            self._is_consumer = vllm_config.ec_transfer_config.is_ec_consumer
        else:
            raise ValueError("ec_transfer_config must be set for ECConnectorBase")

    @property
    def role(self) -> ECConnectorRole:
        return self._role

    @property
    def is_producer(self) -> bool:
        return self._is_producer

    @property
    def is_consumer(self) -> bool:
        return self._is_consumer

    def shutdown(self) -> None:
        """Shutdown the connector. This is called when the process
        is shutting down to ensure that all the async operations are
        completed and the connector is cleaned up properly.
        """
        return None

    def reset(self) -> None:
        """Invalidate connector-side encoder cache bookkeeping.

        Called from `Scheduler.reset_encoder_cache` after the
        EncoderCacheManager is cleared, and from the worker
        `reset_encoder_cache` path after the local encoder cache is
        cleared. Async loads must be drained first. The default clears the
        optional async load scheduler; connectors that mirror local residency
        must also drop that state so a later request cannot skip a needed load.
        """
        if (loads := self.get_async_load_scheduler()) is not None:
            loads.reset()

    # ==============================
    # Worker-side methods
    # ==============================

    def bind_connector_metadata(self, connector_metadata: ECConnectorMetadata) -> None:
        """Set the connector metadata from the scheduler.

        This function should be called by the model runner every time
        before the model execution. The metadata will be used for runtime
        EC cache loading.

        Args:
            connector_metadata (dict): the connector metadata.

        """
        self._connector_metadata = connector_metadata

    def clear_connector_metadata(self) -> None:
        """Clear the connector metadata.

        This function should be called by the model runner every time
        after the model execution.
        """
        self._connector_metadata = None

    def _get_connector_metadata(self) -> ECConnectorMetadata:
        """Get the connector metadata.

        This function should only be called inside the connector.

        Returns:
            ConnectorMetadata: the connector metadata.

        """
        # Should only be called while set to valid metadata.
        assert self._connector_metadata is not None
        return self._connector_metadata

    def register_caches(
        self,
        ec_caches: dict[str, torch.Tensor],
    ):
        """Initialize with the EC caches.

        Args:
            ec_caches: dictionary of encoder cache

        """
        # TODO: Implement this later for P2P feature
        return

    @abstractmethod
    def start_load_caches(
        self, encoder_cache: dict[str, torch.Tensor], **kwargs
    ) -> None:
        """Start loading the cache from the connector into vLLM's encoder cache.

        This method loads the encoder cache based on metadata provided by the scheduler.
        It is called before `gather_mm_embeddings` for the EC Connector. For EC,
        the `encoder_cache` and `mm_hash` are stored in `kwargs`.

        Args:
            encoder_cache (dict[str, torch.Tensor]): A dictionary mapping multimodal
                data hashes (`mm_hash`) to encoder cache tensors.
            kwargs (dict): Additional keyword arguments for the connector.

        """
        pass

    @abstractmethod
    def save_caches(
        self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs
    ) -> None:
        """Save the encoder cache to the connector.

        This method saves the encoder cache from the worker's local storage
        to shared storage or another external connector.

        Args:
            encoder_cache (dict[str, torch.Tensor]): A dictionary mapping multimodal
                data hashes (`mm_hash`) to encoder cache tensors.
            mm_hash (str): The hash of the multimodal data whose cache is being saved.
            kwargs (dict): Additional keyword arguments for the connector.

        """
        pass

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Notifies worker-side connector ids of requests that have
        finished generating tokens on the worker.
        The scheduler process (via the Executors) will use this output
        to track which workers are done.

        Returns:
            ids of requests that have finished asynchronous transfer
            (requests that previously returned True from request_finished()),
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).

        """
        return None, None

    def build_connector_worker_meta(self) -> ECConnectorWorkerMetadata | None:
        """Build the ECConnector worker metadata for this engine step.

        Returns:
            ECConnectorWorkerMetadata: the worker metadata.
            None if no worker metadata is available.

        """
        return None

    def time_encoder_forward(self) -> AbstractContextManager[None]:
        """Optionally measure a scheduled multimodal encoder batch."""
        return nullcontext()

    def get_ec_connector_stats(self) -> "ECConnectorStats | None":
        """Get the EC connector stats collected during the last interval.

        Callable on either a worker-side or scheduler-side connector
        instance: the worker-side instance reports stats gathered during
        cache save/load, while the scheduler-side instance reports stats
        gathered during scheduling decisions.
        """
        return None

    def take_events(self) -> Iterable["ECCacheEvent"]:
        """Take the encoder cache events collected since the last call.

        Returns:
            New encoder cache events. Connectors that do not publish events
            return nothing.

        """
        return ()

    # ==============================
    # Scheduler-side methods
    # ==============================

    def set_collect_stats(self, collect_stats: bool) -> None:
        """Notify the scheduler-side connector whether core collects stats."""
        return None

    def on_new_request(self, request: "Request") -> None:
        """Notify the connector after a new request is queued."""
        return

    def on_streaming_inputs_added(self, request: "Request", start_index: int) -> None:
        """Notify the connector when a session appends features from start_index."""
        return

    def bind_encoder_cache_query(
        self, query: Callable[["Request", int], int | None]
    ) -> None:
        """Provide a read-only query for each input's cached embedding count."""
        if (loads := self.get_async_load_scheduler()) is not None:
            loads.bind_encoder_cache_query(query)

    def bind_encoder_cache_reservation(self, reserve: EncoderCacheReservation) -> None:
        """Provide the Manager's encoder-cache reservation callback."""
        self._encoder_cache_reservation = reserve

    def reserve_encoder_cache(
        self, request: "Request", input_ids: list[int]
    ) -> dict[str, Callable[[bool], None]] | None:
        """Reserve load capacity; settle callbacks with readiness or safe failure.

        Return None if reservations are unavailable or capacity is insufficient.
        """
        reserve = self._encoder_cache_reservation
        return reserve(request, input_ids) if reserve is not None else None

    def get_async_load_scheduler(self) -> "ECAsyncLoadScheduler | None":
        """Opt into shared async loading; report completion through this object.

        Call its `request_finished` on cancellation/finish and `reset` only after
        transfers drain. Existing connectors may retain their own loading path.
        """
        return None

    def set_waiting_lora_blocked(self, is_blocked: Callable[["Request"], bool]) -> None:
        """Supply this step's LoRA eligibility query until metadata is built."""
        return

    def set_waiting_kv_lookup_blocked(self, request: "Request", blocked: bool) -> None:
        """Report whether a waiting request's KV lookup is pending."""
        return

    @abstractmethod
    def has_cache_item(
        self,
        identifier: str,
    ) -> bool:
        """Check if a single encoder cache exists.

        Args:
            identifier (str): the identifier of the media.

        Returns:
            A bool where value is True if cache exist for
            the media

        """
        pass

    def lookup_cache_item(self, identifier: str) -> ECLookupResult:
        """Tell the scheduler how to handle a GPU encoder cache miss.

        - `HIT` means the connector can load the embedding.
        - `MISS` allows local encoding if the input data is available.
        - `HIT_PENDING` means the embedding exists but is not yet readable.
          Schedule only the tokens before this input and retry on a later step.

        Connectors that only report hits and misses can use `has_cache_item`.
        """
        if self.has_cache_item(identifier):
            return ECLookupResult.HIT
        return ECLookupResult.MISS

    def get_cache_publication_rows(
        self, request: "Request", input_id: int
    ) -> int | None:
        """Return the row count of a ready or incompatible publication entry.

        This lookup does not acquire a pin. Return None when neither applies.
        """
        return None

    def commit_cache_publication(
        self, request: "Request", input_ids: list[int], start: int, end: int
    ) -> None:
        """Reserve publication entries used in the committed token range."""
        return None

    def ensure_cache_available(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> bool:
        """Ensure encoder cache items are available for the given request.
        May initiate asynchronous transfers for items not yet local.

        Args:
            request: the request whose multimodal features to check.
            num_computed_tokens: tokens already covered by cached KV blocks.

        Returns:
            True if all items are ready or no transfer is needed.
            False if any items are still in transit (request should be deferred).

        """
        return True

    def prepare_encoder_inputs(
        self,
        request: "Request",
        input_ids: list[int],
        blocked_input_id: int | None = None,
    ) -> bool:
        """Prepare core-selected inputs; False defers execution until ready.

        A blocked input may join an existing load but must not start a new one.
        """
        loads = self.get_async_load_scheduler()
        return loads is None or loads.prepare(
            request, input_ids, blocked_input_id, reserve=self.reserve_encoder_cache
        )

    def requires_encoder_cache_readmission(
        self, request: "Request", input_id: int
    ) -> bool:
        """Whether an evicted runner hit needs another admission check."""
        return False

    def start_save_caches(self, **kwargs: Any) -> None:
        """Prepare this step's outbound pushes before the model runs."""
        return

    def start_worker_services(self) -> None:
        """Start Worker-side services once the model is resident."""
        return

    def take_unavailable_requests(self) -> set[str]:
        """Request IDs whose encoder inputs the connector can no longer obtain.

        The Scheduler fails these; re-issuing the request re-runs the encode.
        """
        return set()

    def take_unavailable_request_errors(self) -> dict[str, RequestError]:
        """Request IDs whose encoder inputs are unavailable, with structured
        retryable errors."""
        return {
            req_id: make_ec_unavailable_error()
            for req_id in self.take_unavailable_requests()
        }

    def take_evictable_items(self) -> Iterable[str]:
        """Cached items to evict in this step unless a request references them."""
        return ()

    def update_state_after_free(self, request: "Request", index: int):
        """Notify the connector that an encoder cache entry was released."""
        return

    def cancel_pending_load(self, identifier: str) -> bool:
        """Cancel an external load queued for this step, before worker dispatch."""
        return False

    def on_encoder_cache_allocated(
        self, request: "Request", index: int, *, external_load: bool
    ) -> None:
        """Notify the connector of a provisional encoder cache allocation."""
        self.update_state_after_alloc(request, index)

    def commit_local_encode(self, request: "Request", index: int) -> None:
        """Prepare write-side work for an encode in the finalized batch."""
        return

    @abstractmethod
    def update_state_after_alloc(self, request: "Request", index: int):
        """Update ECConnector state to decide allocate cache for requests.

        Args:
            request (Request): the request object.
            index (int): index of the encoder cache entry being allocated.

        """
        pass

    @abstractmethod
    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> ECConnectorMetadata:
        """Build the connector metadata for this step.

        This function should NOT modify fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.

        """
        pass

    def update_connector_output(self, connector_output: ECConnectorOutput):
        """Update ECConnector state from worker-side connectors output.

        Args:
            connector_output (ECConnectorOutput): the worker-side
                connectors output.

        """
        return

    def request_finished(
        self, request: "Request"
    ) -> tuple[bool, dict[str, Any] | None]:
        """Called when a request has finished, before its encoder cache is freed.

        Returns:
            True if the request is being saved/sent asynchronously and cached
            should not be freed until the request_id is returned from
            get_finished().

        """
        if (loads := self.get_async_load_scheduler()) is not None:
            loads.request_finished(request.request_id)
        return False, None

    def has_pending_push_work(self) -> bool:
        """Return True if the connector has push-mode work that requires
        the engine main loop to keep stepping (e.g. for EPD,
        Producer has push work when Xfer is in progress - Consumer
        is reading it).
        This mirrors exactly the KV Connector's has_pending_push_work().

        The default keeps stepping while optional async loads are pending.
        """
        loads = self.get_async_load_scheduler()
        return loads is not None and loads.has_pending()

    def request_shutdown(self) -> None:
        """Called once when engine shutdown starts; stop idle keep-alive."""
        return

    @classmethod
    def build_ec_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> "ECConnectorStats | None":
        """ECConnectorStats resolution method. This method allows dynamically
        registered connectors to return their own ECConnectorStats object,
        which can implement custom aggregation logic on the data dict.
        """
        return None

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> "ECConnectorPromMetrics | None":
        """Create an ECConnectorPromMetrics subclass which should register
        per-connector Prometheus metrics and implement observe() to
        expose connector transfer stats via Prometheus.
        """
        return None
