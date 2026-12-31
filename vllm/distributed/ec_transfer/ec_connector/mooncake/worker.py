# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side orchestration of Mooncake control, memory, and data planes.

Consumer Workers expose rank-local reservations and publish received tensors.
Producer Workers reserve every destination shard, bind computed sources, run
batched Mooncake writes, and report asynchronous completion to the Scheduler.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
    _RESERVATION_TTL_SECONDS,
    MooncakeECConfig,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.control import (
    ConsumerControlServer,
    ConsumerPoolFullError,
    ControlClient,
    ControlRequestError,
    make_cancel_request,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.memory import (
    ConsumerMemoryPool,
    ProducerMemoryPool,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakePushSpec,
    ECMooncakeWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metrics import (
    ECMooncakeConnectorStats,
    ECMooncakeMetricName,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.producer import (
    ProducerPushManager,
    ProducerPushRecord,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.reservation import (
    ConsumerReservationManager,
    ConsumerReservationState,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import (
    build_embedding_namespace,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.transfer import (
    MooncakeTransfer,
    ensure_mooncake_available,
)
from vllm.logger import init_logger
from vllm.utils.network_utils import get_ip

from .store.store_client import EmbeddingStoreOperationError

logger = init_logger(__name__)

_T = TypeVar("_T")

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .store.backend import (
        MooncakeEmbeddingStoreBackend,
    )
    from .store.loading import StoreLoadWorker

_RESERVATION_REFRESH_SECONDS = _RESERVATION_TTL_SECONDS / 2
_MAX_CANCELLED_TRANSFER_IDS = 1 << 16
_CANCEL_ATTEMPTS = 2
_TRANSFER_WORKERS = 4
_CONTROL_WORKERS = 8
_CLEANUP_WORKERS = 4
_MAX_OUTSTANDING_RESERVE_CLEANUPS = 64
_READY_CLEANUP_TIMEOUT_S = 0.2


class _FanoutError(RuntimeError):
    """Retain shard outcomes after every started task settles."""

    def __init__(
        self,
        error: BaseException,
        results: Sequence[Any | None],
        *,
        retryable_shards: list[str] | None = None,
    ) -> None:
        self.results: list[Any | None] = list(results)
        self.retryable_shards = list(retryable_shards or ())
        super().__init__(str(error))


class _RetryablePoolFullError(_FanoutError):
    """Reservation failed solely because a consumer pool is transiently full."""


class ECMooncakeWorker:
    """Orchestrate consumer reservations and producer push batches.

    Consumers may use TP, PCP, PP, and DP. Only the first PP stage receives
    encoder outputs, and each PCP/TP rank exposes a consecutive control port
    and receives the same source concurrently. Producers remain unsharded
    and unreplicated.
    With DP, the caller must route both halves of a request to the same replica
    and pass that replica's control address to the producer.
    """

    # Default off for unit-test stubs constructed via `__new__` without `__init__`.
    _collect_stats: bool = False

    def __init__(self, vllm_config: VllmConfig) -> None:
        ensure_mooncake_available()
        config = MooncakeECConfig.from_vllm_config(vllm_config)
        self._max_put_pool_bytes = config.store_max_put_pool_bytes
        self._store_config = None
        if config.cross_encoder_cache:
            ec_config = vllm_config.ec_transfer_config
            assert ec_config is not None
            self._store_config = (
                build_embedding_namespace(vllm_config),
                config.store_max_pending_items,
                config.store_max_pending_bytes,
                config.store_read_buffer_bytes,
                ec_config.get_from_extra_config("preferred_segment", None),
            )
        self._output_store: MooncakeEmbeddingStoreBackend | None = None
        self._store_loader: StoreLoadWorker | None = None
        self._store_read_results: dict[str, bool] = {}
        self._store_copy_done: set[str] = set()
        self.is_producer = config.is_producer
        self.is_consumer = config.is_consumer
        self._buffer_device = config.buffer_device
        self._control_host = config.control_host
        self._control_port = config.control_port
        self._transfer = MooncakeTransfer(get_ip(), config.protocol)
        self._consumer_memory = ConsumerMemoryPool(
            config.pool_size,
            self._transfer,
        )
        self._reservations = ConsumerReservationManager(
            self._consumer_memory,
            _RESERVATION_TTL_SECONDS,
            _MAX_CANCELLED_TRANSFER_IDS,
        )
        self._consumer_rank_resolved = False
        self._is_receiving_rank = True
        self._shard_rank = 0
        self._shard_count = 1
        self._control_server: ConsumerControlServer | None = None
        # Worker producer
        self._producer_memory = ProducerMemoryPool(
            config.pool_size,
            self._transfer,
        )
        self._control_client = ControlClient(config.control_timeout_ms)
        self._reserve_retry_timeout_s = config.reserve_retry_timeout_s
        self._shutdown_drain_timeout_s = config.control_timeout_ms / 1000
        self._io_executor = ThreadPoolExecutor(
            max_workers=_TRANSFER_WORKERS,
            thread_name_prefix="ec-mooncake-transfer",
        )
        self._control_executor = ThreadPoolExecutor(
            max_workers=_CONTROL_WORKERS,
            thread_name_prefix="ec-mooncake-control",
        )
        self._cleanup_executor = ThreadPoolExecutor(
            max_workers=_CLEANUP_WORKERS,
            thread_name_prefix="ec-mooncake-cleanup",
        )
        self._cleanup_slots = threading.BoundedSemaphore(
            _MAX_OUTSTANDING_RESERVE_CLEANUPS
        )
        self._shard_pool: ThreadPoolExecutor | None = None
        self._shard_pool_lock = threading.Lock()
        self._push_ready = threading.Event()
        self._producer_pushes = ProducerPushManager(self._push_ready.set)
        self._dispatch_stop = threading.Event()
        self._dispatcher: threading.Thread | None = None
        self._failed_saves: set[str] = set()
        self._collecting_sources = False
        self._completed_loads: set[str] = set()
        self._failed_loads: set[str] = set()
        self._collect_stats = True
        self._stats = ECMooncakeConnectorStats()
        self._shutdown = False
        if self.is_producer:
            self._dispatcher = threading.Thread(
                target=self._dispatch_pushes, name="ec-mooncake-ready", daemon=True
            )
            self._dispatcher.start()

    def _dispatch_pushes(self) -> None:
        pending_event = False
        while not self._dispatch_stop.is_set():
            retry_in = self._producer_pushes.next_retry_delay(time.monotonic())
            wait_s: float | None = 0.001 if pending_event else None
            if retry_in is not None:
                wait_s = retry_in if wait_s is None else min(wait_s, retry_in)
            self._push_ready.wait(timeout=wait_s)
            self._push_ready.clear()
            if self._dispatch_stop.is_set():
                break
            due, expired = self._producer_pushes.take_due_retries(time.monotonic())
            if expired:
                try:
                    future = self._control_executor.submit(
                        self._fail_expired_retries, expired
                    )
                except RuntimeError:
                    self._fail_expired_retries(expired)
                else:
                    future.add_done_callback(
                        partial(self._reservation_batch_done, expired)
                    )
            for records in due.values():
                try:
                    future = self._control_executor.submit(self._reserve_batch, records)
                except RuntimeError as exc:
                    for record in records:
                        self._release_preserved_reservations(record)
                    self._producer_pushes.finish_reservations(
                        [(record, exc) for record in records]
                    )
                    continue
                future.add_done_callback(partial(self._reservation_batch_done, records))
            if self._collecting_sources:
                pending_event = False
                continue
            pending_event = self._producer_pushes.submit_batches(
                self._io_executor, self._push_batch
            )

    def _resolve_consumer_rank(self) -> None:
        """Place this worker in the consumer receive topology."""
        if self._consumer_rank_resolved:
            return
        self._consumer_rank_resolved = True
        try:
            from vllm.distributed.parallel_state import (
                get_pcp_group,
                get_pp_group,
                get_tp_group,
            )

            tp_group = get_tp_group()
            pcp_group = get_pcp_group()
            self._shard_rank = (
                pcp_group.rank_in_group * tp_group.world_size + tp_group.rank_in_group
            )
            self._shard_count = pcp_group.world_size * tp_group.world_size
            self._is_receiving_rank = get_pp_group().is_first_rank
        except AssertionError:
            # Groups are only absent outside a distributed run, where this
            # worker is the whole consumer.
            self._shard_rank = 0
            self._shard_count = 1
            self._is_receiving_rank = True

    def start_services(self) -> None:
        if self._store_config is not None and self._output_store is None:
            from .store.backend import MooncakeEmbeddingStoreBackend
            from .store.store_client import create_mooncake_embedding_store_client

            namespace, max_items, max_bytes, read_bytes, segment = self._store_config
            self._output_store = MooncakeEmbeddingStoreBackend(
                create_mooncake_embedding_store_client(
                    read_buffer_bytes=read_bytes,
                    preferred_segment=segment,
                ),
                namespace,
                max_pending_items=max_items,
                max_pending_bytes=max_bytes,
                max_put_pool_bytes=self._max_put_pool_bytes,
            )
            if self.is_producer:
                from .store.loading import StoreLoadWorker

                self._store_loader = StoreLoadWorker(
                    self._output_store.store_client, namespace
                )
        if not self.is_consumer or self._control_server is not None:
            return
        self._resolve_consumer_rank()
        if not self._is_receiving_rank:
            # Later pipeline stages hold no encoder outputs, so they need
            # neither a receive pool nor a control channel.
            return
        self._consumer_memory.prepare(torch.device(self._buffer_device))
        consumer_pool = self._consumer_memory.tensor
        if consumer_pool is None:
            raise RuntimeError(
                "Mooncake push mode requires a registered consumer buffer pool."
            )
        base_port = self._control_port
        self._control_server = ConsumerControlServer(
            # The reservation channel hands out registered-memory addresses
            # and takes cancellations, so it listens where the Consumer
            # advertises itself (`ec_ip`), not on every interface.
            self._control_host,
            base_port + self._shard_rank,
            self._reserve_push_destination,
            self._push_status,
            self._reservations.complete,
            self._reservations.cancel,
            self._reservations.expire,
            peer_ports=[base_port + rank for rank in range(self._shard_count)],
            device=consumer_pool.device,
            drain_events=self._reservations.drain_events,
        )
        try:
            self._control_server.start()
        except Exception:
            self._control_server.close()
            self._control_server = None
            raise

    def _reserve_push_destination(self, payload: dict[str, Any]) -> dict[str, Any]:
        transfer_id = str(payload["transfer_id"])
        mm_hash = str(payload["mm_hash"])
        nbytes = int(payload["nbytes"])
        shape = tuple(int(value) for value in payload["shape"])
        dtype_name = str(payload["dtype"])
        dtype = getattr(torch, dtype_name, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"Unsupported torch dtype string: {dtype_name!r}")
        expected_nbytes = math.prod(shape) * dtype.itemsize
        if expected_nbytes != nbytes:
            raise ValueError("shape and dtype do not match nbytes")

        if nbytes > self._consumer_memory.capacity:
            raise RuntimeError(
                f"EC tensor ({nbytes} bytes) exceeds consumer buffer pool "
                f"capacity ({self._consumer_memory.capacity} bytes)"
            )

        self._reservations.expire()
        reservation, should_write = self._reservations.reserve(
            transfer_id, mm_hash, nbytes, shape, dtype_name, dtype
        )
        if reservation is None:
            raise ConsumerPoolFullError("EC consumer buffer pool is full")
        if reservation.state in {
            ConsumerReservationState.CANCEL_PENDING,
            ConsumerReservationState.CANCELLED,
        }:
            return {
                "reservation_id": "",
                "dst_session": "",
                "dst_ptr": 0,
                "nbytes": nbytes,
                "write": False,
                "ready": False,
                "cancelled": True,
            }
        assert reservation.allocation is not None

        return {
            "reservation_id": reservation.reservation_id,
            "dst_session": self._transfer.local_session(),
            "dst_ptr": reservation.allocation.tensor.data_ptr(),
            "nbytes": reservation.allocation.tensor.nbytes,
            "write": should_write,
            "ready": reservation.state is ConsumerReservationState.READY,
            "cached": reservation.lease is not None,
        }

    def _push_status(self, transfer_id: str) -> dict[str, Any] | None:
        reservation = self._reservations.status(transfer_id)
        if reservation is None:
            return None
        assert reservation.allocation is not None
        return {
            "mm_hash": reservation.mm_hash,
            "ready": reservation.state is ConsumerReservationState.READY,
            "reservation_id": reservation.reservation_id,
            "nbytes": reservation.allocation.tensor.nbytes,
            "shape": list(reservation.shape),
            "dtype": reservation.dtype,
        }

    def _shard_executor(self) -> ThreadPoolExecutor:
        """Use a separate pool so nested shard fan-out cannot deadlock."""
        with self._shard_pool_lock:
            if self._shard_pool is None:
                self._shard_pool = ThreadPoolExecutor(
                    max_workers=32, thread_name_prefix="ec-mooncake-shard"
                )
            return self._shard_pool

    def _reserve_one(
        self,
        addr: str,
        spec: ECMooncakePushSpec,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        result = self._control_client.request(
            addr,
            {
                "op": "reserve",
                "transfer_id": spec.transfer_id,
                "mm_hash": spec.mm_hash,
                "nbytes": spec.nbytes,
                "shape": list(spec.shape),
                "dtype": spec.dtype,
            },
            timeout_s=timeout_s,
        )
        if not isinstance(result, dict) or not isinstance(
            result.get("reservation_id"), str
        ):
            raise RuntimeError("Invalid EC reservation response")
        result["_received_at"] = time.monotonic()
        result["addr"] = addr
        return result

    def _run_fanout(
        self,
        tasks: list[Callable[[], _T]],
        on_submit: Callable[[int, Future[_T]], None] | None = None,
    ) -> list[_T]:
        """Run every started shard task and retain partial results on failure.

        Waiting for all submitted tasks is what makes source-memory release and
        partial-reservation cleanup safe after one shard fails.
        """
        if not tasks:
            return []
        futures: list[tuple[int, Future[_T]]] = []
        results: list[_T | None] = [None] * len(tasks)
        error: BaseException | None = None
        for index, task in enumerate(tasks[1:], 1):
            accepted: Future[bool] = Future()
            ready = False
            try:
                future = cast(
                    Future[_T],
                    self._shard_executor().submit(
                        lambda task=task, accepted=accepted: (
                            task() if accepted.result() else None
                        )
                    ),
                )
                futures.append((index, future))
                if on_submit is not None:
                    on_submit(index, future)
                ready = True
            except Exception as exc:
                error = exc
                break
            finally:
                accepted.set_result(ready)
        if error is None:
            try:
                results[0] = tasks[0]()
            except Exception as exc:
                error = exc
        for index, future in futures:
            try:
                results[index] = future.result()
            except Exception as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise _FanoutError(error, results)
        return cast(list[_T], results)

    def _cancel_reservations(
        self,
        spec: ECMooncakePushSpec,
        reservations: list[dict[str, Any]],
        *,
        refresh: bool = False,
        record: ProducerPushRecord | None = None,
        deadline: float | None = None,
    ) -> None:
        reservations = [
            shard for shard in reservations if not shard.get("cancelled", False)
        ]
        if not reservations:
            return

        def cancel(shard: dict[str, Any]) -> dict[str, Any]:
            addr = shard.get("addr")
            if not isinstance(addr, str) or not addr:
                raise RuntimeError(
                    "EC reservation is missing a confirmed shard address"
                )
            timeout_s = None if deadline is None else deadline - time.monotonic()
            result = self._control_client.request(
                addr,
                make_cancel_request(
                    spec.transfer_id,
                    str(shard.get("reservation_id", "")),
                    abandon=True,
                    refresh=refresh,
                ),
                timeout_s=timeout_s,
            )
            if refresh and isinstance(result, dict) and result.get("ready"):
                shard.update(
                    ready=True,
                    write=False,
                    cancelled=False,
                    _received_at=time.monotonic(),
                )
                return shard
            if not isinstance(result, dict) or not result.get("cancelled"):
                raise RuntimeError(
                    f"Could not cancel EC reservation for mm_hash={spec.mm_hash}"
                )
            return shard

        def track(_index: int, future: Future[dict[str, Any]]) -> None:
            if record is not None:
                self._producer_pushes.track_shard_futures([record], [future])

        self._run_fanout([partial(cancel, shard) for shard in reservations], track)

    def _submit_background_cancel(
        self,
        spec: ECMooncakePushSpec,
        reservations: list[dict[str, Any]],
    ) -> bool:
        """Transfer one pre-acquired cleanup slot to a background task."""
        pending = [shard for shard in reservations if not shard.get("cancelled", False)]
        if not pending or self._shutdown:
            return False
        try:
            future = self._cleanup_executor.submit(
                self._background_cancel_reservations, spec, pending
            )
        except RuntimeError:
            return False
        for shard in pending:
            shard["cancelled"] = True
        future.add_done_callback(lambda _: self._cleanup_slots.release())
        return True

    def _background_cancel_reservations(
        self, spec: ECMooncakePushSpec, reservations: list[dict[str, Any]]
    ) -> None:
        # Release confirmed buffers before trying endpoints whose reserve
        # outcome is unknown and may still be unresponsive.
        for shard in sorted(
            reservations, key=lambda shard: not shard["reservation_id"]
        ):
            if self._shutdown:
                return
            self._background_cancel(spec, shard["addr"], shard["reservation_id"])

    def _background_cancel(
        self,
        spec: ECMooncakePushSpec,
        addr: str,
        reservation_id: str,
    ) -> None:
        for _ in range(_CANCEL_ATTEMPTS):
            if self._shutdown:
                return
            try:
                result = self._control_client.request(
                    addr,
                    make_cancel_request(
                        spec.transfer_id,
                        reservation_id,
                        abandon=True,
                    ),
                )
                if isinstance(result, dict) and result.get("cancelled"):
                    return
            except Exception:
                pass
        if not self._shutdown:
            logger.warning(
                "Best-effort EC reservation cleanup failed for transfer_id=%s shard=%s",
                spec.transfer_id,
                addr,
            )

    def _retry_cancel_reservations(
        self,
        spec: ECMooncakePushSpec,
        reservations: list[dict[str, Any]],
        *,
        refresh: bool = False,
        record: ProducerPushRecord | None = None,
        deadline: float | None = None,
    ) -> None:
        pending = [shard for shard in reservations if not shard.get("cancelled", False)]
        if not pending:
            return
        error: _FanoutError | None = None
        for _ in range(_CANCEL_ATTEMPTS):
            try:
                self._cancel_reservations(
                    spec, pending, refresh=refresh, record=record, deadline=deadline
                )
            except _FanoutError as exc:
                error = exc
                results = exc.results
            else:
                results = pending
            next_pending: list[dict[str, Any]] = []
            for shard, result in zip(pending, results):
                if result is None:
                    next_pending.append(shard)
                elif not refresh or not shard.get("ready"):
                    shard["cancelled"] = True
            if not next_pending:
                return
            pending = next_pending
        assert error is not None
        raise error

    def _refresh_remote_reservations(
        self,
        spec: ECMooncakePushSpec,
        reservations: list[dict[str, Any]],
        record: ProducerPushRecord | None = None,
    ) -> list[dict[str, Any]]:
        stale = [
            shard
            for shard in reservations
            if not shard.get("ready", False)
            and not shard.get("cached", False)
            and not shard.get("cancelled", False)
        ]
        try:
            self._cancel_reservations(spec, stale, refresh=True, record=record)
        except _FanoutError as exc:
            pending = [
                shard for index, shard in enumerate(stale) if exc.results[index] is None
            ]
            try:
                self._retry_cancel_reservations(spec, pending, record=record)
            except _FanoutError as cleanup_error:
                raise exc from cleanup_error
            raise
        preserved = {
            str(shard["addr"]): dict(shard)
            for shard in reservations
            if (shard.get("ready", False) or shard.get("cached", False))
            and not shard.get("cancelled", False)
            and shard.get("addr")
        }
        result = self._reserve_remote_many([spec], preserved=[preserved])[0]
        if isinstance(result, Exception):
            raise result
        return result

    @staticmethod
    def _validate_push_source(push: ProducerPushRecord) -> None:
        tensor = push.source_tensor
        assert tensor is not None
        spec = push.spec
        if tuple(tensor.shape) != tuple(spec.shape):
            raise ValueError(f"EC source shape mismatch for mm_hash={spec.mm_hash}")
        if str(tensor.dtype).split(".")[-1] != spec.dtype:
            raise ValueError(f"EC source dtype mismatch for mm_hash={spec.mm_hash}")
        if not tensor.is_contiguous():
            raise ValueError(f"EC source must be contiguous for mm_hash={spec.mm_hash}")
        if tensor.nbytes != spec.nbytes:
            raise ValueError(f"EC source size mismatch for mm_hash={spec.mm_hash}")

    def _sync_collect_stats(self, collect_stats: bool) -> None:
        if not hasattr(self, "_stats"):
            return
        if self._collect_stats == collect_stats:
            return
        self._collect_stats = collect_stats
        if not collect_stats:
            self._stats.reset()

    def start_save_caches(
        self,
        metadata: ECMooncakeConnectorMetadata,
        encoder_cache: dict[str, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        self._sync_collect_stats(metadata.collect_stats)
        self._collecting_sources = True
        new: dict[str, list[ProducerPushRecord]] = {}
        for spec in metadata.pushes:
            try:
                record, created = self._producer_pushes.reserve(spec, Future)
                if created:
                    new.setdefault(spec.consumer_zmq, []).append(record)
            except ValueError:
                logger.warning("Rejected conflicting EC push", exc_info=True)
                self._failed_saves.add(spec.request_id)
                if self._collect_stats:
                    self._stats.increase_counter(ECMooncakeMetricName.PUSH_FAILURES)
        for records in new.values():
            future = self._control_executor.submit(self._reserve_batch, records)
            future.add_done_callback(partial(self._reservation_batch_done, records))
        if not isinstance(encoder_cache, dict):
            return
        for mm_hash in dict.fromkeys(spec.mm_hash for spec in metadata.pushes):
            tensor = encoder_cache.get(mm_hash)
            if tensor is not None:
                self._bind_push_source(tensor, mm_hash)
        if self._output_store is not None:
            self._output_store.prepare_saves(metadata.store_candidates)
            if self._store_loader is not None:
                for load_id, read_spec in metadata.store_loads.items():
                    self._store_loader.submit(load_id, read_spec, self._buffer_device)
                self._store_read_results, self._store_copy_done = (
                    self._store_loader.progress(encoder_cache, self._bind_push_source)
                )
                return
            loaded = self._output_store.resolve_inputs(
                metadata.store_candidates, encoder_cache, self._buffer_device
            )
            # Loaded entries precede the runner's new-output snapshot, so they
            # need explicit P2P source binding here.
            for mm_hash in loaded:
                self._bind_push_source(encoder_cache[mm_hash], mm_hash)

    def _notify_failed_reserve(
        self,
        spec: ECMooncakePushSpec,
        error: str,
        target_addrs: list[str] | None = None,
    ) -> None:
        addrs = list(target_addrs or ())
        if not addrs:
            discovered = self._control_client.discover_shards(spec.consumer_zmq)
            if discovered:
                addrs = [discovered[0]]
        for addr in addrs:
            try:
                self._control_client.request(
                    addr,
                    {
                        "op": "fail",
                        "transfer_id": spec.transfer_id,
                        "mm_hash": spec.mm_hash,
                        "error": error,
                    },
                )
                return
            except Exception:
                logger.debug(
                    "Failed to send EC fail-fast notice to %s for transfer_id=%s",
                    addr,
                    spec.transfer_id,
                    exc_info=True,
                )

    def _release_preserved_reservations(
        self,
        record: ProducerPushRecord,
        reservations: Sequence[Any | None] | None = None,
    ) -> None:
        """Cancel any preserved READY shard reservations so resident leases release."""
        if reservations is not None:
            candidates = [
                shard
                for shard in reservations
                if isinstance(shard, dict)
                and shard.get("ready", False)
                and not shard.get("cancelled", False)
            ]
        else:
            candidates = [
                shard
                for shard in record.preserved_reservations.values()
                if not shard.get("cancelled", False)
            ]
        record.preserved_reservations.clear()
        if not candidates:
            return
        try:
            self._retry_cancel_reservations(
                record.spec,
                candidates,
                deadline=time.monotonic() + _READY_CLEANUP_TIMEOUT_S,
            )
            for shard in candidates:
                shard["cancelled"] = True
        except Exception:
            if self._cleanup_slots.acquire(blocking=False):
                if self._submit_background_cancel(record.spec, candidates):
                    return
                self._cleanup_slots.release()
            # READY allocations can be reclaimed on expiry without a writer.
            logger.warning(
                "Preserved READY EC reservations will expire for transfer_id=%s",
                record.spec.transfer_id,
            )

    def _fail_expired_retries(self, records: list[ProducerPushRecord]) -> None:
        """Fail retries whose budget already expired without issuing reserve RPCs."""
        settled: list[tuple[ProducerPushRecord, list[dict[str, Any]] | Exception]] = []
        for record in records:
            if record.reservation_future.done():
                self._release_preserved_reservations(record)
                continue
            preserved = [
                dict(shard) for shard in record.preserved_reservations.values()
            ]
            retryable_shards = list(record.retryable_shards)
            cause = record.last_retry_error or RuntimeError(
                "EC consumer buffer pool is full (retry budget expired)"
            )
            record.last_retry_error = None
            record.retryable_shards.clear()
            self._release_preserved_reservations(record, preserved)
            if retryable_shards:
                self._notify_failed_reserve(record.spec, str(cause), retryable_shards)
            error = _RetryablePoolFullError(cause, preserved)
            settled.append((record, error))
        if settled:
            self._producer_pushes.finish_reservations(settled)

    def _reserve_batch(self, records: list[ProducerPushRecord]) -> None:
        """Resolve independent item futures with one reserve RPC per shard."""
        active, expired, skipped = self._producer_pushes.begin_retry_batch(
            records, time.monotonic()
        )
        skipped_unsettled: list[
            tuple[ProducerPushRecord, list[dict[str, Any]] | Exception]
        ] = []
        for record in skipped:
            self._release_preserved_reservations(record)
            if not record.reservation_future.done():
                skipped_unsettled.append((record, []))
        if skipped_unsettled:
            self._producer_pushes.finish_reservations(skipped_unsettled)
        if expired:
            self._fail_expired_retries(expired)
        if not active:
            return

        retry_deadlines = [
            record.retry_deadline for record in active if record.retry_deadline > 0.0
        ]
        batch_deadline = min(retry_deadlines) if retry_deadlines else None
        preserved = [dict(record.preserved_reservations) for record in active]
        try:
            outcomes = self._reserve_remote_many(
                [record.spec for record in active],
                preserved=preserved,
                deadline=batch_deadline,
            )
        except Exception as exc:
            for record in active:
                retryable_shards = list(record.retryable_shards)
                record.last_retry_error = None
                record.retryable_shards.clear()
                self._release_preserved_reservations(record)
                if retryable_shards:
                    self._notify_failed_reserve(record.spec, str(exc), retryable_shards)
            self._producer_pushes.finish_reservations(
                [(record, exc) for record in active]
            )
            return

        settled: list[tuple[ProducerPushRecord, list[dict[str, Any]] | Exception]] = []
        now = time.monotonic()
        for record, outcome in zip(active, outcomes):
            if isinstance(outcome, _RetryablePoolFullError):
                ready_shards = {
                    str(shard["addr"]): dict(shard)
                    for shard in outcome.results
                    if isinstance(shard, dict)
                    and shard.get("ready", False)
                    and not shard.get("cancelled", False)
                }
                if not self._shutdown and self._producer_pushes.schedule_retry(
                    record,
                    now,
                    self._reserve_retry_timeout_s,
                    error=outcome,
                    retryable_shards=outcome.retryable_shards,
                    preserved_reservations=ready_shards,
                ):
                    continue
                self._release_preserved_reservations(record, outcome.results)
                record.last_retry_error = None
                record.retryable_shards.clear()
                if outcome.retryable_shards:
                    self._notify_failed_reserve(
                        record.spec, str(outcome), outcome.retryable_shards
                    )
                    outcome.retryable_shards.clear()
                settled.append((record, outcome))
                continue

            if isinstance(outcome, Exception):
                if isinstance(outcome, _FanoutError):
                    self._release_preserved_reservations(record, outcome.results)
                    if outcome.retryable_shards:
                        self._notify_failed_reserve(
                            record.spec, str(outcome), outcome.retryable_shards
                        )
                        outcome.retryable_shards.clear()
                else:
                    self._release_preserved_reservations(record)
                record.last_retry_error = None
                record.retryable_shards.clear()
            else:
                record.preserved_reservations.clear()
                record.last_retry_error = None
                record.retryable_shards.clear()
            settled.append((record, outcome))
        if settled:
            self._producer_pushes.finish_reservations(settled)

    def _reserve_remote_many(
        self,
        specs: list[ECMooncakePushSpec],
        *,
        preserved: list[dict[str, dict[str, Any]]] | None = None,
        deadline: float | None = None,
    ) -> list[list[dict[str, Any]] | Exception]:
        preserved_by_spec = preserved if preserved is not None else [{} for _ in specs]

        shards = None
        for _ in range(_CANCEL_ATTEMPTS):
            timeout_s = None if deadline is None else deadline - time.monotonic()
            if timeout_s is not None and timeout_s <= 0.0:
                raise TimeoutError("EC reservation retry budget expired")
            shards = self._control_client.discover_shards(
                specs[0].consumer_zmq, timeout_s=timeout_s
            )
            if shards is not None:
                break
        if shards is None:
            raise RuntimeError(
                f"Could not discover every EC consumer shard at {specs[0].consumer_zmq}"
            )

        # Admit each embedding only if its cleanup can be queued, even if
        # every receiving shard times out. One slot covers its entire fanout.
        outcomes: list[list[dict[str, Any]] | Exception] = []
        rejection = "EC reservation cleanup capacity exhausted"
        while (start := len(outcomes)) < len(specs):
            if deadline is not None and time.monotonic() >= deadline:
                rejection = "EC reservation retry budget expired"
                break
            end = start
            while end < len(specs) and self._cleanup_slots.acquire(blocking=False):
                end += 1
            if start == end:
                break

            unassigned = end - start
            try:
                batch = specs[start:end]
                batch_outcomes, cleanups = self._reserve_admitted(
                    shards, batch, preserved_by_spec[start:end], deadline
                )
                for spec, reservations in zip(batch, cleanups):
                    if self._submit_background_cancel(spec, reservations):
                        unassigned -= 1
                outcomes.extend(batch_outcomes)
            finally:
                if unassigned:
                    self._cleanup_slots.release(unassigned)

        for preserved_map in preserved_by_spec[len(outcomes) :]:
            outcomes.append(
                _FanoutError(
                    RuntimeError(rejection),
                    list(preserved_map.values()),
                    retryable_shards=[
                        addr for addr in shards if addr not in preserved_map
                    ],
                )
            )
        return outcomes

    def _reserve_admitted(
        self,
        shards: list[str],
        specs: list[ECMooncakePushSpec],
        preserved_by_spec: list[dict[str, dict[str, Any]]],
        deadline: float | None,
    ) -> tuple[list[list[dict[str, Any]] | Exception], list[list[dict[str, Any]]]]:
        def remaining_timeout() -> float | None:
            if deadline is None:
                return None
            return max(0.0, deadline - time.monotonic())

        now = time.monotonic()
        fresh_preserved_by_spec = [
            {
                addr: entry
                for addr, entry in preserved_map.items()
                if not entry.get("cancelled", False)
                and (
                    now - float(entry.get("_received_at", 0.0))
                    < _RESERVATION_REFRESH_SECONDS
                )
            }
            for preserved_map in preserved_by_spec
        ]

        shard_set = set(shards)
        active_shards: list[tuple[str, list[int]]] = []
        for addr in shards:
            needed = [
                index
                for index in range(len(specs))
                if addr not in fresh_preserved_by_spec[index]
            ]
            if needed:
                active_shards.append((addr, needed))

        def reserve(addr: str, needed: list[int]) -> dict[int, dict[str, Any]]:
            timeout_s = remaining_timeout()
            if len(needed) == 1:
                index = needed[0]
                try:
                    return {
                        index: {
                            "ok": True,
                            "result": self._reserve_one(
                                addr, specs[index], timeout_s=timeout_s
                            ),
                        }
                    }
                except ControlRequestError as exc:
                    return {
                        index: {
                            "ok": False,
                            "error": str(exc),
                            "retryable": exc.retryable,
                        }
                    }
            response = self._control_client.request(
                addr,
                {
                    "op": "reserve_batch",
                    "items": [
                        {
                            "transfer_id": specs[index].transfer_id,
                            "mm_hash": specs[index].mm_hash,
                            "nbytes": specs[index].nbytes,
                            "shape": list(specs[index].shape),
                            "dtype": specs[index].dtype,
                        }
                        for index in needed
                    ],
                },
                timeout_s=timeout_s,
            )
            items = response["items"]
            if len(items) != len(needed):
                raise RuntimeError("Malformed EC reservation batch response")
            received_at = time.monotonic()
            mapped: dict[int, dict[str, Any]] = {}
            for index, item in zip(needed, items):
                if item.get("ok"):
                    result = item["result"]
                    if not isinstance(result.get("reservation_id"), str):
                        raise RuntimeError("Invalid EC reservation response")
                    result["_received_at"] = received_at
                elif not isinstance(item.get("error"), str):
                    raise RuntimeError("Invalid EC reservation rejection")
                mapped[index] = item
            return mapped

        fanout_error = None
        results_by_addr: dict[str, dict[int, dict[str, Any]] | None] = {}
        if active_shards:
            raw_results: list[Any]
            try:
                raw_results = self._run_fanout(
                    [partial(reserve, addr, needed) for addr, needed in active_shards]
                )
            except _FanoutError as exc:
                raw_results = exc.results
                fanout_error = exc
            for (addr, _), shard_items in zip(active_shards, raw_results):
                results_by_addr[addr] = shard_items

        outcomes: list[list[dict[str, Any]] | Exception] = []
        background_cleanups: list[list[dict[str, Any]]] = [[] for _ in specs]
        pending_cleanups: list[
            tuple[
                int,
                ECMooncakePushSpec,
                list[dict[str, Any]],
                Exception,
                bool,
                list[str],
            ]
        ] = []
        for index, spec in enumerate(specs):
            reservations: list[dict[str, Any]] = []
            error = None
            all_retryable = True
            retryable_shards: list[str] = []
            preserved_map = preserved_by_spec[index]
            fresh_preserved_map = fresh_preserved_by_spec[index]
            stale_preserved = [
                dict(entry)
                for addr, entry in preserved_map.items()
                if addr not in shard_set and not entry.get("cancelled", False)
            ]
            background_cleanups[index].extend(stale_preserved)
            for addr in shards:
                if addr in fresh_preserved_map:
                    reservations.append(dict(fresh_preserved_map[addr]))
                    continue
                items = results_by_addr.get(addr)
                item = items[index] if items is not None else {}
                if item.get("ok"):
                    reservations.append({**item["result"], "addr": addr})
                else:
                    error = fanout_error or RuntimeError(item["error"])
                    if items is not None and item.get("retryable", False):
                        retryable_shards.append(addr)
                    else:
                        all_retryable = False
                    entry: dict[str, Any] = {"addr": addr, "reservation_id": ""}
                    if items is not None:
                        # The shard explicitly rejected the reservation, so no
                        # destination was allocated there and sending a
                        # wildcard cancel could terminate an active transfer
                        # sharing the same transfer_id.
                        entry["cancelled"] = True
                    reservations.append(entry)
            if error is None:
                outcomes.append(reservations)
            else:
                error_cls = _RetryablePoolFullError if all_retryable else _FanoutError
                outcomes.append(
                    error_cls(
                        error,
                        list(reservations),
                        retryable_shards=retryable_shards,
                    )
                )
                pending_cleanups.append(
                    (
                        index,
                        spec,
                        reservations,
                        error,
                        all_retryable,
                        retryable_shards,
                    )
                )

        # Clean up follower (write=False) reservations before writer
        # (write=True) reservations within the batch: same-batch followers
        # detach cleanly via refresh=True without spurious failed events, while
        # any external follower still attached to a writer properly receives a
        # fail-fast event when that writer expires.
        pending_cleanups.sort(
            key=lambda entry: any(
                shard.get("write", False) and not shard.get("cancelled", False)
                for shard in entry[2]
            )
        )

        # A retry requires confirmed rollback of its non-READY reservations.
        # Bound that rollback by the retry budget. Terminal failures can hand
        # off every shard immediately, including ones that returned an ID.
        cleanup_deadline = time.monotonic() + self._reserve_retry_timeout_s
        if deadline is not None:
            cleanup_deadline = min(cleanup_deadline, deadline)

        for (
            index,
            spec,
            reservations,
            error,
            all_retryable,
            retryable_shards,
        ) in pending_cleanups:
            if all_retryable and cleanup_deadline > time.monotonic():
                to_refresh = [
                    shard for shard in reservations if not shard.get("ready", False)
                ]
                try:
                    self._retry_cancel_reservations(
                        spec, to_refresh, refresh=True, deadline=cleanup_deadline
                    )
                    continue
                except Exception as cleanup_error:
                    failure = _FanoutError(
                        error, reservations, retryable_shards=retryable_shards
                    )
                    failure.__cause__ = cleanup_error
                    outcomes[index] = failure
                    logger.warning(
                        "Could not roll back partial EC reservations for retry",
                        exc_info=True,
                    )
            elif all_retryable:
                outcomes[index] = _FanoutError(
                    error, reservations, retryable_shards=retryable_shards
                )

            background_cleanups[index].extend(reservations)

        return outcomes, background_cleanups

    @staticmethod
    def _reservation_batch_done(
        records: list[ProducerPushRecord], future: Future[None]
    ) -> None:
        error = future.exception()
        if error is not None:
            for record in records:
                if not record.reservation_future.done():
                    record.reservation_future.set_exception(error)

    def start_load_caches(
        self,
        metadata: ECMooncakeConnectorMetadata,
        encoder_cache: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> None:
        self._sync_collect_stats(metadata.collect_stats)
        self._resolve_consumer_rank()
        if not self._is_receiving_rank:
            # Later pipeline stages never gather multimodal embeddings.
            return
        self._transfer.ensure_ready()
        if self._buffer_device == "cuda" and not torch.accelerator.is_available():
            raise RuntimeError(
                "ECMooncakeConnector requires CUDA for ec_buffer_device=cuda"
            )
        self._reservations.retire_stale(encoder_cache, metadata.freed)

        for spec in metadata.loads:
            if spec.mm_hash in encoder_cache:
                if not spec.local:
                    # The spec's id is one shard's; cancel by transfer.
                    self._reservations.cancel(spec.transfer_id, "")
                self._completed_loads.add(spec.transfer_id)
                continue
            if spec.local:
                tensor = self._consumer_memory.take_resident(
                    spec.mm_hash, tuple(spec.shape), spec.dtype
                )
            else:
                try:
                    allocation = self._reservations.take(spec.transfer_id, spec.mm_hash)
                    tensor = allocation.tensor
                except RuntimeError as e:
                    logger.warning("EC Mooncake pushed load failed: %s", e)
                    tensor = None
            if tensor is None:
                self._failed_loads.add(spec.transfer_id)
                if self._collect_stats:
                    self._stats.increase_counter(ECMooncakeMetricName.LOAD_FAILURES)
            else:
                encoder_cache[spec.mm_hash] = tensor
                self._completed_loads.add(spec.transfer_id)
                if self.is_producer:
                    self._bind_push_source(tensor, spec.mm_hash)
                if self._collect_stats:
                    self._stats.increase_counter(
                        ECMooncakeMetricName.LOAD_BYTES, spec.nbytes
                    )

        # After the loads, so one dispatched before the finish is dropped too.
        dropped = []
        for mm_hash in metadata.dropped:
            tensor = encoder_cache.get(mm_hash)
            resident = self._consumer_memory.resident_tensor(mm_hash)
            if tensor is not None and tensor is resident:
                del encoder_cache[mm_hash]
                dropped.append(mm_hash)
        if dropped:
            self._reservations.retire_stale(encoder_cache, dropped)

    def _push_batch(self, pushes: list[ProducerPushRecord]) -> None:
        started_at = time.monotonic()
        ready: list[tuple[ProducerPushRecord, dict[str, Any]]] = []
        written_pushes: dict[str, ProducerPushRecord] = {}
        failure: Exception | None = None
        try:
            for push in pushes:
                self._validate_push_source(push)
                reservations = self._producer_pushes.resolve_reservations(push)
                stale = [
                    index
                    for index, shard in enumerate(reservations)
                    if not shard.get("ready", False)
                    and not shard.get("cancelled", False)
                    and time.monotonic() - float(shard.get("_received_at", started_at))
                    >= _RESERVATION_REFRESH_SECONDS
                ]
                if stale:
                    reservations = self._refresh_remote_reservations(
                        push.spec, reservations, push
                    )
                    self._producer_pushes.replace_reservations(push, reservations)
                self._producer_pushes.begin_writing(push)
                writable = [
                    shard
                    for shard in reservations
                    if not shard.get("cached", False)
                    and not shard.get("cancelled", False)
                    and shard.get("write", True)
                ]
                source = push.source_tensor
                assert source is not None
                for shard in writable:
                    if int(shard["nbytes"]) != source.nbytes:
                        raise RuntimeError(
                            "Reserved EC size does not match tensor for "
                            f"mm_hash={push.spec.mm_hash}"
                        )
                    ready.append((push, shard))
                    written_pushes.setdefault(push.spec.transfer_id, push)
            collect_stats = self._collect_stats
            written_bytes = 0
            write_duration_s = 0.0
            if ready:
                # Stage each source once, then write it to every destination.
                source_index = {
                    push.spec.transfer_id: index
                    for index, push in enumerate(written_pushes.values())
                }
                tensors = [
                    cast(torch.Tensor, push.source_tensor)
                    for push in written_pushes.values()
                    if push.source_tensor is not None
                ]
                lengths = [tensor.nbytes for tensor in tensors]
                staged = self._producer_memory.stage(tensors)
                registered_sources: list[int] = []
                if staged is not None:
                    sources = staged.tensors
                else:
                    sources = tensors
                    registered_sources = self._transfer.acquire_sources(tensors)
                addresses = [tensor.data_ptr() for tensor in sources]
                shared_put = False
                p2p_settled = False
                try:
                    if staged is not None and self._output_store is not None:
                        backend = self._output_store
                        try:
                            backend.store_client.register_put_pool(
                                self._producer_memory.tensor
                            )
                        except (EmbeddingStoreOperationError, OSError):
                            pass  # The original PUT path remains available.
                        else:
                            pool = self._producer_memory

                            def retain_put(indices):
                                lease = pool.retain(staged, indices)

                                def release_put(safe):
                                    if safe:
                                        pool.release(lease)
                                    else:
                                        pool.poison(lease)

                                return release_put

                            backend.submit_deferred(
                                [push.spec.mm_hash for push in written_pushes.values()],
                                sources,
                                retain=retain_put,
                                pool_region_bytes=[size for _, size in staged.regions],
                            )
                            shared_put = True
                    by_session: dict[str, list[tuple[int, int]]] = {}
                    session_records: dict[str, dict[str, ProducerPushRecord]] = {}
                    for push, shard in ready:
                        session = str(shard["dst_session"])
                        by_session.setdefault(session, []).append(
                            (source_index[push.spec.transfer_id], int(shard["dst_ptr"]))
                        )
                        session_records.setdefault(session, {})[
                            push.spec.transfer_id
                        ] = push

                    def write(session: str, items: list[tuple[int, int]]) -> None:
                        self._transfer.write(
                            session,
                            [addresses[index] for index, _ in items],
                            [dst for _, dst in items],
                            [lengths[index] for index, _ in items],
                        )

                    sessions = list(by_session.items())

                    # Write shards concurrently to avoid serial TP latency.
                    def track_write(index: int, future: Future[None]) -> None:
                        session = sessions[index][0]
                        self._producer_pushes.track_shard_futures(
                            list(session_records[session].values()), [future]
                        )

                    writes: list[Callable[[], None]] = [
                        partial(write, *session) for session in sessions
                    ]
                    write_started_at = time.monotonic() if collect_stats else 0.0
                    try:
                        self._run_fanout(writes, track_write)
                    except _FanoutError:
                        # Every started write settled before the fanout failed.
                        p2p_settled = True
                        raise
                    p2p_settled = True
                    if collect_stats:
                        write_duration_s = time.monotonic() - write_started_at
                        written_bytes = sum(int(shard["nbytes"]) for _, shard in ready)
                finally:
                    if staged is not None:
                        if shared_put and not p2p_settled:
                            self._producer_memory.poison(staged)
                            self._output_store.store_client._poison(
                                [self._producer_memory, staged]
                            )
                        self._producer_memory.release(staged)
                    self._transfer.release_sources(registered_sources)

            self._producer_pushes.begin_notifying(pushes)
            self._notify_completions(ready)
            if collect_stats and self._collect_stats and written_bytes > 0:
                self._stats.record_completed_push_batch(written_bytes, write_duration_s)
            self._producer_pushes.complete(pushes)
        except Exception as exc:
            # Report asynchronously; raising here would fail EngineCore.
            failure = exc
            logger.exception(
                "EC Mooncake push batch failed for mm_hashes=%s",
                [push.spec.mm_hash for push in pushes],
            )
            self._producer_pushes.settle_all(pushes)
            if isinstance(exc, _FanoutError) and exc.retryable_shards:
                for push in pushes:
                    self._notify_failed_reserve(
                        push.spec, str(exc), exc.retryable_shards
                    )
            self._abandon_pushes(pushes)
        finally:
            if self._output_store is not None:
                self._output_store.submit_deferred(
                    [push.spec.mm_hash for push in pushes]
                )
            if failure is not None:
                self._producer_pushes.fail(pushes, failure)

    def _notify_completions(
        self, notifications: list[tuple[ProducerPushRecord, dict[str, Any]]]
    ) -> None:
        """Tell the consumer, in one message per destination, what landed."""
        if not notifications:
            return
        by_destination: dict[str, list[tuple[ProducerPushRecord, dict[str, Any]]]] = {}
        for push, reservation in notifications:
            by_destination.setdefault(
                str(reservation.get("addr", push.spec.consumer_zmq)), []
            ).append((push, reservation))
        destinations = list(by_destination.items())

        def notify(
            consumer_zmq: str,
            items: list[tuple[ProducerPushRecord, dict[str, Any]]],
        ) -> None:
            result = self._control_client.request(
                consumer_zmq,
                {
                    "op": "complete_batch",
                    "items": [
                        {
                            "transfer_id": push.spec.transfer_id,
                            "reservation_id": reservation["reservation_id"],
                        }
                        for push, reservation in items
                    ],
                },
            )
            completions = result.get("items", []) if isinstance(result, dict) else []
            if len(completions) != len(items):
                raise RuntimeError("Malformed EC completion response")
            for (push, _), completion in zip(items, completions):
                if not completion.get("completed"):
                    raise RuntimeError(
                        f"Unknown EC reservation for mm_hash={push.spec.mm_hash}"
                    )

        def track(index: int, future: Future[None]) -> None:
            records = {
                push.spec.transfer_id: push for push, _ in destinations[index][1]
            }
            self._producer_pushes.track_shard_futures(list(records.values()), [future])

        self._run_fanout(
            [
                partial(notify, destination, items)
                for destination, items in destinations
            ],
            track,
        )

    @staticmethod
    def _known_reservations(record: ProducerPushRecord) -> list[dict[str, Any]]:
        if record.reservations:
            return list(record.reservations)
        try:
            return list(record.reservation_future.result())
        except _FanoutError as exc:
            return [result for result in exc.results if isinstance(result, dict)]
        except Exception:
            return []

    def _abandon_pushes(self, pushes: list[ProducerPushRecord]) -> None:
        """Release the consumer-side reservations of a batch that failed."""
        for push in pushes:
            shards = self._known_reservations(push)
            if not shards:
                # No confirmed topology means there is no safe address to
                # cancel.  The original push failure remains observable via
                # ProducerPushManager.fail below.
                continue
            try:
                self._retry_cancel_reservations(push.spec, shards, record=push)
            except _FanoutError:
                logger.exception(
                    "Failed to abandon EC reservations for transfer_id=%s",
                    push.spec.transfer_id,
                )

    def _flush_pending_pushes(self) -> None:
        self._producer_pushes.submit_batches(
            self._io_executor,
            self._push_batch,
        )

    def _bind_push_source(self, tensor: torch.Tensor, mm_hash: str) -> None:
        ready_event = None
        if tensor.device.type == "cuda":
            ready_event = torch.Event()
            ready_event.record(torch.accelerator.current_stream(tensor.device))
        acquire_release: Callable[[], Callable[[], None] | None] | None = None
        if self.is_consumer:

            def acquire() -> Callable[[], None] | None:
                lease = self._consumer_memory.acquire_resident_lease(mm_hash, tensor)
                if lease is None:
                    return None
                return partial(self._consumer_memory.release_cached, lease)

            acquire_release = acquire
        if (
            not self._producer_pushes.bind_source(
                mm_hash, tensor, ready_event, acquire_release
            )
            and self._output_store is not None
        ):
            self._output_store.submit_deferred([mm_hash])

    def _cancel_orphaned_reservation(self, record: ProducerPushRecord) -> None:
        resolution_error: Exception | None = None
        try:
            reservations = self._producer_pushes.resolve_reservations(record)
        except Exception as exc:
            resolution_error = exc
            reservations = self._known_reservations(record)
        reservations = [
            shard for shard in reservations if not shard.get("cancelled", False)
        ]
        if not reservations:
            if resolution_error is not None:
                self._producer_pushes.fail([record], resolution_error)
            else:
                self._producer_pushes.finish_cancel(record)
            return
        try:
            self._retry_cancel_reservations(record.spec, reservations, record=record)
        except Exception as cleanup_error:
            if resolution_error is not None:
                combined_error = RuntimeError(
                    f"EC reservation resolution failed ({resolution_error}); "
                    f"cleanup also failed ({cleanup_error})"
                )
                combined_error.__cause__ = resolution_error
                cleanup_error = combined_error
            self._producer_pushes.fail([record], cleanup_error)
            return
        if resolution_error is not None:
            self._producer_pushes.fail([record], resolution_error)
        else:
            self._producer_pushes.finish_cancel(record)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        if not self.is_producer:
            return None, None

        if self._output_store is not None:
            self._output_store.reap()
        for record in self._producer_pushes.cancel_requests(finished_req_ids):
            self._producer_pushes.submit_cancel(
                record,
                self._io_executor,
                self._cancel_orphaned_reservation,
            )
        return None, None

    def save_caches(
        self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs: Any
    ) -> None:
        if not self.is_producer:
            return
        tensor = encoder_cache[mm_hash]
        if self._output_store is not None:
            self._output_store.save_output(mm_hash, tensor)
        self._bind_push_source(tensor, mm_hash)

    def build_connector_worker_meta(self) -> ECMooncakeWorkerMetadata | None:
        if self.is_consumer and not self._is_receiving_rank:
            # `loaded` is intersected across reporting ranks, so a stage that
            # never loads must not report at all rather than report nothing.
            return None

        self._collecting_sources = False
        self._push_ready.set()
        self._flush_pending_pushes()
        failures = self._producer_pushes.poll()
        for mm_hash, error in failures:
            logger.error(
                "EC Mooncake async save failed for mm_hash=%s: %s",
                mm_hash,
                error,
            )
        if self._collect_stats and failures:
            self._stats.increase_counter(
                ECMooncakeMetricName.PUSH_FAILURES, len(failures)
            )
        reclaimed = self._consumer_memory.drain_reclaimed()
        meta = ECMooncakeWorkerMetadata(
            loaded=self._completed_loads,
            failed_loads=self._failed_loads,
            reclaimed=reclaimed,
            pending_saves=self._producer_pushes.pending,
            failed_saves=self._failed_saves,
            store_read_results=self._store_read_results,
            store_copy_done=self._store_copy_done,
        )
        self._store_read_results = {}
        self._store_copy_done = set()
        self._failed_saves = set()
        self._completed_loads = set()
        self._failed_loads = set()
        return meta

    def get_ec_connector_stats(self) -> ECMooncakeConnectorStats | None:
        if not self._collect_stats:
            return None
        return self._stats.clone_and_reset()

    def reset(self) -> None:
        """Invalidate published ConsumerMemoryPool residents after a reset.

        `reset_encoder_cache` already clears the worker encoder cache,
        and the Scheduler expires its own records. Unleased published
        residents are evicted at once; leased ones are marked
        invalidated, so lookups miss, `take` refuses their stale READY
        leases, and the entry is evicted at final lease release.
        In-flight WRITING reservations are not cancelled. Safe to call
        before the receive slab is prepared.
        """
        self._consumer_memory.invalidate_published()
        if self._store_loader is not None:
            self._store_loader.reset()
            self._store_read_results = {}
            self._store_copy_done = set()

    def close(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        dispatcher = getattr(self, "_dispatcher", None)
        if dispatcher is not None:
            self._dispatch_stop.set()
            self._push_ready.set()
            dispatcher.join()
        if self._control_server is not None:
            self._reservations.begin_shutdown()
        self._flush_pending_pushes()
        for record in self._producer_pushes.cancel_requests(None):
            self._producer_pushes.submit_cancel(
                record,
                self._io_executor,
                self._cancel_orphaned_reservation,
            )
        self._control_executor.shutdown(wait=True)
        aborted = self._producer_pushes.abort_retries(
            RuntimeError("EC Mooncake worker is shutting down")
        )
        for record in aborted:
            self._release_preserved_reservations(record)
        self._producer_pushes.submit_batches(
            self._io_executor, self._push_batch, wait=True
        )
        self._io_executor.shutdown(wait=True)
        if self._shard_pool is not None:
            self._shard_pool.shutdown(wait=True)
        # Close the control client before joining best-effort background
        # cleanups so any cancel blocked on an unresponsive shard wakes up
        # immediately instead of stalling shutdown for full control timeouts.
        self._control_client.close()
        self._cleanup_executor.shutdown(wait=True)
        drained = True
        if self._control_server is not None:
            drained = self._reservations.wait_for_writers(
                self._shutdown_drain_timeout_s
            )
            self._control_server.close()
        if drained:
            self._consumer_memory.close()
        else:
            logger.error(
                "Timed out waiting for Mooncake EC writers; keeping the consumer "
                "receive pool registered"
            )
        if self._output_store is not None:
            if self._store_loader is not None:
                self._store_loader.shutdown()
            self._output_store.shutdown()
            self._output_store = None
        self._producer_memory.close()
        self._transfer.close()
