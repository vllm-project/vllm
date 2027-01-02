# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side planning and observation for Mooncake cache transfers.

The Scheduler prepares Producer reservations, consumes Consumer readiness
events, emits per-step Worker metadata, and converts Worker results back into
request availability without owning tensor memory or running data transfers.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
    bypasses_encoder,
    get_encoder_output_width,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
    _RESERVATION_TTL_SECONDS,
    MooncakeECConfig,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.control import (
    ControlClient,
    EventInbox,
    make_cancel_request,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakeLoadSpec,
    ECMooncakePushSpec,
    ECMooncakeWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metrics import (
    ECMooncakeConnectorStats,
    ECMooncakeMetricName,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import (
    SchedulerTransferState,
    SchedulerTransferTable,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import (
    TensorSpec,
    build_embedding_namespace,
    make_embedding_key,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.loading import (
    StoreLoadScheduler,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.store_client import (  # noqa: E501
    EmbeddingStoreOperationError,
    create_mooncake_embedding_lookup_client,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.transfer import (
    ensure_mooncake_available,
)
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
    make_ec_unavailable_error,
)
from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Unmatched `ec_items` entries are a protocol desync, not a per-request
# event: warn on the first few, then only once in a while.
_MAX_UNRESOLVED_TRANSFER_ID_WARNINGS = 5

_DRAIN_MIN_INTERVAL = 0.005
_MAX_PENDING_EVENTS = 4096
_MAX_TERMINAL_TRANSFER_RECORDS = 1 << 16
_CANCEL_ATTEMPTS = 2
_CONTROL_WORKERS = 8


class ECMooncakeScheduler:
    """Coordinate Mooncake transfers from the vLLM Scheduler process."""

    # Default off for unit-test stubs constructed via `__new__` without `__init__`.
    _collect_stats: bool = False
    _missing_unavailable: dict[str, list[str]] | None = None

    def __init__(self, vllm_config: VllmConfig) -> None:
        ensure_mooncake_available()
        config = MooncakeECConfig.from_vllm_config(vllm_config)

        self._store_candidates: list[tuple[str, str, TensorSpec]] = []
        self._cross_encoder_cache = config.cross_encoder_cache
        self._store_loading: StoreLoadScheduler | None = None
        self._store_lookup_client = None
        if config.cross_encoder_cache and config.is_producer:
            self._store_loading = StoreLoadScheduler(
                config.store_read_buffer_bytes,
                self._describe_store_input,
                self._lookup_store,
            )
        self._is_producer = config.is_producer
        self._is_consumer = config.is_consumer
        self._control_addr = config.control_addr
        self._push_wait_timeout = config.push_wait_timeout_s
        self._vllm_config = vllm_config
        self._model_config = vllm_config.model_config
        self._control_client = ControlClient(config.control_timeout_ms)
        self._control_executor = ThreadPoolExecutor(
            max_workers=_CONTROL_WORKERS,
            thread_name_prefix="ec-mooncake-control",
        )
        self._event_inbox = EventInbox(self._control_client, self._control_executor)

        self._metadata_resolver = PlaceholderMetadataResolver(vllm_config.model_config)
        self._unresolved_transfer_ids = 0
        self._drain_pending = True
        self._drained_at = 0.0
        self._pending_cancels: dict[str, Future[Any]] = {}
        self._transfers = SchedulerTransferTable(
            config.pool_size, _RESERVATION_TTL_SECONDS
        )
        self._scheduler_pending_work = False
        self._pushes_to_prepare: dict[str, ECMooncakePushSpec] = {}
        self._prepared_push_transfer_ids: set[str] = set()
        self._event_ready_shards: OrderedDict[str, set[int]] = OrderedDict()
        # Mirror of the engine's encoder cache, maintained from the alloc and
        # free notifications the Scheduler already sends. Tracking it here
        # keeps `ensure_cache_available` on the upstream two-argument shape.
        self._local_cache: set[str] = set()
        self._failed_saves: set[str] = set()
        self._missing_unavailable = {}
        # Embeddings load as they arrive, before scheduling, and the engine
        # frees only what it scheduled. Track requests that have checked
        # each input so we can drop unallocated loads on finish.
        self._needed_by: dict[str, set[str]] = {}
        self._dropped: list[str] = []
        self._released: dict[str, None] = {}
        self._request_users: dict[str, dict[str, Request]] = {}
        self._push_users: dict[tuple[str, str], dict[str, tuple[Any, int]]] = {}
        self._collect_stats = True
        self._stats = ECMooncakeConnectorStats()

    def set_collect_stats(self, collect_stats: bool) -> None:
        if not hasattr(self, "_stats"):
            return
        if self._collect_stats == collect_stats:
            return
        self._collect_stats = collect_stats
        if not collect_stats:
            self._stats.reset()

    def get_ec_connector_stats(self) -> ECMooncakeConnectorStats | None:
        if not self._collect_stats:
            return None
        return self._stats.clone_and_reset()

    def _cancel_remote(self, consumer_zmq: str, transfer_id: str) -> bool:
        pending = None
        for _ in range(_CANCEL_ATTEMPTS):
            pending = self._control_client.discover_shards(consumer_zmq)
            if pending is not None:
                break
        if pending is None:
            raise RuntimeError(
                f"Could not discover every EC consumer shard at {consumer_zmq}"
            )

        cancelled = False
        error: BaseException | None = None
        for _ in range(_CANCEL_ATTEMPTS):
            failed = []
            for addr in pending:
                try:
                    result = self._control_client.request(
                        addr,
                        make_cancel_request(transfer_id),
                    )
                except Exception as exc:
                    if error is None:
                        error = exc
                    failed.append(addr)
                    continue
                cancelled |= isinstance(result, dict) and bool(result.get("cancelled"))
            if not failed:
                return cancelled
            pending = failed
        if error is not None:
            raise error
        return cancelled

    def _note_awaiting_push(
        self,
        mm_hash: str,
        transfer_id: str,
        request_id: str,
        now: float,
    ) -> None:
        record = self._transfers.wait_for_event(
            transfer_id,
            request_id,
            mm_hash,
            now + self._push_wait_timeout,
        )
        if record is None:
            # The id names another encoding; the request is already failed.
            return
        if record.state is not SchedulerTransferState.WAITING_EVENT:
            return
        assert record.deadline is not None
        if now < record.deadline:
            return
        elapsed = now - record.deadline + self._push_wait_timeout
        self._transfers.mark_unavailable(transfer_id, now)
        logger.warning(
            "EC Mooncake waited %.1fs for a push of mm_hash=%s "
            "(transfer_id=%s) that never arrived; "
            "requests needing it fail with a retryable error.",
            elapsed,
            mm_hash,
            transfer_id,
        )

    def take_unavailable_requests(self) -> set[str]:
        failed, self._failed_saves = self._failed_saves, set()
        missing = self._missing_unavailable
        self._missing_unavailable = {}
        unavailable = (
            failed | set(missing or ()) | self._transfers.take_unavailable_requests()
        )
        if self._collect_stats and unavailable:
            self._stats.increase_counter(
                ECMooncakeMetricName.UNAVAILABLE_REQUESTS, len(unavailable)
            )
        return unavailable

    def take_unavailable_request_errors(self) -> dict[str, RequestError]:
        failed, self._failed_saves = self._failed_saves, set()
        missing = self._missing_unavailable or {}
        self._missing_unavailable = {}
        transfer_hashes = self._transfers.take_unavailable_request_hashes()
        errors = {
            req_id: make_ec_unavailable_error(
                (*missing.get(req_id, ()), *transfer_hashes.get(req_id, ()))
            )
            for req_id in failed | set(missing) | set(transfer_hashes)
        }
        if self._collect_stats and errors:
            self._stats.increase_counter(
                ECMooncakeMetricName.UNAVAILABLE_REQUESTS, len(errors)
            )
        return errors

    def _poll_pending_cancels(self) -> None:
        pending = {}
        for transfer_id, future in self._pending_cancels.items():
            if not future.done():
                pending[transfer_id] = future
                continue
            try:
                future.result()
            except Exception:
                logger.warning(
                    "EC Mooncake reservation cancellation failed", exc_info=True
                )
        self._pending_cancels = pending

    def _note_shard_ready(self, data: dict[str, Any]) -> bool:
        shard_count = self._event_inbox.shard_count
        if shard_count <= 1:
            return True
        transfer_id = str(data["transfer_id"])
        record = self._transfers.get(transfer_id)
        if (
            record is not None
            and record.state is not SchedulerTransferState.WAITING_EVENT
        ):
            return False
        shard = data.get("shard")
        shards = self._event_ready_shards.setdefault(transfer_id, set())
        self._event_ready_shards.move_to_end(transfer_id)
        shards.add(int(shard) if shard is not None else len(shards))
        if len(shards) < shard_count:
            while len(self._event_ready_shards) > _MAX_PENDING_EVENTS:
                self._event_ready_shards.popitem(last=False)
            return False
        self._event_ready_shards.pop(transfer_id, None)
        return True

    def _forget_shard_readiness(self, transfer_id: str) -> None:
        self._event_ready_shards.pop(transfer_id, None)

    def _store_pushed_spec(self, data: dict[str, Any]) -> bool:
        transfer_id = str(data["transfer_id"])
        identifier = str(data["mm_hash"])
        _, accepted = self._transfers.observe_ready(
            ECMooncakeLoadSpec(
                mm_hash=identifier,
                nbytes=int(data["nbytes"]),
                shape=tuple(int(value) for value in data["shape"]),
                dtype=str(data["dtype"]),
                transfer_id=transfer_id,
            ),
            time.monotonic() + _RESERVATION_TTL_SECONDS,
        )
        return accepted

    def _queue_cancel(
        self,
        transfer_id: str,
        mm_hash: str = "",
        request_id: str = "",
    ) -> None:
        if not self._transfers.cancel(
            transfer_id,
            time.monotonic(),
            mm_hash=mm_hash,
            request_id=request_id,
        ):
            return
        self._forget_shard_readiness(transfer_id)
        self._pending_cancels[transfer_id] = self._control_executor.submit(
            self._cancel_remote,
            self._control_addr,
            transfer_id,
        )

    def _expire_transfers(self) -> None:
        now = time.monotonic()
        expired = self._transfers.expire(now, _MAX_TERMINAL_TRANSFER_RECORDS)
        if self._collect_stats and expired:
            self._stats.increase_counter(
                ECMooncakeMetricName.EXPIRED_TRANSFERS, len(expired)
            )
        for record in expired:
            self._queue_cancel(record.transfer_id)

    def _drain_push_notifications(self) -> None:
        now = time.monotonic()
        if not self._drain_pending and now - self._drained_at < _DRAIN_MIN_INTERVAL:
            return
        self._drain_pending = False
        self._drained_at = now
        self._poll_pending_cancels()
        self._expire_transfers()
        events = self._event_inbox.drain(self._control_addr)
        for data in events:
            try:
                if not isinstance(data, dict):
                    raise TypeError("EC readiness event must be an object")
                if data.get("failed"):
                    self._accept_failed_event(data)
                    continue
                if not data.get("ready"):
                    continue
                self._accept_ready_event(data)
            except (KeyError, TypeError, ValueError):
                # Readiness events cross a plain PULL socket, so a malformed
                # one costs that event and not the engine.
                logger.warning(
                    "Discarding a malformed EC readiness event.", exc_info=True
                )

    def _accept_failed_event(self, data: dict[str, Any]) -> None:
        transfer_id = str(data["transfer_id"])
        raw_mm_hash = data.get("mm_hash")
        mm_hash = "" if raw_mm_hash is None else str(raw_mm_hash)
        if not self._transfers.observe_failed(
            transfer_id, time.monotonic(), mm_hash=mm_hash
        ):
            return
        self._forget_shard_readiness(transfer_id)
        error = data.get("error") or "consumer rejected or producer abandoned push"
        logger.warning(
            "EC Mooncake push failed for mm_hash=%s (transfer_id=%s): %s; "
            "failing waiting requests with a retryable error.",
            mm_hash or "<unknown>",
            transfer_id,
            error,
        )

    def _accept_ready_event(self, data: dict[str, Any]) -> None:
        transfer_id = str(data["transfer_id"])
        record = self._transfers.get(transfer_id)
        if record is not None and record.state in {
            SchedulerTransferState.CANCELLED,
            SchedulerTransferState.UNAVAILABLE,
            SchedulerTransferState.EXPIRED,
            SchedulerTransferState.FAILED,
        }:
            return
        if not self._note_shard_ready(data):
            return
        self._store_pushed_spec(data)

    def has_cache_item(self, identifier: str) -> bool:
        if not self._is_consumer:
            return False
        self._drain_push_notifications()
        return self._transfers.has_state(
            identifier,
            (
                SchedulerTransferState.READY,
                SchedulerTransferState.RESIDENT,
                SchedulerTransferState.AVAILABLE,
            ),
        )

    def _warn_unresolved_transfer_id(
        self, request: Any, index: int, where: str
    ) -> None:
        """Report an `ec_items` entry that cannot be matched to a feature.

        A caller that cannot resolve a transfer id has to fall back to a
        locally invented one or skip its bookkeeping entirely, and either way
        the two sides of a transfer stop agreeing on its name. That desyncs
        silently -- reservations are never released and only surface minutes
        later as a full buffer pool -- so say it out loud the first time.

        `mm_hash` in `ec_items` must be a value some engine reported, never one
        the caller derived itself: `mm_features[i].identifier` folds in the
        engine's media_io_kwargs and mm_processor_kwargs, so a media uuid alone
        no longer equals it. Omit the field to match by position instead.
        """
        self._unresolved_transfer_ids += 1
        count = self._unresolved_transfer_ids
        if count > _MAX_UNRESOLVED_TRANSFER_ID_WARNINGS and count % 1000:
            return
        params = getattr(request, "ec_transfer_params", None)
        items = (params or {}).get("ec_items") or []
        logger.warning(
            "EC Mooncake could not resolve a transfer id at %s for req=%s "
            "index=%d: feature identifier=%s does not match any of the %d "
            "ec_items %s (ec_transfer_params present=%s). Occurrence %d. "
            "ec_items[].mm_hash must echo an engine-reported identifier, or "
            "be omitted so the entry is matched by position.",
            where,
            request.request_id,
            index,
            request.mm_features[index].identifier[:16],
            len(items),
            [str(item.get("mm_hash"))[:16] for item in items[:4]],
            params is not None,
            count,
        )

    @staticmethod
    def _media_indices(request: Any) -> Iterator[tuple[int, int]]:
        # ec_items lists only media. Prefix-based IDs use the full feature index.
        media_index = 0
        for index, feature in enumerate(request.mm_features):
            if feature.modality != "prompt_embeds":
                yield index, media_index
                media_index += 1

    @staticmethod
    def _request_transfer_id(
        request: Any, index: int, media_index: int | None = None
    ) -> str | None:
        params = getattr(request, "ec_transfer_params", None) or {}
        items = params.get("ec_items") or []
        mm_hash = request.mm_features[index].identifier
        if items:
            matches = [
                str(item["transfer_id"])
                for item in items
                if item.get("mm_hash") == mm_hash and item.get("transfer_id")
            ]
            if matches:
                occurrence = sum(
                    getattr(request.mm_features[i], "modality", None) != "prompt_embeds"
                    and request.mm_features[i].identifier == mm_hash
                    for i in range(index)
                )
                return matches[occurrence] if occurrence < len(matches) else matches[0]
            if media_index is None:
                # Single-feature allocation/free callbacks only know the full index.
                media_index = index
                if len(items) != len(request.mm_features):
                    media_index = sum(
                        request.mm_features[i].modality != "prompt_embeds"
                        for i in range(index)
                    )
            if media_index < len(items):
                item = items[media_index]
                if item.get("mm_hash") is None and item.get("transfer_id"):
                    return str(item["transfer_id"])
        prefix = params.get("transfer_id_prefix")
        if params.get("consumer_zmq") and isinstance(prefix, str) and prefix:
            # Token-level EPD numbers the actual processed features.
            return f"{prefix}:{index}"
        return None

    def _is_omitted_from_ec_items(self, request: Any, index: int) -> bool:
        """Whether a hash-addressed `ec_items` list intentionally omits `index`."""
        feature = request.mm_features[index]
        params = getattr(request, "ec_transfer_params", None) or {}
        items = params.get("ec_items") or []
        if not items:
            return False
        # An unknown hash may be a typo for this feature, not an omission.
        media_hashes = {
            request.mm_features[i].identifier for i, _ in self._media_indices(request)
        }
        media_hashes.discard(feature.identifier)
        return all(
            item.get("mm_hash") and item["mm_hash"] in media_hashes for item in items
        )

    def get_async_load_scheduler(self) -> StoreLoadScheduler | None:
        return self._store_loading

    def _describe_store_input(self, request: Any, index: int) -> TensorSpec | None:
        if request.mm_features[index].modality == "image":
            return self._encoder_output_spec(request, index)
        return None

    def _lookup_store(self, expected: Mapping[str, TensorSpec]) -> set[str]:
        try:
            if self._store_lookup_client is None:
                self._store_lookup_client = create_mooncake_embedding_lookup_client()
            namespace = build_embedding_namespace(self._vllm_config)
            exists = self._store_lookup_client.batch_exists(
                [make_embedding_key(namespace, key) for key in expected]
            )
        except (EmbeddingStoreOperationError, OSError):
            return set()
        return {key for key, hit in zip(expected, exists, strict=True) if hit}

    def _is_outbound_push(self, request: Any) -> bool:
        if not self._is_producer:
            return False
        params = getattr(request, "ec_transfer_params", None)
        consumer_zmq = params.get("consumer_zmq") if isinstance(params, dict) else None
        return isinstance(consumer_zmq, str) and consumer_zmq != ""

    def on_new_request(self, request: Any, start_index: int = 0) -> None:
        if not self._is_consumer:
            return
        outbound_push = self._is_outbound_push(request)
        for index, media_index in self._media_indices(request):
            if index < start_index:
                continue
            feature = request.mm_features[index]
            users = self._request_users.setdefault(feature.identifier, {})
            users[request.request_id] = request
            if outbound_push:
                continue
            transfer_id = self._request_transfer_id(request, index, media_index)
            if transfer_id is not None:
                self._track_push_user(request, index, transfer_id)

    def _track_push_user(self, request: Request, index: int, transfer_id: str) -> None:
        feature = request.mm_features[index]
        position = feature.mm_position
        users = self._push_users.setdefault((transfer_id, feature.identifier), {})
        users[request.request_id] = (request, position.offset + position.length)

    def _is_push_awaited(self, transfer_id: str, mm_hash: str) -> bool:
        return any(
            request.num_computed_tokens < end
            for request, end in self._push_users.get(
                (transfer_id, mm_hash), {}
            ).values()
        )

    def ensure_cache_available(self, request: Any, num_computed_tokens: int) -> bool:
        outbound_push = self._is_outbound_push(request)
        if self._is_producer:
            for index, media_index in self._media_indices(request):
                feature = request.mm_features[index]
                if (
                    feature.mm_position.offset + feature.mm_position.length
                    > num_computed_tokens
                    and not bypasses_encoder(self._vllm_config, feature.modality)
                ):
                    self._prepare_push_spec(request, index, media_index)
        if not self._is_consumer:
            return True

        self._drain_push_notifications()
        # Check for unannounced/omitted layout-only misses before mutating
        # `_needed_by` / `_transfers` so healthy warm siblings are never dropped.
        if not outbound_push:
            missing_hashes: list[str] = []
            local_hashes: set[str] = set()
            for index, media_index in self._media_indices(request):
                feature = request.mm_features[index]
                if (
                    feature.mm_position.offset + feature.mm_position.length
                    <= num_computed_tokens
                ):
                    continue
                mm_hash = feature.identifier
                if mm_hash in self._local_cache or self._transfers.has_state(
                    mm_hash,
                    (
                        SchedulerTransferState.READY,
                        SchedulerTransferState.LOADING,
                        SchedulerTransferState.RESIDENT,
                        SchedulerTransferState.AVAILABLE,
                    ),
                ):
                    continue
                transfer_id = self._request_transfer_id(request, index, media_index)
                omitted = transfer_id is None and self._is_omitted_from_ec_items(
                    request, index
                )
                if getattr(request, "ec_transfer_params", None) and not omitted:
                    continue
                if self._metadata_resolver.has_encoder_input(feature):
                    local_hashes.add(mm_hash)
                    continue
                if mm_hash in local_hashes:
                    continue
                if mm_hash not in missing_hashes:
                    missing_hashes.append(mm_hash)
            if missing_hashes:
                if self._missing_unavailable is None:
                    self._missing_unavailable = {}
                recorded = self._missing_unavailable.setdefault(request.request_id, [])
                for mm_hash in missing_hashes:
                    if mm_hash not in recorded:
                        recorded.append(mm_hash)
                return False

        # One timestamp for the whole decision, so the deadlines it hands out
        # cannot disagree between features.
        now = time.monotonic()
        all_ready = True
        awaiting_push = False
        retired: dict[str, str] = {}
        for index, media_index in self._media_indices(request):
            feature = request.mm_features[index]
            mm_hash = feature.identifier
            if (
                feature.mm_position.offset + feature.mm_position.length
                <= num_computed_tokens
            ):
                continue
            self._needed_by.setdefault(mm_hash, set()).add(request.request_id)
            transfer_id = (
                None
                if outbound_push
                else self._request_transfer_id(request, index, media_index)
            )
            if transfer_id is not None:
                self._transfers.touch_available(
                    transfer_id, now + _RESERVATION_TTL_SECONDS
                )
            if mm_hash in self._local_cache:
                continue
            if self._transfers.has_state(mm_hash, (SchedulerTransferState.READY,)):
                continue
            if self._transfers.has_state(mm_hash, (SchedulerTransferState.LOADING,)):
                all_ready = False
                continue
            if transfer_id is not None and self._transfers.is_retired_before_push(
                mm_hash, transfer_id
            ):
                retired[mm_hash] = transfer_id
                all_ready = False
                continue
            record = self._transfers.begin_load(
                mm_hash,
                transfer_id,
                request.request_id,
                now + self._push_wait_timeout,
            )
            if record is not None:
                self._scheduler_pending_work = True
                all_ready = False
            elif not outbound_push and getattr(request, "ec_transfer_params", None):
                # Only requests with inbound EC params expect a push.
                if transfer_id is None and self._is_omitted_from_ec_items(
                    request, index
                ):
                    continue
                waiting_id = transfer_id or f"{request.request_id}:{index}"
                self._note_awaiting_push(mm_hash, waiting_id, request.request_id, now)
                all_ready = False
                awaiting_push = True
        if not awaiting_push:
            for mm_hash, transfer_id in retired.items():
                self._transfers.begin_load(
                    mm_hash,
                    transfer_id,
                    request.request_id,
                    now + self._push_wait_timeout,
                )
                self._scheduler_pending_work = True
        return all_ready

    def _prepare_push_spec(
        self, request: Any, index: int, media_index: int | None = None
    ) -> None:
        params = getattr(request, "ec_transfer_params", None) or {}
        consumer_zmq = params.get("consumer_zmq")
        mm_hash = request.mm_features[index].identifier
        transfer_id = self._request_transfer_id(request, index, media_index)
        if transfer_id is None:
            # Still push: after the proxy has rewritten the item to embeds the
            # consumer has no media left to fall back on, so a nameless push
            # beats none. But the consumer knows this transfer by the id it
            # sent, not by the one invented here, so its cancel will never
            # reach the reservation this push is about to take.
            if consumer_zmq:
                self._warn_unresolved_transfer_id(request, index, "push prepare")
            transfer_id = f"{request.request_id}:{index}"
        if not consumer_zmq or transfer_id in self._prepared_push_transfer_ids:
            return
        output = self._encoder_output_spec(request, index)
        self._pushes_to_prepare[transfer_id] = ECMooncakePushSpec(
            mm_hash=mm_hash,
            nbytes=output.nbytes,
            shape=output.shape,
            dtype=output.dtype.removeprefix("torch."),
            consumer_zmq=str(consumer_zmq),
            transfer_id=transfer_id,
            request_id=request.request_id,
        )
        self._prepared_push_transfer_ids.add(transfer_id)

    def _encoder_output_spec(self, request: Any, index: int) -> TensorSpec:
        dtype = self._model_config.dtype
        assert isinstance(dtype, torch.dtype)
        hidden_dim = get_encoder_output_width(
            self._vllm_config, request.mm_features[index].modality
        )
        shape = (request.get_num_encoder_embeds(index), hidden_dim)
        return TensorSpec(shape, str(dtype), math.prod(shape) * dtype.itemsize)

    def update_state_after_alloc(self, request: Any, index: int) -> None:
        self._local_cache.add(request.mm_features[index].identifier)
        if self._is_producer and not bypasses_encoder(
            self._vllm_config, request.mm_features[index].modality
        ):
            self._prepare_push_spec(request, index)
            if (
                self._cross_encoder_cache
                and request.mm_features[index].modality == "image"
            ):
                self._store_candidates.append(
                    (
                        request.request_id,
                        request.mm_features[index].identifier,
                        self._encoder_output_spec(request, index),
                    )
                )

    def take_evictable_items(self) -> list[str]:
        now = time.monotonic()
        evictable = []
        for mm_hash in list(self._released):
            # Admitted requests can need the image again after KV preemption.
            # Outbound requests have no inbound push to protect their source,
            # so keep it until they finish. Check inbound waiters by push below.
            if any(
                request.status == RequestStatus.RUNNING
                or request.num_computed_tokens > 0
                or request.num_preemptions > 0
                or self._is_outbound_push(request)
                for request in self._request_users.get(mm_hash, {}).values()
            ):
                continue
            loaded = self._transfers.records_for_hash(
                mm_hash, (SchedulerTransferState.READY, SchedulerTransferState.RESIDENT)
            )
            if any(
                self._is_push_awaited(record.transfer_id, mm_hash)
                if (record.transfer_id, mm_hash) in self._push_users
                else record.needed_until > now
                for record in loaded
            ):
                continue
            if self._transfers.has_state(mm_hash, (SchedulerTransferState.READY,)):
                evictable.append(mm_hash)
            else:
                del self._released[mm_hash]
        return evictable

    def update_state_after_free(self, request: Any, index: int) -> None:
        if (
            not self._is_consumer
            or self._is_outbound_push(request)
            or not getattr(request, "ec_transfer_params", None)
        ):
            return
        feature = request.mm_features[index]
        if feature.modality == "prompt_embeds":
            return
        transfer_id = self._request_transfer_id(request, index)
        if transfer_id is None:
            if not self._is_omitted_from_ec_items(request, index):
                self._warn_unresolved_transfer_id(request, index, "encoder-cache free")
            return
        mm_hash = feature.identifier
        if not self._is_push_awaited(transfer_id, mm_hash):
            self._queue_cancel(
                transfer_id, mm_hash=mm_hash, request_id=request.request_id
            )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> ECConnectorMetadata:
        for mm_hash in scheduler_output.free_encoder_mm_hashes:
            self._local_cache.discard(mm_hash)
            self._transfers.release_ready(mm_hash, time.monotonic())
        for transfer_id in self._transfers.drain_orphaned():
            self._queue_cancel(transfer_id)
        meta = ECMooncakeConnectorMetadata(
            freed=scheduler_output.free_encoder_mm_hashes,
            collect_stats=self._collect_stats,
        )
        # Held while a live request needs the hash again.
        held: dict[str, None] = {}
        for mm_hash in self._dropped:
            if mm_hash in self._needed_by or mm_hash in self._local_cache:
                held[mm_hash] = None
            elif mm_hash not in meta.dropped:
                meta.dropped.append(mm_hash)
        self._dropped = list(held)
        preempted = scheduler_output.preempted_req_ids or set()
        meta.store_candidates = {
            identifier: output
            for request_id, identifier, output in self._store_candidates
            if request_id not in preempted
        }
        if self._store_loading is not None:
            meta.store_loads = self._store_loading.metadata()
        self._store_candidates.clear()
        for push_spec in self._pushes_to_prepare.values():
            meta.pushes.append(push_spec)
        self._pushes_to_prepare.clear()
        for record in self._transfers.take_loads_to_dispatch():
            assert record.spec is not None
            meta.loads.append(record.spec)
        self._poll_pending_cancels()
        self._drain_pending = True
        return meta

    def update_connector_output(self, connector_output: ECConnectorOutput) -> None:
        meta = connector_output.ec_connector_worker_meta
        if not isinstance(meta, ECMooncakeWorkerMetadata):
            return
        if self._store_loading is not None:
            self._local_cache.update(
                self._store_loading.complete(
                    {
                        **{
                            key: False
                            for key, hit in meta.store_read_results.items()
                            if not hit
                        },
                        **dict.fromkeys(meta.store_copy_done, True),
                    }
                )
            )
        for mm_hash in meta.reclaimed:
            self._transfers.reclaim(mm_hash, time.monotonic())
        for transfer_id in meta.loaded:
            self._transfers.complete_load(transfer_id)
        for transfer_id in meta.failed_loads:
            self._transfers.fail_load(transfer_id, time.monotonic())
        self._scheduler_pending_work = meta.pending_saves
        self._failed_saves.update(meta.failed_saves)

    def has_pending_push_work(self) -> bool:
        return self._scheduler_pending_work or (
            self._store_loading is not None and self._store_loading.has_pending()
        )

    def _unneeded_loads(self, request: Any) -> list[str]:
        """Its images no live request needs and the engine never allocated.

        A cancelled or timed-out load can still land. The worker drops only
        entries its receive buffer owns.
        """
        unneeded = []
        for index, _ in self._media_indices(request):
            mm_hash = request.mm_features[index].identifier
            users = self._needed_by.get(mm_hash)
            if users is None:
                continue
            users.discard(request.request_id)
            if users:
                continue
            if mm_hash not in self._local_cache:
                loads = self._transfers.records_for_hash(
                    mm_hash,
                    (SchedulerTransferState.READY, SchedulerTransferState.LOADING),
                )
                # Keep the empty entry so even a waiter aborted before its
                # first scheduling pass rechecks the shared load on finish.
                if any(self._is_push_awaited(r.transfer_id, mm_hash) for r in loads):
                    continue
                unneeded.append(mm_hash)
            del self._needed_by[mm_hash]
        return unneeded

    def request_finished(self, request: Any) -> tuple[bool, dict[str, Any] | None]:
        if self._store_loading is not None:
            self._store_loading.request_finished(request.request_id)
        if (
            self._is_consumer
            and not self._is_outbound_push(request)
            and getattr(request, "ec_transfer_params", None)
        ):
            for index, media_index in self._media_indices(request):
                transfer_id = self._request_transfer_id(request, index, media_index)
                if transfer_id is None:
                    if not self._is_omitted_from_ec_items(request, index):
                        self._warn_unresolved_transfer_id(
                            request, index, "request finish"
                        )
                    continue
                mm_hash = request.mm_features[index].identifier
                users = self._push_users.get((transfer_id, mm_hash), {})
                users.pop(request.request_id, None)
                if not users:
                    self._push_users.pop((transfer_id, mm_hash), None)
                if not self._is_push_awaited(transfer_id, mm_hash):
                    self._queue_cancel(
                        transfer_id, mm_hash=mm_hash, request_id=request.request_id
                    )
        if self._is_consumer:
            unneeded = self._unneeded_loads(request)
            now = time.monotonic()
            for mm_hash in unneeded:
                self._transfers.expire_loaded(mm_hash, now)
            self._dropped.extend(unneeded)
            for index, _ in self._media_indices(request):
                mm_hash = request.mm_features[index].identifier
                if (users := self._request_users.get(mm_hash)) is not None:
                    users.pop(request.request_id, None)
                    if not users:
                        del self._request_users[mm_hash]
                self._released[mm_hash] = None
        if not self._is_producer:
            return False, None

        items = collect_ec_item_metadata(request.mm_features, self._metadata_resolver)
        for index, media_index in self._media_indices(request):
            transfer_id = self._request_transfer_id(request, index, media_index)
            self._prepared_push_transfer_ids.discard(
                transfer_id or f"{request.request_id}:{index}"
            )
            if transfer_id is not None:
                mm_hash = request.mm_features[index].identifier
                items[mm_hash]["transfer_id"] = transfer_id

        if not items:
            return False, None
        return False, items

    def reset(self) -> None:
        """Invalidate local encoder-cache bookkeeping after a cache reset.

        `reset_encoder_cache` already clears EncoderCacheManager and the
        worker encoder cache. `_local_cache` is only a mirror of that
        cache; leaving it in place lets `ensure_cache_available` skip
        Load and hit an encoder cache miss. Consumed READY/RESIDENT
        records are expired so a later request cannot treat a consumed
        `transfer_id` as a cache hit. Unconsumed AVAILABLE
        reservations remain Load-able. This does not make in-flight
        reset concurrency-safe. Store loading requires the caller to pause
        dispatch and drain worker I/O before resetting scheduling state.
        """
        self._local_cache.clear()
        self._missing_unavailable = {}
        if self._store_loading is not None:
            self._store_loading.reset()
        self._released.clear()
        self._transfers.invalidate_local(time.monotonic())
        self._scheduler_pending_work = False
        self._pushes_to_prepare.clear()
        self._prepared_push_transfer_ids.clear()
        self._store_candidates.clear()
        self._failed_saves.clear()
        self._event_ready_shards.clear()

    def close(self) -> None:
        if self._store_lookup_client is not None:
            self._store_lookup_client.close()
            self._store_lookup_client = None
        self._control_executor.shutdown(wait=False, cancel_futures=True)
        # Closing the client wakes requests blocked on an unresponsive shard.
        self._control_client.close()
        self._control_executor.shutdown(wait=True)
        self._event_inbox.close()
