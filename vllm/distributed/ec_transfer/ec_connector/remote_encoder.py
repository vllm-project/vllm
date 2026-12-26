# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Demand-driven remote encoder dispatcher for EC consumer instances."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import msgspec
import pybase64
import requests

from vllm.logger import init_logger
from vllm.v1.serial_utils import MsgpackEncoder

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.request import Request

logger = init_logger(__name__)

_GENERATE_PATH = "/inference/v1/generate"
_DEFAULT_TIMEOUT_S = 30.0
_DEFAULT_MAX_WORKERS = 8


@dataclass(slots=True, eq=False)
class _EncodeTask:
    gen: int
    mm_hash: str
    url: str
    feature: MultiModalFeatureSpec | None
    token_ids: list[int] | None
    deadline: float
    queued: bool = False
    cancelled: bool = False


class RemoteEncodeDispatcher:
    """Non-blocking scheduler-side client for on-demand remote encoding.

    Public methods run on the scheduler thread; tensor serialization and HTTP
    I/O run in daemon worker threads so scheduling and process exit never block
    on a hung encoder instance.
    """

    def __init__(
        self,
        encoder_urls: Sequence[str],
        *,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
        max_workers: int = _DEFAULT_MAX_WORKERS,
        max_queue_size: int | None = None,
    ) -> None:
        self._urls = tuple(encoder_urls)
        self._timeout_s = timeout_s
        self._max_workers = max_workers
        queue_size = max_workers * 4 if max_queue_size is None else max_queue_size
        if queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {queue_size}")
        self._max_queue_size = queue_size
        self._rr_idx = 0
        self._gen = 0
        self._closed = False
        self._cond = threading.Condition()
        self._pending: deque[_EncodeTask] = deque()
        self._active_workers = 0
        self._done_q: queue.SimpleQueue[
            tuple[int, _EncodeTask, dict[str, Any] | None]
        ] = queue.SimpleQueue()
        self._workers: list[threading.Thread] = []
        self._in_flight: dict[str, _EncodeTask] = {}
        self._waiters: dict[str, dict[str, Request]] = {}

    @classmethod
    def from_extra_config(
        cls, extra_config: Mapping[str, Any]
    ) -> RemoteEncodeDispatcher | None:
        raw_urls = extra_config.get("ec_encoder_urls")
        if not raw_urls:
            return None
        if not isinstance(raw_urls, (list, tuple)) or not all(
            isinstance(u, str)
            and u.strip().startswith(("http://", "https://"))
            and u.strip().rstrip("/").split("://", 1)[1]
            for u in raw_urls
        ):
            raise ValueError(
                "ec_encoder_urls must be a list of http(s):// encoder URLs"
            )
        urls = [u.strip().rstrip("/") for u in raw_urls]
        timeout_s = float(extra_config.get("ec_encoder_timeout_s", _DEFAULT_TIMEOUT_S))
        if not (0 < timeout_s < float("inf")):
            raise ValueError(
                f"ec_encoder_timeout_s must be positive and finite, got {timeout_s!r}"
            )
        max_workers = int(
            extra_config.get("ec_encoder_max_workers", _DEFAULT_MAX_WORKERS)
        )
        if max_workers < 1:
            raise ValueError(f"ec_encoder_max_workers must be >= 1, got {max_workers}")
        return cls(urls, timeout_s=timeout_s, max_workers=max_workers)

    def _cancel_task_locked(self, task: _EncodeTask) -> None:
        task.cancelled = True
        task.feature = task.token_ids = None
        if task.queued:
            task.queued = False
            self._pending.remove(task)

    def _invalidate_locked(self) -> None:
        self._gen += 1
        for task in self._in_flight.values():
            task.cancelled = True
            task.feature = task.token_ids = None
            task.queued = False
        self._pending.clear()

    def _worker_loop(self) -> None:
        # Each worker owns its Session and MsgpackEncoder (neither is
        # thread-safe) and closes its Session on exit.
        session = requests.Session()
        encoder = MsgpackEncoder(size_threshold=2**62)
        try:
            while True:
                with self._cond:
                    while not self._pending and not self._closed:
                        self._cond.wait()
                    if self._closed:
                        return
                    task = self._pending.popleft()
                    task.queued = False
                    feature, token_ids = task.feature, task.token_ids
                    task.feature = task.token_ids = None
                    assert feature is not None and token_ids is not None
                    self._active_workers += 1
                try:
                    if task.deadline <= time.monotonic():
                        logger.warning(
                            "EC consumer: remote encode timed out for mm_hash=%s",
                            task.mm_hash,
                        )
                        announcement = None
                    else:
                        try:
                            announcement = self._encode_one(
                                session, encoder, task, feature, token_ids
                            )
                        except Exception as exc:
                            logger.warning(
                                "EC consumer: remote encode failed for mm_hash=%s: %s",
                                task.mm_hash,
                                exc,
                            )
                            announcement = None
                    with self._cond:
                        publish = (
                            not self._closed
                            and not task.cancelled
                            and task.gen == self._gen
                        )
                    if publish:
                        if (
                            announcement is not None
                            and time.monotonic() >= task.deadline
                        ):
                            logger.warning(
                                "EC consumer: remote encode timed out for mm_hash=%s",
                                task.mm_hash,
                            )
                            announcement = None
                        self._done_q.put((task.gen, task, announcement))
                finally:
                    feature = token_ids = None
                    with self._cond:
                        self._active_workers -= 1
                        if not self._pending and self._active_workers == 0:
                            self._cond.notify_all()
        finally:
            session.close()

    def _encode_one(
        self,
        session: requests.Session,
        encoder: MsgpackEncoder,
        task: _EncodeTask,
        feature: MultiModalFeatureSpec,
        token_ids: list[int],
    ) -> dict[str, Any] | None:
        # Scheduler-side preprocessed multimodal tensors are on CPU, matching
        # mm_serde.encode_mm_kwargs_item inline encoding.
        bufs = encoder.encode(feature.data)
        assert len(bufs) == 1, "All tensors should be inline"
        encoded_data = pybase64.b64encode(bufs[0]).decode("ascii")

        pos = feature.mm_position
        placeholder: dict[str, Any] = {"offset": 0, "length": pos.length}
        if pos.is_embed is not None:
            placeholder["is_embed"] = pos.is_embed.tolist()
        body = {
            "token_ids": token_ids,
            "features": {
                "mm_hashes": {feature.modality: [feature.identifier]},
                "mm_placeholders": {feature.modality: [placeholder]},
                "kwargs_data": {feature.modality: [encoded_data]},
            },
            "sampling_params": {"max_tokens": 1},
        }
        payload_bytes = msgspec.json.encode(body)
        remaining = task.deadline - time.monotonic()
        with self._cond:
            stale = self._closed or task.cancelled or task.gen != self._gen
        if stale:
            return None
        if remaining <= 0:
            logger.warning(
                "EC consumer: remote encode timed out for mm_hash=%s",
                task.mm_hash,
            )
            return None
        resp = session.post(
            f"{task.url}{_GENERATE_PATH}",
            data=payload_bytes,
            headers={
                "Content-Type": "application/json",
                "X-Request-Id": f"ec-dispatch-{uuid.uuid4().hex}",
            },
            timeout=remaining,
        )
        resp.raise_for_status()
        payload = msgspec.json.decode(resp.content)
        ec_params = (
            payload.get("ec_transfer_params") if isinstance(payload, dict) else None
        )
        item = (
            ec_params.get(feature.identifier) if isinstance(ec_params, dict) else None
        )
        if not isinstance(item, dict) or item.get("unavailable"):
            return None
        return item

    def dispatch(self, request: Request, feature: MultiModalFeatureSpec) -> bool:
        """Ensure a remote encode is in flight for `feature` and register waiter."""
        if self._closed or feature.data is None:
            return False
        mm_hash = feature.identifier
        if mm_hash in self._in_flight:
            self._waiters.setdefault(mm_hash, {})[request.request_id] = request
            return True

        pos = feature.mm_position
        all_token_ids: Sequence[int] = getattr(request, "all_token_ids", ())
        token_ids: list[int] = list(all_token_ids[pos.offset : pos.offset + pos.length])
        if len(token_ids) != pos.length:
            return False

        url = self._urls[self._rr_idx % len(self._urls)]
        with self._cond:
            if self._closed:
                return False
            if len(self._pending) >= self._max_queue_size:
                logger.warning(
                    "EC consumer: remote encode queue saturated; falling back locally "
                    "for mm_hash=%s",
                    mm_hash,
                )
                return False
            task = _EncodeTask(
                gen=self._gen,
                mm_hash=mm_hash,
                url=url,
                feature=feature,
                token_ids=token_ids,
                deadline=time.monotonic() + self._timeout_s,
                queued=True,
            )
            self._pending.append(task)
            self._cond.notify()

        self._rr_idx += 1
        self._in_flight[mm_hash] = task
        self._waiters.setdefault(mm_hash, {})[request.request_id] = request
        if len(self._workers) < self._max_workers:
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"ec-remote-encode-{len(self._workers)}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)
        logger.debug(
            "EC consumer: dispatched remote encode mm_hash=%s to %s", mm_hash, url
        )
        return True

    def poll(self) -> list[tuple[str, list[Request], dict[str, Any] | None]]:
        """Drain completed or expired remote encodes without blocking."""
        results: list[tuple[str, list[Request], dict[str, Any] | None]] = []
        while True:
            try:
                gen, task, announcement = self._done_q.get_nowait()
            except queue.Empty:
                break
            if gen != self._gen or self._in_flight.get(task.mm_hash) is not task:
                continue
            del self._in_flight[task.mm_hash]
            waiters = self._waiters.pop(task.mm_hash, {})
            if waiters:
                results.append((task.mm_hash, list(waiters.values()), announcement))
        now = time.monotonic()
        expired = [
            (mm_hash, task)
            for mm_hash, task in self._in_flight.items()
            if now >= task.deadline
        ]
        if expired:
            with self._cond:
                for _, task in expired:
                    self._cancel_task_locked(task)
            for mm_hash, _ in expired:
                del self._in_flight[mm_hash]
                waiters = self._waiters.pop(mm_hash, {})
                if waiters:
                    logger.warning(
                        "EC consumer: remote encode timed out for mm_hash=%s", mm_hash
                    )
                    results.append((mm_hash, list(waiters.values()), None))
        return results

    def cancel_request(self, request_id: str) -> None:
        """Stop waiting for any in-flight remote encodes owned by `request_id`."""
        cancelled_tasks: list[_EncodeTask] = []
        for mm_hash, waiters in list(self._waiters.items()):
            if waiters.pop(request_id, None) is not None and not waiters:
                del self._waiters[mm_hash]
                task = self._in_flight.pop(mm_hash, None)
                if task is not None:
                    cancelled_tasks.append(task)
        if cancelled_tasks:
            with self._cond:
                for task in cancelled_tasks:
                    self._cancel_task_locked(task)

    def reset(self) -> None:
        """Invalidate pre-reset encodes so stale embeddings are never used."""
        with self._cond:
            self._invalidate_locked()
        self._in_flight.clear()
        self._waiters.clear()

    def close(self) -> None:
        """Signal idle workers to exit without blocking on a hung encoder."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._invalidate_locked()
            self._cond.notify_all()
        self._in_flight.clear()
        self._waiters.clear()
