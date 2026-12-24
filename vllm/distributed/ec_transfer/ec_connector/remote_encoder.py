# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Demand-driven remote encoder dispatcher for EC consumer instances."""

from __future__ import annotations

import queue
import threading
import uuid
from collections.abc import Mapping, Sequence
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
    ) -> None:
        self._urls = tuple(encoder_urls)
        self._timeout_s = timeout_s
        self._max_workers = max_workers
        self._rr_idx = 0
        self._gen = 0
        self._closed = False
        self._req_q: queue.Queue[
            tuple[int, str, MultiModalFeatureSpec, list[int]] | None
        ] = queue.Queue()
        self._done_q: queue.SimpleQueue[tuple[int, str, dict[str, Any] | None]] = (
            queue.SimpleQueue()
        )
        self._workers: list[threading.Thread] = []
        self._in_flight: set[str] = set()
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

    def _worker_loop(self) -> None:
        # Each worker owns its Session and MsgpackEncoder (neither is
        # thread-safe) and closes its Session on exit.
        session = requests.Session()
        encoder = MsgpackEncoder(size_threshold=2**62)
        try:
            while True:
                task = self._req_q.get()
                try:
                    if task is None:
                        return
                    gen, url, feature, token_ids = task
                    if gen != self._gen:
                        continue
                    mm_hash = feature.identifier
                    try:
                        announcement = self._encode_one(
                            session, encoder, url, feature, token_ids
                        )
                    except Exception as exc:
                        logger.warning(
                            "EC consumer: remote encode failed for mm_hash=%s: %s",
                            mm_hash,
                            exc,
                        )
                        announcement = None
                    self._done_q.put((gen, mm_hash, announcement))
                finally:
                    self._req_q.task_done()
        finally:
            session.close()

    def _encode_one(
        self,
        session: requests.Session,
        encoder: MsgpackEncoder,
        url: str,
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
        resp = session.post(
            f"{url}{_GENERATE_PATH}",
            data=msgspec.json.encode(body),
            headers={
                "Content-Type": "application/json",
                "X-Request-Id": f"ec-dispatch-{uuid.uuid4().hex}",
            },
            timeout=self._timeout_s,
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
        pos = feature.mm_position
        all_token_ids: Sequence[int] = getattr(request, "all_token_ids", ())
        token_ids: list[int] = list(all_token_ids[pos.offset : pos.offset + pos.length])
        if len(token_ids) != pos.length:
            return False

        mm_hash = feature.identifier
        self._waiters.setdefault(mm_hash, {})[request.request_id] = request
        if mm_hash in self._in_flight:
            return True

        if len(self._workers) < self._max_workers:
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"ec-remote-encode-{len(self._workers)}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)

        url = self._urls[self._rr_idx % len(self._urls)]
        self._rr_idx += 1
        self._in_flight.add(mm_hash)
        self._req_q.put((self._gen, url, feature, token_ids))
        logger.debug(
            "EC consumer: dispatched remote encode mm_hash=%s to %s", mm_hash, url
        )
        return True

    def poll(self) -> list[tuple[str, list[Request], dict[str, Any] | None]]:
        """Drain completed remote encodes without blocking."""
        results: list[tuple[str, list[Request], dict[str, Any] | None]] = []
        while True:
            try:
                gen, mm_hash, announcement = self._done_q.get_nowait()
            except queue.Empty:
                break
            if gen != self._gen:
                continue
            self._in_flight.discard(mm_hash)
            waiters = self._waiters.pop(mm_hash, {})
            if waiters:
                results.append((mm_hash, list(waiters.values()), announcement))
        return results

    def cancel_request(self, request_id: str) -> None:
        """Stop waiting for any in-flight remote encodes owned by `request_id`."""
        for mm_hash, waiters in list(self._waiters.items()):
            if waiters.pop(request_id, None) is not None and not waiters:
                del self._waiters[mm_hash]

    def reset(self) -> None:
        """Invalidate pre-reset encodes so stale embeddings are never used."""
        self._gen += 1
        self._in_flight.clear()
        self._waiters.clear()

    def close(self) -> None:
        """Signal idle workers to exit without blocking on a hung encoder."""
        if self._closed:
            return
        self._closed = True
        self.reset()
        for _ in self._workers:
            self._req_q.put(None)
