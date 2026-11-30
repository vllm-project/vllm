# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side export of minGRU features to the activation monitor scorer."""

import threading
import uuid
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import zmq

from vllm.activation_monitors.frames import (
    Finish,
    Frame,
    Gap,
    Rows,
    Start,
    Trim,
    encode,
)
from vllm.config.activation_monitor import (
    ActivationMonitorConfig,
    probe_digest,
    resolve_probe_file,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.outputs import ActivationFeatures
    from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass(slots=True)
class _RequestState:
    # Positions below this were sent; rows the engine recomputes after a
    # preemption fall below it and are dropped.
    sent_until: int = 0
    gapped: bool = False


class ActivationSidecarConnector:
    """Sends the features of accepted positions, in order and once each.

    The scheduler reports request arrivals and finishes, and hands over each
    step's features. Positions below `request.num_tokens - 1` hold accepted
    input tokens; later rows (rejected drafts) are recomputed and sent with a
    later step. A background thread owns the socket, so the scheduler never
    waits on the scorer: when the queue is full, a running request gets a gap
    and a new one is not monitored.
    """

    def __init__(
        self,
        config: ActivationMonitorConfig,
        max_queued_bytes: int = 256 << 20,
    ) -> None:
        spec = config.spec
        assert config.sidecar is not None and spec.feature_size is not None
        self._probe = config.name
        weights = resolve_probe_file(config, spec.weights).read_bytes()
        self._digest = probe_digest(spec, weights)
        self._width = spec.feature_size
        self._dtype = spec.compute_dtype
        self._engine_id = uuid.uuid4().hex
        self._requests: dict[str, _RequestState] = {}
        self._sender = _FrameSender(config.sidecar, max_queued_bytes)

    def add_request(self, request: "Request") -> None:
        if request.sampling_params is None:
            return
        start = Start(
            request_id=request.request_id,
            rid=request.external_req_id or request.request_id,
            engine_id=self._engine_id,
            probe_digest=self._digest,
            prompt_len=request.num_prompt_tokens,
        )
        if not self._sender.send(start):
            # The scorer never hears of this request, so its scores read 404.
            logger.warning_once(
                "Activation monitor scorer queue is full; new requests are "
                "not monitored until it drains"
            )
            return
        # The scorer has no state at a prefix-cache hit until checkpoints exist.
        request.prefix_cache_hit_limit = 0
        self._requests[request.request_id] = _RequestState()

    def take_output(
        self, request: "Request", features: "ActivationFeatures", req_index: int
    ) -> None:
        state = self._requests.get(request.request_id)
        if state is None or state.gapped:
            return
        token_start, rows = features.slice_request(req_index)
        if token_start > state.sent_until:
            self._gap(request.request_id, state)
            return
        start = state.sent_until
        end = min(request.num_tokens - 1, token_start + len(rows))
        if start >= end:
            return
        frame = Rows(
            request_id=request.request_id,
            probe=self._probe,
            token_start=start,
            n=end - start,
            width=self._width,
            dtype=self._dtype,
        )
        if self._sender.send(frame, rows[start - token_start : end - token_start]):
            state.sent_until = end
        else:
            self._gap(request.request_id, state)

    def request_finished(self, request: "Request") -> None:
        state = self._requests.pop(request.request_id, None)
        if state is None:
            return
        reason = request.get_finished_reason()
        status = str(reason) if reason is not None else "abort"
        output_len = request.num_output_tokens
        if request.stopped_output_len is not None:
            # The frontend aborted the request at a stop string and dropped
            # the tokens generated after it.
            status = "stop"
            output_len = min(output_len, request.stopped_output_len)
        self._sender.send(
            Finish(
                request_id=request.request_id,
                status=status,
                num_positions=state.sent_until,
                output_len=output_len,
            ),
            required=True,
        )

    def request_trimmed(self, request_id: str, output_len: int) -> None:
        """Report the output length of a request the engine had finished
        before the frontend stopped it at an earlier stop string."""
        self._sender.send(
            Trim(request_id=request_id, output_len=output_len), required=True
        )

    def shutdown(self) -> None:
        self._sender.close()

    def _gap(self, request_id: str, state: _RequestState) -> None:
        logger.warning_once(
            "Activation monitor scorer queue is full or rows are missing; "
            "requests are being marked partial"
        )
        state.gapped = True
        self._sender.send(
            Gap(request_id=request_id, start=state.sent_until), required=True
        )


class _FrameSender:
    """Pushes frames to the scorer from a daemon thread that owns the socket.

    Every queued byte counts toward `max_queued_bytes`. `Start` and `Rows`
    frames are refused once it is reached. `Gap` and `Finish` frames are
    `required`, so the scorer learns the fate of every request it was told
    about; refusing `Start` frames bounds how many of those there can be.
    """

    def __init__(self, address: str, max_queued_bytes: int) -> None:
        self._address = address
        self._max_queued_bytes = max_queued_bytes
        self._queued_bytes = 0
        self._queue: deque[tuple[bytes, np.ndarray | None, int]] = deque()
        self._cond = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="ActivationMonitorSender", daemon=True
        )
        self._thread.start()

    def send(
        self,
        frame: Frame,
        payload: np.ndarray | None = None,
        *,
        required: bool = False,
    ) -> bool:
        header = encode(frame)
        size = len(header) + (0 if payload is None else payload.nbytes)
        with self._cond:
            if not required and self._queued_bytes + size > self._max_queued_bytes:
                return False
            self._queued_bytes += size
            self._queue.append((header, payload, size))
            self._cond.notify()
        return True

    def _run(self) -> None:
        context = zmq.Context()
        socket = context.socket(zmq.PUSH)
        socket.setsockopt(zmq.LINGER, 0)
        # Queue only on a live connection, so frames wait here, where the
        # byte budget applies, while the scorer is down.
        socket.setsockopt(zmq.IMMEDIATE, 1)
        socket.connect(self._address)
        try:
            while True:
                with self._cond:
                    while not self._queue and not self._closed:
                        self._cond.wait()
                    if self._closed:
                        return
                    header, payload, size = self._queue[0]
                # Poll so that close() is noticed while the scorer is down.
                if not socket.poll(100, zmq.POLLOUT):
                    continue
                socket.send_multipart(
                    [header, b"" if payload is None else payload], copy=False
                )
                with self._cond:
                    self._queue.popleft()
                    self._queued_bytes -= size
        finally:
            socket.close()
            context.term()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify()
        self._thread.join(timeout=5)
