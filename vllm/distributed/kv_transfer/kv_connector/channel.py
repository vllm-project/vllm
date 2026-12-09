# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Channel that carries KV transfer reports from the worker halves of a KV
connector to its scheduler half, outside of step outputs.

Each worker's reports form one stream, numbered in the order they are sent,
and are applied in that order. A step-bound report belongs to one step: it is
applied with that step's output, and the worker's later reports wait for it.
Every other report is applied with the first step output processed after it
arrives. A step output's fence names, per worker, the last step-bound report
sent up to its step, so an output that never reaches the scheduler delays its
reports only until the next output.

Each worker binds a ROUTER socket that sends only to the engine core's
routing id, and the engine core connects a DEALER socket with that id to each
address the workers report. As with the worker response queue, a process only
decodes messages from connections it opened, and other peers that connect to a
worker receive nothing.
"""

import pickle
import queue
import threading
import time
from collections import defaultdict, deque
from typing import NamedTuple

import zmq

from vllm.config import VllmConfig
from vllm.utils.network_utils import (
    get_ip,
    get_open_zmq_ipc_path,
    get_tcp_uri,
    make_zmq_socket,
)
from vllm.v1.outputs import KVConnectorOutput

# How long to wait for the reports a step output names.
_FENCE_TIMEOUT_S = 300.0


class KVReport(NamedTuple):
    rank: int
    seq: int
    step_bound: bool
    report: KVConnectorOutput


class KVReportStreams:
    """The workers' report streams and the order in which reports apply."""

    def __init__(self) -> None:
        # Per worker rank: reports received and not yet taken, and the
        # sequence number of the last one taken.
        self._pending: defaultdict[int, deque[KVReport]] = defaultdict(deque)
        self._taken: defaultdict[int, int] = defaultdict(int)

    def add(self, report: KVReport) -> None:
        self._pending[report.rank].append(report)

    def missing(self, fence: dict[int, int]) -> bool:
        """Whether a report that `fence` names has not been added yet."""
        return any(
            self._taken[rank] + len(self._pending[rank]) < seq
            for rank, seq in fence.items()
        )

    def take(self, fence: dict[int, int] | None = None) -> list[KVConnectorOutput]:
        """Reports to apply with a step output whose fence (worker rank ->
        sequence number) is `fence`: every report up to the one it names,
        then each worker's reports up to its next step-bound one."""
        reports: list[KVConnectorOutput] = []
        for rank, seq in (fence or {}).items():
            pending = self._pending[rank]
            while self._taken[rank] < seq:
                reports.append(self._pop(rank, pending))
        for rank, pending in self._pending.items():
            while pending and not pending[0].step_bound:
                reports.append(self._pop(rank, pending))
        return reports

    def _pop(self, rank: int, pending: deque[KVReport]) -> KVConnectorOutput:
        report = pending.popleft()
        self._taken[rank] = report.seq
        return report.report


class KVConnectorChannelSender:
    """Worker end. Not thread-safe: used only by the thread that runs the model."""

    def __init__(self, vllm_config: VllmConfig, rank: int, engine_id: bytes):
        parallel_config = vllm_config.parallel_config
        local_only = (
            parallel_config.nnodes_within_dp == 1
            and parallel_config.distributed_executor_backend != "ray"
        )
        self._socket = make_zmq_socket(
            zmq.Context.instance(),
            get_open_zmq_ipc_path() if local_only else get_tcp_uri(get_ip(), 0),
            zmq.ROUTER,
            bind=True,
            linger=0,
        )
        # Fail instead of dropping reports while the engine core is not connected.
        self._socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
        # Peers send nothing but the engine core's first message.
        self._socket.setsockopt(zmq.RCVHWM, 1)
        self.address: str = self._socket.getsockopt(zmq.LAST_ENDPOINT).decode()
        self._engine_id = engine_id
        self._rank = rank
        self._seq = 0

    def send(
        self, report: KVConnectorOutput, step_bound: bool = False
    ) -> dict[int, int]:
        """Send a report; returns the fence that names it."""
        self._seq += 1
        message = KVReport(self._rank, self._seq, step_bound, report)
        payload = pickle.dumps(tuple(message), protocol=pickle.HIGHEST_PROTOCOL)
        deadline = time.monotonic() + _FENCE_TIMEOUT_S
        while True:
            try:
                self._socket.send_multipart([self._engine_id, payload], copy=False)
                return {self._rank: self._seq}
            except zmq.ZMQError as e:
                if e.errno != zmq.EHOSTUNREACH:
                    raise
            # The engine core announces its connection with an empty message;
            # anything that arrives is discarded unread.
            timeout_ms = max(0, int((deadline - time.monotonic()) * 1000))
            if not self._socket.poll(timeout_ms):
                raise RuntimeError(
                    f"The engine core did not connect to the KV connector "
                    f"channel within {_FENCE_TIMEOUT_S} s"
                )
            self._socket.recv_multipart()

    def close(self) -> None:
        self._socket.close()


class KVConnectorChannelReceiver:
    """Engine-core end. A background thread receives the reports; the engine
    core takes them on its own thread."""

    def __init__(self, worker_addresses: list[str], engine_id: bytes):
        self._ctx = zmq.Context()
        # Only the receiver thread uses the sockets once it starts.
        sockets = [
            make_zmq_socket(
                self._ctx,
                address,
                zmq.DEALER,
                bind=False,
                identity=engine_id,
                linger=0,
            )
            for address in worker_addresses
        ]
        for socket in sockets:
            # As the engine cores do on the frontend's input socket: a first
            # message tells the worker that it can send to this routing id.
            socket.send(b"")
        self._incoming = queue.SimpleQueue[KVReport]()
        self._streams = KVReportStreams()
        threading.Thread(
            target=self._run, args=(sockets,), daemon=True, name="KVConnectorChannel"
        ).start()

    def _run(self, sockets: list[zmq.Socket]) -> None:
        poller = zmq.Poller()
        for socket in sockets:
            poller.register(socket, zmq.POLLIN)
        try:
            while True:
                for socket, _ in poller.poll():
                    message = socket.recv(copy=False)
                    self._incoming.put(KVReport(*pickle.loads(message.buffer)))
        except zmq.ContextTerminated:
            for socket in sockets:
                socket.close()

    def close(self) -> None:
        """Stop the receiver thread and close its sockets."""
        self._ctx.term()

    def take(self, fence: dict[int, int] | None = None) -> list[KVConnectorOutput]:
        """Reports to apply with a step output whose fence is `fence`, waiting
        for the ones it names."""
        while True:
            try:
                self._streams.add(self._incoming.get_nowait())
            except queue.Empty:
                break
        while fence and self._streams.missing(fence):
            try:
                self._streams.add(self._incoming.get(timeout=_FENCE_TIMEOUT_S))
            except queue.Empty:
                raise RuntimeError(
                    f"No KV connector report named by a step output after "
                    f"{_FENCE_TIMEOUT_S} s"
                ) from None
        return self._streams.take(fence)
