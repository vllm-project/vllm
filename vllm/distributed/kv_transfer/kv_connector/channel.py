# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Channel that carries KV transfer reports from the worker halves of a KV
connector to its scheduler half, outside of step outputs.

Each worker's reports form one stream, numbered in the order they are sent,
and are applied in that order. A connector that does not poll sends
step-bound reports: each belongs to the output of the step that found its
results and is applied with it, and the worker's later reports wait for it.
Every other report is applied with the first step output processed after it
arrives. A step output's fence names, per worker, the last report sent up to
its step, and the engine core waits for the reports it names, so each is
applied with that output at the latest; an output that never reaches the
scheduler delays them only until the next output.

Each worker binds a ROUTER socket that sends only to the engine core's
routing id, and the engine core connects a DEALER socket with that id to each
address the workers report. As with the worker response queue, a process only
decodes messages from connections it opened, and other peers that connect to a
worker receive nothing.
"""

import os
import pickle
import queue
import threading
import time
from collections import defaultdict, deque
from typing import TYPE_CHECKING, NamedTuple

import zmq

import vllm.envs as envs
from vllm.utils.network_utils import close_sockets, get_ip, make_zmq_socket
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.utils import get_engine_client_zmq_addr

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.executor.abstract import Executor


class KVReport(NamedTuple):
    rank: int
    seq: int
    step_bound: bool
    report: KVConnectorOutput


class KVReportStreams:
    """The workers' report streams and the order in which reports apply."""

    def __init__(self) -> None:
        # Per worker rank: reports added and not yet taken, and the sequence
        # number of the last one added.
        self._pending: defaultdict[int, deque[KVReport]] = defaultdict(deque)
        self._added: defaultdict[int, int] = defaultdict(int)

    def add(self, report: KVReport) -> None:
        self._pending[report.rank].append(report)
        self._added[report.rank] = report.seq

    def missing(self, fence: dict[int, int]) -> bool:
        """Whether a report that `fence` names has not been added yet."""
        return any(self._added[rank] < seq for rank, seq in fence.items())

    def take(self, fence: dict[int, int] | None = None) -> list[KVConnectorOutput]:
        """Reports to apply with a step output whose fence (worker rank ->
        sequence number) is `fence`: every report up to the one it names,
        then each worker's reports up to its next step-bound one."""
        fence = fence or {}
        reports: list[KVConnectorOutput] = []
        for rank, pending in self._pending.items():
            last = fence.get(rank, 0)
            while pending and (pending[0].seq <= last or not pending[0].step_bound):
                reports.append(pending.popleft().report)
        return reports


class KVConnectorChannelSender:
    """Worker end. Not thread-safe: used only by the thread that runs the model."""

    def __init__(self, rank: int, engine_id: bytes, local_only: bool):
        self._socket = make_zmq_socket(
            zmq.Context.instance(),
            get_engine_client_zmq_addr(local_only, get_ip()),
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
        self._timeout_s = envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        # The fence that names the last report sent.
        self.fence: dict[int, int] | None = None

    def send(self, report: KVConnectorOutput, step_bound: bool = False) -> None:
        self._seq += 1
        message = KVReport(self._rank, self._seq, step_bound, report)
        payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
        deadline = time.monotonic() + self._timeout_s
        while True:
            try:
                self._socket.send_multipart([self._engine_id, payload], copy=False)
                break
            except zmq.ZMQError as e:
                if e.errno != zmq.EHOSTUNREACH:
                    raise
            # The engine core announces its connection with an empty message;
            # anything that arrives is discarded unread.
            timeout_ms = max(0, int((deadline - time.monotonic()) * 1000))
            if not self._socket.poll(timeout_ms):
                raise TimeoutError(
                    "The engine core did not connect to the KV connector channel "
                    f"within {self._timeout_s} s (VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)"
                )
            self._socket.recv_multipart()
        self.fence = {self._rank: self._seq}

    def close(self) -> None:
        self._socket.close()


class KVConnectorChannelReceiver:
    """Engine-core end. A background thread receives the reports; the engine
    core adds them to step outputs on its own thread."""

    @classmethod
    def connect(cls, executor: "Executor") -> "KVConnectorChannelReceiver | None":
        """Have the workers open their ends and connect to them; None if no
        worker opens one."""
        engine_id = os.urandom(16)
        # IPC only if every worker runs on this node, which Ray does not ensure.
        local_only = (
            not executor.uses_ray and executor.parallel_config.nnodes_within_dp == 1
        )
        addresses = executor.collective_rpc(
            "init_kv_connector_channel", args=(engine_id, local_only)
        )
        if not (worker_addresses := [a for a in addresses if a is not None]):
            return None
        assert executor.kv_output_aggregator is not None
        return cls(worker_addresses, engine_id, executor.kv_output_aggregator)

    def __init__(
        self,
        worker_addresses: list[str],
        engine_id: bytes,
        aggregator: "KVOutputAggregator",
    ):
        self._aggregator = aggregator
        self._timeout_s = envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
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
        self._incoming = queue.SimpleQueue[KVReport | Exception]()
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
                    self._incoming.put(pickle.loads(socket.recv()))
        except zmq.ContextTerminated:
            pass
        except Exception as e:
            # Raised on the engine core's thread when it next takes reports.
            self._incoming.put(e)
        finally:
            close_sockets(sockets)

    def close(self) -> None:
        """Stop the receiver thread and close its sockets."""
        self._ctx.term()

    def add_reports(self, model_output: ModelRunnerOutput) -> ModelRunnerOutput:
        """Add the reports to apply with a step's output, counted across
        workers, waiting for those its fence names."""
        kv_output = model_output.kv_connector_output
        reports = self.take(kv_output.kv_report_fence if kv_output else None)
        if not reports:
            return model_output
        results = self._aggregator.combine(reports)
        if kv_output is None:
            return ModelRunnerOutput.with_kv_conn_output(model_output, results)
        kv_output.merge_transfer_results(results)
        return model_output

    def take(self, fence: dict[int, int] | None = None) -> list[KVConnectorOutput]:
        """Reports to apply with a step output whose fence is `fence`, waiting
        for the ones it names."""
        while not self._incoming.empty():
            self._add(self._incoming.get_nowait())
        while fence and self._streams.missing(fence):
            try:
                item = self._incoming.get(timeout=self._timeout_s)
            except queue.Empty:
                raise TimeoutError(
                    "Workers' KV transfer results sent up to this step did not "
                    f"arrive within {self._timeout_s} s "
                    "(VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)"
                ) from None
            self._add(item)
        return self._streams.take(fence)

    def _add(self, item: KVReport | Exception) -> None:
        if isinstance(item, Exception):
            # The receiver thread has stopped: every later take fails as well.
            self._incoming.put(item)
            raise RuntimeError(
                "The KV connector channel stopped receiving reports"
            ) from item
        self._streams.add(item)
