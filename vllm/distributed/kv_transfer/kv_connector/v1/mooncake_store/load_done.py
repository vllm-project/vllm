# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Early completion reports for asynchronous Mooncake store loads.

A worker rank reports a finished load in the output of the next step it
executes, and the scheduler sees the request as loaded only once every rank
has done so. With pipeline parallelism a rank runs a step only after the
earlier stages, and the step output reaches the scheduler only after the last
stage, so the report trails the finished transfer by several stage times.

With the `report_loads_early` key of `kv_connector_extra_config`, each rank
also sends a message on this channel as soon as its load succeeds, and the
scheduler counts a load as finished once every rank of the engine has
reported it. The usual report still follows; the scheduler skips it for loads
it already finished. Failed loads send nothing and keep the usual path.
The `start_loads_early` key (see load_start.py) implies it.

Wire format (PUSH/PULL over IPC on the scheduler's host):

    [req_id: utf-8 bytes] [struct "<iq": worker rank, load sequence number]
"""

import os
import socket
import struct
import threading
from typing import Any

import zmq

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_socket

logger = init_logger(__name__)

_PAYLOAD = struct.Struct("<iq")


def reports_loads_early(extra_config: dict[str, Any]) -> bool:
    """Whether finished async loads are reported early: `report_loads_early`,
    or `start_loads_early`, which implies it."""
    return bool(
        extra_config.get("load_async", True)
        and (
            extra_config.get("report_loads_early", False)
            or extra_config.get("start_loads_early", False)
        )
    )


def get_zmq_path_load_done(vllm_config: VllmConfig) -> str:
    """IPC path of the early load-completion channel of this engine."""
    assert vllm_config.kv_transfer_config is not None
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    rpc_port = extra_config.get("lookup_rpc_port", 0)
    dp_rank = vllm_config.parallel_config.data_parallel_index
    hostname = socket.gethostname()
    return (
        f"ipc://{envs.VLLM_RPC_BASE_PATH}/mooncake_load_done_{rpc_port}"
        f"_host_{hostname}_dp_rank{dp_rank}"
    )


class LoadDoneNotifier:
    """Worker side: report each load that succeeded on this rank.

    Shared by the receive threads of one worker. A rank whose scheduler runs
    on another host never reaches it; the scheduler then keeps waiting for the
    usual report.
    """

    def __init__(self, vllm_config: VllmConfig):
        self._rank = vllm_config.parallel_config.rank
        self._socket = zmq.Context.instance().socket(zmq.PUSH)  # type: ignore[attr-defined]
        self._socket.setsockopt(zmq.LINGER, 0)  # type: ignore[attr-defined]
        # The default send high-water mark bounds the reports queued for a
        # scheduler that is not reachable; later ones are dropped.
        self._socket.connect(get_zmq_path_load_done(vllm_config))
        self._lock = threading.Lock()

    def notify(self, req_id: str, load_seq: int) -> None:
        frames = [req_id.encode(), _PAYLOAD.pack(self._rank, load_seq)]
        try:
            with self._lock:
                self._socket.send_multipart(frames, flags=zmq.NOBLOCK)  # type: ignore[attr-defined]
        except zmq.ZMQError:  # type: ignore[attr-defined]
            # The scheduler falls back to the step-output report.
            logger.debug("Dropped early load report for request %s", req_id)

    def close(self) -> None:
        with self._lock:
            self._socket.close(linger=0)


class LoadDoneListener:
    """Scheduler side: collect early reports and finish a load once every
    worker rank has reported it.

    Each load gets a sequence number when its metadata is built, and only
    reports carrying it count: a request id is reused when a preempted request
    loads again, and a late report of its earlier load must not finish the
    new one.
    """

    def __init__(self, vllm_config: VllmConfig, num_workers: int):
        self._num_workers = num_workers
        path = get_zmq_path_load_done(vllm_config)
        ipc_path = path.removeprefix("ipc://")
        if os.path.exists(ipc_path):
            os.unlink(ipc_path)
        self._socket = make_zmq_socket(
            zmq.Context.instance(),  # type: ignore[attr-defined]
            path,
            zmq.PULL,  # type: ignore[attr-defined]
            bind=True,
        )
        self._next_seq = 0
        # req_id -> (sequence number of its load in flight, ranks done)
        self._pending: dict[str, tuple[int, set[int]]] = {}

    def expect(self, req_id: str) -> int:
        """Track a load issued now; returns its sequence number."""
        load_seq = self._next_seq
        self._next_seq += 1
        self._pending[req_id] = (load_seq, set())
        return load_seq

    def forget(self, req_id: str) -> None:
        """Stop tracking the request's load once a step output reported it."""
        self._pending.pop(req_id, None)

    def poll(self) -> set[str]:
        """Requests whose load every rank has finished since the last poll."""
        done: set[str] = set()
        while True:
            try:
                frames = self._socket.recv_multipart(flags=zmq.NOBLOCK)  # type: ignore[attr-defined]
            except zmq.Again:  # type: ignore[attr-defined]
                return done
            req_id = frames[0].decode()
            rank, load_seq = _PAYLOAD.unpack(frames[1])
            entry = self._pending.get(req_id)
            if entry is None or entry[0] != load_seq:
                continue
            ranks = entry[1]
            ranks.add(rank)
            if len(ranks) == self._num_workers:
                del self._pending[req_id]
                done.add(req_id)
