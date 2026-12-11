# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Starting asynchronous Mooncake store loads early (`start_loads_early`).

An async load lands in blocks the scheduler handed out in the step that
carries it, outside stream order, so it waits for a step fence (step_fence.py).
By default that is the fence of its own step, recorded before the step's
forward, which completes once all earlier GPU work of the rank is done.

With overlapping batches the scheduler returns a request's blocks to the pool
only after the outputs of all steps that ran the request were processed
(`Scheduler.defer_block_free`). The blocks of a load were therefore last used
by a processed step, so all their earlier GPU work, including post-sample work
such as the drafter, was enqueued before the oldest step that was not yet
processed when the load's step was scheduled
(`SchedulerOutput.oldest_unprocessed_step_seq`). The fence of that step is
enough, and it is usually done already when the load's step runs. A load into
the tail block of a partial local prefix hit keeps the fence of its own step:
that block's copy-on-write copy is enqueued in the same step.

With pipeline parallelism a rank runs a step only once the earlier stages have
run it, several stage times after the scheduler built it. The scheduler then
also sends each step's loads to the workers of the engine on its host when it
builds the step, and each worker starts them as soon as it has recorded the
fence they wait for. A load starts once: whichever of this channel and the
step's own metadata reaches the worker first starts it.

Wire format (PUB/SUB over IPC on the scheduler's host): one pickled tuple
`(fence step sequence number, send time on the monotonic clock, ReqMeta list)`.
"""

import os
import pickle
import socket
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import zmq

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import step_fence
from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_socket

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
        ReqMeta,
    )

logger = init_logger(__name__)


def starts_loads_early(
    vllm_config: VllmConfig, kv_role: str, extra_config: dict[str, Any]
) -> bool:
    """Whether async loads wait only for the fence of the oldest step in
    flight when their step was scheduled (`start_loads_early`).

    Off without overlapping batches (every load's step is the oldest one) and
    for non-consumers (no deferred frees).
    """
    if not (
        extra_config.get("start_loads_early", False)
        and extra_config.get("load_async", True)
    ):
        return False
    reason = None
    if vllm_config.max_concurrent_batches <= 1:
        reason = "batches do not overlap"
    elif kv_role not in ("kv_consumer", "kv_both"):
        reason = f"kv_role {kv_role} does not defer block frees"
    if reason is not None:
        logger.info("start_loads_early has no effect: %s", reason)
        return False
    return True


def sends_loads_at_schedule(vllm_config: VllmConfig) -> bool:
    """Whether the scheduler also sends each step's loads to the workers when
    it builds the step (pipeline parallelism)."""
    return vllm_config.parallel_config.pipeline_parallel_size > 1


def get_zmq_path_load_start(vllm_config: VllmConfig) -> str:
    """IPC path of the early load-start channel of this engine."""
    assert vllm_config.kv_transfer_config is not None
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    rpc_port = extra_config.get("lookup_rpc_port", 0)
    dp_rank = vllm_config.parallel_config.data_parallel_index
    hostname = socket.gethostname()
    return (
        f"ipc://{envs.VLLM_RPC_BASE_PATH}/mooncake_load_start_{rpc_port}"
        f"_host_{hostname}_dp_rank{dp_rank}"
    )


class LoadStartPublisher:
    """Scheduler side: send the async loads of each step to the workers of the
    engine as the step is built.

    Workers on another host never receive them and start the loads from the
    step's metadata as usual. A dropped message has the same effect.
    """

    def __init__(self, vllm_config: VllmConfig):
        path = get_zmq_path_load_start(vllm_config)
        ipc_path = path.removeprefix("ipc://")
        if os.path.exists(ipc_path):
            os.unlink(ipc_path)
        self._socket = make_zmq_socket(
            zmq.Context.instance(),  # type: ignore[attr-defined]
            path,
            zmq.PUB,  # type: ignore[attr-defined]
            bind=True,
        )
        self._socket.setsockopt(zmq.LINGER, 0)  # type: ignore[attr-defined]

    def publish(self, fence_step_seq: int, requests: list["ReqMeta"]) -> None:
        payload = pickle.dumps(
            (fence_step_seq, time.monotonic(), requests),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        try:
            self._socket.send(payload, flags=zmq.NOBLOCK)  # type: ignore[attr-defined]
        except zmq.ZMQError:  # type: ignore[attr-defined]
            logger.debug("Dropped early start of %d store loads", len(requests))

    def close(self) -> None:
        self._socket.close(linger=0)


class EarlyLoadStarter:
    """Worker side: the fences of recent steps by step sequence number, the
    loads already started, and with `listen` a thread that starts the loads
    the scheduler sends as their steps are built.

    `start(req_meta, fence)` queues a load; it must be thread-safe.
    """

    # Steps whose fences are kept; far more than the steps in flight.
    _MAX_STEPS = 64
    # Loads remembered as started; far more than the loads in flight.
    _MAX_STARTED = 1 << 16

    def __init__(
        self,
        vllm_config: VllmConfig | None,
        start: Callable[["ReqMeta", torch.cuda.Event | None], None],
        *,
        listen: bool,
        record_lead: Callable[[float], None] | None = None,
    ):
        self._start = start
        self._record_lead = record_lead
        self._cond = threading.Condition()
        # step_seq -> fence, in recording (= step) order.
        self._fences: OrderedDict[int, torch.cuda.Event | None] = OrderedDict()
        self._latest_step_seq = 0
        self._started_lock = threading.Lock()
        self._started: OrderedDict[tuple[str, int], None] = OrderedDict()
        self._stop = threading.Event()
        self._socket: Any = None
        self._thread: threading.Thread | None = None
        if listen:
            assert vllm_config is not None
            self._socket = zmq.Context.instance().socket(zmq.SUB)  # type: ignore[attr-defined]
            self._socket.setsockopt(zmq.LINGER, 0)  # type: ignore[attr-defined]
            self._socket.setsockopt(zmq.SUBSCRIBE, b"")  # type: ignore[attr-defined]
            self._socket.connect(get_zmq_path_load_start(vllm_config))
            self._thread = threading.Thread(
                target=self._listen, name="MooncakeStoreLoadStart", daemon=True
            )
            self._thread.start()

    def record_step(self, step_seq: int | None) -> None:
        """Record the fence of the step starting now (before its forward)."""
        if step_seq is None:
            return
        fence = step_fence.current_event()
        with self._cond:
            self._fences[step_seq] = fence
            self._latest_step_seq = max(self._latest_step_seq, step_seq)
            while len(self._fences) > self._MAX_STEPS:
                self._fences.popitem(last=False)
            self._cond.notify_all()

    def _recorded_fence(self, fence_step_seq: int) -> tuple[bool, Any]:
        # A later step's fence also covers all GPU work before fence_step_seq.
        with self._cond:
            for step_seq, fence in self._fences.items():
                if step_seq >= fence_step_seq:
                    return True, fence
        return False, None

    def fence(self, fence_step_seq: int | None) -> torch.cuda.Event | None:
        """The fence for a load of the current step: that of step
        `fence_step_seq` (or a later one), else the current step's, which
        covers everything enqueued before it."""
        if fence_step_seq is not None:
            found, fence = self._recorded_fence(fence_step_seq)
            if found:
                return fence
        return step_fence.current_event()

    def claim(self, req_meta: "ReqMeta") -> bool:
        """Whether the caller starts this load; False if it already started."""
        if req_meta.load_seq is None:
            return True
        key = (req_meta.req_id, req_meta.load_seq)
        with self._started_lock:
            if key in self._started:
                del self._started[key]
                return False
            self._started[key] = None
            while len(self._started) > self._MAX_STARTED:
                self._started.popitem(last=False)
            return True

    def _wait_for_fence(self, fence_step_seq: int) -> tuple[bool, Any]:
        with self._cond:
            while self._latest_step_seq < fence_step_seq:
                if self._stop.is_set():
                    return False, None
                self._cond.wait(timeout=0.1)
        return self._recorded_fence(fence_step_seq)

    def _listen(self) -> None:
        poller = zmq.Poller()  # type: ignore[attr-defined]
        poller.register(self._socket, zmq.POLLIN)  # type: ignore[attr-defined]
        while not self._stop.is_set():
            try:
                if not poller.poll(timeout=100):
                    continue
                fence_step_seq, sent_at, requests = pickle.loads(self._socket.recv())
            except zmq.ZMQError:  # type: ignore[attr-defined]
                if self._stop.is_set():
                    return
                logger.exception("Mooncake store load-start channel failed")
                return
            found, fence = self._wait_for_fence(fence_step_seq)
            if not found:
                # Stopping; the step metadata starts these loads, if any.
                continue
            for req_meta in requests:
                if self.claim(req_meta):
                    self._start(req_meta, fence)
            if self._record_lead is not None:
                self._record_lead(sent_at)

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._socket is not None:
            self._socket.close(linger=0)
