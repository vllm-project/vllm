# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The engine core admits the members of one ADD_BATCH message like ADDs."""

import queue
import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any

import zmq

from vllm.pooling_params import PoolingParams
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.serial_utils import MsgpackEncoder

ADD = EngineCoreRequestType.ADD
ADD_BATCH = EngineCoreRequestType.ADD_BATCH


def make_request(index: int) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=f"request-{index}",
        external_req_id=f"external-{index}",
        prompt_token_ids=[1, 2, 3, index],
        mm_features=None,
        sampling_params=None,
        pooling_params=PoolingParams(),
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def test_batch_members_are_admitted_in_order_through_the_add_rejection_check():
    engine = object.__new__(EngineCoreProc)
    engine.shutdown_state = EngineShutdownState.RUNNING
    engine.reject_new_requests = False
    # request-1 continues an open streaming session, which is not new work.
    engine.scheduler = SimpleNamespace(has_request=lambda rid: rid == "request-1")
    added: list[tuple[str, int]] = []
    rejected: list[str] = []
    engine.add_request = lambda req, wave=0: added.append((req.request_id, wave))  # type: ignore[method-assign]
    engine._send_finish_outputs_to_client = (  # type: ignore[method-assign]
        lambda ids, *args: rejected.extend(ids)
    )
    # Preprocessed requests, with the fields the rejection check reads.
    batch = [
        (
            SimpleNamespace(
                request_id=f"request-{i}",
                client_index=0,
                abort_immediately=False,
                kv_transfer_params=None,
            ),
            i,
        )
        for i in range(3)
    ]

    engine._handle_client_request(ADD_BATCH, batch)
    assert added == [("request-0", 0), ("request-1", 1), ("request-2", 2)]

    added.clear()
    engine.reject_new_requests = True  # paused
    engine._handle_client_request(ADD_BATCH, batch)
    assert added == [("request-1", 1)]
    assert rejected == ["request-0", "request-2"]


def run_input_thread(messages: list[tuple[EngineCoreRequestType, Any]]):
    """Send messages to the engine's input thread; return what it queued for
    the busy loop (after the last message) and the requests it rejected."""
    identity = (0).to_bytes(2, "little")
    engine = object.__new__(EngineCoreProc)
    engine.vllm_config = SimpleNamespace(  # type: ignore[assignment]
        model_config=SimpleNamespace(enable_prompt_embeds=False),
        parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
    )
    engine.tensor_ipc_receiver = None
    engine.input_queue = queue.Queue()
    engine._deferred_inputs = deque()
    engine._make_ready_response = lambda: None  # type: ignore[method-assign,assignment,return-value]
    rejected: list[str] = []

    def preprocess_add_request(request: EngineCoreRequest) -> Any:
        if request.request_id.startswith("bad"):
            raise RuntimeError("bad request")
        return (request.request_id, 0)

    engine.preprocess_add_request = preprocess_add_request  # type: ignore[method-assign,assignment]
    engine._handle_request_preproc_error = (  # type: ignore[method-assign]
        lambda request: rejected.append(request.request_id)
    )

    ctx = zmq.Context()
    router = ctx.socket(zmq.ROUTER)
    try:
        router.bind("tcp://127.0.0.1:0")
        address = router.getsockopt_string(zmq.LAST_ENDPOINT)
        threading.Thread(
            target=engine.process_input_sockets,
            args=([address], None, identity, threading.Event()),
            daemon=True,
        ).start()
        assert router.poll(timeout=5000) == zmq.POLLIN
        assert router.recv_multipart()[0] == identity
        encoder = MsgpackEncoder()
        for request_type, payload in messages:
            router.send_multipart(
                (identity, request_type.value, *encoder.encode(payload))
            )
        queued = [engine.input_queue.get(timeout=5)]
        while queued[-1][0] != messages[-1][0]:
            queued.append(engine.input_queue.get(timeout=5))
    finally:
        router.close(linger=0)
        ctx.term()
    return queued, rejected


def packed(request_id: str) -> EngineCoreRequest:
    request = make_request(0)
    request.request_id = request_id
    return _with_packed_prompt(request)


def test_input_thread_reports_a_failed_member_and_queues_the_others():
    queued, rejected = run_input_thread(
        [(ADD_BATCH, [packed("request-0"), packed("bad-1"), packed("request-2")])]
    )

    assert queued == [(ADD_BATCH, [("request-0", 0), ("request-2", 0)])]
    assert rejected == ["bad-1"]


def test_input_thread_queues_nothing_when_every_member_fails():
    queued, rejected = run_input_thread(
        [(ADD_BATCH, [packed("bad-0"), packed("bad-1")]), (ADD, packed("request-2"))]
    )

    assert queued == [(ADD, ("request-2", 0))]
    assert rejected == ["bad-0", "bad-1"]
