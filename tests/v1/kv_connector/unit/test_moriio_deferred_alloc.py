# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoRIIO WRITE mode: decode allocates on the prefill signal (`alloc_signal`)."""

import importlib.util
import socket
import time
import uuid

import pytest
import zmq

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.platforms import current_platform
from vllm.v1.request import RequestStatus

from .utils import create_request, create_scheduler

mori_available = importlib.util.find_spec("mori") is not None
pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and mori_available),
    reason="MoRIIOs are only available on ROCm with aiter package installed",
)

BLOCK = 16


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _config(role: str, notify_port: int, handshake_port: int, **extra) -> VllmConfig:
    return VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=64,
            max_model_len=10000,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m", trust_remote_code=True, dtype="bfloat16", seed=42
        ),
        cache_config=CacheConfig(
            block_size=BLOCK,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MoRIIOConnector",
            kv_role=role,
            kv_connector_extra_config={
                "read_mode": False,
                "backend": "xgmi",
                "host_ip": "127.0.0.1",
                "notify_port": notify_port,
                "handshake_port": handshake_port,
                **extra,
            },
        ),
        device_config=DeviceConfig("cpu"),
    )


class _Pair:
    """A decode and a prefill scheduler, addressed as the router addresses them."""

    def __init__(self, num_blocks: int = 1000, **extra):
        self.p_notify, self.p_hs = _free_port(), _free_port()
        self.d_notify, self.d_hs = _free_port(), _free_port()
        self.decode = create_scheduler(
            _config("kv_consumer", self.d_notify, self.d_hs, **extra),
            num_blocks=num_blocks,
        )
        self.prefill = create_scheduler(
            _config("kv_producer", self.p_notify, self.p_hs, **extra),
            num_blocks=num_blocks,
        )
        self.dconn = self.decode.connector.connector_scheduler
        self.pconn = self.prefill.connector.connector_scheduler
        self.notifies: list[str] = []
        self.releases: list[str] = []
        self.dconn.send_notify_block = lambda **kw: self.notifies.append(
            kw["transfer_id"]
        )
        self.dconn._send_transfer_release = lambda tid, host, port: (
            self.releases.append(tid)
        )

    def legs(self, num_tokens: int = 5 * BLOCK):
        transfer_id = "tx-" + uuid.uuid4().hex
        request_id = (
            f"___prefill_addr_host:127.0.0.1,handshake:{self.p_hs},"
            f"notify:{self.p_notify}___decode_addr_host:127.0.0.1,"
            f"handshake:{self.d_hs},notify:{self.d_notify}_{uuid.uuid4().hex}"
        )
        decode = create_request(
            num_tokens=num_tokens, do_remote_prefill=True, block_size=BLOCK
        )
        decode.request_id = f"cmpl-{request_id}-0-aaaa"
        decode.kv_transfer_params.update(
            transfer_id=transfer_id,
            remote_host="127.0.0.1",
            remote_notify_port=self.p_notify,
            remote_handshake_port=self.p_hs,
            remote_block_ids=None,
        )
        prefill = create_request(
            num_tokens=num_tokens, do_remote_decode=True, block_size=BLOCK
        )
        prefill.request_id = f"cmpl-{request_id}-0-bbbb"
        prefill.kv_transfer_params.update(
            transfer_id=transfer_id,
            remote_host="127.0.0.1",
            remote_port=self.d_hs,
            remote_notify_port=self.d_notify,
            remote_handshake_port=self.d_hs,
            remote_block_ids=None,
            remote_engine_id="decode",
        )
        return decode, prefill

    def held(self, request) -> int:
        block_ids = self.decode.kv_cache_manager.get_block_ids(request.request_id)
        return sum(len(group) for group in block_ids)


def _deliver(pair):
    assert pair.dconn._alloc_in.poll(3000, zmq.POLLIN), "allocation signal not received"


def test_default_allocates_on_arrival():
    pair = _Pair()
    assert pair.dconn._alloc_signal_when is None and pair.dconn._alloc_in is None
    decode, _ = pair.legs()
    pair.decode.add_request(decode)
    pair.decode.schedule()
    assert decode.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert pair.held(decode) == 5
    assert pair.notifies == [decode.kv_transfer_params["transfer_id"]]


def test_invalid_alloc_signal_is_rejected():
    with pytest.raises(ValueError, match="alloc_signal"):
        _Pair(alloc_signal="always")


def test_prefill_admit_signal():
    pair = _Pair(alloc_signal="prefill_admit", alloc_signal_max_wait=30)
    a_decode, _ = pair.legs()
    b_decode, b_prefill = pair.legs()
    local = create_request(num_tokens=2 * BLOCK, block_size=BLOCK)
    for request in (a_decode, b_decode, local):
        pair.decode.add_request(request)
    for _ in range(3):
        pair.decode.schedule()
    assert a_decode.status == b_decode.status == RequestStatus.WAITING
    assert pair.held(a_decode) == pair.held(b_decode) == 0
    assert pair.notifies == []
    assert local.status == RequestStatus.RUNNING

    # The prefiller serves B first.
    pair.prefill.add_request(b_prefill)
    pair.prefill.schedule()
    assert pair.pconn._alloc_stats[4] == 1
    _deliver(pair)
    pair.decode.schedule()
    assert b_decode.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert pair.held(b_decode) == 5
    assert a_decode.status == RequestStatus.WAITING and pair.held(a_decode) == 0
    assert pair.notifies == [b_decode.kv_transfer_params["transfer_id"]]

    # One signal per request.
    pair.prefill.schedule()
    assert pair.pconn._alloc_stats[4] == 1

    # Abort while deferred: prefill blocks are released.
    pair.decode.finish_requests(a_decode.request_id, RequestStatus.FINISHED_ABORTED)
    assert set(pair.releases) == {a_decode.kv_transfer_params["transfer_id"]}
    assert a_decode.request_id not in pair.dconn._alloc_first_seen


def test_signal_before_decode_leg():
    pair = _Pair(alloc_signal="prefill_admit", alloc_signal_max_wait=30)
    decode, prefill = pair.legs()
    pair.prefill.add_request(prefill)
    pair.prefill.schedule()
    _deliver(pair)
    pair.decode.add_request(decode)
    pair.decode.schedule()
    assert decode.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert pair.held(decode) == 5


def test_prefill_finish_signal():
    pair = _Pair(alloc_signal="prefill_finish", alloc_signal_max_wait=30)
    decode, prefill = pair.legs()
    pair.decode.add_request(decode)
    pair.prefill.add_request(prefill)
    pair.prefill.schedule()
    pair.decode.schedule()
    assert pair.pconn._alloc_stats[4] == 0
    assert decode.status == RequestStatus.WAITING and pair.held(decode) == 0

    pair.prefill.finish_requests(
        prefill.request_id, RequestStatus.FINISHED_LENGTH_CAPPED
    )
    assert pair.pconn._alloc_stats[4] == 1
    _deliver(pair)
    pair.decode.schedule()
    assert decode.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert pair.held(decode) == 5
    assert pair.notifies == [decode.kv_transfer_params["transfer_id"]]


def test_max_wait_fallback():
    pair = _Pair(alloc_signal="prefill_finish", alloc_signal_max_wait=0.5)
    decode, _ = pair.legs()
    pair.decode.add_request(decode)
    pair.decode.schedule()
    assert decode.status == RequestStatus.WAITING and pair.held(decode) == 0
    time.sleep(0.6)
    pair.decode.schedule()
    assert decode.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert pair.held(decode) == 5
    assert pair.dconn._alloc_stats[1] == 1


@pytest.mark.parametrize("alloc_signal", [None, "prefill_admit"])
def test_blocks_go_to_the_served_request(alloc_signal):
    extra = {} if alloc_signal is None else {"alloc_signal": alloc_signal}
    pair = _Pair(num_blocks=24, **extra)
    legs = [pair.legs() for _ in range(6)]
    for decode, _ in legs:
        pair.decode.add_request(decode)
    pair.decode.schedule()
    # The prefiller serves the last arrival first.
    pair.prefill.add_request(legs[-1][1])
    pair.prefill.schedule()
    if alloc_signal is not None:
        _deliver(pair)
    pair.decode.schedule()
    served = legs[-1][0]
    holders = sum(pair.held(decode) > 0 for decode, _ in legs)
    if alloc_signal is None:
        assert served.status == RequestStatus.WAITING and holders == 4
    else:
        assert served.status == RequestStatus.WAITING_FOR_REMOTE_KVS and holders == 1


@pytest.mark.parametrize("alloc_signal", ["prefill_admit", "prefill_finish"])
def test_failed_signal_is_retried_by_scheduler(monkeypatch, alloc_signal):
    pair = _Pair(alloc_signal=alloc_signal)
    decode, prefill = pair.legs()
    real_send = zmq.Socket.send
    blocked = True

    def send(sock, *args, **kwargs):
        if blocked and sock.type == zmq.PUSH:
            raise zmq.Again()
        return real_send(sock, *args, **kwargs)

    monkeypatch.setattr(zmq.Socket, "send", send)
    try:
        pair.decode.add_request(decode)
        pair.prefill.add_request(prefill)
        pair.prefill.schedule()
        if alloc_signal == "prefill_finish":
            pair.prefill.finish_requests(
                prefill.request_id, RequestStatus.FINISHED_LENGTH_CAPPED
            )
        pair.decode.schedule()
        assert pair.held(decode) == 0
        assert pair.pconn._alloc_stats[5] > 0
        blocked = False
        # No second request_finished notification: the ordinary step retries.
        assert pair.prefill.has_requests()
        pair.prefill.schedule()
        _deliver(pair)
        pair.decode.schedule()
        assert pair.held(decode) == 5
        assert pair.dconn._alloc_stats[1] == 0
        pair.prefill.schedule()
        assert pair.pconn._alloc_stats[4] == 1
    finally:
        pair.prefill.shutdown()
        pair.decode.shutdown()


def test_shutdown_releases_signal_sockets_and_listener():
    pair = _Pair(alloc_signal="prefill_admit")
    _, prefill = pair.legs()
    pair.prefill.add_request(prefill)
    pair.prefill.schedule()
    listener = pair.dconn._alloc_in
    senders = list(pair.pconn._alloc_out.values())
    assert senders
    pair.prefill.shutdown()
    pair.decode.shutdown()
    assert listener.closed and all(sock.closed for sock in senders)
    replacement = create_scheduler(
        _config("kv_consumer", pair.d_notify, pair.d_hs, alloc_signal="prefill_admit")
    )
    replacement.shutdown()


def test_busy_signal_port_fails_explicit_configuration():
    pair = _Pair(alloc_signal="prefill_admit")
    try:
        with pytest.raises(RuntimeError, match="alloc_signal cannot bind"):
            create_scheduler(
                _config(
                    "kv_consumer",
                    pair.d_notify,
                    pair.d_hs,
                    alloc_signal="prefill_admit",
                )
            )
    finally:
        pair.prefill.shutdown()
        pair.decode.shutdown()


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_signal_retry_ends_on_timeout_or_cancel(monkeypatch, cancel):
    pair = _Pair(alloc_signal="prefill_admit", defer_timeout=0.05)
    decode, prefill = pair.legs()
    real_send = zmq.Socket.send

    def send(sock, *args, **kwargs):
        if sock.type == zmq.PUSH:
            raise zmq.Again()
        return real_send(sock, *args, **kwargs)

    monkeypatch.setattr(zmq.Socket, "send", send)
    try:
        pair.decode.add_request(decode)
        pair.prefill.add_request(prefill)
        pair.prefill.schedule()
        if cancel:
            pair.prefill.finish_requests(
                prefill.request_id, RequestStatus.FINISHED_ABORTED
            )
        else:
            deadline = time.monotonic() + 3
            while pair.pconn._alloc_pending and time.monotonic() < deadline:
                pair.prefill.schedule()
        assert not pair.pconn._alloc_pending
        monkeypatch.setattr(zmq.Socket, "send", real_send)
        pair.prefill.schedule()
        assert pair.pconn._alloc_stats[4] == 0
        pair.decode.schedule()
        assert pair.held(decode) == 0
    finally:
        pair.prefill.shutdown()
        pair.decode.shutdown()
