# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time

import pytest


@pytest.fixture
def p2p_control_peer(reserve_ports):
    """A control-only peer: delay its handshake or fail fetches on demand."""
    import queue
    import threading

    from vllm.v1.kv_offload.tiering.p2p.control.base import ControlConnection
    from vllm.v1.kv_offload.tiering.p2p.control.zmq import ZmqTransport

    (port,) = reserve_ports(1)
    handshake = threading.Event()
    reply_to_fetch = threading.Event()
    fetches: queue.Queue[dict] = queue.Queue()
    ready = threading.Event()
    stop = threading.Event()
    errors = []

    def serve():
        transport = None
        try:
            transport = ZmqTransport(f"127.0.0.1:{port}", "127.0.0.1", port)
            connections: list[ControlConnection] = []
            acknowledged = set()
            ready.set()
            while not stop.is_set():
                connections.extend(transport.poll())
                for conn in connections:
                    if handshake.is_set() and conn.peer_id not in acknowledged:
                        conn.send(
                            {"type": "connect_ack", "peer_id": f"127.0.0.1:{port}"}
                        )
                        acknowledged.add(conn.peer_id)
                    for msg in conn.recv():
                        kind = msg["type"]
                        if kind == "fetch" and msg["keys"]:
                            fetches.put(msg)
                            if not reply_to_fetch.is_set():
                                continue
                            conn.send(
                                {
                                    "type": "transfer_done",
                                    "kv_request_id": msg["kv_request_id"],
                                    "round_seq": msg["round_seq"],
                                    "success": False,
                                }
                            )
                        elif kind == "abort_fetch":
                            conn.send(
                                {
                                    "type": "abort_ack",
                                    "kv_request_id": msg["kv_request_id"],
                                    "round_seq": msg["round_seq"],
                                }
                            )
                stop.wait(0.001)
        except Exception as exc:
            errors.append(exc)
            ready.set()
        finally:
            if transport is not None:
                transport.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert ready.wait(10)
    assert not errors
    try:
        yield port, handshake, reply_to_fetch, fetches
    finally:
        stop.set()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert not errors


def test_inference_reuses_a_finished_kv_request_id(
    vllm_runner, monkeypatch, p2p_control_peer, reserve_ports
):
    """A cancellation's late failure must not suppress a later request's fetch."""
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_P2P_HANDSHAKE_TIMEOUT_S", "120")
    peer_port, handshake, reply_to_fetch, fetches = p2p_control_peer
    (local_port,) = reserve_ports(1)
    config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 16 * 1024 * 1024,
            "secondary_tiers": [
                {"type": "p2p", "host": "127.0.0.1", "port": local_port}
            ],
        },
    )
    with vllm_runner(
        "HuggingFaceTB/SmolLM2-135M",
        skip_tokenizer_init=True,
        dtype="float16",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.35,
        max_num_seqs=2,
        max_num_batched_tokens=512,
        enable_prefix_caching=True,
        disable_log_stats=False,
        kv_transfer_config=config,
    ) as runner:
        llm = runner.llm
        params = SamplingParams(
            temperature=0,
            max_tokens=4,
            ignore_eos=True,
            extra_args={
                "kv_transfer_params": {
                    "remote_prefiller": {
                        "remote_host": "127.0.0.1",
                        "remote_port": peer_port,
                        "kv_request_id": "retired",
                    }
                }
            },
        )
        prompt = {"prompt_token_ids": [3 + i % 100 for i in range(192)]}

        handshake.set()
        request_ids = llm.enqueue([prompt], params, use_tqdm=False)
        deadline = time.monotonic() + 30
        while fetches.empty():
            assert time.monotonic() < deadline, "no initial P2P fetch"
            llm.llm_engine.step()
        fetches.get_nowait()
        llm.llm_engine.abort_request(request_ids, internal=True)
        from vllm.v1.metrics.reader import Counter

        deadline = time.monotonic() + 30
        while True:
            llm.generate(
                [{"prompt_token_ids": [0]}],
                SamplingParams(temperature=0, max_tokens=1),
                use_tqdm=False,
            )
            failures = [
                metric.value
                for metric in llm.get_metrics()
                if isinstance(metric, Counter)
                and "promotion_job_failures" in metric.name
            ]
            if sum(failures) > 0:
                break
            assert time.monotonic() < deadline, (
                f"cancelled load was not drained: {failures}"
            )
        reply_to_fetch.set()
        second_prompt = {"prompt_token_ids": [103 + i % 100 for i in range(192)]}
        result = llm.generate([second_prompt], params, use_tqdm=False)[0]
        assert len(result.outputs[0].token_ids) == 4
        assert not fetches.empty(), "late failure poisoned the reused KV request id"
        assert fetches.get_nowait()["kv_request_id"] == "retired"


def _p2p_inference_kwargs(port):
    from vllm.config import KVTransferConfig

    return dict(
        model="HuggingFaceTB/SmolLM2-135M",
        skip_tokenizer_init=True,
        dtype="float16",
        block_size=16,
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.30,
        # Concurrent engines cannot profile their shared GPU's free memory reliably.
        kv_cache_memory_bytes=64 * 1024 * 1024,
        max_num_seqs=2,
        max_num_batched_tokens=512,
        enable_prefix_caching=True,
        disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": 16 * 1024 * 1024,
                "secondary_tiers": [{"type": "p2p", "host": "127.0.0.1", "port": port}],
            },
        ),
    )


def test_p2p_loaded_by_class_omits_primary_cpu_scope(vllm_runner, monkeypatch):
    """Peers can fetch primary CPU chunks even when P2P uses a module path."""
    from contextlib import closing
    from uuid import uuid4

    from tests.v1.kv_connector.unit.test_offloading_connector import (
        MockSubscriber,
        _wait_for_prefix_cache_reset,
    )
    from vllm import SamplingParams, TokensPrompt

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    kwargs = _p2p_inference_kwargs(port=0)
    tier = kwargs["kv_transfer_config"].kv_connector_extra_config["secondary_tiers"][0]
    tier.update(
        type="P2PSecondaryTierManager",
        module_path="vllm.v1.kv_offload.tiering.p2p.manager",
    )
    endpoint = f"inproc://p2p-events-{uuid4().hex}"
    kwargs["kv_events_config"] = dict(
        enable_kv_cache_events=True, enable_kv_event_metadata=True, endpoint=endpoint
    )
    model = kwargs.pop("model")
    with (
        vllm_runner(model, **kwargs) as runner,
        closing(MockSubscriber(endpoint, topic="")) as subscriber,
    ):
        runner.llm.generate(
            TokensPrompt(prompt_token_ids=list(range(64))),
            SamplingParams(temperature=0, max_tokens=4),
        )
        _wait_for_prefix_cache_reset(runner.llm)
        stores = subscriber.get_new_cpu_stored_events()
        assert stores
        assert all(e.source is not None and e.sharing_scope is None for e in stores)


def _serve_p2p_inference_source(port, ready, stop):
    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(**_p2p_inference_kwargs(port))
    try:
        prompt = TokensPrompt(prompt_token_ids=[3 + i % 100 for i in range(192)])
        params = SamplingParams(
            temperature=0,
            max_tokens=4,
            ignore_eos=True,
            extra_args={
                "kv_transfer_params": {
                    "remote_decoder": {
                        "kv_request_id": "buffered",
                    }
                }
            },
        )
        reference = llm.generate([prompt], params, use_tqdm=False)[0]
        ready.put(reference.outputs[0].token_ids)
        deadline = time.monotonic() + 180
        while not stop.is_set():
            assert time.monotonic() < deadline, "consumer did not finish"
            llm.generate(
                [TokensPrompt(prompt_token_ids=[0])],
                SamplingParams(temperature=0, max_tokens=1),
                use_tqdm=False,
            )
    finally:
        llm.llm_engine.engine_core.shutdown()


def test_inference_uses_completion_buffered_after_disconnect(
    vllm_runner, monkeypatch, reserve_ports
):
    """A completed NIXL transfer must not become a failed promotion on disconnect."""
    import multiprocessing
    import threading

    import msgspec.msgpack
    import zmq
    import zmq.utils.monitor

    from vllm import SamplingParams, TokensPrompt
    from vllm.v1.metrics.reader import Counter

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    ports = reserve_ports(2)
    source_id = f"127.0.0.1:{ports[0]}".encode()
    target_endpoint = f"tcp://127.0.0.1:{ports[1]}".encode()
    buffered = threading.Event()
    recv = zmq.Socket.recv_multipart
    recv_monitor = zmq.utils.monitor.recv_monitor_message
    injected = False

    def receive_both_before_dispatch(sock, *args, **kwargs):
        frames = recv(sock, *args, **kwargs)
        if (
            sock.getsockopt(zmq.TYPE) == zmq.ROUTER
            and sock.getsockopt(zmq.LAST_ENDPOINT) == target_endpoint
            and frames[0] == source_id
            and msgspec.msgpack.decode(frames[-1]).get("type") == "transfer_done"
        ):
            buffered.set()
        return frames

    def disconnect_after_buffering(sock, *args, **kwargs):
        nonlocal injected
        if buffered.is_set() and not injected:
            injected = True
            return {"event": zmq.EVENT_DISCONNECTED}
        return recv_monitor(sock, *args, **kwargs)

    monkeypatch.setattr(zmq.Socket, "recv_multipart", receive_both_before_dispatch)
    monkeypatch.setattr(
        zmq.utils.monitor, "recv_monitor_message", disconnect_after_buffering
    )
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Queue()
    stop = ctx.Event()
    producer = ctx.Process(
        target=_serve_p2p_inference_source, args=(ports[0], ready, stop)
    )
    producer.start()
    try:
        kwargs = _p2p_inference_kwargs(ports[1])
        model = kwargs.pop("model")
        with vllm_runner(model, **kwargs) as runner:
            reference = ready.get(timeout=180)
            prompt = TokensPrompt(prompt_token_ids=[3 + i % 100 for i in range(192)])
            params = SamplingParams(
                temperature=0,
                max_tokens=4,
                ignore_eos=True,
                extra_args={
                    "kv_transfer_params": {
                        "remote_prefiller": {
                            "remote_host": "127.0.0.1",
                            "remote_port": ports[0],
                            "kv_request_id": "buffered",
                        }
                    }
                },
            )
            result = runner.llm.generate([prompt], params, use_tqdm=False)[0]
            assert buffered.is_set()
            assert result.outputs[0].token_ids == reference
            failures = [
                metric.value
                for metric in runner.llm.get_metrics()
                if isinstance(metric, Counter)
                and "promotion_job_failures" in metric.name
            ]
            assert sum(failures) == 0, failures
    finally:
        stop.set()
        producer.join(timeout=30)
        if producer.is_alive():
            producer.terminate()
            producer.join(timeout=10)
        ready.close()
    assert producer.exitcode == 0
