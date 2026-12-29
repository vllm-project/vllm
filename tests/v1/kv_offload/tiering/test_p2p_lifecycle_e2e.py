# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time

import pytest

from tests.utils import create_new_process_for_each_test
from tests.v1.kv_offload.conftest import elapse_p2p_retention_window
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Background CPU tier setup requires CUDA."
)
@pytest.mark.parametrize("p2p_control_peer", ["skipped-prefill"], indirect=True)
def test_inference_continues_during_secondary_memory_registration(
    vllm_runner, monkeypatch, reserve_ports, p2p_control_peer
):
    """Serving and connector resets continue while P2P registers primary memory."""
    import threading

    from vllm import SamplingParams, TokensPrompt
    from vllm.config import KVTransferConfig
    from vllm.distributed.nixl_utils import NixlWrapper

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    started = threading.Event()
    release = threading.Event()
    registered = threading.Event()
    live_registrations = set()
    register_memory = NixlWrapper.register_memory
    deregister_memory = NixlWrapper.deregister_memory

    def delayed_registration(agent, *args, **kwargs):
        if threading.current_thread().name == "vllm_offload_tier_setup":
            started.set()
            assert release.wait(120)
        result = register_memory(agent, *args, **kwargs)
        if threading.current_thread().name == "vllm_offload_tier_setup":
            live_registrations.add(id(agent))
        registered.set()
        return result

    def deregister(agent, *args, **kwargs):
        result = deregister_memory(agent, *args, **kwargs)
        live_registrations.discard(id(agent))
        return result

    monkeypatch.setattr(NixlWrapper, "register_memory", delayed_registration)
    monkeypatch.setattr(NixlWrapper, "deregister_memory", deregister)
    peer_port, handshake, reply_to_fetch, fetches, rejected = p2p_control_peer
    handshake.set()
    reply_to_fetch.set()
    (port,) = reserve_ports(1)
    config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 16 * 1024 * 1024,
            "async_init": True,
            "secondary_tiers": [{"type": "p2p", "host": "127.0.0.1", "port": port}],
        },
    )
    with vllm_runner(
        "HuggingFaceTB/SmolLM2-135M",
        skip_tokenizer_init=True,
        dtype="float16",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.35,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        enable_prefix_caching=True,
        disable_log_stats=False,
        kv_transfer_config=config,
    ) as runner:
        prompt = TokensPrompt(prompt_token_ids=[3 + i % 100 for i in range(128)])
        params = SamplingParams(
            temperature=0,
            max_tokens=8,
            ignore_eos=True,
            extra_args={
                "kv_transfer_params": {
                    "remote_prefiller": {
                        "remote_host": "127.0.0.1",
                        "remote_port": peer_port,
                        "kv_request_id": "registration",
                    }
                }
            },
        )
        try:
            warmup = params.clone()
            assert warmup.extra_args is not None
            warmup.extra_args["kv_transfer_params"]["remote_decoder"] = {
                "kv_request_id": "skipped-prefill"
            }
            first = runner.llm.generate([prompt], warmup, use_tqdm=False)[0]
            assert started.wait(30), (
                "secondary setup did not run on its background thread"
            )
            assert not registered.is_set()
            assert fetches.empty()
            assert len(first.outputs[0].token_ids) == 8
            elapse_p2p_retention_window(monkeypatch)
            assert runner.llm.reset_prefix_cache(reset_connector=True)
            release.set()
            assert registered.wait(30)
            deadline = time.monotonic() + 30
            while True:
                result = runner.llm.generate([prompt], params, use_tqdm=False)[0]
                assert result.outputs[0].token_ids == first.outputs[0].token_ids
                configured_tiers = {
                    metric.labels["tier"]
                    for metric in runner.llm.get_metrics()
                    if metric.name == "vllm:kv_offload_config_info"
                }
                assert configured_tiers == {"0:primary", "1:p2p"}
                if not fetches.empty():
                    assert fetches.get_nowait()["kv_request_id"] == "registration"
                    break
                assert time.monotonic() < deadline, "peer never received a P2P fetch"
                assert runner.llm.reset_prefix_cache(reset_connector=True)
            assert rejected.wait(5), "peer's fetch for the skipped prefill stayed open"
            assert len(live_registrations) == 1
        finally:
            release.set()
    assert not live_registrations


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="async_init requires CUDA here."
)
@pytest.mark.parametrize("async_init", [False, True])
@create_new_process_for_each_test("spawn")
def test_tier_construction_error_fails_startup(
    vllm_runner, monkeypatch, tmp_path, async_init
):
    from glob import glob

    from vllm.config import KVTransferConfig
    from vllm.distributed.device_communicators.shm_broadcast import SHM_PATH

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    invalid_root = tmp_path / "not-a-directory"
    invalid_root.touch()
    config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 16 * 1024 * 1024,
            "async_init": async_init,
            "secondary_tiers": [{"type": "fs", "root_dir": str(invalid_root)}],
        },
    )
    with (
        pytest.raises(NotADirectoryError, match="not-a-directory"),
        vllm_runner(
            "HuggingFaceTB/SmolLM2-135M",
            skip_tokenizer_init=True,
            dtype="float16",
            max_model_len=256,
            enforce_eager=True,
            gpu_memory_utilization=0.35,
            kv_transfer_config=config,
        ),
    ):
        pass
    assert config.engine_id is not None
    leftover = glob(f"{SHM_PATH}/vllm_offload_{config.engine_id}.mmap*")
    assert leftover == []


def test_startup_reclaims_region_left_by_an_engine_killed_during_startup(
    vllm_runner, tmp_path
):
    """An engine killed before its scheduler unlinked the shared region leaves
    the region's files in /dev/shm under an engine_id that no later launch
    reuses. The next engine must remove them, or a /dev/shm sized for one
    region cannot fit the next one."""
    import os
    import uuid

    from vllm.config import KVTransferConfig
    from vllm.v1.kv_offload.cpu.shared_offload_region import SHM_PATH

    # What a SIGKILL between region creation and the scheduler's unlink
    # leaves behind: the first file and its numbered segments, held by nobody.
    stale = os.path.join(SHM_PATH, f"vllm_offload_{uuid.uuid4()}.mmap")
    stale_files = [stale, f"{stale}.1", f"{stale}.2"]
    for path in stale_files:
        with open(path, "wb") as f:
            f.truncate(1 << 20)
    config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 16 * 1024 * 1024,
            "secondary_tiers": [{"type": "fs", "root_dir": str(tmp_path)}],
        },
    )
    try:
        with vllm_runner(
            "HuggingFaceTB/SmolLM2-135M",
            dtype="float16",
            max_model_len=256,
            enforce_eager=True,
            gpu_memory_utilization=0.35,
            kv_transfer_config=config,
        ) as runner:
            assert [p for p in stale_files if os.path.exists(p)] == []
            outputs = runner.generate_greedy(["The capital of France is"], 4)
            assert outputs[0][1]
    finally:
        for path in stale_files:
            if os.path.exists(path):
                os.unlink(path)


@pytest.fixture
def p2p_control_peer(reserve_ports, request):
    """A control-only peer: delay its handshake or fail fetches on demand."""
    import queue
    import threading

    from vllm.v1.kv_offload.tiering.p2p.control.base import ControlConnection
    from vllm.v1.kv_offload.tiering.p2p.control.zmq import ZmqTransport

    (port,) = reserve_ports(1)
    handshake = threading.Event()
    reply_to_fetch = threading.Event()
    fetches: queue.Queue[dict] = queue.Queue()
    fetch_id = getattr(request, "param", None)
    rejected = threading.Event()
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
                        if fetch_id is not None:
                            conn.send(
                                {
                                    "type": "fetch",
                                    "kv_request_id": fetch_id,
                                    "keys": [b"key"],
                                    "block_indexes": [0],
                                    "round_seq": 0,
                                }
                            )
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
                        elif (
                            kind == "transfer_done" and msg["kv_request_id"] == fetch_id
                        ):
                            assert msg["success"] is False
                            rejected.set()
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
        yield port, handshake, reply_to_fetch, fetches, rejected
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
    peer_port, handshake, reply_to_fetch, fetches, _ = p2p_control_peer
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
    source_peer_id = f"127.0.0.1:{ports[0]}".encode()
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
            and frames[0].startswith(source_peer_id + b"#")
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
