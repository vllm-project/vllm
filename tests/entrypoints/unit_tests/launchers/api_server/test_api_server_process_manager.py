# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import multiprocessing
import os
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import zmq

import vllm.envs as envs
from vllm.utils.network_utils import make_zmq_listener, make_zmq_socket
from vllm.v1.engine.admission_control import SharedAdmissionStats
from vllm.v1.utils import (
    APIServerProcessManager,
    rust_frontend_args,
    wait_for_completion_or_failure,
)

# Global variables to control worker behavior
WORKER_RUNTIME_SECONDS = 0.5


# Mock implementation of run_api_server_worker
def mock_run_api_server_worker(listen_address, sock, args, client_config=None):
    """Mock run_api_server_worker that runs for a specific time."""
    print(f"Mock worker started with client_config: {client_config}")
    time.sleep(WORKER_RUNTIME_SECONDS)
    print("Mock worker completed successfully")


def update_admission_stats_worker(listen_address, sock, args, client_config):
    stats = SharedAdmissionStats(
        client_config,
        client_config["client_count"],
        client_config["client_index"],
    )
    value = client_config["client_index"] + 1
    stats.set_num_requests(value)
    args.barrier.wait()
    args.results.put(stats.get_num_requests())


def _adopt_zmq_listener_worker(listen_address, sock, args, client_config):
    ctx = zmq.Context()
    router = make_zmq_socket(
        ctx,
        client_config["input_address"],
        zmq.ROUTER,
        bind=True,
        listener=client_config["input_listener"],
    )
    pull = make_zmq_socket(
        ctx,
        client_config["output_address"],
        zmq.PULL,
        bind=True,
        listener=client_config["output_listener"],
    )
    try:
        identity, payload = router.recv_multipart()
        assert payload == b"input"
        assert pull.recv() == b"output"
        router.send_multipart([identity, b"ok"])
    finally:
        router.close(linger=0)
        pull.close(linger=0)
        ctx.term()


@pytest.fixture
def api_server_args():
    """Fixture to provide arguments for APIServerProcessManager."""
    sock = socket.socket()
    return {
        "target_server_fn": mock_run_api_server_worker,
        "listen_address": "localhost:8000",
        "sock": sock,
        "args": "test_args",  # Simple string to avoid pickling issues
        "num_servers": 3,
        "input_listeners": [
            make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER) for _ in range(3)
        ],
        "output_listeners": [
            make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL) for _ in range(3)
        ],
        "stats_update_address": "tcp://127.0.0.1:7000",
    }


@pytest.mark.parametrize("with_stats_update", [True, False])
def test_api_server_process_manager_init(api_server_args, with_stats_update):
    """Test initializing the APIServerProcessManager."""
    # Set the worker runtime to ensure tests complete in reasonable time
    global WORKER_RUNTIME_SECONDS
    WORKER_RUNTIME_SECONDS = 0.5

    # Copy the args to avoid mutating them
    args = api_server_args.copy()

    if not with_stats_update:
        args.pop("stats_update_address")
    manager = APIServerProcessManager(**args)

    try:
        # Verify the manager was initialized correctly
        assert len(manager.processes) == 3
        assert all(
            listener.socket.fileno() == -1
            for listener in (
                *args["input_listeners"],
                *args["output_listeners"],
            )
        )

        # Verify all processes are running
        for proc in manager.processes:
            assert proc.is_alive()

        print("Waiting for processes to run...")
        time.sleep(WORKER_RUNTIME_SECONDS / 2)

        # They should still be alive at this point
        for proc in manager.processes:
            assert proc.is_alive()

    finally:
        # Always clean up the processes
        print("Cleaning up processes...")
        manager.shutdown()

        # Give processes time to terminate
        time.sleep(0.2)

        # Verify all processes were terminated
        for proc in manager.processes:
            assert not proc.is_alive()


def _assert_endpoint_reserved(address: str) -> None:
    """A competing bind must fail while the endpoint has a listener owner."""
    if address.startswith("ipc://"):
        competitor = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        bind_address: str | tuple[str, int] = address.removeprefix("ipc://")
    else:
        competitor = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bind_address = ("127.0.0.1", int(address.rsplit(":", 1)[1]))
    with competitor, pytest.raises(OSError, match="Address already in use"):
        competitor.bind(bind_address)


@pytest.mark.parametrize("scheme", ["tcp", "ipc"])
def test_api_server_child_adopts_inherited_zmq_listeners(tmp_path, scheme):
    if scheme == "tcp":
        input_path = output_path = "tcp://127.0.0.1:0"
    else:
        input_path = f"ipc://{tmp_path}/input.sock"
        output_path = f"ipc://{tmp_path}/output.sock"
    input_listener = make_zmq_listener(input_path, zmq.ROUTER)
    output_listener = make_zmq_listener(output_path, zmq.PULL)
    input_address = input_listener.address
    output_address = output_listener.address
    # The supervisor reserves each endpoint as soon as it allocates it.
    _assert_endpoint_reserved(input_address)
    _assert_endpoint_reserved(output_address)
    http_socket = socket.socket()
    manager = APIServerProcessManager(
        target_server_fn=_adopt_zmq_listener_worker,
        listen_address="localhost:8000",
        sock=http_socket,
        args="test_args",
        num_servers=1,
        input_listeners=[input_listener],
        output_listeners=[output_listener],
    )

    ctx = zmq.Context()
    dealer = make_zmq_socket(
        ctx, input_address, zmq.DEALER, bind=False, identity=b"test"
    )
    push = make_zmq_socket(ctx, output_address, zmq.PUSH, bind=False)
    dealer.setsockopt(zmq.RCVTIMEO, 30_000)
    try:
        assert input_listener.socket.fileno() == -1
        assert output_listener.socket.fileno() == -1
        # After the parent closes its copies, the child's inherited descriptors
        # keep both endpoints reserved; closing must not unlink IPC paths.
        assert manager.processes[0].is_alive()
        _assert_endpoint_reserved(input_address)
        _assert_endpoint_reserved(output_address)
        dealer.send(b"input")
        push.send(b"output")
        assert dealer.recv() == b"ok"
        manager.processes[0].join(timeout=10)
        assert manager.processes[0].exitcode == 0
    finally:
        manager.shutdown()
        dealer.close(linger=0)
        push.close(linger=0)
        ctx.term()
        http_socket.close()


@pytest.mark.skip_global_cleanup
def test_api_server_processes_share_admission_stats(api_server_args):
    args = api_server_args.copy()
    spawn_context = multiprocessing.get_context("spawn")
    worker_args = SimpleNamespace(
        barrier=spawn_context.Barrier(args["num_servers"]),
        results=spawn_context.Queue(),
        max_num_queued_reqs=10,
    )
    args["args"] = worker_args
    args["target_server_fn"] = update_admission_stats_worker
    manager = APIServerProcessManager(**args)

    try:
        for process in manager.processes:
            process.join(timeout=30)
            assert process.exitcode == 0

        assert [worker_args.results.get(timeout=5) for _ in range(3)] == [6] * 3
    finally:
        manager.shutdown()
        worker_args.results.close()
        worker_args.results.join_thread()


@patch("vllm.v1.utils.run_api_server_worker_proc", mock_run_api_server_worker)
def test_wait_for_completion_or_failure(api_server_args):
    """Test that wait_for_completion_or_failure works with failures."""
    global WORKER_RUNTIME_SECONDS
    WORKER_RUNTIME_SECONDS = 1.0

    # Create the manager
    manager = APIServerProcessManager(**api_server_args)

    try:
        assert len(manager.processes) == 3

        # Create a result capture for the thread
        result: dict[str, Exception | None] = {"exception": None}

        def run_with_exception_capture():
            try:
                wait_for_completion_or_failure(api_server_manager=manager)
            except Exception as e:
                result["exception"] = e
            finally:
                manager.shutdown()

        # Start a thread to run wait_for_completion_or_failure
        wait_thread = threading.Thread(target=run_with_exception_capture, daemon=True)
        wait_thread.start()

        # Let all processes run for a short time
        time.sleep(0.2)

        # All processes should still be running
        assert all(proc.is_alive() for proc in manager.processes)

        # Now simulate a process failure
        print("Simulating process failure...")
        manager.processes[0].terminate()

        # Wait for the wait_for_completion_or_failure
        # to detect and handle the failure
        # This should trigger it to terminate all other processes
        wait_thread.join(timeout=1.0)

        # The wait thread should have exited
        assert not wait_thread.is_alive()

        # Verify that an exception was raised with appropriate error message
        assert result["exception"] is not None
        assert "died with exit code" in str(result["exception"])

        # All processes should now be terminated
        for i, proc in enumerate(manager.processes):
            assert not proc.is_alive(), f"Process {i} should not be alive"

    finally:
        manager.shutdown()
        time.sleep(0.2)


@pytest.mark.timeout(30)
def test_normal_completion(api_server_args):
    """Test that wait_for_completion_or_failure works in normal completion."""
    global WORKER_RUNTIME_SECONDS
    WORKER_RUNTIME_SECONDS = 0.1

    # Create the manager
    manager = APIServerProcessManager(**api_server_args)

    try:
        # Give processes time to terminate
        # wait for processes to complete
        remaining_processes = manager.processes.copy()
        while remaining_processes:
            for proc in remaining_processes:
                if not proc.is_alive():
                    remaining_processes.remove(proc)
            time.sleep(0.1)

        # Verify all processes have terminated
        for i, proc in enumerate(manager.processes):
            assert not proc.is_alive(), f"Process {i} still alive after terminate()"

        # Now call wait_for_completion_or_failure
        # since all processes have already
        # terminated, it should return immediately
        # with no error
        try:
            wait_for_completion_or_failure(api_server_manager=manager)
        finally:
            manager.shutdown()

    finally:
        # Clean up just in case
        manager.shutdown()
        time.sleep(0.2)


@pytest.mark.timeout(30)
def test_external_process_monitoring(api_server_args):
    """Test that wait_for_completion_or_failure handles additional processes."""
    global WORKER_RUNTIME_SECONDS
    prev_worker_runtime = WORKER_RUNTIME_SECONDS
    WORKER_RUNTIME_SECONDS = 100

    # Create and start the external process
    # (simulates local_engine_manager or coordinator)
    spawn_context = multiprocessing.get_context("spawn")
    external_proc = spawn_context.Process(
        target=mock_run_api_server_worker, name="MockExternalProcess"
    )
    external_proc.start()

    # Create the class to simulate a coordinator
    class MockCoordinator:
        def __init__(self, proc):
            self.proc = proc

        def shutdown(self):
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout=0.5)

    # Create a mock coordinator with the external process
    mock_coordinator = MockCoordinator(external_proc)

    # Create the API server manager
    manager = APIServerProcessManager(**api_server_args)

    try:
        # Verify manager initialization
        assert len(manager.processes) == 3

        # Create a result capture for the thread
        result: dict[str, Exception | None] = {"exception": None}

        def run_with_exception_capture():
            try:
                wait_for_completion_or_failure(
                    api_server_manager=manager,
                    coordinator=mock_coordinator,
                )
            except Exception as e:
                result["exception"] = e
            finally:
                manager.shutdown()
                mock_coordinator.shutdown()

        # Start a thread to run wait_for_completion_or_failure
        wait_thread = threading.Thread(target=run_with_exception_capture, daemon=True)
        wait_thread.start()

        # Terminate the external process to trigger a failure
        time.sleep(0.2)
        external_proc.terminate()

        # Wait for the thread to detect the failure
        wait_thread.join(timeout=1.0)

        # The wait thread should have completed
        assert not wait_thread.is_alive(), (
            "wait_for_completion_or_failure thread still running"
        )

        # Verify that an exception was raised with appropriate error message
        assert result["exception"] is not None, "No exception was raised"
        error_message = str(result["exception"])
        assert "died with exit code" in error_message, (
            f"Unexpected error message: {error_message}"
        )
        assert "MockExternalProcess" in error_message, (
            f"Error doesn't mention external process: {error_message}"
        )

        # Verify that all API server processes were terminated as a result
        for i, proc in enumerate(manager.processes):
            assert not proc.is_alive(), f"API server process {i} was not terminated"

    finally:
        # Clean up
        manager.shutdown()
        mock_coordinator.shutdown()
        time.sleep(0.2)
        WORKER_RUNTIME_SECONDS = prev_worker_runtime


def test_rust_frontend_launch_log_redacts_credentials(monkeypatch):
    """The Rust frontend command carries every non-default arg as JSON.
    Credentials must not reach the log line."""
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    hf_token = "hf_TESTTOKEN123"
    api_key = "sk-TESTKEY456"
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", "--hf-token", hf_token, "--api-key", api_key]
    )

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", lambda *a, **kw: _FakeProc())
        with patch("vllm.v1.utils.logger.info") as log_info:
            RustFrontendProcessManager(
                binary_path="/nonexistent/vllm-rs",
                sock=sock,
                args=args,
                input_listener=input_listener,
                output_listener=output_listener,
                engine_start_index=0,
                engine_count=1,
                data_parallel_size=1,
            )
    finally:
        sock.close()

    log_format, *log_args = log_info.call_args.args
    message = log_format % tuple(log_args)
    assert "Launching Rust frontend:" in message
    assert hf_token not in message
    assert api_key not in message
    assert '"hf_token": "***"' in message
    assert '"api_key": "***"' in message


def test_rust_frontend_uses_config_model_as_model_tag(monkeypatch, caplog, tmp_path):
    """Config-only model selection must be forwarded to the Rust frontend."""
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    config_path = tmp_path / "config.yml"
    config_path.write_text("model: org/model\n")
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--config", str(config_path)]
    )
    assert args.model == "org/model"
    assert args.model_tag is None

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", lambda *a, **kw: _FakeProc())
        with caplog.at_level("INFO", logger="vllm.v1.utils"):
            RustFrontendProcessManager(
                binary_path="/nonexistent/vllm-rs",
                sock=sock,
                args=args,
                input_listener=input_listener,
                output_listener=output_listener,
                engine_start_index=0,
                engine_count=1,
                data_parallel_size=1,
            )
    finally:
        sock.close()

    assert '"model_tag": "org/model"' in caplog.text


@pytest.mark.parametrize(
    ("extra_args", "expected_served_model_name"),
    [
        ([], ["s3://bucket/model"]),
        (["--served-model-name", "my-model"], ["my-model"]),
    ],
)
def test_rust_frontend_uses_pulled_object_storage_model(
    monkeypatch, tmp_path, extra_args, expected_served_model_name
):
    """The Rust frontend can't read object storage, so it gets the local
    directory the config and tokenizer were pulled into."""
    import json
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "s3://bucket/model", *extra_args]
    )
    model_config = SimpleNamespace(
        model=str(tmp_path),
        model_weights="s3://bucket/model",
        served_model_name=expected_served_model_name[0],
    )

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    popen_calls = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append(cmd)
        return _FakeProc()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
        RustFrontendProcessManager(
            binary_path="/nonexistent/vllm-rs",
            sock=sock,
            args=args,
            input_listener=input_listener,
            output_listener=output_listener,
            engine_start_index=0,
            engine_count=1,
            data_parallel_size=1,
            model_config=model_config,
        )
    finally:
        sock.close()

    [cmd] = popen_calls
    args_json = json.loads(cmd[cmd.index("--args-json") + 1])
    assert args_json["model_tag"] == str(tmp_path)
    assert args_json["served_model_name"] == expected_served_model_name


@pytest.mark.parametrize(
    ("runner_type", "architecture", "logprobs_mode", "knowline_config", "expected"),
    [
        ("generate", "Qwen3ForCausalLM", "raw_logprobs", None, "NextTokenStrategy"),
        # Forwarded even though the Rust frontend refuses it at startup.
        (
            "generate",
            "Qwen3_5ForConditionalGeneration",
            "raw_logprobs",
            {},
            "KnowLineStrategy",
        ),
        ("generate", "Qwen3_5ForSlotDecision", "raw_logprobs", None, "SlotLMStrategy"),
        ("pooling", "D3ForSequenceClassification", "raw_logits", None, "D3Strategy"),
        # Where Python answers 501, nothing is forwarded: architectures
        # without a read strategy, and the cases select_read_strategy refuses.
        ("generate", "LlamaForCausalLM", "raw_logprobs", None, None),
        ("generate", "Qwen3ForCausalLM", "raw_logits", None, None),
        ("pooling", "Qwen3ForCausalLM", "raw_logprobs", None, None),
        ("generate", "D3ForSequenceClassification", "raw_logprobs", None, None),
    ],
)
def test_rust_frontend_receives_decisions_read_strategy(
    monkeypatch, runner_type, architecture, logprobs_mode, knowline_config, expected
):
    """The launcher forwards the read strategy Python's table picks, so the
    Rust frontend keeps no copy of the table."""
    import json
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(["--model", "m"])
    model_config = SimpleNamespace(
        model="m",
        model_weights=None,
        runner_type=runner_type,
        architecture=architecture,
        logprobs_mode=logprobs_mode,
        hf_config=SimpleNamespace(knowline_config=knowline_config),
    )

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    popen_calls = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append(cmd)
        return _FakeProc()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
        RustFrontendProcessManager(
            binary_path="/nonexistent/vllm-rs",
            sock=sock,
            args=args,
            input_listener=input_listener,
            output_listener=output_listener,
            engine_start_index=0,
            engine_count=1,
            data_parallel_size=1,
            model_config=model_config,
        )
    finally:
        sock.close()

    [cmd] = popen_calls
    args_json = json.loads(cmd[cmd.index("--args-json") + 1])
    assert args_json.get("decisions_read_strategy") == expected


def test_rust_frontend_inherits_grpc_listener(monkeypatch):
    """The Python-bound gRPC socket is passed to Rust like the HTTP one."""
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", "--grpc-port", "50051"]
    )

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    popen_calls = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return _FakeProc()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    grpc_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    input_fd = input_listener.socket.fileno()
    output_fd = output_listener.socket.fileno()
    http_fd = sock.fileno()
    grpc_fd = grpc_sock.fileno()
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
        RustFrontendProcessManager(
            binary_path="/nonexistent/vllm-rs",
            sock=sock,
            args=args,
            input_listener=input_listener,
            output_listener=output_listener,
            engine_start_index=0,
            engine_count=1,
            data_parallel_size=1,
            grpc_sock=grpc_sock,
        )
        [(cmd, kwargs)] = popen_calls
        flag_index = cmd.index("--grpc-listen-fd")
        assert cmd[flag_index + 1] == str(grpc_fd)
        assert list(kwargs["pass_fds"]) == [http_fd, input_fd, output_fd, grpc_fd]
    finally:
        sock.close()
        grpc_sock.close()


@pytest.mark.parametrize(
    ("cli_args", "level", "formatter", "warns"),
    [
        ([], envs.VLLM_LOGGING_LEVEL, "text", False),
        (["--log-level", "DEBUG"], "DEBUG", "text", False),
        (["--logging-config.log_level", "WARNING"], "WARNING", "text", False),
        (
            ["--log-level", "DEBUG", "--logging-config.formatter", "json"],
            "DEBUG",
            "json",
            False,
        ),
        (
            ["--logging-config.pylogging_config_file", "/tmp/logging.json"],
            envs.VLLM_LOGGING_LEVEL,
            "text",
            True,
        ),
        (
            ["--logging-config.configure_logging=false"],
            envs.VLLM_LOGGING_LEVEL,
            "text",
            True,
        ),
    ],
)
def test_rust_frontend_receives_resolved_logging_config(
    monkeypatch, cli_args, level, formatter, warns
):
    """Logging arguments are not among the non-default args. The resolved
    level and formatter reach the Rust frontend as `--logging-config`, outside
    `--args-json`, since they are process-level; the fields that configure
    Python logging only are warned about."""
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.logger import configure_logging_from_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", *cli_args]
    )
    with patch("vllm.logger.configure_logging_if_needed"):
        configure_logging_from_args(args)

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    popen_calls = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return _FakeProc()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
        warning = patch("vllm.v1.utils.logger.warning").start()
        RustFrontendProcessManager(
            binary_path="/nonexistent/vllm-rs",
            sock=sock,
            args=args,
            input_listener=input_listener,
            output_listener=output_listener,
            engine_start_index=0,
            engine_count=1,
            data_parallel_size=1,
        )
    finally:
        patch.stopall()
        sock.close()

    [(cmd, _)] = popen_calls
    logging_config = json.loads(cmd[cmd.index("--logging-config") + 1])
    assert logging_config == {"log_level": level, "formatter": formatter}
    args_json = json.loads(cmd[cmd.index("--args-json") + 1])
    assert "logging_config" not in args_json
    assert warning.called == warns


@pytest.mark.parametrize(
    ("cli_args", "env", "expected"),
    [
        ([], {}, {}),
        (
            [],
            {
                "VLLM_SERVER_DEV_MODE": "1",
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
                "VLLM_HTTP_MAX_REQUEST_BODY_SIZE": "0",
                "VLLM_LOG_STATS_INTERVAL": "inf",
                "VLLM_ENABLE_COHERE_API": "1",
                "VLLM_USE_MODELSCOPE": "True",
                "VLLM_REQUEST_BODY_LOG_LEVEL": "info",
                "VLLM_LORA_RESOLVER_CACHE_DIR": "/loras",
                "VLLM_LORA_RESOLVER_HF_REPO_LIST": "org/adapters",
                "VLLM_MEDIA_CACHE": "/tmp/media",
                "VLLM_MEDIA_FETCH_MAX_RETRIES": "1",
                "VLLM_MAX_IMAGE_PIXELS": "1000000",
                "VLLM_VIDEO_LOADER_BACKEND": "opencv",
                "VLLM_MAX_MEDIA_PREPROCESSING_BYTES": "0",
                "VLLM_MAX_TOKENIZE_TOKENS": "4096",
                "VLLM_MAX_COMPLETION_PROMPTS": " 5 ",
                "VLLM_API_KEY": "env-key",
                "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
            },
            {
                "server_dev_mode": True,
                "allow_runtime_lora_updating": True,
                "http_max_request_body_size": 0,
                "log_stats_interval": sys.float_info.max,
                "enable_cohere_api": True,
                "use_modelscope": True,
                "request_body_log_level": "INFO",
                "lora_resolver_cache_dir": "/loras",
                "lora_resolver_hf_repo_list": "org/adapters",
                "media_cache": "/tmp/media",
                "media_fetch_max_retries": 1,
                "max_image_pixels": 1000000,
                "video_loader_backend": "opencv",
                "max_media_preprocessing_bytes": 0,
                "max_tokenize_tokens": 4096,
                "max_completion_prompts": 5,
                "api_key": "env-key",
                "engine_ready_timeout_secs": 1800,
            },
        ),
        # Off values are passed too; unset values are left out.
        (
            [],
            {
                "VLLM_SERVER_DEV_MODE": "0",
                "VLLM_ENABLE_COHERE_API": "0",
                "VLLM_ENABLE_RESPONSES_API_STORE": "0",
                "VLLM_USE_MODELSCOPE": "false",
                "VLLM_ENFORCE_STRICT_TOOL_CALLING": "False",
                "VLLM_MEDIA_URL_ALLOW_REDIRECTS": "0",
                "VLLM_MEDIA_CACHE": "",
                "VLLM_MAX_TOKENIZE_TOKENS": " ",
                "VLLM_API_KEY": "",
            },
            {
                "server_dev_mode": False,
                "enable_cohere_api": False,
                "enable_responses_api_store": False,
                "use_modelscope": False,
                "enforce_strict_tool_calling": False,
                "media_url_allow_redirects": False,
            },
        ),
        # The CLI flag takes precedence over the environment variable.
        (
            ["--api-key", "cli-key", "--max-tokenize-tokens", "10"],
            {"VLLM_API_KEY": "env-key", "VLLM_MAX_TOKENIZE_TOKENS": "4096"},
            {"api_key": ["cli-key"], "max_tokenize_tokens": 10},
        ),
    ],
)
def test_rust_frontend_receives_resolved_env_settings(
    monkeypatch, cli_args, env, expected
):
    """Settings Python reads from environment variables reach --args-json as
    `vllm.envs` resolves them."""
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import _RUST_FRONTEND_ENV_ARGS, RustFrontendProcessManager

    for name in _RUST_FRONTEND_ENV_ARGS.values():
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", *cli_args]
    )

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    popen_calls = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append(cmd)
        return _FakeProc()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
        RustFrontendProcessManager(
            binary_path="/nonexistent/vllm-rs",
            sock=sock,
            args=args,
            input_listener=input_listener,
            output_listener=output_listener,
            engine_start_index=0,
            engine_count=1,
            data_parallel_size=1,
        )
    finally:
        sock.close()

    [cmd] = popen_calls
    args_json = json.loads(cmd[cmd.index("--args-json") + 1])
    forwarded = {
        key: args_json[key] for key in _RUST_FRONTEND_ENV_ARGS if key in args_json
    }
    assert forwarded == expected


@pytest.mark.parametrize(
    ("cli_args", "env", "expected"),
    [
        ([], None, None),  # neither set: key absent
        (["--skip-model-name-validation"], "0", True),  # flag wins over env 0
        ([], "1", True),  # deprecated env alone still works
    ],
)
def test_rust_frontend_args_resolve_skip_model_name_validation(
    monkeypatch, disable_log_dedup, caplog_vllm, cli_args, env, expected
):
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    if env is None:
        monkeypatch.delenv("VLLM_SKIP_MODEL_NAME_VALIDATION", raising=False)
    else:
        monkeypatch.setenv("VLLM_SKIP_MODEL_NAME_VALIDATION", env)

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", *cli_args]
    )
    result = rust_frontend_args(args, None)

    assert result.get("skip_model_name_validation") == expected
    assert any(
        "VLLM_SKIP_MODEL_NAME_VALIDATION" in m for m in caplog_vllm.messages
    ) == (env is not None)


@pytest.mark.parametrize(
    ("cli_args", "env", "expected"),
    [
        ([], None, None),  # neither set: key absent
        (["--keep-alive-on-engine-death"], "0", True),  # flag wins over env 0
        ([], "1", True),  # deprecated env alone still works
    ],
)
def test_rust_frontend_args_resolve_keep_alive_on_engine_death(
    monkeypatch, disable_log_dedup, caplog_vllm, cli_args, env, expected
):
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    if env is None:
        monkeypatch.delenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", raising=False)
    else:
        monkeypatch.setenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", env)

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", *cli_args]
    )
    result = rust_frontend_args(args, None)

    assert result.get("keep_alive_on_engine_death") == expected
    assert any(
        "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH" in m for m in caplog_vllm.messages
    ) == (env is not None)


def test_rust_frontend_parent_releases_listening_sockets(monkeypatch):
    """The parent's copies must not keep the ports listening once Rust has them."""
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", "--grpc-port", "50051"]
    )

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    listeners = []
    for _ in range(2):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        s.listen()
        listeners.append(s)
    addresses = [s.getsockname() for s in listeners]
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", lambda *a, **kw: _FakeProc())
        RustFrontendProcessManager(
            binary_path="/nonexistent/vllm-rs",
            sock=listeners[0],
            args=args,
            input_listener=input_listener,
            output_listener=output_listener,
            engine_start_index=0,
            engine_count=1,
            data_parallel_size=1,
            grpc_sock=listeners[1],
        )
        for address in addresses:
            with pytest.raises(ConnectionRefusedError):
                socket.create_connection(address, timeout=1).close()
    finally:
        for s in listeners:
            s.close()


def test_rust_frontend_spawn_failure_cleans_up_listeners(tmp_path):
    """No child owns the listeners when Popen fails, so the parent removes them."""
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model"]
    )
    input_listener = make_zmq_listener(f"ipc://{tmp_path}/input.sock", zmq.ROUTER)
    output_listener = make_zmq_listener(f"ipc://{tmp_path}/output.sock", zmq.PULL)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(FileNotFoundError):
            RustFrontendProcessManager(
                binary_path=str(tmp_path / "missing-vllm-rs"),
                sock=sock,
                args=args,
                input_listener=input_listener,
                output_listener=output_listener,
                engine_start_index=0,
                engine_count=1,
                data_parallel_size=1,
            )
    finally:
        sock.close()

    for listener in (input_listener, output_listener):
        assert listener.socket.fileno() == -1
        assert not os.path.exists(listener.address.removeprefix("ipc://"))


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--enable-fault-tolerance"],
        ["--fault-tolerance-config", '{"engine_recovery_timeout_sec": 30}'],
    ],
)
def test_rust_frontend_forwards_fault_tolerance_flags(monkeypatch, cli_args):
    """Both --enable-fault-tolerance and --fault-tolerance-config enable FT in Rust."""
    import json
    import subprocess as subprocess_mod

    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.utils import RustFrontendProcessManager

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", "org/model", *cli_args]
    )

    class _FakeProc:
        pid = 4321
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    popen_calls = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append(cmd)
        return _FakeProc()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    input_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.ROUTER)
    output_listener = make_zmq_listener("tcp://127.0.0.1:0", zmq.PULL)
    try:
        monkeypatch.setattr(subprocess_mod, "Popen", fake_popen)
        RustFrontendProcessManager(
            binary_path="/nonexistent/vllm-rs",
            sock=sock,
            args=args,
            input_listener=input_listener,
            output_listener=output_listener,
            engine_start_index=0,
            engine_count=1,
            data_parallel_size=2,
        )
    finally:
        sock.close()

    [cmd] = popen_calls
    args_json = json.loads(cmd[cmd.index("--args-json") + 1])
    assert args_json["enable_fault_tolerance"] is True


@pytest.mark.parametrize("enable_fault_tolerance", [False, True])
def test_run_multi_api_server_coordinator_watch_under_fault_tolerance(
    monkeypatch, enable_fault_tolerance
):
    """Under FT, run_multi_api_server ignores DP Coordinator exit so the
    frontend stays alive to report engine status, while still shutting the
    coordinator down on exit."""
    import contextlib
    from types import SimpleNamespace

    import vllm.entrypoints.cli.serve as serve_mod
    import vllm.v1.engine.utils as engine_utils_mod

    class _FakeCoordinator:
        def __init__(self):
            self.shutdown_called = False

        def get_stats_publish_address(self):
            return "ipc:///tmp/fake-stats"

        def shutdown(self, timeout=None):
            self.shutdown_called = True

    class _FakeManager:
        def __init__(self, *args, **kwargs):
            self.processes = []
            self.shutdown_called = False

        def shutdown(self, timeout=None):
            self.shutdown_called = True

    fake_coord = _FakeCoordinator()
    fake_engine_manager = _FakeManager()
    wait_calls = []

    @contextlib.contextmanager
    def fake_launch_core_engines(*args, **kwargs):
        yield SimpleNamespace(
            engine_manager=fake_engine_manager,
            coordinator=fake_coord,
            addresses=SimpleNamespace(),
            tensor_queue=None,
            assign_kv_event_addresses=False,
            watched_frontend_processes=None,
        )

    fake_vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(otlp_traces_endpoint=None),
        parallel_config=SimpleNamespace(
            data_parallel_rank=0,
            data_parallel_size=2,
            data_parallel_size_local=1,
            local_engines_only=True,
            enable_fault_tolerance=enable_fault_tolerance,
        ),
        model_config=SimpleNamespace(),
        shutdown_timeout=5,
    )
    fake_engine_args = SimpleNamespace(
        disable_log_stats=True,
        _api_process_count=1,
        _api_process_rank=-1,
        mm_processor_cache_gb=0,
        create_engine_config=lambda usage_context: fake_vllm_config,
    )

    monkeypatch.setattr(serve_mod.envs, "VLLM_USE_RUST_FRONTEND", True)
    monkeypatch.setattr(serve_mod.envs, "VLLM_RUST_FRONTEND_PATH", "/fake/vllm-rs")
    monkeypatch.setattr(serve_mod, "warn_if_rust_frontend_stale", lambda path: None)
    monkeypatch.setattr(
        serve_mod, "setup_server", lambda args, reuse_port=False: ("127.0.0.1:0", None)
    )
    monkeypatch.setattr(
        serve_mod.vllm.AsyncEngineArgs,
        "from_cli_args",
        classmethod(lambda cls, args: fake_engine_args),
    )
    monkeypatch.setattr(
        serve_mod, "propagate_flash_late_interaction", lambda a, e: None
    )
    monkeypatch.setattr(serve_mod.Executor, "get_class", lambda cfg: object)
    monkeypatch.setattr(
        engine_utils_mod,
        "bind_engine_zmq_listeners",
        lambda cfg, n: SimpleNamespace(
            addresses=SimpleNamespace(),
            inputs=[object()],
            outputs=[object()],
        ),
    )
    monkeypatch.setattr(serve_mod, "launch_core_engines", fake_launch_core_engines)
    monkeypatch.setattr(serve_mod, "RustFrontendProcessManager", _FakeManager)
    monkeypatch.setattr(
        serve_mod,
        "wait_for_completion_or_failure",
        lambda **kwargs: wait_calls.append(kwargs),
    )
    monkeypatch.setattr(serve_mod.signal, "signal", lambda *args: None)

    args = SimpleNamespace(
        headless=False,
        api_server_count=1,
        grpc_port=None,
    )
    serve_mod.run_multi_api_server(args)

    [call] = wait_calls
    if enable_fault_tolerance:
        assert call["coordinator"] is None
    else:
        assert call["coordinator"] is fake_coord
    assert fake_coord.shutdown_called is True
    assert fake_engine_manager.shutdown_called is True
