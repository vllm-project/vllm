# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
import errno
import gc
import io
import pickle
import random
import threading
import time
import weakref
from types import SimpleNamespace
from typing import Any
from unittest import mock

import multiprocess as mp
import numpy as np
import pytest
import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators import (
    shm_broadcast,
    shm_event_queue,
    shm_tensor_arena,
)
from vllm.distributed.device_communicators.shm_broadcast import (
    MessageQueue,
    ShmRingBuffer,
    _rebuild_tensor,
    _reduce_tensor,
    check_shm_free_space,
)
from vllm.distributed.device_communicators.shm_tensor_arena import (
    ShmTensorArena,
    _ArenaPickler,
)
from vllm.distributed.utils import StatelessProcessGroup
from vllm.utils import host_memory
from vllm.utils.network_utils import get_open_port
from vllm.utils.system_utils import update_environment_variables
from vllm.utils.wait_slice import CONSTANT_BOUNDS, SliceBounds


@pytest.fixture
def stock_wait_backend(monkeypatch):
    """Keep tests of stock notification internals on the explicit opt-out."""
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", "stock")


def selects_futex(backend: str) -> bool:
    """Whether VLLM_SHM_WAIT_BACKEND=`backend` selects futex here; where futex
    can't run, auto falls back to stock and names the reason."""
    from vllm.distributed.device_communicators.shm_utils import resolve_shm_wait_backend

    mode, reason = resolve_shm_wait_backend(backend)
    assert mode == "futex" or backend == "stock" or reason
    return mode == "futex"


def require_futex(monkeypatch) -> None:
    """Select auto for a futex-only test. Where futex can't run here, check that
    auto fell back to stock with its reason, and skip the test."""
    from vllm.distributed.device_communicators.shm_utils import resolve_shm_wait_backend

    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", "auto")
    mode, reason = resolve_shm_wait_backend("auto")
    if mode != "futex":
        assert mode == "stock" and reason
        pytest.skip(f"auto selects stock here: {reason}")


def get_arrays(n: int, seed: int = 0) -> list[np.ndarray]:
    np.random.seed(seed)
    sizes = np.random.randint(1, 10_000, n)
    # on average, each array will have 5k elements
    # with int64, each array will have 40kb
    return [np.random.randint(1, 100, i) for i in sizes]


def distributed_run(fn, world_size, timeout=60, mp_context=None):
    """Run a function in multiple processes with proper error handling.

    Args:
        fn: Function to run in each process
        world_size: Number of processes to spawn
        timeout: Maximum time in seconds to wait for processes (default: 60)
        mp_context: Optional multiprocess context (e.g. `mp.get_context("spawn")`)
            for workers that must not inherit the parent's thread/CUDA state.

    """
    ctx = mp_context or mp
    number_of_processes = world_size
    processes = []
    master_port = str(get_open_port())
    for i in range(number_of_processes):
        env = {}
        env["RANK"] = str(i)
        env["LOCAL_RANK"] = str(i)
        env["WORLD_SIZE"] = str(number_of_processes)
        env["LOCAL_WORLD_SIZE"] = str(number_of_processes)
        env["MASTER_ADDR"] = "localhost"
        env["MASTER_PORT"] = master_port
        p = ctx.Process(target=fn, args=(env,))
        processes.append(p)
        p.start()

    # Monitor processes and fail fast if any process fails
    start_time = time.time()
    failed_processes = []

    # Wait for all processes, checking for failures
    while time.time() - start_time < timeout:
        all_done = True
        for i, p in enumerate(processes):
            if p.is_alive():
                all_done = False
            elif p.exitcode != 0:
                # Process failed
                failed_processes.append((i, p.exitcode))
                break

        if failed_processes or all_done:
            break
        time.sleep(0.1)  # Check every 100ms

    # Reap every child; failures can occur after the last polling iteration.
    failed_processes.clear()
    for i, p in enumerate(processes):
        if p.is_alive():
            p.kill()
        p.join()
        if p.exitcode != 0:
            failed_processes.append((i, p.exitcode))

    # Report failures
    if failed_processes:
        error_msg = "Distributed test failed:\n"
        for rank, status in failed_processes:
            error_msg += f"  Rank {rank}: Exit code {status}\n"
        raise AssertionError(error_msg)


def test_distributed_run_reports_timeout():
    with pytest.raises(AssertionError, match="Distributed test failed"):
        distributed_run(lambda _: time.sleep(60), world_size=1, timeout=0)


def worker_fn_wrapper(fn):
    # `mp.Process` cannot accept environment variables directly
    # so we need to pass the environment variables as arguments
    # and update the environment variables in the function
    def wrapped_fn(env):
        update_environment_variables(env)
        dist.init_process_group(backend="gloo")
        fn()

    return wrapped_fn


@worker_fn_wrapper
def worker_fn():
    rank = dist.get_rank()
    if rank == 0:
        port = get_open_port()
        ip = "127.0.0.1"
        dist.broadcast_object_list([ip, port], src=0)
    else:
        recv = [None, None]
        dist.broadcast_object_list(recv, src=0)
        ip, port = recv

    stateless_pg = StatelessProcessGroup.create(ip, port, rank, dist.get_world_size())

    for pg in [dist.group.WORLD, stateless_pg]:
        writer_rank = 2
        broadcaster = MessageQueue.create_from_process_group(
            pg, 40 * 1024, 2, writer_rank
        )
        if rank == writer_rank:
            seed = random.randint(0, 1000)
            dist.broadcast_object_list([seed], writer_rank)
        else:
            recv = [None]
            dist.broadcast_object_list(recv, writer_rank)
            seed = recv[0]

        if pg == dist.group.WORLD:
            dist.barrier()
        else:
            pg.barrier()

        # in case we find a race condition
        # print the seed so that we can reproduce the error
        print(f"Rank {rank} got seed {seed}")
        # test broadcasting with about 400MB of data
        N = 10_000
        if rank == writer_rank:
            arrs = get_arrays(N, seed)
            for x in arrs:
                broadcaster.broadcast_object(x)
                time.sleep(random.random() / 1000)
        else:
            arrs = get_arrays(N, seed)
            for x in arrs:
                y = broadcaster.broadcast_object(None)
                assert np.array_equal(x, y)
                time.sleep(random.random() / 1000)

        if pg == dist.group.WORLD:
            dist.barrier()
            print(f"torch distributed passed the test! Rank {rank}")
        else:
            pg.barrier()
            print(f"StatelessProcessGroup passed the test! Rank {rank}")


@pytest.mark.parametrize("backend", ["stock", "auto"])
def test_shm_broadcast(monkeypatch, backend):
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    distributed_run(worker_fn, 4)


@worker_fn_wrapper
def worker_fn_test_shutdown_busy():
    rank = dist.get_rank()
    writer_rank = 2
    message_queue = MessageQueue.create_from_process_group(
        dist.group.WORLD, 40 * 1024, 2, writer_rank
    )

    if not message_queue._is_writer:
        assert message_queue._spin_condition is not None
        # Put into busy mode
        message_queue._spin_condition.busy_loop_s = 9999

        shutdown_event = threading.Event()

        def shutdown_thread(mq, shutdown_event):
            shutdown_event.wait()
            mq.shutdown()

        threading.Thread(
            target=shutdown_thread, args=(message_queue, shutdown_event)
        ).start()

        with pytest.raises(TimeoutError):
            message_queue.dequeue(timeout=0.01)

        shutdown_event.set()

        with pytest.raises(RuntimeError, match="cancelled"):
            message_queue.dequeue(timeout=1)

        assert message_queue.shutting_down

    print(f"torch distributed passed the test! Rank {rank}")
    dist.barrier()


@pytest.mark.usefixtures("stock_wait_backend")
def test_message_queue_shutdown_busy(caplog_vllm):
    distributed_run(worker_fn_test_shutdown_busy, 4)
    print(caplog_vllm.text)


@worker_fn_wrapper
def worker_fn_test_shutdown_idle():
    rank = dist.get_rank()
    writer_rank = 2
    message_queue = MessageQueue.create_from_process_group(
        dist.group.WORLD, 40 * 1024, 2, writer_rank
    )

    if not message_queue._is_writer:
        assert message_queue._spin_condition is not None
        # Put into idle mode
        message_queue._spin_condition.last_read = 0

        shutdown_event = threading.Event()

        def shutdown_thread(mq, shutdown_event):
            shutdown_event.wait()
            mq.shutdown()

        threading.Thread(
            target=shutdown_thread, args=(message_queue, shutdown_event)
        ).start()

        with pytest.raises(TimeoutError):
            message_queue.dequeue(timeout=0.01)

        shutdown_event.set()

        with pytest.raises(RuntimeError, match="cancelled"):
            message_queue.dequeue(timeout=1)

        assert message_queue.shutting_down

    print(f"torch distributed passed the test! Rank {rank}")
    dist.barrier()


@pytest.mark.usefixtures("stock_wait_backend")
def test_message_queue_shutdown_idle():
    distributed_run(worker_fn_test_shutdown_idle, 4)


@worker_fn_wrapper
def worker_fn_test_idle_to_busy():
    rank = dist.get_rank()
    writer_rank = 2
    message_queue = MessageQueue.create_from_process_group(
        dist.group.WORLD, 40 * 1024, 2, writer_rank
    )

    message1 = "hello world"
    message2 = np.random.randint(1, 100, 100)
    assert message_queue._spin_condition is not None
    with mock.patch.object(
        message_queue._spin_condition, "wait", wraps=message_queue._spin_condition.wait
    ) as wrapped_wait:
        if not message_queue._is_writer:
            # Put into idle mode
            message_queue._spin_condition.last_read = 0

            # no messages, so expect a TimeoutError
            with pytest.raises(TimeoutError):
                message_queue.dequeue(timeout=0.01)
            # wait should only be called once while idle
            assert wrapped_wait.call_count == 1

            # sync with the writer and wait for message1
            dist.barrier()
            recv_message = message_queue.dequeue(timeout=5)
            assert recv_message == message1
            # second call to wait, with a message read, this puts in a busy spin
            assert wrapped_wait.call_count == 2

            # sync with the writer and wait for message2
            dist.barrier()
            recv_message = message_queue.dequeue(timeout=1)
            assert np.array_equal(recv_message, message2)
            # in busy mode, we expect wait to have been called multiple times
            assert wrapped_wait.call_count > 3
        else:
            # writer writes two messages in sync with the reader
            dist.barrier()
            # sleep delays the send to ensure reader enters the read loop
            time.sleep(0.1)
            message_queue.enqueue(message1)

            dist.barrier()
            time.sleep(0.1)
            message_queue.enqueue(message2)

    message_queue.shutdown()
    assert message_queue.shutting_down
    print(f"torch distributed passed the test! Rank {rank}")


@pytest.mark.usefixtures("stock_wait_backend")
def test_message_queue_idle_wake():
    distributed_run(worker_fn_test_idle_to_busy, 4)


@worker_fn_wrapper
def worker_fn_test_busy_to_idle():
    rank = dist.get_rank()
    writer_rank = 2
    message_queue = MessageQueue.create_from_process_group(
        dist.group.WORLD, 40 * 1024, 2, writer_rank
    )

    message1 = 12345
    message2 = list(range(3))
    assert message_queue._spin_condition is not None
    with mock.patch.object(
        message_queue._spin_condition, "wait", wraps=message_queue._spin_condition.wait
    ) as wrapped_wait:
        if not message_queue._is_writer:
            # Put into busy mode
            message_queue._spin_condition.busy_loop_s = 9999

            # sync with the writer and wait for message1
            dist.barrier()
            recv_message = message_queue.dequeue(timeout=1)
            assert recv_message == message1
            # in busy mode, we expect wait to have been called many times
            assert wrapped_wait.call_count > 1

            # simulate busy loop ending
            message_queue._spin_condition.busy_loop_s = 0
            # ensure we enter idle mode, then record call count
            with pytest.raises(TimeoutError):
                message_queue.dequeue(timeout=0.01)
            call_count = wrapped_wait.call_count

            # sync with the writer and wait for message2
            dist.barrier()
            recv_message = message_queue.dequeue(timeout=1)
            assert recv_message == message2

            # call to wait after idle should only happen once
            assert wrapped_wait.call_count == call_count + 1
        else:
            # writer writes two messages in sync with the reader
            dist.barrier()
            # sleep delays the send to ensure reader enters the read loop
            time.sleep(0.1)
            message_queue.enqueue(message1)

            dist.barrier()
            time.sleep(0.1)
            message_queue.enqueue(message2)

    message_queue.shutdown()
    assert message_queue.shutting_down
    print(f"torch distributed passed the test! Rank {rank}")


@pytest.mark.usefixtures("stock_wait_backend")
def test_message_queue_busy_to_idle():
    distributed_run(worker_fn_test_busy_to_idle, 4)


@worker_fn_wrapper
def worker_fn_tensor_broadcast():
    rank = dist.get_rank()
    writer_rank = 0
    message_queue = MessageQueue.create_from_process_group(
        dist.group.WORLD, 8 * 1024 * 1024, 4, writer_rank
    )

    # Both ranks construct the identical reference payload.
    torch.manual_seed(42)
    payload = {
        "mid": torch.randn(1024, 512),
        "nested": ["plain", 123, {"inner": torch.arange(5)}],
    }
    big = torch.randn(4096, 2048, dtype=torch.bfloat16)

    if rank == writer_rank:
        with mock.patch(
            "vllm.distributed.device_communicators.shm_broadcast._reduce_tensor",
            wraps=_reduce_tensor,
        ) as wrapped_reduce:
            message_queue.enqueue(payload)
            # Overflow is per message, not per tensor: send this separately.
            message_queue.enqueue(big)
        assert wrapped_reduce.call_count == 3
    else:
        with mock.patch.object(MessageQueue, "recv", wraps=MessageQueue.recv) as recv:
            received = message_queue.dequeue(timeout=30)
            recv.assert_not_called()
            received_big = message_queue.dequeue(timeout=30)
            recv.assert_called_once()
        assert torch.equal(received["mid"], payload["mid"])
        assert received["mid"].dtype == payload["mid"].dtype
        assert torch.equal(received_big, big)
        assert received_big.dtype == big.dtype
        assert torch.equal(received["nested"][2]["inner"], torch.arange(5))
        # Rebuilt tensors must be writable, like regular tensors.
        received["mid"] += 1.0
        received_big[0, 0] = 1.0

    dist.barrier()
    print(f"tensor broadcast passed the test! Rank {rank}")


def test_tensor_broadcast():
    distributed_run(worker_fn_tensor_broadcast, 2)


@pytest.mark.parametrize("kind", ["tensor", "numpy", "numpy_readonly"])
@pytest.mark.parametrize(
    "nbytes, overflow, num_oob",
    [
        pytest.param(1024 * 1024 - 2, False, 0, id="inline"),
        pytest.param(1024 * 1024, False, 1, id="shm_oob"),
        pytest.param(2 * 1024 * 1024, True, 1, id="overflow"),
    ],
)
def test_broadcast_retains_values_after_ring_reuse(kind, nbytes, overflow, num_oob):
    """Received data belongs to its consumer, not the next queue message."""
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=2 * 1024 * 1024,
        max_chunks=1,
        connect_ip="127.0.0.1",
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    writer.wait_until_ready()
    reader.wait_until_ready()
    array = np.full(nbytes // 2, 17, dtype=np.uint16)
    array.flags.writeable = kind != "numpy_readonly"
    payload = torch.from_numpy(array) if kind == "tensor" else array
    try:
        with (
            mock.patch.object(MessageQueue, "recv", wraps=MessageQueue.recv) as recv,
            mock.patch.object(pickle, "loads", wraps=pickle.loads) as loads,
        ):
            writer.enqueue(payload)
            received = reader.dequeue(timeout=5)
            received_oob = len(loads.call_args.kwargs["buffers"])
            # The spy must not keep the ring's memoryviews alive.
            loads.reset_mock()
            assert recv.call_count == int(overflow)
            assert received_oob == num_oob
        assert type(received) is type(payload)
        assert received.dtype == payload.dtype
        if isinstance(received, np.ndarray):
            assert received.flags.writeable == array.flags.writeable
        np.testing.assert_array_equal(received, array)
        for value in range(4):
            # Fit the replacement in SHM even when the original overflowed.
            writer.enqueue(np.full(512 * 1024, value, dtype=np.uint16))
            replacement = reader.dequeue(timeout=5)
            np.testing.assert_array_equal(replacement, value)
            np.testing.assert_array_equal(received, array)
        if array.flags.writeable:
            received[0] = 42
            assert array[0] == 17
    finally:
        reader.shutdown()
        writer.shutdown()


def _dumps_oob(obj) -> tuple[bytes, list]:
    """Pickle `obj` the same way `MessageQueue.enqueue` does: tensor
    dispatch table + out-of-band buffers >= 1MiB."""
    buffers = []

    def callback(buf: pickle.PickleBuffer) -> bool:
        raw = buf.raw()
        if raw.nbytes < 1024 * 1024:
            return True
        buffers.append(raw)
        return False

    bio = io.BytesIO()
    pickler = pickle.Pickler(
        bio, protocol=pickle.HIGHEST_PROTOCOL, buffer_callback=callback
    )
    pickler.dispatch_table = {torch.Tensor: _reduce_tensor}
    pickler.dump(obj)
    return bio.getvalue(), buffers


@pytest.mark.parametrize(
    "case",
    [
        "small",
        "mid",
        "bf16",
        "fp8",
        "empty",
        "scalar",
        "noncontig",
        "requires_grad",
        "conj",
        "param",
    ],
)
def test_tensor_pickle_roundtrip(case: str):
    tensor = {
        # Inlined in-band (< 1MiB) and out-of-band (>= 1MiB) buffers.
        "small": lambda: torch.randn(100, 10),
        "mid": lambda: torch.randn(1024, 512),
        # Dtypes numpy doesn't recognize.
        "bf16": lambda: torch.randn(512, 512, dtype=torch.bfloat16),
        "fp8": lambda: torch.randn(32, 32).to(torch.float8_e4m3fn),
        # Shape edge cases.
        "empty": lambda: torch.empty(0, 8),
        "scalar": lambda: torch.tensor(3.14),
        "noncontig": lambda: torch.randn(64, 64).t(),
        # These fall back to torch's default reducer.
        "requires_grad": lambda: torch.randn(8, 8, requires_grad=True),
        "conj": lambda: torch.randn(4, dtype=torch.complex64).conj(),
        "param": lambda: torch.nn.Parameter(torch.randn(4), requires_grad=False),
    }[case]()

    data, buffers = _dumps_oob({"tensor": tensor, "meta": list(range(10))})
    received = pickle.loads(data, buffers=buffers)["tensor"]

    assert received.shape == tensor.shape
    assert received.dtype == tensor.dtype
    if tensor.dtype == torch.float8_e4m3fn:
        assert torch.equal(received.view(torch.uint8), tensor.view(torch.uint8))
    else:
        assert torch.equal(received, tensor)
    assert received.requires_grad == tensor.requires_grad
    assert isinstance(received, type(tensor))
    if tensor.numel() and not tensor.requires_grad:
        # Rebuilt tensors must be writable, like regular tensors.
        received.view(-1)[0] = 1.0


@pytest.mark.parametrize("case", ["cuda", "requires_grad", "conj"])
def test_reduce_tensor_fallback(case: str):
    """Tensors the zero-copy reducer can't safely alias must fall back to
    torch's default reduction."""
    if case == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        tensor = torch.randn(4, device="cuda")
    elif case == "requires_grad":
        tensor = torch.randn(8, requires_grad=True)
    else:
        tensor = torch.randn(4, dtype=torch.complex64).conj()

    reduced = _reduce_tensor(tensor)
    assert reduced[0] is not _rebuild_tensor


@pytest.mark.parametrize("should_warn", [False, True])
def test_reader_timeout_caps_indefinite_waits(should_warn):
    with (
        mock.patch(
            "vllm.distributed.device_communicators.shm_broadcast."
            "SHM_READER_RECHECK_INTERVAL_MS",
            new=7,
        ),
        mock.patch(
            "vllm.distributed.device_communicators.shm_broadcast."
            "VLLM_RINGBUFFER_WARNING_INTERVAL",
            new=60,
        ),
    ):
        timeout = MessageQueue.ReadTimeoutWithWarnings(
            timeout=None, should_warn=should_warn
        )
        assert timeout.timeout_ms() == 7


@pytest.mark.usefixtures("stock_wait_backend")
def test_reader_rechecks_shm_after_idle_wait_timeout_without_notify():
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024 * 1024,
        max_chunks=1,
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    payload = 123
    poll_started = threading.Event()
    allow_timeout = threading.Event()
    result = {}

    def acquire_read_in_thread():
        try:
            with reader.acquire_read(indefinite=True) as buf:
                result["value"] = buf[0]
        except Exception as exc:
            result["exc"] = exc

    def poll_timeout(*, timeout: int | None = None):
        poll_started.set()
        assert allow_timeout.wait(timeout=5)
        return []

    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        assert reader._spin_condition is not None
        reader._spin_condition.last_read = 0
        reader._spin_condition.busy_loop_s = 0

        with (
            mock.patch(
                "vllm.distributed.device_communicators.shm_broadcast."
                "SHM_READER_RECHECK_INTERVAL_MS",
                new=50,
            ),
            mock.patch(
                "vllm.distributed.device_communicators.shm_broadcast."
                "VLLM_RINGBUFFER_WARNING_INTERVAL",
                new=60,
            ),
            mock.patch.object(
                reader._spin_condition.poller,
                "poll",
                side_effect=poll_timeout,
            ) as poll,
        ):
            read_thread = threading.Thread(target=acquire_read_in_thread, daemon=True)
            read_thread.start()
            assert poll_started.wait(timeout=5)
            with writer.acquire_write(timeout=0.1) as buf:
                buf[0] = payload
            allow_timeout.set()
            read_thread.join(timeout=5)

            assert not read_thread.is_alive()
            poll.assert_called_once_with(timeout=50)

        if "exc" in result:
            raise result["exc"]
        assert result["value"] == payload
        with writer.buffer.get_metadata(0) as metadata_buffer:
            assert metadata_buffer[0] == 1
            assert metadata_buffer[1] == 1
    finally:
        writer.shutdown()
        reader.shutdown()
        assert writer._spin_condition is not None
        assert reader._spin_condition is not None
        for socket in (
            writer.local_socket,
            writer._spin_condition.local_notify_socket,
            reader.local_socket,
            reader._spin_condition.local_notify_socket,
            reader._spin_condition.read_cancel_socket,
            reader._spin_condition.write_cancel_socket,
        ):
            socket.close(linger=0)


@pytest.mark.usefixtures("stock_wait_backend")
def test_busy_reader_consumes_write_notifications():
    """A reader that never goes idle must still service its notify socket,
    otherwise libzmq queues a command per notification and memory grows with
    every message read.
    """
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024,
        max_chunks=1,
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    assert reader._spin_condition is not None
    notify_socket = reader._spin_condition.local_notify_socket
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()

        writer.enqueue("payload")
        assert notify_socket.poll(timeout=5000)
        with mock.patch.object(shm_broadcast, "SHM_NOTIFY_POLL_INTERVAL_S", 0):
            assert reader.dequeue(timeout=5) == "payload"
        assert not notify_socket.poll(timeout=0)
    finally:
        writer.shutdown()
        reader.shutdown()


@pytest.mark.parametrize("backend", ["stock", "auto"])
def test_acquire_read_releases_slot_when_reader_raises(monkeypatch, backend):
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024 * 1024,
        max_chunks=1,
    )
    futex = selects_futex(backend)
    assert (writer.export_handle().event_handle is not None) == futex
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()

        writer.enqueue({"payload": "first"})

        with (
            pytest.raises(RuntimeError, match="reader failed"),
            reader.acquire_read(timeout=0.1),
        ):
            raise RuntimeError("reader failed")

        if not futex:
            # Stock keeps slot state in the ring metadata; the futex backend keeps
            # it in its control block, so only the reacquire below is common.
            with writer.buffer.get_metadata(0) as metadata_buffer:
                assert metadata_buffer[0] == 1
                assert metadata_buffer[1] == 1

        with writer.acquire_write(timeout=0.1) as buf:
            buf[0] = 0
    finally:
        writer.shutdown()
        reader.shutdown()


@pytest.mark.parametrize("backend", ["stock", "auto"])
def test_ring_slot_views_are_released_after_each_message(monkeypatch, backend):
    """On both wait backends every message's slot views are released: after
    traffic around the ring, its shared memory closes with no view left."""
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    writer = MessageQueue(1, 1, max_chunk_bytes=1024, max_chunks=2)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        for value in range(5):
            writer.enqueue({"value": value}, timeout=5)
            assert reader.dequeue(timeout=5) == {"value": value}
        with writer.acquire_write(timeout=5) as buf:
            buf[0] = 42
        with reader.acquire_read(timeout=5) as buf:
            assert buf[0] == 42
    finally:
        writer.shutdown()
        reader.shutdown()
    # BufferError here would mean a view of the ring was still exported.
    reader.buffer.shared_memory.close()
    writer.buffer.shared_memory.close()


@pytest.mark.parametrize("backend", ["stock", "auto"])
def test_readable_reports_pending_message_without_consuming(monkeypatch, backend):
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024 * 1024,
        max_chunks=2,
    )
    assert (writer.export_handle().event_handle is not None) is selects_futex(backend)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()

        assert not reader.readable()
        writer.enqueue("first")
        writer.enqueue("second")
        # Checking readability doesn't consume the message.
        assert reader.readable()
        assert reader.readable()
        assert reader.dequeue(timeout=5) == "first"
        assert reader.readable()
        assert reader.dequeue(timeout=5) == "second"
        assert not reader.readable()

        reader.shutdown()
        with pytest.raises(RuntimeError, match="cancelled"):
            reader.readable()
    finally:
        writer.shutdown()
        reader.shutdown()


@pytest.mark.parametrize("backend", ["stock", "auto"])
def test_spin_until_readable_returns_on_each_condition(monkeypatch, backend):
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024 * 1024,
        max_chunks=2,
    )
    assert (writer.export_handle().event_handle is not None) is selects_futex(backend)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        far_future = time.monotonic() + 60

        # None of these would return before the deadline if the condition failed.
        reader.spin_until_readable(["input"], far_future)
        reader.spin_until_readable([], time.monotonic())
        assert not reader.readable()

        threading.Timer(0.05, writer.enqueue, args=("message",)).start()
        reader.spin_until_readable([], far_future)
        assert reader.readable()
        # Doesn't consume the message.
        assert reader.dequeue(timeout=5) == "message"
    finally:
        writer.shutdown()
        reader.shutdown()


def test_spin_until_readable_sleeps_on_remote_socket():
    reader = mock.Mock(_is_local_reader=False, _is_remote_reader=True)
    MessageQueue.spin_until_readable(reader, [], time.monotonic() + 60)
    reader.remote_socket.poll.assert_called_once_with(
        timeout=shm_broadcast.REMOTE_POLL_WAIT_MS
    )
    reader.buffer.get_metadata.assert_not_called()


def test_readable_does_not_wait_on_remote_socket():
    reader = mock.Mock(
        shutting_down=False, _is_local_reader=False, _is_remote_reader=True
    )
    reader.remote_socket.poll.return_value = 0
    assert MessageQueue.readable(reader) is False
    reader.remote_socket.poll.assert_called_once_with(timeout=0)


def doorbell_input_queue():
    from vllm.distributed.device_communicators.shm_doorbell import (
        DoorbellQueue,
        new_doorbell,
    )

    doorbell = new_doorbell(fd=True)
    assert doorbell is not None, "vllm._shm_wait without a doorbell"
    return DoorbellQueue(doorbell)


def test_futex_reader_parks_until_message_or_input_with_doorbell(monkeypatch):
    """With a doorbell rung on every input, a futex-mode reader parks (no
    spinning) until a message is published, an input arrives or the deadline."""
    require_futex(monkeypatch)
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024 * 1024, max_chunks=2
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    inputs = doorbell_input_queue()
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        assert reader._event_queue is not None
        endpoint = reader._event_queue.endpoint
        far_future = time.monotonic() + 60

        def when_parked(post, *args):
            # Post only once the reader has announced its park.
            def run():
                deadline = time.monotonic() + 5
                while endpoint.snapshot()["reader_waiters"] == 0:
                    if time.monotonic() > deadline:
                        break
                    time.sleep(0.001)
                post(*args)

            thread = threading.Thread(target=run)
            thread.start()
            return thread

        inputs.put("early")  # already pending: returns without parking
        reader.spin_until_readable(inputs.queue, far_future, inputs.doorbell)
        assert endpoint.stats()["parks"] == 0
        assert inputs.get_nowait() == "early"

        poster = when_parked(inputs.put, "input")
        reader.spin_until_readable(inputs.queue, far_future, inputs.doorbell)
        poster.join(5)
        assert inputs.get_nowait() == "input"
        assert not reader.readable()

        poster = when_parked(writer.enqueue, "message")
        reader.spin_until_readable(inputs.queue, far_future, inputs.doorbell)
        poster.join(5)
        assert reader.readable()
        assert reader.dequeue(timeout=5) == "message"

        reader.spin_until_readable(
            inputs.queue, time.monotonic() + 0.05, inputs.doorbell
        )
        assert not reader.readable() and not inputs.queue
        stats = endpoint.stats()
        # At most one park per wait that had to sleep (a post can land between
        # the announcement and the park); none spun or missed a wake.
        assert 1 <= stats["parks"] - stats["spurious"] <= 3
        assert stats["timeouts_with_work"] == 0
    finally:
        writer.shutdown()
        reader.shutdown()


def test_remote_reader_waits_for_message_or_input_with_doorbell():
    """A remote reader polls its socket and the doorbell's eventfd together
    until either is ready, instead of returning every REMOTE_POLL_WAIT_MS."""
    envs.disable_envs_cache()
    writer = MessageQueue(
        1, 0, max_chunk_bytes=1024, max_chunks=1, connect_ip="127.0.0.1"
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    inputs = doorbell_input_queue()
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        assert reader._is_remote_reader
        far_future = time.monotonic() + 60

        def when_polling(post, *args):
            # Post 50 ms after the reader armed the doorbell's eventfd for its poll.
            arms = inputs.doorbell.stats()["fd_arms"]

            def run():
                deadline = time.monotonic() + 5
                while inputs.doorbell.stats()["fd_arms"] == arms:
                    if time.monotonic() > deadline:
                        break
                    time.sleep(0.001)
                time.sleep(0.05)
                post(*args)

            thread = threading.Thread(target=run)
            thread.start()
            return thread

        poster = when_polling(inputs.put, "input")
        start = time.monotonic()
        reader.spin_until_readable(inputs.queue, far_future, inputs.doorbell)
        assert time.monotonic() - start >= 0.04
        poster.join(5)
        assert inputs.get_nowait() == "input"

        poster = when_polling(writer.enqueue, b"message")
        start = time.monotonic()
        reader.spin_until_readable(inputs.queue, far_future, inputs.doorbell)
        assert time.monotonic() - start >= 0.04
        poster.join(5)
        assert reader.readable()
        assert reader.dequeue(timeout=5) == b"message"
        assert inputs.doorbell.stats()["fd_writes"] == 1
    finally:
        reader.shutdown()
        writer.shutdown()


@pytest.fixture
def futex_queue_pair(monkeypatch, request):
    readers = request.param
    require_futex(monkeypatch)
    writer = MessageQueue(
        n_reader=readers,
        n_local_reader=readers,
        max_chunk_bytes=1024 * 1024,
        max_chunks=1,
    )
    # The handle carries the control's shared-memory name and its geometry.
    event_handle = writer.export_handle().event_handle
    assert event_handle is not None
    assert event_handle[1:] == (readers, 1)
    local = [
        MessageQueue.create_from_handle(writer.export_handle(), rank=rank)
        for rank in range(readers)
    ]
    try:
        writer.wait_until_ready()
        for reader in local:
            reader.wait_until_ready()
        yield writer, local
    finally:
        for reader in local:
            reader.shutdown()
        writer.shutdown()


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_shutdown_interrupts_reader(futex_queue_pair):
    """Shutdown cancels a parked acquire."""
    _, (reader,) = futex_queue_pair
    event_queue = reader._event_queue
    assert event_queue is not None
    result = {}

    def consume():
        try:
            result["value"] = reader.dequeue(timeout=5, indefinite=True)
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while event_queue.endpoint.snapshot()["reader_waiters"] != 1:
            assert time.monotonic() < deadline, "the reader never parked"
            time.sleep(0.001)
        reader.shutdown()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert isinstance(result.get("error"), RuntimeError)
        assert "cancelled" in str(result["error"])
    finally:
        reader.shutdown()
        thread.join(timeout=5)


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_reader_shutdown_ends_writer_waits(futex_queue_pair):
    """After a reader's shutdown(), the writer's next wait raises
    BrokenPipeError instead of waiting for its timeout."""
    writer, (reader,) = futex_queue_pair
    reader.shutdown()
    with pytest.raises(BrokenPipeError):
        writer.enqueue("after the reader's shutdown", timeout=5)


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_writer_shutdown_ends_reader_waits_after_draining(futex_queue_pair):
    """After the writer's shutdown(), a reader still takes what was published;
    its next wait then raises BrokenPipeError."""
    writer, (reader,) = futex_queue_pair
    writer.enqueue("published", timeout=5)
    writer.shutdown()
    assert reader.dequeue(timeout=5) == "published"
    assert reader.readable()  # The next dequeue does not wait: it raises.
    with pytest.raises(BrokenPipeError):
        reader.dequeue(timeout=5)


@pytest.mark.parametrize(
    "futex_queue_pair",
    [1, 2],
    indirect=True,
)
def test_futex_wakes_all_readers_across_ring_reuse(futex_queue_pair):
    """Every reader receives each publication after a one-slot ring wraps."""
    writer, readers = futex_queue_pair
    started = [threading.Event() for _ in readers]
    values: list[list[dict[str, int]]] = [[] for _ in readers]
    errors = []

    def consume(rank):
        started[rank].set()
        try:
            for _ in range(3):
                values[rank].append(readers[rank].dequeue(timeout=5, indefinite=True))
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=consume, args=(rank,), daemon=True)
        for rank in range(len(readers))
    ]
    for thread in threads:
        thread.start()
    try:
        assert all(event.wait(timeout=5) for event in started)
        for value in range(3):
            writer.enqueue({"value": value}, timeout=5)
        for thread in threads:
            thread.join(timeout=5)
        assert not any(thread.is_alive() for thread in threads)
        assert not errors
        assert values == [[{"value": i} for i in range(3)] for _ in readers]
    finally:
        for reader in readers:
            reader.shutdown()
        for thread in threads:
            thread.join(timeout=5)


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_producer_exception_does_not_publish(futex_queue_pair):
    """An aborted write leaves no message and does not consume ring capacity."""
    writer, (reader,) = futex_queue_pair
    with (
        pytest.raises(RuntimeError, match="producer failed"),
        writer.acquire_write(timeout=0) as buf,
    ):
        buf[0] = 123
        raise RuntimeError("producer failed")
    with pytest.raises(TimeoutError):
        reader.dequeue(timeout=0, indefinite=True)
    writer.enqueue({"value": "next"}, timeout=5)
    assert reader.dequeue(timeout=5) == {"value": "next"}


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_timeout_preserves_next_publication(futex_queue_pair):
    """A finite empty-queue timeout must not poison the next acquire."""
    writer, (reader,) = futex_queue_pair
    with pytest.raises(TimeoutError):
        reader.dequeue(timeout=0.01, indefinite=True)
    writer.enqueue({"value": "after timeout"}, timeout=5)
    assert reader.dequeue(timeout=5) == {"value": "after timeout"}


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_sub_millisecond_timeout_takes_a_ready_slot(futex_queue_pair):
    """A timeout under a millisecond still takes a slot that is already there,
    as the stock path does, and still times out when there is none."""
    writer, (reader,) = futex_queue_pair
    writer.enqueue("ready", timeout=5)
    assert reader.dequeue(timeout=0.0005) == "ready"
    with pytest.raises(TimeoutError):
        reader.dequeue(timeout=0.0005)
    # The writer's side: a free slot is taken; a full ring (one chunk) times out.
    writer.enqueue("free", timeout=0.0005)
    with pytest.raises(TimeoutError):
        writer.enqueue("full", timeout=0.0005)
    assert reader.dequeue(timeout=5) == "free"


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_timeouts_follow_the_stock_path(
    futex_queue_pair, monkeypatch, caplog_vllm
):
    """A timeout <= 0 is one look, as on the stock path; an infinite or very
    long one is no error; NaN is; a warning interval <= 0 turns the long-wait
    message off instead of raising."""
    writer, (reader,) = futex_queue_pair
    with pytest.raises(TimeoutError):
        reader.dequeue(timeout=-1)
    writer.enqueue("negative", timeout=-1)  # a free slot: the one look takes it
    with pytest.raises(TimeoutError):
        writer.enqueue("full", timeout=-1)
    assert reader.dequeue(timeout=-1) == "negative"
    writer.enqueue("infinite", timeout=float("inf"))
    assert reader.dequeue(timeout=float("inf")) == "infinite"
    # Longer than one native wait (1e9 s), with no warning slices.
    writer.enqueue("long", timeout=5)
    assert reader.dequeue(timeout=1e10, indefinite=True) == "long"
    with pytest.raises(ValueError, match="NaN"):
        reader.dequeue(timeout=float("nan"))
    monkeypatch.setattr(shm_broadcast, "VLLM_RINGBUFFER_WARNING_INTERVAL", 0)
    with pytest.raises(TimeoutError):
        reader.dequeue(timeout=0.01)
    assert not any(
        "No available shared memory broadcast block found" in record.message
        for record in caplog_vllm.records
    )


@pytest.mark.parametrize(
    ("code", "falls_back"),
    [(errno.ENOSYS, True), (errno.EPERM, True), (errno.EINVAL, False)],
    ids=["ENOSYS", "EPERM", "EINVAL"],
)
@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_waitv_unavailable_keeps_the_yielding_spin(
    monkeypatch, futex_queue_pair, code, falls_back
):
    """Without futex_waitv (ENOSYS: a kernel before 5.16; EPERM: a seccomp
    filter) an output wait falls back to the yielding spin, and later waits skip
    the doorbell park. Another error is raised."""
    _, (reader,) = futex_queue_pair
    monkeypatch.setattr(shm_broadcast, "_FUTEX_WAITV_USABLE", True)
    doorbell = mock.Mock()
    doorbell.value.return_value = 0
    endpoint = mock.Mock(wraps=reader._event_queue.endpoint)
    endpoint.wait_readable.side_effect = OSError(code, "futex_waitv")
    with mock.patch.object(reader._event_queue, "endpoint", endpoint):
        if not falls_back:
            with pytest.raises(OSError):
                reader.spin_until_readable([], time.monotonic() + 5, doorbell)
        else:
            for _ in range(2):
                reader.spin_until_readable([], time.monotonic() + 0.01, doorbell)
    assert shm_broadcast._FUTEX_WAITV_USABLE is not falls_back
    assert endpoint.wait_readable.call_count == 1


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_owed_overflow_payload_is_awaited_on_the_local_socket(
    monkeypatch, futex_queue_pair
):
    """A non-blocking dequeue can take an overflow marker before its payload
    lands on the local socket. The output wait then polls that socket: the
    doorbell park watches only the ring, which holds nothing more for it."""
    writer, (reader,) = futex_queue_pair
    monkeypatch.setattr(shm_broadcast, "_FUTEX_WAITV_USABLE", True)
    payload = b"A" * (2 * 1024 * 1024)  # over max_chunk_bytes: an overflow
    sends: list[tuple[Any, Any]] = []
    real_send = writer.local_socket.send_multipart
    writer.local_socket.send_multipart = lambda *a, **kw: sends.append((a, kw))
    try:
        writer.enqueue(payload)
    finally:
        writer.local_socket.send_multipart = real_send
    with pytest.raises(TimeoutError):
        reader.dequeue(timeout=0.0)
    assert reader._pending_overflow and len(sends) == 1

    doorbell = mock.Mock()
    doorbell.value.return_value = 0
    endpoint = mock.Mock(wraps=reader._event_queue.endpoint)
    endpoint.wait_readable.side_effect = AssertionError("parked on the ring")
    with mock.patch.object(reader._event_queue, "endpoint", endpoint):
        reader.spin_until_readable([], time.monotonic() + 5, doorbell)
        assert not reader.readable()
        args, kwargs = sends.pop()
        real_send(*args, **kwargs)
        deadline = time.monotonic() + 5
        while not reader.readable():
            assert time.monotonic() < deadline, "the payload never became readable"
            reader.spin_until_readable([], deadline, doorbell)
    endpoint.wait_readable.assert_not_called()
    assert reader.dequeue(timeout=5) == payload
    assert not reader._pending_overflow


@pytest.mark.parametrize(
    ("kv_role", "linger", "backend", "expected"),
    [
        ("kv_producer", None, "auto", (8, 35.0)),
        ("kv_both", None, "auto", (8, 35.0)),
        ("kv_consumer", None, "auto", None),
        (None, None, "auto", None),
        ("kv_producer", "off", "auto", None),
        ("kv_producer", None, "stock", None),
    ],
    ids=["producer", "both", "consumer", "no-kv", "opt-out", "stock-queue"],
)
def test_read_linger_default_on_only_for_kv_producer_or_kv_both_step_queue(
    monkeypatch, kv_role, linger, backend, expected
):
    """The worker arms its step-queue reader's linger by default only on a
    KV-producing instance (kv_producer or kv_both); kv_consumer and no-KV
    workers, the opt-out, stock queues and the worker's own response queue (a
    writer) keep the ordinary wait. Only a worker that may linger reads the
    slice policy."""
    from vllm.config import KVTransferConfig
    from vllm.v1.executor.multiproc_executor import WorkerProc

    envs.disable_envs_cache()
    # The default, auto, takes its slice from the slice policy: pin its bounds,
    # whatever this host's idle states are.
    calls = []

    def bounds():
        calls.append(None)
        return CONSTANT_BOUNDS

    monkeypatch.setattr(shm_event_queue, "default_slice_bounds", bounds)
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    if backend == "auto" and not selects_futex("auto"):
        expected = None  # auto selects stock here, and a stock queue never lingers
    if linger is None:
        monkeypatch.delenv("VLLM_SHM_READ_LINGER", raising=False)
    else:
        monkeypatch.setenv("VLLM_SHM_READ_LINGER", linger)
    kv = (
        None
        if kv_role is None
        else KVTransferConfig(kv_connector="NixlConnector", kv_role=kv_role)
    )
    vllm_config = SimpleNamespace(
        kv_transfer_config=kv, parallel_config=SimpleNamespace(nnodes_within_dp=1)
    )
    step = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=1
    )
    worker = SimpleNamespace(worker=SimpleNamespace(rank=0))
    try:
        WorkerProc._init_message_queues(worker, step.export_handle(), vllm_config)
        assert worker.rpc_broadcast_mq._read_linger == expected
        assert worker.worker_response_mq._read_linger is None
        may_linger = kv_role in ("kv_producer", "kv_both") and linger != "off"
        assert len(calls) == may_linger
    finally:
        for queue in (
            getattr(worker, "rpc_broadcast_mq", None),
            getattr(worker, "worker_response_mq", None),
            step,
        ):
            if queue is not None:
                queue.shutdown()


# Bounds a 16 ms deepest idle state with a 200 us exit would give.
POLICY_16MS = SliceBounds(0.008, 0.014, "a 16 ms deepest idle state")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, (8, 14.0)), ("auto", (8, 14.0)), ("off", None)],
    ids=["default", "auto", "off"],
)
def test_read_linger_auto_takes_the_slice_policy(monkeypatch, value, expected):
    """The linger's default, auto, is 8 of the slice policy's linger slices; off
    opts out."""
    envs.disable_envs_cache()
    monkeypatch.setattr(shm_event_queue, "default_slice_bounds", lambda: POLICY_16MS)
    if value is None:
        monkeypatch.delenv("VLLM_SHM_READ_LINGER", raising=False)
    else:
        monkeypatch.setenv("VLLM_SHM_READ_LINGER", value)
    assert shm_event_queue.parse_read_linger(envs.VLLM_SHM_READ_LINGER) == expected


def test_read_linger_slice_is_at_most_one_second(monkeypatch):
    """A deepest idle state long enough to give a linger slice over 1 s (7/8 of
    a residency over about 1.14 s) gets 1 s, the most Endpoint.acquire() takes,
    instead of every lingering read failing."""
    monkeypatch.setattr(
        shm_event_queue,
        "default_slice_bounds",
        lambda: SliceBounds(0.75, 1.75, "a 2 s deepest idle state"),
    )
    assert shm_event_queue.parse_read_linger("auto") == (8, 1000.0)


@pytest.mark.parametrize("futex_queue_pair", [1], indirect=True)
def test_futex_read_linger_ends_on_publication(futex_queue_pair):
    """A publication ends a linger slice at once. With none, the slices expire
    and the reader parks as before until the next publication wakes it."""
    writer, (reader,) = futex_queue_pair
    started = threading.Event()
    result = {}

    def consume():
        started.set()
        start = time.monotonic()
        try:
            result["value"] = reader.dequeue(timeout=5, indefinite=True)
        except Exception as exc:
            result["error"] = exc
        result["elapsed"] = time.monotonic() - start

    def read_after(delay_s: float, value: int):
        started.clear()
        result.clear()
        thread = threading.Thread(target=consume, daemon=True)
        thread.start()
        assert started.wait(timeout=5)
        time.sleep(delay_s)
        writer.enqueue({"value": value}, timeout=5)
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert "error" not in result
        assert result["value"] == {"value": value}

    event_queue = reader._event_queue
    assert event_queue is not None
    # One 1 s slice: the publication at ~0.1 s wakes the reader inside it.
    reader.set_read_linger((1, 1000.0))
    read_after(0.1, 1)
    assert result["elapsed"] < 0.9
    assert event_queue.linger_timeouts == 0
    # Two 20 ms slices expire first; the publication at ~0.3 s ends the park.
    reader.set_read_linger((2, 20.0))
    read_after(0.3, 2)
    assert event_queue.linger_timeouts == 2


@pytest.mark.parametrize("selection", [None, "stock"], ids=["default", "opt-out"])
def test_writer_handle_preserves_policy_for_attaching_reader(monkeypatch, selection):
    """An attaching reader follows its writer, not its own environment."""
    envs.disable_envs_cache()
    if selection is None:
        monkeypatch.delenv("VLLM_SHM_WAIT_BACKEND", raising=False)
    else:
        monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", selection)
    writer = MessageQueue(1, 1, max_chunk_bytes=1024, max_chunks=1)
    handle = writer.export_handle()
    futex = selection is None and selects_futex("auto")
    assert (handle.event_handle is not None) == futex
    monkeypatch.setenv(
        "VLLM_SHM_WAIT_BACKEND", "auto" if selection == "stock" else "stock"
    )
    reader = MessageQueue.create_from_handle(handle, rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        for value in range(3):
            writer.enqueue(value, timeout=5)
            assert reader.dequeue(timeout=5) == value
    finally:
        reader.shutdown()
        writer.shutdown()


@pytest.mark.parametrize(
    "nbytes, arena, readonly",
    [
        pytest.param(8192, False, False, id="inline-tensor"),
        pytest.param(1024 * 1024, False, False, id="shm-oob-tensor"),
        pytest.param(2 * 1024 * 1024, False, False, id="overflow-tensor"),
        pytest.param(8 * 1024 * 1024, True, False, id="tensor-arena"),
        pytest.param(1024 * 1024, False, True, id="readonly-numpy"),
    ],
)
def test_futex_payload_survives_ring_reuse(monkeypatch, nbytes, arena, readonly):
    """Real payloads retain their values without intercepting serialization."""
    require_futex(monkeypatch)
    writer = MessageQueue(
        1,
        1,
        max_chunk_bytes=2 * 1024 * 1024,
        max_chunks=1,
        enable_shm_tensor_arena=arena,
    )
    handle = writer.export_handle()
    assert (handle.tensor_arena_handle is not None) is arena
    reader = MessageQueue.create_from_handle(handle, rank=0)
    array = np.full(nbytes // 2, 17, dtype=np.uint16)
    array.flags.writeable = not readonly
    payload = array if readonly else torch.from_numpy(array)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        writer.enqueue(payload, timeout=5)
        received = reader.dequeue(timeout=5)
        assert type(received) is type(payload)
        assert received.dtype == payload.dtype
        if readonly:
            assert not received.flags.writeable
        np.testing.assert_array_equal(received, array)
        for value in range(4):
            writer.enqueue(torch.full((4096,), value), timeout=5)
            replacement = reader.dequeue(timeout=5)
            assert torch.equal(replacement, torch.full((4096,), value))
            np.testing.assert_array_equal(received, array)
        if not readonly:
            received[0] = 42
            assert array[0] == 17
    finally:
        reader.shutdown()
        writer.shutdown()


@pytest.mark.parametrize("n_local_reader", [0, 1], ids=["remote-only", "mixed"])
def test_futex_preserves_remote_payload_transport(monkeypatch, n_local_reader):
    """Futex controls local slots only; remote readers still receive bytes."""
    require_futex(monkeypatch)
    n_reader = n_local_reader + 1
    writer = MessageQueue(
        n_reader,
        n_local_reader,
        max_chunk_bytes=1024,
        max_chunks=1,
        connect_ip="127.0.0.1",
    )
    handle = writer.export_handle()
    assert (handle.event_handle is not None) is bool(n_local_reader)
    readers = [
        MessageQueue.create_from_handle(handle, rank=rank) for rank in range(n_reader)
    ]
    try:
        writer.wait_until_ready()
        for reader in readers:
            reader.wait_until_ready()
        for payload in (b"small", bytes(range(256)) * 16):
            writer.enqueue(payload, timeout=5)
            for reader in readers:
                assert reader.dequeue(timeout=5) == payload
    finally:
        for reader in readers:
            reader.shutdown()
        writer.shutdown()


def test_reader_in_reference_cycle_is_collected_without_blocking():
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024 * 1024,
        max_chunks=1,
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    reader.cycle = reader  # type: ignore[attr-defined]
    reader_ref = weakref.ref(reader)
    del reader

    collector = threading.Thread(target=gc.collect, daemon=True)
    collector.start()
    collector.join(timeout=10)

    assert not collector.is_alive()
    assert reader_ref() is None


def test_warning_logs(caplog_vllm):
    """Test that warning logs are emitted at VLLM_RINGBUFFER_WARNING_INTERVAL intervals
    when indefinite=False, and are not emitted when indefinite=True.
    """
    # Patch the warning log interval to every 1 ms during reads
    with mock.patch(
        "vllm.distributed.device_communicators.shm_broadcast.VLLM_RINGBUFFER_WARNING_INTERVAL",
        new=0.001,  # 1 ms
    ):
        writer = MessageQueue(
            n_reader=1,
            n_local_reader=1,
            max_chunk_bytes=1024 * 1024,  # 1MB chunks
            max_chunks=10,
        )
        reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
        writer.wait_until_ready()
        reader.wait_until_ready()

        # We should have at least one warning log here
        # "0 seconds" expected due to rounding of 1ms test interval
        with pytest.raises(TimeoutError):
            reader.dequeue(timeout=0.01, indefinite=False)
        assert any(
            "No available shared memory broadcast block found in 0 seconds"
            in record.message
            for record in caplog_vllm.records
        )
        caplog_vllm.clear()

        # We should have no warnings this time
        with pytest.raises(TimeoutError):
            reader.dequeue(timeout=0.01, indefinite=True)
        assert all(
            "No available shared memory broadcast block found in 0 seconds"
            not in record.message
            for record in caplog_vllm.records
        )

        # Clean up when done
        writer.shutdown()
        reader.shutdown()


def _fake_disk_usage(free_bytes: int):
    return SimpleNamespace(total=free_bytes, used=0, free=free_bytes)


def test_check_shm_free_space_raises_when_insufficient(tmp_path):
    with (
        mock.patch.object(
            shm_broadcast.shutil, "disk_usage", return_value=_fake_disk_usage(32 << 20)
        ),
        pytest.raises(RuntimeError, match="Insufficient space"),
    ):
        check_shm_free_space(240 << 20, shm_path=str(tmp_path))


def test_check_shm_free_space_passes_when_sufficient(tmp_path):
    with (
        mock.patch.object(
            shm_broadcast.shutil,
            "disk_usage",
            return_value=_fake_disk_usage(512 << 20),
        ),
        mock.patch.object(shm_broadcast, "check_cgroup_memory_available"),
    ):
        check_shm_free_space(240 << 20, shm_path=str(tmp_path))


def test_check_shm_free_space_skipped_when_path_missing(tmp_path):
    with mock.patch.object(shm_broadcast, "check_cgroup_memory_available"):
        check_shm_free_space(1 << 60, shm_path=str(tmp_path / "does-not-exist"))


def test_check_shm_free_space_checks_cgroup(tmp_path):
    with (
        mock.patch.object(
            shm_broadcast.shutil,
            "disk_usage",
            return_value=_fake_disk_usage(512 << 20),
        ),
        mock.patch.object(
            shm_broadcast, "check_cgroup_memory_available"
        ) as check_cgroup,
    ):
        check_shm_free_space(
            240 << 20,
            shm_path=str(tmp_path),
            allocation_name="SHM mmap",
        )

    check_cgroup.assert_called_once_with(
        240 << 20,
        "SHM mmap",
    )


def test_shm_ring_buffer_creation_checks_free_space():
    with (
        mock.patch.object(
            shm_broadcast.shutil, "disk_usage", return_value=_fake_disk_usage(1 << 20)
        ),
        mock.patch.object(shm_broadcast.os.path, "isdir", return_value=True),
        pytest.raises(RuntimeError, match="Insufficient space"),
    ):
        ShmRingBuffer(n_reader=1, max_chunk_bytes=24 * 1024 * 1024, max_chunks=10)


def test_shm_tensor_arena_creation_checks_free_space():
    """Like ShmRingBuffer, arena creation must fail fast with a clear error
    on an undersized /dev/shm instead of discovering the shortfall via a
    SIGBUS the first time a tensor is copied into pages past tmpfs capacity."""
    with (
        mock.patch.object(
            shm_broadcast.shutil, "disk_usage", return_value=_fake_disk_usage(1 << 20)
        ),
        mock.patch.object(shm_broadcast.os.path, "isdir", return_value=True),
        pytest.raises(RuntimeError, match="Insufficient space"),
    ):
        ShmTensorArena(n_reader=1, slot_bytes=256 << 20, n_slots=8)


def test_remote_subscribe_addr_unique_concurrent_writers(
    monkeypatch: pytest.MonkeyPatch,
):
    """Writers bind the remote socket to port 0 (kernel-assigned), so
    concurrent writers never race for the same probed port and the
    announced address is connectable.

    Pre-fix, the writer probed a port with get_open_port() and bound it
    afterwards; pinning the probe to one free port makes every writer
    bind the same port and fail deterministically on that code path,
    while the late-binding implementation never consults the probe."""
    from vllm.distributed.device_communicators import shm_broadcast

    colliding_port = get_open_port()
    monkeypatch.setattr(
        shm_broadcast, "get_open_port", lambda: colliding_port, raising=False
    )

    n_writers = 32
    queues: list[MessageQueue] = []
    lock = threading.Lock()

    def make_writer():
        q = MessageQueue(
            n_reader=1,
            n_local_reader=0,
            max_chunk_bytes=4096,
            max_chunks=2,
            connect_ip="127.0.0.1",
        )
        with lock:
            queues.append(q)

    threads = [threading.Thread(target=make_writer) for _ in range(n_writers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(queues) == n_writers
    addrs = [q.export_handle().remote_subscribe_addr for q in queues]
    assert all(addr and addr.startswith("tcp://") for addr in addrs)
    assert len(set(addrs)) == n_writers

    writer = queues[0]
    received = []

    def reader_main():
        reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
        reader.wait_until_ready()
        received.append(reader.dequeue())
        reader.remote_socket.close(linger=0)

    reader_thread = threading.Thread(target=reader_main)
    reader_thread.start()
    writer.wait_until_ready()
    writer.enqueue("ping")
    reader_thread.join(timeout=30)
    assert not reader_thread.is_alive()
    assert received == ["ping"]

    for q in queues:
        q.remote_socket.close(linger=0)


# --------------- ShmTensorArena (zero-copy tensor arena) tests ---------------


def _make_arena(n_reader: int = 2, slot_bytes: int = 4 << 20, n_slots: int = 3):
    """Writer arena plus attached per-reader arenas (same process)."""
    writer = ShmTensorArena(n_reader, slot_bytes, n_slots)
    readers = [
        ShmTensorArena(*writer.handle(), reader_rank=i)  # type: ignore[misc]
        for i in range(n_reader)
    ]
    return writer, readers


def _get_view(reader: ShmTensorArena, idx: int, ref: torch.Tensor) -> torch.Tensor:
    return reader.get_tensor(
        idx, ref.numel() * ref.element_size(), ref.dtype, tuple(ref.shape)
    )


def _drain(reader: ShmTensorArena) -> None:
    """Flush a reader's releases to completion. On the pinned path the first
    flush defers the release behind an H2D-completion event; the second flush
    retires it once the event has fired."""
    reader.flush_releases()
    if reader._deferred_releases:
        torch.accelerator.synchronize()
        reader.flush_releases()
    assert not reader._pending_release
    assert not reader._deferred_releases


def test_arena_zero_copy_roundtrip():
    writer, (r0, r1) = _make_arena(n_reader=2)
    src = torch.randn(400, 512)
    idx = writer.write_tensor(src)
    assert idx is not None
    a = _get_view(r0, idx, src)
    b = _get_view(r1, idx, src)
    assert torch.equal(a, src)
    assert torch.equal(b, src)
    assert a.dtype == src.dtype and a.shape == src.shape
    # Readers alias one shared mapping: a write through one reader's view is
    # visible through the other's (this is what "zero-copy" means here).
    a[0, 0] = 12345.0
    assert b[0, 0].item() == 12345.0
    del a, b


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_arena_dtype_roundtrip(dtype):
    """Dtypes numpy doesn't recognize traverse the arena's uint8 view path."""
    writer, (reader,) = _make_arena(n_reader=1)
    src = torch.randn(256, 256).to(dtype)
    idx = writer.write_tensor(src)
    assert idx is not None
    got = _get_view(reader, idx, src)
    assert got.dtype == dtype
    assert torch.equal(got.view(torch.uint8), src.view(torch.uint8))
    del got


def test_arena_slot_lifecycle():
    """A slot must not be reusable until EVERY reader has released it —
    the writer overwriting a slot a reader still consumes would corrupt data.
    Release is tied to the returned tensor's storage lifetime (`get_tensor`):
    a reader that still holds its view keeps the slot reserved even across
    repeated `flush_releases()` calls, not just until the "next" one."""
    writer, readers = _make_arena(n_reader=2, n_slots=3)
    t = torch.ones(1000)
    first = writer.write_tensor(t)
    views = [_get_view(r, first, t) for r in readers]
    # Fill the remaining slots; the arena is now exhausted.
    assert all(writer.write_tensor(t) is not None for _ in range(2))
    assert writer.write_tensor(t) is None  # exhausted -> caller falls back

    # Flushing while both readers still hold their view releases nothing:
    # the slot is only queued once the returned tensor's storage is freed.
    readers[0].flush_releases()
    readers[1].flush_releases()
    assert writer.write_tensor(t) is None

    # Dropping one reader's view queues its release; still not enough.
    views[0] = None
    _drain(readers[0])
    assert writer.write_tensor(t) is None
    # Once every reader has dropped (and released) its view, it's reused.
    views[1] = None
    _drain(readers[1])
    assert writer.write_tensor(t) == first


def test_arena_slot_not_released_while_tensor_retained_across_multiple_flushes():
    """A caller retaining the tensor across many `flush_releases()` calls
    (e.g. `prompt_embeds` across chunked-prefill steps) must keep its slot
    reserved the whole time, not just until the reader's next flush."""
    writer, (reader,) = _make_arena(n_reader=1, n_slots=2)
    t = torch.ones(1000)
    idx = writer.write_tensor(t)
    retained = _get_view(reader, idx, t)
    # Several flush cycles pass while the caller still holds `retained`.
    for _ in range(5):
        reader.flush_releases()
        assert reader._pending_release == []
    # The slot is still reserved: only the arena's other slot is available...
    assert writer.write_tensor(t) is not None
    assert writer.write_tensor(t) is None  # ...and now the arena is exhausted.
    # ...and the bytes the caller is reading are unchanged throughout.
    assert torch.equal(retained, t)
    # Only once the caller drops its reference is the slot released.
    del retained
    _drain(reader)
    assert writer.write_tensor(t) == idx


def test_arena_slot_not_released_while_view_retained():
    """A view/slice (or wrapper) sharing the returned tensor's storage keeps
    the slot reserved even after the original tensor object is dropped."""
    writer, (reader,) = _make_arena(n_reader=1, n_slots=1)
    t = torch.arange(1000, dtype=torch.float32)
    idx = writer.write_tensor(t)
    view = _get_view(reader, idx, t)[10:20].unsqueeze(0)
    param = torch.nn.Parameter(view, requires_grad=False)
    del view
    reader.flush_releases()
    assert reader._pending_release == []
    assert writer.write_tensor(t) is None
    assert torch.equal(param[0], t[10:20])
    del param
    assert reader._pending_release == [idx]
    _drain(reader)
    assert writer.write_tensor(t) == idx


def test_arena_release_survives_intervening_flush_from_another_tensor():
    """`flush_releases()` must clear `_pending_release` in place, never
    rebind it: a finalizer registered before a rebind would append into the
    now-orphaned old list and permanently leak its slot. Exercises the
    interleaving a long-lived `prompt_embeds` tensor sees once a
    shorter-lived tensor through the same reader triggers a flush first."""
    writer, (reader,) = _make_arena(n_reader=1, n_slots=2)
    t = torch.ones(1000)
    # `a` is long-lived: its finalizer is registered first, while
    # _pending_release is still the arena's original (empty) list object.
    idx_a = writer.write_tensor(t)
    a = _get_view(reader, idx_a, t)
    # `b` is short-lived and its finalizer is registered against that SAME
    # list object (nothing has flushed yet).
    idx_b = writer.write_tensor(t)
    b = _get_view(reader, idx_b, t)
    del b
    assert reader._pending_release == [idx_b]
    # This flush must not orphan `a`'s still-pending finalizer. `_drain`,
    # not a bare `flush_releases()` call: on the pinned fast path (real
    # CUDA present) the release is gated behind an event and may need a
    # second flush once it fires -- see `flush_releases`.
    _drain(reader)
    assert writer.write_tensor(t) == idx_b  # b's slot correctly reused.
    # `a` is dropped well after that intervening flush.
    del a
    assert reader._pending_release == [idx_a]
    _drain(reader)
    assert writer.write_tensor(t) == idx_a  # a's slot must NOT be leaked.


def test_arena_oversize_falls_back():
    writer, _ = _make_arena(n_reader=1, slot_bytes=1 << 20, n_slots=2)
    big = torch.empty((1 << 20) + 4096, dtype=torch.uint8)
    assert writer.write_tensor(big) is None


def _dumps_arena(obj, arena: ShmTensorArena) -> tuple[bytes, list, list[int]]:
    """Pickle `obj` the same way `MessageQueue.enqueue` does when an arena is
    attached: arena diversion first (reducer_override), then the tensor
    dispatch table, with out-of-band buffers >= 1MiB. Also returns the slot
    indices the arena actually wrote to, in write order."""
    buffers = []

    def callback(buf: pickle.PickleBuffer) -> bool:
        raw = buf.raw()
        if raw.nbytes < 1024 * 1024:
            return True
        buffers.append(raw)
        return False

    written: list[int] = []
    orig_write_tensor = arena.write_tensor

    def _spy_write_tensor(t):
        idx = orig_write_tensor(t)
        if idx is not None:
            written.append(idx)
        return idx

    bio = io.BytesIO()
    pickler = _ArenaPickler(bio, arena, buffer_callback=callback)
    pickler.dispatch_table = {torch.Tensor: _reduce_tensor}
    with mock.patch.object(arena, "write_tensor", side_effect=_spy_write_tensor):
        pickler.dump(obj)
    return bio.getvalue(), buffers, written


def test_arena_pickler_composes(monkeypatch):
    """Large contiguous tensors are diverted into the arena; everything the
    arena declines falls through to `_reduce_tensor` unchanged."""
    writer, (reader,) = _make_arena(n_reader=1)
    monkeypatch.setattr(shm_tensor_arena, "_ARENA_MIN_BYTES", 1 << 20)
    monkeypatch.setitem(
        shm_tensor_arena._TENSOR_ARENAS, reader.shared_memory.name, reader
    )
    big = torch.randn(1024, 1024)  # 4MiB -> diverted into the arena
    small = torch.randn(16, 16)  # 1KiB -> falls through to _reduce_tensor
    data, buffers, written = _dumps_arena({"big": big, "small": small}, writer)
    # The diverted tensor's bytes are in the arena, not the pickle stream.
    assert len(data) + sum(b.nbytes for b in buffers) < big.numel() * 4
    out = pickle.loads(data, buffers=buffers)
    assert torch.equal(out["big"], big)
    assert torch.equal(out["small"], small)
    # "big" is a zero-copy view of the reader's slot; "small" is not.
    (idx,) = written
    nbytes = big.numel() * big.element_size()
    slot_ptr = torch.frombuffer(reader._slot(idx, nbytes), dtype=torch.uint8).data_ptr()
    assert out["big"].data_ptr() == slot_ptr
    assert out["small"].data_ptr() != slot_ptr
    # Not yet queued for release: `out["big"]` is still alive (see get_tensor).
    assert reader._pending_release == []
    del out
    assert reader._pending_release == [idx]
    _drain(reader)


def test_arena_pickler_noncontig_falls_through(monkeypatch):
    writer, (reader,) = _make_arena(n_reader=1)
    monkeypatch.setattr(shm_tensor_arena, "_ARENA_MIN_BYTES", 1 << 20)
    monkeypatch.setitem(
        shm_tensor_arena._TENSOR_ARENAS, reader.shared_memory.name, reader
    )
    nc = torch.randn(2048, 1024)[:, ::2]  # non-contiguous, above threshold
    assert not nc.is_contiguous()
    data, buffers, written = _dumps_arena(nc, writer)
    out = pickle.loads(data, buffers=buffers)
    assert torch.equal(out, nc)
    # The arena never saw it: no slot consumed on the reader.
    assert written == []
    assert reader._pending_release == []
    del out


@pytest.mark.parametrize("case", ["requires_grad", "conj"])
def test_arena_pickler_excludes_requires_grad_and_conj(monkeypatch, case: str):
    """Tensors `_reduce_tensor` excludes (requires_grad, or an exotic
    conjugate-bit view that can't alias as uint8) must fall through the
    arena the same way, even when every other criterion qualifies."""
    writer, (reader,) = _make_arena(n_reader=1)
    monkeypatch.setattr(shm_tensor_arena, "_ARENA_MIN_BYTES", 1 << 20)
    monkeypatch.setitem(
        shm_tensor_arena._TENSOR_ARENAS, reader.shared_memory.name, reader
    )
    if case == "requires_grad":
        tensor = torch.randn(1024, 1024, requires_grad=True)  # 4MiB, above threshold
    else:
        tensor = torch.randn(600, 600, dtype=torch.complex64).conj()  # ~2.9MiB
    assert tensor.is_contiguous()
    assert tensor.numel() * tensor.element_size() >= shm_tensor_arena._ARENA_MIN_BYTES

    data, buffers, written = _dumps_arena(tensor, writer)
    # Declined by the arena -- no slot consumed -- and handled by
    # _reduce_tensor's identical exclusion instead.
    assert written == []
    out = pickle.loads(data, buffers=buffers)
    assert torch.equal(out, tensor)
    assert out.requires_grad == tensor.requires_grad


def test_arena_pickler_excludes_tensor_subclasses(monkeypatch):
    """`torch.nn.Parameter` is diverted via its own `_rebuild_arena_parameter`
    hook, which wraps an intermediate tensor it keeps no Python reference to.
    The slot must stay reserved while the Parameter is alive -- the
    `_pending_release` assertions below check this even though
    `type(out) is torch.nn.Parameter` alone would not."""
    writer, (reader,) = _make_arena(n_reader=1)
    monkeypatch.setattr(shm_tensor_arena, "_ARENA_MIN_BYTES", 1 << 20)
    monkeypatch.setitem(
        shm_tensor_arena._TENSOR_ARENAS, reader.shared_memory.name, reader
    )
    # requires_grad=False to isolate the subclass check from the (already
    # separately tested) requires_grad exclusion.
    param = torch.nn.Parameter(torch.randn(1024, 1024), requires_grad=False)
    assert type(param) is not torch.Tensor
    assert param.is_contiguous()
    assert param.numel() * param.element_size() >= shm_tensor_arena._ARENA_MIN_BYTES

    data, buffers, written = _dumps_arena(param, writer)
    # The Parameter itself is diverted directly (_ARENA_REBUILD_FNS routes
    # it to _rebuild_arena_parameter) -- Parameter.__reduce_ex__ never runs,
    # so there's no separate "inner" tensor diversion to speak of.
    assert written != []
    out = pickle.loads(data, buffers=buffers)
    # The outer Parameter's type identity survives.
    assert type(out) is torch.nn.Parameter
    assert torch.equal(out, param)
    assert out.requires_grad == param.requires_grad
    # Not yet queued for release: `out` still shares the slot's storage.
    assert reader._pending_release == []
    del out
    assert reader._pending_release == written
    _drain(reader)


def test_arena_unregisters_pinned_memory_on_del(monkeypatch):
    """A reader that cudaHostRegister-ed its mapping must cudaHostUnregister
    the same pointer before the mapping is closed; an unpinned arena must not
    unregister memory it never registered."""
    writer, (reader,) = _make_arena(n_reader=1)
    cudart = mock.MagicMock()
    cudart.cudaHostRegister.return_value = 0
    cudart.cudaHostUnregister.return_value = 0
    monkeypatch.setattr(
        shm_tensor_arena,
        "current_platform",
        SimpleNamespace(is_cuda_alike=lambda: True),
    )
    monkeypatch.setattr(host_memory, "_cudart", lambda: cudart)
    reader._ensure_pinned()
    assert reader._pinned
    ptr = cudart.cudaHostRegister.call_args.args[0]
    del reader
    cudart.cudaHostUnregister.assert_called_once_with(ptr)
    del writer  # never pinned -> no unregister
    cudart.cudaHostUnregister.assert_called_once()


def test_arena_failed_registration_drains_error(monkeypatch):
    """A failed cudaHostRegister leaves the arena pageable and clears the
    pending error, which the next kernel launch check would otherwise raise."""
    writer, (reader,) = _make_arena(n_reader=1)
    cudart = mock.MagicMock()
    cudart.cudaHostRegister.return_value = 712
    monkeypatch.setattr(
        shm_tensor_arena,
        "current_platform",
        SimpleNamespace(is_cuda_alike=lambda: True),
    )
    monkeypatch.setattr(host_memory, "_cudart", lambda: cudart)
    reader._ensure_pinned()
    assert not reader._pinned
    cudart.cudaGetLastError.assert_called_once_with()
    del reader, writer
    cudart.cudaHostUnregister.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_arena_event_gated_release():
    """On the pinned path a slot release is gated on an H2D-completion CUDA
    event: the writer must not see the reader's done flag until the async DMA
    sourced from the slot has been retired. Release is first queued once the
    caller drops the CPU-side view -- the realistic pattern: the view is only
    needed as the H2D source, while the GPU tensor is what's retained for the
    rest of the step."""
    writer, (reader,) = _make_arena(n_reader=1)
    reader._ensure_pinned()
    if not reader._pinned:
        pytest.skip("cudaHostRegister unavailable in this environment")
    src = torch.randn(512, 1024)
    idx = writer.write_tensor(src)
    view = _get_view(reader, idx, src)
    dev = view.to("cuda", non_blocking=True)
    # Not yet queued: this test still holds `view`.
    assert reader._pending_release == []
    del view
    assert reader._pending_release == [idx]
    reader.flush_releases()
    # Deferred behind the event, not applied eagerly.
    assert len(reader._deferred_releases) == 1
    with reader._meta(idx) as meta:
        assert meta[1] == 0
    torch.accelerator.synchronize()
    reader.flush_releases()
    assert reader._deferred_releases == []
    with reader._meta(idx) as meta:
        assert meta[1] == 1
    assert torch.equal(dev.cpu(), src)
    del dev


def test_tensor_arena_registry_is_weak_and_survives_shutdown():
    """`_TENSOR_ARENAS` must not keep an arena alive past its owning
    MessageQueue, but also must not be cleared by `shutdown()` -- which can
    run on a different thread than an in-flight `dequeue()` still
    reconstructing a tensor from that arena. A weak-value registry gets
    both: the entry survives `shutdown()` and vanishes only once
    unreferenced."""
    writer_mq = MessageQueue(n_reader=1, n_local_reader=1, enable_shm_tensor_arena=True)
    handle = writer_mq.export_handle()
    reader_mq = MessageQueue.create_from_handle(handle, rank=0)

    assert reader_mq.tensor_arena is not None
    name = reader_mq.tensor_arena.shared_memory.name
    assert shm_tensor_arena._TENSOR_ARENAS[name] is reader_mq.tensor_arena

    # shutdown() must NOT remove the entry: that would race with a
    # concurrent dequeue() still reconstructing a tensor from this arena.
    reader_mq.shutdown()
    assert shm_tensor_arena._TENSOR_ARENAS[name] is reader_mq.tensor_arena

    # Once nothing else references the arena, the registry entry vanishes
    # on its own.
    reader_mq.tensor_arena = None
    assert name not in shm_tensor_arena._TENSOR_ARENAS

    writer_mq.shutdown()


def test_create_from_handle_tolerates_arena_attach_failure():
    """If a reader's `ShmTensorArena.__init__` can't attach to the writer's
    segment (`FileNotFoundError`, e.g. deserialized on a different node),
    `create_from_handle` must not crash -- same deferred-failure convention
    as the sibling `ShmRingBuffer` path."""
    writer_mq = MessageQueue(n_reader=1, n_local_reader=1, enable_shm_tensor_arena=True)
    handle = writer_mq.export_handle()
    assert handle.tensor_arena_handle is not None
    n_reader, slot_bytes, n_slots, _real_name = handle.tensor_arena_handle
    bogus_handle = dataclasses.replace(
        handle,
        tensor_arena_handle=(
            n_reader,
            slot_bytes,
            n_slots,
            "vllm-arena-does-not-exist",
        ),
    )

    reader_mq = MessageQueue.create_from_handle(bogus_handle, rank=0)

    # Attach failed silently: the arena object exists but never got its
    # shared_memory attribute, and was never registered.
    assert reader_mq.tensor_arena is not None
    assert not hasattr(reader_mq.tensor_arena, "shared_memory")
    assert "vllm-arena-does-not-exist" not in shm_tensor_arena._TENSOR_ARENAS

    reader_mq.shutdown()
    writer_mq.shutdown()


@worker_fn_wrapper
def worker_fn_arena_broadcast():
    rank = dist.get_rank()
    writer_rank = 0
    if rank == writer_rank:
        message_queue = MessageQueue(
            1,
            1,
            local_reader_ranks=[1],
            max_chunk_bytes=8 * 1024 * 1024,
            enable_shm_tensor_arena=True,
        )
        handles: list[Any] = [message_queue.export_handle()]
        dist.broadcast_object_list(handles, src=writer_rank)
    else:
        handles = [None]
        dist.broadcast_object_list(handles, src=writer_rank)
        message_queue = MessageQueue.create_from_handle(handles[0], rank)
    message_queue.wait_until_ready()

    torch.manual_seed(42)
    payload = {
        # 16MiB: above the arena divert threshold (8MiB) -> arena slot.
        "huge": torch.randn(2048, 2048),
        # 2MiB: declined by the arena -> out-of-band _reduce_tensor path.
        "mid": torch.randn(1024, 512),
    }

    if rank == writer_rank:
        assert message_queue.tensor_arena is not None
        with mock.patch(
            "vllm.distributed.device_communicators.shm_broadcast._reduce_tensor",
            wraps=_reduce_tensor,
        ) as wrapped_reduce:
            message_queue.enqueue(payload)
        # "huge" was diverted into the arena before the dispatch table was
        # consulted; only "mid" went through _reduce_tensor.
        assert wrapped_reduce.call_count == 1
    else:
        received = message_queue.dequeue(timeout=30)
        assert torch.equal(received["huge"], payload["huge"])
        assert torch.equal(received["mid"], payload["mid"])
        # The huge tensor is a zero-copy view into the arena's shared memory
        # (not a copy received over the transport). Its slot is not yet
        # queued for release while `received` still holds the reference.
        arena = message_queue.tensor_arena
        assert arena is not None
        assert arena._pending_release == []
        huge_ptr = received["huge"].data_ptr()
        arena_base = torch.frombuffer(
            arena.shared_memory.buf, dtype=torch.uint8
        ).data_ptr()
        assert arena_base <= huge_ptr < arena_base + arena.total_bytes
        # Dropping the last reference to the slot's storage queues it for
        # release (see get_tensor).
        del received
        assert len(arena._pending_release) == 1

    dist.barrier()
    print(f"arena broadcast passed the test! Rank {rank}")


def test_arena_broadcast():
    # Spawn (not fork): by the time this test runs, the pytest process may be
    # multi-threaded / CUDA-initialized (earlier GPU tests), and a forked
    # child running the arena's slot memcpy can deadlock on inherited lock
    # state. Spawned workers start clean; the larger timeout absorbs their
    # interpreter + import startup.
    distributed_run(
        worker_fn_arena_broadcast,
        2,
        timeout=180,
        mp_context=mp.get_context("spawn"),
    )
