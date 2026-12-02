# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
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
import zmq

from vllm.distributed.device_communicators import shm_broadcast, shm_tensor_arena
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
from vllm.distributed.utils import StatelessProcessGroup, sched_yield
from vllm.utils.network_utils import get_open_port
from vllm.utils.system_utils import update_environment_variables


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


def test_shm_broadcast():
    distributed_run(worker_fn, 4)


@worker_fn_wrapper
def worker_fn_test_shutdown_busy():
    rank = dist.get_rank()
    writer_rank = 2
    message_queue = MessageQueue.create_from_process_group(
        dist.group.WORLD, 40 * 1024, 2, writer_rank
    )

    if not message_queue._is_writer:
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
    # Count parks on the notify socket: an idle reader parks once per wait,
    # a busy reader never parks, whether it spins in Python or natively.
    with mock.patch.object(
        message_queue._spin_condition,
        "poll_notify",
        wraps=message_queue._spin_condition.poll_notify,
    ) as parks:
        if not message_queue._is_writer:
            # This test counts waits under the fixed 1 s grace.
            message_queue._spin_condition.busy_loop_s = 1
            # Put into idle mode
            message_queue._spin_condition.last_read = 0

            # no messages, so expect a TimeoutError
            with pytest.raises(TimeoutError):
                message_queue.dequeue(timeout=0.01)
            # an idle reader parks once
            assert parks.call_count == 1

            # sync with the writer and wait for message1
            dist.barrier()
            recv_message = message_queue.dequeue(timeout=5)
            assert recv_message == message1
            # still idle: it parked once more, until the write woke it
            assert parks.call_count == 2

            # sync with the writer and wait for message2
            dist.barrier()
            recv_message = message_queue.dequeue(timeout=1)
            assert np.array_equal(recv_message, message2)
            # the read made it busy, so it waited without parking
            assert parks.call_count == 2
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
    # Count parks on the notify socket: a busy reader never parks, whether it
    # spins in Python or natively; an idle reader parks once per wait.
    with mock.patch.object(
        message_queue._spin_condition,
        "poll_notify",
        wraps=message_queue._spin_condition.poll_notify,
    ) as parks:
        if not message_queue._is_writer:
            # Put into busy mode
            message_queue._spin_condition.busy_loop_s = 9999

            # sync with the writer and wait for message1
            dist.barrier()
            recv_message = message_queue.dequeue(timeout=1)
            assert recv_message == message1
            # in busy mode, the reader waited without parking
            assert parks.call_count == 0

            # simulate busy loop ending
            message_queue._spin_condition.busy_loop_s = 0
            # ensure we enter idle mode, then record the park count
            with pytest.raises(TimeoutError):
                message_queue.dequeue(timeout=0.01)
            assert parks.call_count == 1
            call_count = parks.call_count

            # sync with the writer and wait for message2
            dist.barrier()
            recv_message = message_queue.dequeue(timeout=1)
            assert recv_message == message2

            # after idling, it parks once more, until the write wakes it
            assert parks.call_count == call_count + 1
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
        with mock.patch.object(message_queue, "recv", wraps=message_queue.recv) as recv:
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
            mock.patch.object(reader, "recv", wraps=reader.recv) as recv,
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
        for socket in (
            writer.local_socket,
            writer._spin_condition.local_notify_socket,
            reader.local_socket,
            reader._spin_condition.local_notify_socket,
            reader._spin_condition.read_cancel_socket,
            reader._spin_condition.write_cancel_socket,
        ):
            socket.close(linger=0)


def test_busy_reader_consumes_write_notifications():
    """A reader that never goes idle must still service its notify socket,
    otherwise libzmq queues a command per notification and memory grows with
    every message read. Readers without a native fence get a ping per write.
    """
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024,
        max_chunks=1,
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    notify_socket = reader._spin_condition.local_notify_socket
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        writer._wake_mode = reader._wake_mode = shm_broadcast._WAKE_PING

        writer.enqueue("payload")
        assert notify_socket.poll(timeout=5000)
        with mock.patch.object(shm_broadcast, "SHM_NOTIFY_POLL_INTERVAL_S", 0):
            assert reader.dequeue(timeout=5) == "payload"
        assert not notify_socket.poll(timeout=0)
    finally:
        writer.shutdown()
        reader.shutdown()


def _read_pair(reader, read_first, sent_second, latencies):
    assert reader.dequeue(timeout=5) == 1
    read_first.set()
    assert reader.dequeue(timeout=5) == 2
    latencies.append(time.monotonic() - sent_second[0])


@pytest.mark.parametrize(
    "wake_mode",
    [
        shm_broadcast._WAKE_PING,
        pytest.param(
            shm_broadcast._WAKE_PARKED_PING,
            marks=pytest.mark.skipif(
                shm_broadcast._full_fence is None,
                reason="needs the spinloop extension",
            ),
        ),
    ],
)
def test_back_to_back_writes_wake_a_parked_reader(wake_mode):
    """A write right after another must wake a reader that parked in between.

    The reader never busy-waits, so after each read it parks on the notify
    socket; the writer sends the second message as soon as the reader has
    entered its poll, well within zmq's ~1-3 ms flow-control window after the
    first. A dropped notification would leave the reader asleep until the
    recheck.
    """
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=4
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    latencies: list[float] = []
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        cond = reader._spin_condition
        cond.busy_loop_s = 0
        writer._wake_mode = reader._wake_mode = wake_mode
        poller = cond.poller
        assert poller is not None
        real_poll = poller.poll
        parked = threading.Event()
        first_read = [threading.Event()]

        def poll(*args, **kwargs):
            # Only a poll that starts after the first message was read counts:
            # that is the reader parked, waiting for the second.
            if first_read[0].is_set():
                parked.set()
            return real_poll(*args, **kwargs)

        poller.poll = poll
        with mock.patch.object(shm_broadcast, "SHM_READER_RECHECK_INTERVAL_MS", 2000):
            for _ in range(50):
                read_first = threading.Event()
                first_read[0] = read_first
                parked.clear()
                sent_second = [0.0]
                thread = threading.Thread(
                    target=_read_pair,
                    args=(reader, read_first, sent_second, latencies),
                    daemon=True,
                )
                thread.start()
                writer.enqueue(1)
                assert read_first.wait(timeout=5)
                assert parked.wait(timeout=5)  # the reader is in its poll now
                sent_second[0] = time.monotonic()
                writer.enqueue(2)
                thread.join(timeout=5)
                assert not thread.is_alive()
        assert max(latencies) < 0.5, f"slowest wake-up {max(latencies):.3f} s"
    finally:
        writer.shutdown()
        reader.shutdown()


def test_writer_ready_waits_for_notify_subscription():
    """wait_until_ready must not finish before the writer can notify a reader.

    A notification sent before the writer knows a reader's subscription is
    dropped, so a reader parked on its first message would sleep until the
    recheck. The reader here subscribes to the data socket first and to the
    notify socket only after the writer has had time to finish the handshake.
    """
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=2
    )
    handle = writer.export_handle()
    assert handle.local_subscribe_addr is not None
    assert handle.local_notify_addr is not None
    context = zmq.Context()
    data = context.socket(zmq.SUB)
    data.setsockopt_string(zmq.SUBSCRIBE, "")
    data.connect(handle.local_subscribe_addr)
    notify = context.socket(zmq.SUB)
    notify.setsockopt_string(zmq.SUBSCRIBE, "")
    ready = threading.Thread(target=writer.wait_until_ready, daemon=True)
    try:
        ready.start()
        ready.join(timeout=0.5)
        assert ready.is_alive(), "ready before the notify subscription arrived"
        notify.connect(handle.local_notify_addr)
        ready.join(timeout=5)
        assert not ready.is_alive()
        assert data.poll(timeout=5000)
        assert data.recv() == b"READY"
        writer._spin_condition.notify()
        assert notify.poll(timeout=5000)
    finally:
        writer.shutdown()
        for socket in (data, notify):
            socket.close(linger=0)
        context.term()


@pytest.mark.parametrize("has_fence", [True, False])
def test_writer_picks_wake_mode_every_reader_supports(monkeypatch, has_fence):
    """One reader without a native fence keeps every write pinging."""
    if has_fence and shm_broadcast._full_fence is None:
        pytest.skip("needs the spinloop extension")
    if not has_fence:
        monkeypatch.setattr(shm_broadcast, "_full_fence", None)
    writer = MessageQueue(
        n_reader=2, n_local_reader=2, max_chunk_bytes=1024, max_chunks=2
    )
    readers = [
        MessageQueue.create_from_handle(writer.export_handle(), rank=r) for r in (0, 1)
    ]
    try:
        threads = [threading.Thread(target=r.wait_until_ready) for r in readers]
        for t in threads:
            t.start()
        writer.wait_until_ready()
        for t in threads:
            t.join(timeout=5)
        want = (
            shm_broadcast._WAKE_PARKED_PING if has_fence else shm_broadcast._WAKE_PING
        )
        assert {writer._wake_mode} | {r._wake_mode for r in readers} == {want}
    finally:
        writer.shutdown()
        for r in readers:
            r.shutdown()


def _wait_parked(writer, rank: int, timeout_s: float = 5) -> bool:
    """Wait until reader `rank` has set its parked flag."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with writer.buffer.get_park_flags() as flags:
            if flags[rank]:
                return True
        sched_yield()
    return False


@pytest.mark.skipif(
    shm_broadcast._full_fence is None, reason="needs the spinloop extension"
)
def test_writer_pings_only_parked_readers():
    """A write pings the notify socket only while a reader is parked on it."""
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=4
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    cond = reader._spin_condition
    notify = cond.local_notify_socket
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        assert writer._wake_mode == shm_broadcast._WAKE_PARKED_PING

        writer.enqueue(1)
        assert not notify.poll(timeout=200), "pinged a reader that never parked"
        assert reader.dequeue(timeout=5) == 1

        cond.busy_loop_s = 0
        received = []
        thread = threading.Thread(
            target=lambda: received.append(reader.dequeue(timeout=5)), daemon=True
        )
        thread.start()
        assert _wait_parked(writer, 0), "reader never parked"
        sent = time.monotonic()
        writer.enqueue(2)
        thread.join(timeout=5)
        assert received == [2]
        assert time.monotonic() - sent < 0.5
        with writer.buffer.get_park_flags() as flags:
            assert flags[0] == 0, "reader left its parked flag set"
    finally:
        writer.shutdown()
        reader.shutdown()


@pytest.mark.skipif(
    shm_broadcast._full_fence is None, reason="needs the spinloop extension"
)
def test_parked_reader_rechecks_slot_after_setting_its_flag():
    """A slot written while the reader sets its flag is read without a ping.

    The writer here publishes the slot and skips the ping (no flag was set
    yet); the reader's re-check after its fence must still see the slot.
    """
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=2
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        cond = reader._spin_condition
        cond.busy_loop_s = 0
        real_fence = shm_broadcast._full_fence
        assert real_fence is not None

        def fence_after_write():
            # The reader's flag store is visible; publish the slot now, as a
            # writer that read the flags just before it would.
            with writer.acquire_write(timeout=1) as buf:
                buf[0] = 0
                buf[1:3] = (1).to_bytes(2, "big")
                payload = pickle.dumps("raced", protocol=pickle.HIGHEST_PROTOCOL)
                buf[3:7] = len(payload).to_bytes(4, "big")
                buf[7 : 7 + len(payload)] = payload
            real_fence()

        with (
            mock.patch.object(shm_broadcast, "_full_fence", fence_after_write),
            mock.patch.object(
                cond.poller,
                "poll",
                side_effect=AssertionError("polled although the slot was ready"),
            ),
        ):
            reader._park(timeout_ms=5000)
        assert reader.dequeue(timeout=1) == "raced"
    finally:
        writer.shutdown()
        reader.shutdown()


def test_overflow_payloads_survive_rapid_sends():
    """Every overflow payload reaches the reader intact and in order."""
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=4
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    sent = [np.full(64 * 1024, i, dtype=np.uint8) for i in range(64)]
    received: list[np.ndarray] = []
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        thread = threading.Thread(
            target=lambda: received.extend(reader.dequeue(timeout=10) for _ in sent),
            daemon=True,
        )
        thread.start()
        for array in sent:
            writer.enqueue(array, timeout=10)
        thread.join(timeout=30)
        assert not thread.is_alive()
        assert len(received) == len(sent)
        for want, got in zip(sent, received):
            np.testing.assert_array_equal(got, want)
    finally:
        writer.shutdown()
        reader.shutdown()


def _dequeue_error(reader) -> list[BaseException]:
    errors: list[BaseException] = []
    entered = threading.Event()

    def run():
        entered.set()
        try:
            reader.dequeue()
        except BaseException as e:
            errors.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert entered.wait(timeout=5)
    # Nothing is ever sent, so dequeue() ends up blocked on a data socket. A
    # shutdown before it gets there is caught too: the cancel ping stays
    # queued on the cancel socket and the wait returns at once.
    thread.join(timeout=0.05)
    assert thread.is_alive(), "dequeue returned before anything was sent"
    reader.shutdown()
    thread.join(timeout=5)
    assert not thread.is_alive(), "shutdown did not wake the blocked reader"
    return errors


def test_shutdown_wakes_remote_reader():
    """A remote reader blocked on its socket stops when shutdown() runs."""
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=0,
        max_chunk_bytes=1024,
        max_chunks=2,
        connect_ip="127.0.0.1",
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    ready = threading.Thread(target=reader.wait_until_ready, daemon=True)
    ready.start()
    writer.wait_until_ready()
    ready.join(timeout=5)
    try:
        errors = _dequeue_error(reader)
        assert len(errors) == 1 and str(errors[0]) == "cancelled"
    finally:
        writer.shutdown()


def test_shutdown_wakes_reader_waiting_for_overflow_payload():
    """A reader that took an overflow slot stops on shutdown() even if the
    payload never follows on local_socket."""
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=2
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        with writer.acquire_write() as buf:
            buf[0] = 1  # overflow; the payload is never sent
        errors = _dequeue_error(reader)
        assert len(errors) == 1 and str(errors[0]) == "cancelled"
    finally:
        writer.shutdown()


def test_remote_send_honours_the_enqueue_timeout(monkeypatch):
    """XPUB_NODROP blocks a send to a full remote pipe instead of dropping it,
    so enqueue(timeout=...) must still return within its timeout."""
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=0,
        max_chunk_bytes=1024,
        max_chunks=2,
        connect_ip="127.0.0.1",
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    ready = threading.Thread(target=reader.wait_until_ready, daemon=True)
    ready.start()
    writer.wait_until_ready()
    ready.join(timeout=5)
    try:

        def full_pipe(*args, **kwargs):
            raise zmq.Again

        monkeypatch.setattr(writer.remote_socket, "send_multipart", full_pipe)
        with pytest.raises(TimeoutError, match="remote readers"):
            writer.enqueue("dropped", timeout=0.05)
        assert writer.remote_socket.getsockopt(zmq.SNDTIMEO) == -1
        monkeypatch.undo()
        writer.enqueue("delivered", timeout=5)
        assert reader.dequeue(timeout=5) == "delivered"
    finally:
        writer.shutdown()
        reader.shutdown()


def test_overflow_send_honours_the_enqueue_timeout(monkeypatch):
    """A timed-out overflow send leaves the slot unpublished, so the reader
    is not left waiting for a payload that never comes."""
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=2
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()

        def full_pipe(*args, **kwargs):
            raise zmq.Again

        monkeypatch.setattr(writer.local_socket, "send_multipart", full_pipe)
        with pytest.raises(TimeoutError, match="local readers"):
            writer.enqueue(np.zeros(4096, dtype=np.uint8), timeout=0.05)
        assert writer.local_socket.getsockopt(zmq.SNDTIMEO) == -1
        assert not reader.readable(), "published a slot whose payload never came"
        monkeypatch.undo()
        sent = np.arange(4096, dtype=np.int32)
        writer.enqueue(sent, timeout=5)
        np.testing.assert_array_equal(reader.dequeue(timeout=5), sent)
    finally:
        writer.shutdown()
        reader.shutdown()


def test_remote_reader_in_reference_cycle_is_collected_without_blocking():
    """The remote reader's cancel sockets close with the rest at collection."""
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=0,
        max_chunk_bytes=1024,
        max_chunks=1,
        connect_ip="127.0.0.1",
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    reader.cycle = reader
    reader_ref = weakref.ref(reader)
    del reader

    collector = threading.Thread(target=gc.collect, daemon=True)
    collector.start()
    collector.join(timeout=10)

    assert not collector.is_alive()
    assert reader_ref() is None
    writer.shutdown()


def _spinloop_ext():
    return pytest.importorskip("vllm.spinloop", reason="needs the spinloop extension")


def test_spinloop_returns_at_its_timeout():
    """A predicate that never turns true returns False after the timeout."""
    spinloop = _spinloop_ext()
    flag = bytearray(8)
    start = time.monotonic()
    assert spinloop.spinloop(flag, lambda: False, timeout=0.05) is False
    # The extension times on CLOCK_MONOTONIC_RAW, time.monotonic on
    # CLOCK_MONOTONIC, so the two can disagree by a little.
    assert 0.045 <= time.monotonic() - start < 1.0


def test_spinloop_wakes_on_a_store_to_the_watched_bytes():
    """A store from another thread ends the wait well before its timeout."""
    spinloop = _spinloop_ext()
    flag = bytearray(8)
    timer = threading.Timer(0.02, flag.__setitem__, args=(0, 1))
    timer.start()
    start = time.monotonic()
    try:
        assert spinloop.spinloop(flag, lambda: flag[0] == 1, timeout=5) is True
    finally:
        timer.cancel()
    assert time.monotonic() - start < 1.0


def test_spinloop_propagates_callback_errors():
    spinloop = _spinloop_ext()

    def broken():
        raise ValueError("callback failed")

    with pytest.raises(ValueError, match="callback failed"):
        spinloop.spinloop(bytearray(8), broken, timeout=1)


def test_reader_watches_its_own_read_flag():
    """The bytes a hardware wait is armed on must include every byte
    `_is_readable` reads, or a store to the uncovered read flag never ends
    the wait."""
    writer = MessageQueue(n_reader=3, n_local_reader=3, max_chunk_bytes=1024)
    readers = [
        MessageQueue.create_from_handle(writer.export_handle(), rank=r)
        for r in range(3)
    ]
    try:
        for reader in readers:
            with (
                reader.buffer.get_metadata(0) as metadata_buffer,
                reader._watched_flags(metadata_buffer) as watched,
            ):
                assert len(watched) == reader.local_reader_rank + 2
                metadata_buffer[0] = 1
                metadata_buffer[reader.local_reader_rank + 1] = 0
                assert reader._is_readable(metadata_buffer)
                # The reader's own read flag is the last watched byte.
                watched[-1] = 1
                assert not reader._is_readable(metadata_buffer)
                metadata_buffer[0] = 0
                watched[-1] = 0
    finally:
        writer.shutdown()
        for reader in readers:
            reader.shutdown()


def test_spin_until_readable_waits_in_the_extension(monkeypatch):
    """With the extension on, the executor's reply wait is a bounded hardware
    wait on the reader's flags rather than a sched_yield loop, and still
    returns on each condition."""
    spinloop = _spinloop_ext()
    calls = []

    def recording_spinloop(buffer, callback, timeout):
        calls.append((len(buffer), timeout))
        return spinloop.spinloop(buffer, callback, timeout=timeout)

    monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", True)
    monkeypatch.setattr(shm_broadcast, "spinloop", recording_spinloop, raising=False)
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024 * 1024, max_chunks=2
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        # Spin for the whole wait, whatever the grace policy.
        reader._spin_condition.busy_loop_s = 9999
        far_future = time.monotonic() + 60

        reader.spin_until_readable(["input"], far_future)
        reader.spin_until_readable([], time.monotonic())
        assert calls == []

        start = time.monotonic()
        reader.spin_until_readable([], start + 0.05)
        assert 0.05 <= time.monotonic() - start < 1.0
        assert calls and all(
            n == 2 and timeout <= shm_broadcast.SPINLOOP_TIMEOUT_SECONDS
            for n, timeout in calls
        )

        threading.Timer(0.05, writer.enqueue, args=("message",)).start()
        reader.spin_until_readable([], far_future)
        assert reader.readable()
        assert reader.dequeue(timeout=5) == "message"
    finally:
        writer.shutdown()
        reader.shutdown()


@pytest.fixture
def adaptive_spin(monkeypatch):
    monkeypatch.setenv("VLLM_EXPERIMENTAL_SHM_BROADCAST_ADAPTIVE_SPIN", "1")


def test_adaptive_grace_follows_traffic(adaptive_spin):
    grace = shm_broadcast._AdaptiveSpinGrace()
    assert grace.adaptive
    # Seeded at the pivot: a 1 ms interval gives a 1 ms grace.
    assert grace.current() == pytest.approx(1e-3)
    fast = shm_broadcast._AdaptiveSpinGrace()
    slow = shm_broadcast._AdaptiveSpinGrace()
    for _ in range(50):
        fast.train(0.2e-3)
        slow.train(10e-3)
    # Faster traffic spins longer, slower parks sooner, within the bounds.
    assert fast.current() == pytest.approx(2e-3)
    assert slow.current() == pytest.approx(0.1e-3, rel=0.05)
    graces = []
    for interval in (0.0, 0.5e-3, 1e-3, 2e-3, 5e-3, 50e-3):
        g = shm_broadcast._AdaptiveSpinGrace()
        for _ in range(50):
            g.train(interval)
        graces.append(g.current())
    assert graces == sorted(graces, reverse=True)
    assert graces[0] == pytest.approx(2e-3)  # a zero interval clamps to MAX
    assert graces[-1] == pytest.approx(0.05e-3)  # MIN


def test_pinned_grace_ignores_traffic(adaptive_spin):
    grace = shm_broadcast._AdaptiveSpinGrace(0.0)
    for _ in range(50):
        grace.train(1e-6)
    assert not grace.adaptive and grace.current() == 0.0
    with pytest.raises(ValueError, match="busy_loop_s"):
        shm_broadcast._AdaptiveSpinGrace(-1.0)


def test_adaptive_grace_rejects_bad_tunables(monkeypatch):
    monkeypatch.setenv("VLLM_SHM_BROADCAST_ADAPTIVE_ALPHA", "0")
    with pytest.raises(ValueError, match="ALPHA"):
        shm_broadcast._AdaptiveSpinGrace()
    monkeypatch.setenv("VLLM_SHM_BROADCAST_ADAPTIVE_ALPHA", "0.25")
    monkeypatch.setenv("VLLM_SHM_BROADCAST_ADAPTIVE_MIN_GRACE_MS", "3")
    with pytest.raises(ValueError, match="MIN_GRACE_MS"):
        shm_broadcast._AdaptiveSpinGrace()


def test_adaptive_spin_is_opt_in(monkeypatch):
    """Without the switch, readers keep the fixed 1 s grace and writers keep
    yielding; an explicit busy_loop_s always pins the grace."""
    monkeypatch.delenv("VLLM_EXPERIMENTAL_SHM_BROADCAST_ADAPTIVE_SPIN", raising=False)
    writer = MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=1024)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        cond = reader._spin_condition
        assert not cond.adaptive and cond.busy_loop_s == 1.0
        assert writer._write_grace is None
        monkeypatch.setenv("VLLM_EXPERIMENTAL_SHM_BROADCAST_ADAPTIVE_SPIN", "1")
        cond.busy_loop_s = 0.25
        assert not cond.adaptive and cond.busy_loop_s == 0.25
    finally:
        writer.shutdown()
        reader.shutdown()


def test_reader_grace_counts_down_from_its_last_read(adaptive_spin):
    writer = MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=1024)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        cond = reader._spin_condition
        assert cond.adaptive
        cond.last_read = 100.0
        grace = cond.busy_loop_s
        assert cond.remaining_grace_s(100.0) == pytest.approx(grace)
        assert cond.remaining_grace_s(100.0 + grace / 2) == pytest.approx(grace / 2)
        assert cond.remaining_grace_s(100.0 + 2 * grace) == 0.0
    finally:
        writer.shutdown()
        reader.shutdown()


def test_native_spin_is_capped_by_the_remaining_grace(adaptive_spin, monkeypatch):
    """The reader's hardware wait never outlasts its grace, and is skipped
    once the grace is gone, so a short adaptive grace really parks."""
    timeouts = []

    def fake_spinloop(buffer, callback, timeout):
        timeouts.append(timeout)
        return False

    monkeypatch.setattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", True)
    monkeypatch.setattr(shm_broadcast, "spinloop", fake_spinloop, raising=False)
    writer = MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=1024)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        cond = reader._spin_condition
        # Pin a long grace so scheduling delays cannot use it up first, with
        # a known quarter of it left when the reader starts waiting.
        cond.busy_loop_s = 0.4
        cond.last_read = time.monotonic() - 0.3
        with pytest.raises(TimeoutError):
            reader.dequeue(timeout=0.01)
        assert timeouts and timeouts[0] <= 0.1
        timeouts.clear()
        cond.last_read = 0.0  # grace long gone
        with pytest.raises(TimeoutError):
            reader.dequeue(timeout=0.01)
        assert timeouts == []
    finally:
        writer.shutdown()
        reader.shutdown()


def test_adaptive_writer_parks_in_doubling_steps(adaptive_spin, monkeypatch):
    """Past its grace, a writer blocked on a reader sleeps 50 us, 100 us, ...
    up to VLLM_SHM_BROADCAST_WRITE_PARK_MAX_MS instead of yielding."""
    monkeypatch.setenv("VLLM_SHM_BROADCAST_WRITE_PARK_MAX_MS", "0.4")
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=1
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    sleeps: list[float] = []
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        writer.enqueue("held")  # the only block; the reader never reads it
        with (
            mock.patch.object(shm_broadcast.time, "sleep", sleeps.append),
            pytest.raises(TimeoutError),
        ):
            writer.enqueue("blocked", timeout=0.05)
        assert sleeps[:4] == pytest.approx([50e-6, 100e-6, 200e-6, 400e-6])
        assert sleeps and max(sleeps) == pytest.approx(400e-6)
        # A park never sleeps past the caller's timeout, even when the first
        # park step alone is far longer than it.
        monkeypatch.setattr(shm_broadcast, "_WRITE_PARK_MIN_S", 5.0)
        monkeypatch.setattr(writer, "_write_park_max_s", 10.0)
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            writer.enqueue("blocked", timeout=0.05)
        assert time.monotonic() - start < 1.0
    finally:
        writer.shutdown()
        reader.shutdown()


def test_adaptive_writer_uses_a_slot_freed_while_it_slept(adaptive_spin, monkeypatch):
    """A block freed during the writer's last sleep is used, not reported as
    a timeout, even if the sleep ran past the deadline."""
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=1
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        writer.enqueue("held")
        real_sleep = time.sleep

        def slow_sleep(seconds):
            # The reader frees the block while the writer sleeps past its
            # deadline.
            assert reader.dequeue(timeout=5) == "held"
            real_sleep(0.1)

        monkeypatch.setattr(writer._write_grace, "current", lambda: 0.0)
        monkeypatch.setattr(shm_broadcast.time, "sleep", slow_sleep)
        writer.enqueue("next", timeout=0.01)
        monkeypatch.undo()
        assert reader.dequeue(timeout=5) == "next"
    finally:
        writer.shutdown()
        reader.shutdown()


def test_writer_grace_trains_before_the_payload_copy(adaptive_spin):
    """The writer learns how long a block took to free, not how long the
    caller then spent writing into it."""
    writer = MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=1024)
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        grace = writer._write_grace
        assert grace is not None
        with mock.patch.object(grace, "train", wraps=grace.train) as train:
            with writer.acquire_write(timeout=1) as buf:
                # Trained before the caller copies its payload into `buf`.
                train.assert_called_once()
                buf[0] = 0
            train.assert_called_once()
    finally:
        writer.shutdown()
        reader.shutdown()


def test_adaptive_reader_with_a_tiny_grace_wakes_on_back_to_back_writes(
    adaptive_spin, monkeypatch
):
    """A reader that parks within a sub-millisecond grace of each read must
    still be woken by the next write, not by the 5 s recheck."""
    monkeypatch.setenv("VLLM_SHM_BROADCAST_ADAPTIVE_MAX_GRACE_MS", "0.05")
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024, max_chunks=4
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    latencies = []
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        assert reader._spin_condition.busy_loop_s <= 0.05e-3
        with mock.patch.object(shm_broadcast, "SHM_READER_RECHECK_INTERVAL_MS", 5000):
            for i in range(50):
                result: list = []
                thread = threading.Thread(
                    target=lambda out=result: out.append(reader.dequeue(timeout=10)),
                    daemon=True,
                )
                thread.start()
                assert _wait_parked(writer, 0), "reader never parked"
                sent = time.monotonic()
                writer.enqueue(i)
                thread.join(timeout=10)
                latencies.append(time.monotonic() - sent)
                assert result == [i]
        assert max(latencies) < 0.5, f"slowest wake-up {max(latencies):.3f} s"
    finally:
        writer.shutdown()
        reader.shutdown()


def test_adaptive_reply_wait_parks_past_the_grace(adaptive_spin):
    """The executor's reply wait spins only within the adaptive grace, then
    parks in short steps, and returns as soon as the reply lands or engine
    input arrives."""
    writer = MessageQueue(
        n_reader=1, n_local_reader=1, max_chunk_bytes=1024 * 1024, max_chunks=2
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        cond = reader._spin_condition
        cond.last_read = 0.0  # grace long gone
        far_future = time.monotonic() + 60
        with mock.patch.object(
            cond, "poll_notify", wraps=cond.poll_notify
        ) as poll_notify:
            # Parks in steps of at most REMOTE_POLL_WAIT_MS until the deadline.
            start = time.monotonic()
            reader.spin_until_readable([], start + 0.05)
            assert 0.04 <= time.monotonic() - start < 0.5
            parks = poll_notify.call_count
            assert parks > 1
        threading.Timer(0.05, writer.enqueue, args=("reply",)).start()
        start = time.monotonic()
        reader.spin_until_readable([], far_future)
        assert time.monotonic() - start < 1.0
        assert reader.readable()
        assert reader.dequeue(timeout=5) == "reply"
        # Engine input arriving mid-wait ends it within one park step.
        pending: list[str] = []
        threading.Timer(0.05, pending.append, args=("input",)).start()
        cond.last_read = 0.0
        start = time.monotonic()
        reader.spin_until_readable(pending, far_future)
        assert pending and time.monotonic() - start < 1.0
    finally:
        writer.shutdown()
        reader.shutdown()


def test_acquire_read_releases_slot_when_reader_raises():
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024 * 1024,
        max_chunks=1,
    )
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

        with writer.buffer.get_metadata(0) as metadata_buffer:
            assert metadata_buffer[0] == 1
            assert metadata_buffer[1] == 1

        with writer.acquire_write(timeout=0.1) as buf:
            buf[0] = 0
    finally:
        writer.shutdown()
        reader.shutdown()


def test_readable_reports_pending_message_without_consuming():
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024 * 1024,
        max_chunks=2,
    )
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


def test_spin_until_readable_returns_on_each_condition():
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=1024 * 1024,
        max_chunks=2,
    )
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
        SimpleNamespace(is_cuda_alike=lambda: True, cudart=lambda: cudart),
    )
    reader._ensure_pinned()
    assert reader._pinned
    ptr = cudart.cudaHostRegister.call_args.args[0]
    del reader
    cudart.cudaHostUnregister.assert_called_once_with(ptr)
    del writer  # never pinned -> no unregister
    cudart.cudaHostUnregister.assert_called_once()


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
