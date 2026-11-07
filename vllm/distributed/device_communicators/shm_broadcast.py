# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copyreg
import errno
import functools
import io
import math
import os
import pickle
import shutil
import sys
import threading
import time
import weakref
from collections.abc import Sized
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from pickle import PickleBuffer
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import zmq
from torch.distributed import ProcessGroup
from zmq import (
    IPV6,
    PUB,
    SUB,
    SUBSCRIBE,
    XPUB,
    XPUB_VERBOSE,
    Context,
)

import vllm.envs as envs
from vllm.distributed.device_communicators.shm_event_queue import (
    EventQueue,
    futex_selected,
)
from vllm.distributed.device_communicators.shm_utils import attach_shared_memory
from vllm.distributed.utils import StatelessProcessGroup, sched_yield
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.cpu_resource_utils import check_cgroup_memory_available
from vllm.utils.network_utils import (
    get_ip,
    get_open_zmq_inproc_path,
    get_open_zmq_ipc_path,
    is_valid_ipv6_address,
)

logger = init_logger(__name__)

SPINLOOP_EXT_ENABLED = False
if envs.VLLM_USE_SPINLOOP_EXT:
    try:
        from vllm.spinloop import spinloop

        SPINLOOP_EXT_ENABLED = True
    except ImportError:
        logger.warning(
            "spinloop extension could not be loaded, disabling VLLM_USE_SPINLOOP_EXT!"
        )
SPINLOOP_TIMEOUT_SECONDS = 0.1
# How long MessageQueue.spin_until_readable() sleeps on a remote reader's socket.
REMOTE_POLL_WAIT_MS = 1

# Doorbell waits on futex-mode queues use futex_waitv(2) (Linux >= 5.16). It is
# cleared on the first ENOSYS/EPERM; output waits then keep the yielding spin.
_FUTEX_WAITV_USABLE = True


def _disable_futex_waitv(error: OSError) -> None:
    global _FUTEX_WAITV_USABLE
    _FUTEX_WAITV_USABLE = False
    logger.info_once(
        "futex_waitv is unavailable (%s); output waits keep the yielding spin",
        errno.errorcode.get(error.errno or 0, error.errno),
        scope="process",
    )


if TYPE_CHECKING:
    from _typeshed import SizedBuffer

    from vllm.distributed.device_communicators.shm_tensor_arena import (
        ShmTensorArena,
    )

VLLM_RINGBUFFER_WARNING_INTERVAL = envs.VLLM_RINGBUFFER_WARNING_INTERVAL
# Cap on how long an idle reader parks before re-reading the authoritative SHM
# written-flag. Bounds lost-notify recovery latency to ~5s while the periodic
# wakeup stays negligible (one flag check per reader every 5s).
SHM_READER_RECHECK_INTERVAL_MS = 5000
# How often a busy reader polls its notify socket. CONFLATE keeps one message,
# but libzmq still queues an internal command per notification until the socket
# is polled, so a reader that never goes idle would grow without bound.
SHM_NOTIFY_POLL_INTERVAL_S = 2.0


from_bytes_big = functools.partial(int.from_bytes, byteorder="big")


# Memory fence for cross-process shared memory visibility.
# Required for correct producer-consumer synchronization when using
# shared memory without locks.
_memory_fence_lock = threading.Lock()


def memory_fence():
    """Full memory barrier for shared memory synchronization.

    Ensures all prior memory writes are visible to other processes before
    any subsequent reads. This is critical for lock-free producer-consumer
    patterns using shared memory.

    Implementation acquires and immediately releases a lock. Python's
    threading.Lock provides sequentially consistent memory barrier semantics
    across all major platforms (POSIX, Windows). This is a lightweight
    operation (~20ns) that guarantees:
    - All stores before the barrier are visible to other threads/processes
    - All loads after the barrier see the latest values
    """
    # Lock acquire/release provides full memory barrier semantics.
    # Using context manager ensures lock release even on exceptions.
    with _memory_fence_lock:
        pass


def to_bytes_big(value: int, size: int) -> bytes:
    return value.to_bytes(size, byteorder="big")


LONG_WAIT_TIME_LOG_MSG = (
    "No available shared memory broadcast block found "
    "in %d seconds. This typically happens "
    "when some processes are hanging or doing some "
    "time-consuming work (e.g. compilation, "
    "weight/kv cache quantization)."
)


class SpinCondition:
    """This class implements an interface similar to a threading.Condition. It
    allows a writer to notify readers to wake up and read from the shared memory
    buffer. This notification is done over a zmq socket.

    For optimal performance under load we don't want the readers to need to poll
    the zmq socket for every read. So the `wait` method here will return
    immediately when reads are frequent, and will only enter "idle mode" and
    await a notification on the zmq socket after a period of inactivity. This
    allows the readers to spin quickly, hence "SpinCondition".

    To support clean shutdown, a separate thread in the reader's process must be
    able to wake the reader so that it can exit. A separate cancel() method is
    implemented with an in-process socket to allow this interruption.
    """

    def __init__(
        self,
        is_reader: bool,
        context: zmq.Context,
        notify_address: str,
        busy_loop_s: float = 1,
    ):
        self.is_reader = is_reader

        if is_reader:
            # Time of last shm buffer read
            self.last_read = time.monotonic()
            # Time a busy reader last polled the notify socket
            self.last_notify_poll = self.last_read

            # Time to keep busy-looping on the shm buffer before going idle
            self.busy_loop_s = busy_loop_s

            # Readers subscribe to write notifications
            self.local_notify_socket: zmq.Socket = context.socket(SUB)
            # Set zmq.CONFLATE to only keep the last message that the socket
            # receives. This prevents us from piling up notification messages
            # under high load when we aren't polling the socket.
            self.local_notify_socket.setsockopt(zmq.CONFLATE, 1)
            # Subscribe to all messages on the socket
            self.local_notify_socket.setsockopt_string(SUBSCRIBE, "")
            self.local_notify_socket.connect(notify_address)

            # Readers require a process-local socket to poll for cancellation
            cancel_path = get_open_zmq_inproc_path()
            self.write_cancel_socket: zmq.Socket = context.socket(zmq.PAIR)
            self.write_cancel_socket.bind(cancel_path)
            self.read_cancel_socket: zmq.Socket = context.socket(zmq.PAIR)
            self.read_cancel_socket.connect(cancel_path)

            # Poller allows waiting on either `.notify()` or `.cancel()`
            self.poller = zmq.Poller()
            self.poller.register(self.read_cancel_socket, zmq.POLLIN)
            self.poller.register(self.local_notify_socket, zmq.POLLIN)
        else:
            # Writer side publishes write notifications
            self.local_notify_socket: zmq.Socket = context.socket(PUB)
            # Set high water mark to 1 - we don't need to send a massive amount of
            # pings during busy operation. PUB sockets will silently drop subsequent
            # messages after the high water mark is reached.
            self.local_notify_socket.setsockopt(zmq.SNDHWM, 1)
            self.local_notify_socket.bind(notify_address)

            self.last_read = 0
            self.busy_loop_s = 0
            self.read_cancel_socket = None
            self.write_cancel_socket = None
            self.poller = None

    def record_read(self):
        self.last_read = time.monotonic()
        if self.last_read - self.last_notify_poll >= SHM_NOTIFY_POLL_INTERVAL_S:
            self.last_notify_poll = self.last_read
            # poll() makes libzmq process the queued commands; a bare recv()
            # returns the pending message without doing so.
            if self.local_notify_socket.poll(timeout=0):
                self.local_notify_socket.recv(flags=zmq.NOBLOCK, copy=False)

    def cancel(self):
        # Sends cancellation ping that will cause the reader to wake up.
        # This is done from a monitor thread in the same process as the reader.
        if self.is_reader:
            logger.debug("Canceling waiting reads on SHM Buffer")
            self.write_cancel_socket.send(b"\x00")

    def wait(self, timeout_ms: int | None = None) -> None:
        """Wait for data on the shared memory buffer.

        Yields the scheduler then returns immediately if it has been less than
        self.busy_loop_s since the last read.

        Otherwise, enters idle mode and awaits a socket ping for at most
        `timeout_ms` milliseconds, or indefinitely if timeout_ms is None.
        """
        assert self.is_reader, "Only readers can wait"

        current_time = time.monotonic()
        if current_time <= self.last_read + self.busy_loop_s:
            sched_yield()
        else:
            events = dict(self.poller.poll(timeout=timeout_ms))

            if self.read_cancel_socket in events:
                logger.debug("Poller received cancel event")
            elif self.local_notify_socket in events:
                logger.debug("Poller received notify event")
                # Since zmq.CONFLATE is set, there will only be one notification
                # to read from the socket
                self.local_notify_socket.recv(flags=zmq.NOBLOCK, copy=False)
            else:
                logger.debug("Poller timed out")

    def notify(self):
        """Notifies all readers to wake up"""
        assert not self.is_reader, "Only writers can notify"
        self.local_notify_socket.send(b"\x00")


SHM_PATH = "/dev/shm"


def check_shm_free_space(
    required_bytes: int,
    shm_path: str = SHM_PATH,
    *,
    allocation_name: str = "shared-memory allocation",
) -> None:
    """Raise if SHM cannot fit a shared segment and log cgroup headroom.

    Args:
        required_bytes: Size of the shared-memory segment to be created.
        shm_path: Mount point backing POSIX shared memory; its filesystem
            check is skipped if absent.
        allocation_name: Human-readable name used in errors and logs.

    Raises:
        RuntimeError: If the SHM filesystem has insufficient space.

    """
    if os.path.isdir(shm_path):
        free_bytes = shutil.disk_usage(shm_path).free
        if required_bytes > free_bytes:
            mib = 1 << 20
            raise RuntimeError(
                f"Insufficient space in {shm_path} for {allocation_name}: "
                f"{required_bytes / mib:.0f} MiB required, "
                f"{free_bytes / mib:.0f} MiB free. Increase {shm_path} "
                "(e.g. --shm-size or --ipc=host)."
            )

    check_cgroup_memory_available(
        required_bytes,
        allocation_name,
    )


class ShmRingBuffer:
    def __init__(
        self,
        n_reader: int,
        max_chunk_bytes: int,
        max_chunks: int,
        name: str | None = None,
    ):
        """
        A shared memory ring buffer implementation for broadcast communication.
        Essentially, it is a queue where only one will `enqueue` and multiple
        will `dequeue`. The max size of each item, together with the max number
        of items that can be stored in the buffer are known in advance.
        In this case, we don't need to synchronize the access to
         the buffer.

        Buffer memory layout:
                  data                                 metadata
                    |                                      |
                    | (current_idx)                        | (current_idx)
                    v                                      v
        +-------------------------------+----------------------------------------+
        | chunk0 | chunk1 | ... | chunk | metadata0 | metadata1 | ... | metadata |
        +-------------------------------+----------------------------------------+
        | max_chunks x max_chunk_bytes  | max_chunks x (1 + n_reader) bytes      |

        metadata memory layout: each byte is a flag, the first byte is the written
        flag, and the rest are reader flags. The flags are set to 0 by default.
        +--------------+--------------+--------------+-----+--------------+
        | written_flag | reader0_flag | reader1_flag | ... | readerN_flag |
        +--------------+--------------+--------------+-----+--------------+

        The state of metadata is as follows:

        (case 1) 0???...???: the block is not written yet, cannot read, can write
        (case 2) 1000...000: the block is just written, can read, cannot write
        (case 3) 1???...???: the block is written and read by some readers, can read if not read, cannot write
        (case 4) 1111...111: the block is written and read by all readers, cannot read, can write

        State transition for readers:

        When a reader finds a block that it can read (case 2 or 3), it can yield the block for caller to read.
        Only after the caller finishes reading the block, the reader can mark the block as read.
        Readers only mark the block as read (from 0 to 1), the writer marks the block as ready to read (from 1 to 0).

        State transition for writer:

        When the writer writes to a block (case 1 or 4), it first resets the written flag to 0, converting either case
        to case 1. Then it can yield the block for caller to write. After the caller finishes writing the block, the writer
        can reset the reader flags to 0, and mark the block as written (from 0 to 1).
        NOTE: the order is important here, first reset the reader flags (so that we are still in case 1), then mark the block as written. The state transition is atomic. If we do it in the reverse order, it will go through case 3 and then back to case 2, and readers might read the intermediate case 3, which is not correct.

        During creation, `name` is None and the buffer is created. We can pass the
        created object to other processes by pickling it. The other processes will
        get the name of the shared memory and open it, so that they can access the
        same shared memory buffer.
        """  # noqa
        self.n_reader = n_reader
        self.metadata_size = 1 + n_reader
        self.max_chunk_bytes = max_chunk_bytes
        self.max_chunks = max_chunks
        self.total_bytes_of_buffer = (
            self.max_chunk_bytes + self.metadata_size
        ) * self.max_chunks
        self.data_offset = 0
        self.metadata_offset = self.max_chunk_bytes * self.max_chunks

        if name is None:
            # we are creating a buffer
            self.is_creator = True
            check_shm_free_space(self.total_bytes_of_buffer)
            self.shared_memory = shared_memory.SharedMemory(
                create=True, size=self.total_bytes_of_buffer
            )
            assert self.shared_memory.buf is not None, "Buffer was not created"
            # initialize the metadata section to 0
            with self.shared_memory.buf[self.metadata_offset :] as metadata_buffer:
                torch.frombuffer(metadata_buffer, dtype=torch.uint8).fill_(0)
        else:
            # we are opening an existing buffer
            self.is_creator = False
            try:
                self.shared_memory = attach_shared_memory(name)
                # See https://docs.python.org/3/library/multiprocessing.shared_memory.html
                # Some platforms allocate memory based on page size,
                # so the shared memory block size may be larger or equal
                # to the requested size. The size parameter is ignored
                # when attaching to an existing block.
                assert self.shared_memory.size >= self.total_bytes_of_buffer
            except FileNotFoundError:
                # we might deserialize the object in a different node
                # in this case, this object is not used,
                # and we should suppress the error
                pass

    def handle(self):
        return (
            self.n_reader,
            self.max_chunk_bytes,
            self.max_chunks,
            self.shared_memory.name,
        )

    def __reduce__(self):
        return (
            self.__class__,
            self.handle(),
        )

    def __del__(self):
        if hasattr(self, "shared_memory"):
            self.shared_memory.close()
            if self.is_creator:
                self.shared_memory.unlink()

    # Slot views are memoryviews: a with block releases the view.
    def get_data(self, current_idx: int) -> memoryview:
        start = self.data_offset + current_idx * self.max_chunk_bytes
        end = start + self.max_chunk_bytes
        assert self.shared_memory.buf is not None, "Buffer has been closed"
        return self.shared_memory.buf[start:end]

    def get_metadata(self, current_idx: int) -> memoryview:
        start = self.metadata_offset + current_idx * self.metadata_size
        end = start + self.metadata_size
        assert self.shared_memory.buf is not None, "Buffer has been closed"
        return self.shared_memory.buf[start:end]


def _rebuild_tensor(buf: Any, shape: tuple[int, ...], dtype_str: str) -> torch.Tensor:
    """Rebuild a tensor from an out-of-band pickle buffer.

    Counterpart of `_reduce_tensor`. Note that pickle passes the original
    buffer-providing object from `loads(buffers=...)` straight to this
    function (no `PickleBuffer` wrapper on the receiving side), so `buf` is
    a `zmq.Frame`, an owned `bytearray` from the shared-memory ring, or
    `bytes`/`bytearray` if the buffer was serialized in-band.
    """
    dtype = getattr(torch, dtype_str)
    assert isinstance(dtype, torch.dtype)
    if isinstance(buf, zmq.Frame):
        # ZMQ frames own their message memory independently of any context,
        # so the tensor can safely alias it with zero copies. The tensor's
        # storage keeps the frame (and thus its bytes) alive via a strong
        # reference for as long as the tensor is.
        try:
            return torch.frombuffer(buf, dtype=torch.uint8).view(dtype).view(shape)
        except ValueError:
            # Empty or read-only frame buffer; fall through to the copy path.
            pass
    # dequeue already owns SHM buffers. Copy other buffers to keep them writable.
    raw = buf if isinstance(buf, bytearray) else bytearray(buf)
    if not raw:
        assert 0 in shape
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(raw, dtype=torch.uint8).view(dtype).view(shape)


def _reduce_tensor(tensor: torch.Tensor):
    """Reduce a CPU tensor to a `PickleBuffer` for out-of-band pickling.

    `torch.Tensor.__reduce_ex__` copies the tensor bytes into the pickle
    byte stream via `torch.serialization` and never emits a `PickleBuffer`,
    which defeats the out-of-band buffer handling in `MessageQueue.enqueue`.
    This reducer instead exposes the tensor's memory directly, so large
    tensors (e.g. `prompt_embeds` in `SchedulerOutput`) traverse the queue
    without being copied into and back out of the pickled message.
    """
    if (
        tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and not tensor.requires_grad
    ):
        try:
            # The uint8 view exposes the raw bytes via the buffer protocol,
            # including for dtypes numpy doesn't recognize (bfloat16, fp8, ...).
            # reshape(-1) first so that 0-dim tensors can be viewed as well.
            raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
        except RuntimeError:
            # Exotic tensors (e.g. with the conjugate bit set) that don't
            # support aliasing views; let torch handle them.
            pass
        else:
            dtype_str = str(tensor.dtype).removeprefix("torch.")
            return _rebuild_tensor, (PickleBuffer(raw), tuple(tensor.shape), dtype_str)

    # Fall back to torch's default (copying) reduction.
    return tensor.__reduce_ex__(pickle.HIGHEST_PROTOCOL)


@dataclass(slots=True)
class Handle:
    local_reader_ranks: list[int] = field(default_factory=list)

    buffer_handle: tuple[int, int, int, str] | None = None
    local_subscribe_addr: str | None = None
    local_notify_addr: str | None = None
    remote_subscribe_addr: str | None = None
    remote_addr_ipv6: bool = False
    tensor_arena_handle: tuple[int, int, int, str] | None = None
    event_handle: tuple[str, int, int] | None = None


def _close_zmq(context: zmq.Context, sockets: list[zmq.Socket]) -> None:
    for socket in sockets:
        socket.close(linger=0)
    context.term()


class MessageQueue:
    def __init__(
        self,
        n_reader,  # number of all readers
        n_local_reader,  # number of local readers through shared memory
        local_reader_ranks: list[int] | None = None,
        # Default of 24MiB chosen to be large enough to accommodate grammar
        # bitmask tensors for large batches (1024 requests).
        max_chunk_bytes: int = 1024 * 1024 * 24,
        max_chunks: int = 10,
        connect_ip: str | None = None,
        enable_shm_tensor_arena: bool = False,
    ):
        if local_reader_ranks is None:
            local_reader_ranks = list(range(n_local_reader))
        else:
            assert len(local_reader_ranks) == n_local_reader
        self.n_local_reader = n_local_reader
        n_remote_reader = n_reader - n_local_reader
        self.n_remote_reader = n_remote_reader
        self.shutting_down = False
        # Before the ZMQ context, so that a failure here leaves nothing to close.
        self._event_queue = (
            EventQueue.create(n_local_reader, max_chunks)
            if n_local_reader > 0 and futex_selected()
            else None
        )
        self._read_linger: tuple[int, float] | None = None
        context = Context()

        self.tensor_arena: ShmTensorArena | None = None
        if n_local_reader > 0:
            # for local readers, we will:
            # 1. create a shared memory ring buffer to communicate small data
            # 2. create a publish-subscribe socket to communicate large data
            self.buffer = ShmRingBuffer(n_local_reader, max_chunk_bytes, max_chunks)

            # Zero-copy arena for large CPU tensors (see ShmTensorArena).
            # Local readers only: remote readers receive the pickled bytes
            # over a socket and cannot map the arena, so the substitution
            # would break them.
            if enable_shm_tensor_arena and n_remote_reader == 0:
                from vllm.distributed.device_communicators import shm_tensor_arena

                self.tensor_arena = shm_tensor_arena.ShmTensorArena(n_local_reader)

            # XPUB is very similar to PUB,
            # except that it can receive subscription messages
            # to confirm the number of subscribers
            self.local_socket = context.socket(XPUB)
            # set the verbose option so that we can receive every subscription
            # message. otherwise, we will only receive the first subscription
            # see http://api.zeromq.org/3-3:zmq-setsockopt for more details
            self.local_socket.setsockopt(XPUB_VERBOSE, True)
            local_subscribe_addr = get_open_zmq_ipc_path()
            logger.debug("Binding to %s", local_subscribe_addr)
            self.local_socket.bind(local_subscribe_addr)

            self.current_idx = 0

            # Create the notification side of the SpinCondition
            if self._event_queue is not None:
                local_notify_addr = None
                self._spin_condition = None
            else:
                local_notify_addr = get_open_zmq_ipc_path()
                self._spin_condition = SpinCondition(
                    is_reader=False, context=context, notify_address=local_notify_addr
                )
        else:
            self.buffer = None
            local_subscribe_addr = None
            self.local_socket = None
            self.current_idx = -1
            local_notify_addr = None
            self._spin_condition = None

        remote_addr_ipv6 = False
        if n_remote_reader > 0:
            # for remote readers, we will:
            # create a publish-subscribe socket to communicate large data
            if not connect_ip:
                connect_ip = get_ip()
            self.remote_socket = context.socket(XPUB)
            self.remote_socket.setsockopt(XPUB_VERBOSE, True)
            if is_valid_ipv6_address(connect_ip):
                self.remote_socket.setsockopt(IPV6, 1)
                remote_addr_ipv6 = True
                connect_ip = f"[{connect_ip}]"
            self.remote_socket.bind(f"tcp://{connect_ip}:0")
            last_endpoint = self.remote_socket.getsockopt(zmq.LAST_ENDPOINT)
            remote_subscribe_port = last_endpoint.decode().rsplit(":", 1)[1]
            remote_subscribe_addr = f"tcp://{connect_ip}:{remote_subscribe_port}"
        else:
            remote_subscribe_addr = None
            self.remote_socket = None

        self._is_writer = True
        self._is_local_reader = False
        self.local_reader_rank = -1
        # rank does not matter for remote readers
        self._is_remote_reader = False
        self._pending_overflow = False

        self.handle = Handle(
            event_handle=self._event_queue.handle if self._event_queue else None,
            local_reader_ranks=local_reader_ranks,
            buffer_handle=self.buffer.handle() if self.buffer is not None else None,
            local_subscribe_addr=local_subscribe_addr,
            local_notify_addr=local_notify_addr,
            remote_subscribe_addr=remote_subscribe_addr,
            remote_addr_ipv6=remote_addr_ipv6,
            tensor_arena_handle=(
                self.tensor_arena.handle() if self.tensor_arena is not None else None
            ),
        )
        self._close_zmq_on_collect(context)

        logger.debug("vLLM message queue communication handle: %s", self.handle)

    def _close_zmq_on_collect(self, context: zmq.Context) -> None:
        # pyzmq's Context.__del__ can block forever in term() when the context
        # and its sockets are collected in the same GC cycle, so the finalizer
        # keeps them alive and closes the sockets before terminating.
        sockets = [self.local_socket, self.remote_socket]
        if self._spin_condition is not None:
            sockets += [
                self._spin_condition.local_notify_socket,
                self._spin_condition.read_cancel_socket,
                self._spin_condition.write_cancel_socket,
            ]
        finalizer = weakref.finalize(
            self, _close_zmq, context, [s for s in sockets if s is not None]
        )
        finalizer.atexit = False  # type: ignore[misc]

    def export_handle(self) -> Handle:
        return self.handle

    @staticmethod
    def create_from_handle(handle: Handle, rank) -> "MessageQueue":
        self = MessageQueue.__new__(MessageQueue)
        self.handle = handle
        self._is_writer = False

        # Before the ZMQ context, so that a failure here leaves nothing to close.
        self._event_queue = None
        if handle.event_handle is not None and rank in handle.local_reader_ranks:
            self._event_queue = EventQueue.attach(
                handle.event_handle, handle.local_reader_ranks.index(rank)
            )
        self._read_linger = None
        context = Context()

        self.tensor_arena = None
        if rank in handle.local_reader_ranks:
            assert handle.buffer_handle is not None
            self.buffer = ShmRingBuffer(*handle.buffer_handle)
            self.current_idx = 0
            self.local_reader_rank = handle.local_reader_ranks.index(rank)
            self._is_local_reader = True
            self._is_remote_reader = False

            arena_handle = handle.tensor_arena_handle
            if arena_handle is not None:
                from vllm.distributed.device_communicators import shm_tensor_arena

                self.tensor_arena = shm_tensor_arena.ShmTensorArena(
                    *arena_handle, reader_rank=self.local_reader_rank
                )
                # `shared_memory` is unset (not just None) if attaching to
                # the writer's segment raised FileNotFoundError -- see
                # ShmTensorArena.__init__'s reader branch. Registering a
                # broken arena is a no-op deferred failure (same convention
                # ShmRingBuffer uses above), not a crash here.
                if hasattr(self.tensor_arena, "shared_memory"):
                    shm_tensor_arena._TENSOR_ARENAS[
                        self.tensor_arena.shared_memory.name
                    ] = self.tensor_arena

            self.local_socket = context.socket(SUB)
            self.local_socket.setsockopt_string(SUBSCRIBE, "")
            socket_addr = handle.local_subscribe_addr
            logger.debug("Connecting to %s", socket_addr)
            self.local_socket.connect(socket_addr)

            self.remote_socket = None
            if self._event_queue is not None:
                self._spin_condition = None
            else:
                assert isinstance(handle.local_notify_addr, str)
                self._spin_condition = SpinCondition(
                    is_reader=True,
                    context=context,
                    notify_address=handle.local_notify_addr,
                )
        else:
            self.buffer = None
            self.current_idx = -1
            self.local_reader_rank = -1
            self._is_local_reader = False
            self._is_remote_reader = True

            self.local_socket = None

            self.remote_socket = context.socket(SUB)
            self.remote_socket.setsockopt_string(SUBSCRIBE, "")
            if handle.remote_addr_ipv6:
                self.remote_socket.setsockopt(IPV6, 1)
            socket_addr = handle.remote_subscribe_addr
            logger.debug("Connecting to %s", socket_addr)
            self.remote_socket.connect(socket_addr)
            self._spin_condition = None

        self.shutting_down = False
        self._pending_overflow = False
        self._close_zmq_on_collect(context)
        return self

    def wait_until_ready(self):
        """This is a collective operation. All processes (including the
        readers and the writer) should call this function.
        """
        if self._is_writer:
            # wait for all readers to connect

            # local readers
            for _ in range(self.n_local_reader):
                # wait for subscription messages from all local readers
                self.local_socket.recv()
            if self.n_local_reader > 0:
                # send a message to all local readers
                # to make sure the publish channel is working
                self.local_socket.send(b"READY")

            # remote readers
            for _ in range(self.n_remote_reader):
                # wait for subscription messages from all remote readers
                self.remote_socket.recv()
            if self.n_remote_reader > 0:
                # send a message to all remote readers
                # to make sure the publish channel is working
                self.remote_socket.send(b"READY")
        elif self._is_local_reader:
            # wait for the writer to send a message
            recv = self.local_socket.recv()
            assert recv == b"READY"
        elif self._is_remote_reader:
            # wait for the writer to send a message
            recv = self.remote_socket.recv()
            assert recv == b"READY"

    def set_read_linger(self, linger: tuple[int, float] | None) -> None:
        """Arm (or clear with None) this local reader's linger, `(count,
        every_ms)`: its first `count` waits of each read are capped at
        `every_ms` (shm_event_queue.parse_read_linger). Only a local reader of a
        futex queue lingers; otherwise this is a logged no-op."""
        if linger is not None and (
            not self._is_local_reader or self._event_queue is None
        ):
            logger.info("Read linger not armed: not a local reader of a futex queue")
            return
        self._read_linger = linger
        if linger is not None:
            logger.info(
                "Read linger armed: up to %d waits of %.1f ms per read", *linger
            )

    def shutdown(self):
        """If this is an idle reader, wakes it up so it can clean up and shut
        down"""
        self.shutting_down = True
        if self._event_queue is not None:
            self._event_queue.cancel()
        if self._spin_condition is not None:
            self._spin_condition.cancel()

    def _event_acquire(
        self,
        timeout: float | None,
        should_warn: bool,
        linger: tuple[int, float] | None = None,
    ) -> int:
        """The next slot's index on the futex backend. A timeout <= 0 is one look,
        as on the stock path, and an infinite one has no deadline. A reader's
        `linger` (shm_event_queue.parse_read_linger) caps its first `count` parks
        at `every_ms` each; the endpoint runs them inside its own wait, and a
        publication ends them at once."""
        assert self._event_queue is not None
        if timeout is not None and math.isnan(timeout):
            raise ValueError("queue timeout must not be NaN")
        count, every_s = (0, 0.0) if linger is None else (linger[0], linger[1] / 1000)
        wait = self.ReadTimeoutWithWarnings(
            None if timeout == math.inf else timeout,
            should_warn and VLLM_RINGBUFFER_WARNING_INTERVAL > 0,
        )
        while True:
            try:
                return self._event_queue.acquire(wait.timeout_s(), count, every_s)
            except TimeoutError:
                # The linger slices this read has not used go to the next wait.
                count = self._event_queue.endpoint.linger_left()
                if wait.should_warn():
                    logger.info(
                        LONG_WAIT_TIME_LOG_MSG, VLLM_RINGBUFFER_WARNING_INTERVAL
                    )
                if wait.expired():
                    raise

    @contextmanager
    def acquire_write(self, timeout: float | None = None):
        assert self._is_writer, "Only writers can acquire write"
        if self._event_queue is not None:
            assert self.buffer is not None
            index = self._event_acquire(timeout, True)
            commit = False
            try:
                with self.buffer.get_data(index) as buf:
                    yield buf
                commit = True
            finally:
                self._event_queue.release(commit)
            return
        start_time = time.monotonic()
        n_warning = 1
        while True:
            with self.buffer.get_metadata(self.current_idx) as metadata_buffer:

                def check():
                    memory_fence()
                    read_count = sum(metadata_buffer[1:])
                    written_flag = metadata_buffer[0]
                    return not (written_flag and read_count != self.buffer.n_reader)

                if SPINLOOP_EXT_ENABLED and not check():
                    spinloop(metadata_buffer, check, timeout=SPINLOOP_TIMEOUT_SECONDS)

                if not check():
                    # this block is written and not read by all readers
                    # for writers, `self.current_idx` is the next block to write
                    # if this block is not ready to write,
                    # we need to wait until it is read by all readers

                    # Release the processor to other threads
                    sched_yield()

                    # if we time out, raise an exception
                    elapsed = time.monotonic() - start_time
                    if timeout is not None and elapsed > timeout:
                        raise TimeoutError

                    # if we wait for a long time, log a message
                    if elapsed > VLLM_RINGBUFFER_WARNING_INTERVAL * n_warning:
                        logger.info(
                            LONG_WAIT_TIME_LOG_MSG, VLLM_RINGBUFFER_WARNING_INTERVAL
                        )
                        n_warning += 1

                    continue
                # found a block that is either
                # (1) not written
                # (2) read by all readers

                # mark the block as not written
                metadata_buffer[0] = 0
                # let caller write to the buffer
                with self.buffer.get_data(self.current_idx) as buf:
                    yield buf

                # caller has written to the buffer
                # NOTE: order is important here
                # first set the read flags to 0
                # then set the written flag to 1
                # otherwise, the readers may think they already read the block
                for i in range(1, self.buffer.n_reader + 1):
                    # set read flag to 0, meaning it is not read yet
                    metadata_buffer[i] = 0
                # Memory fence here ensures the order of the buffer and flag
                # writes. This guarantees that when `metadata_buffer[0] = 1` is
                # visible to readers, `buf` can be completely ready. Without
                # this, some CPU architectures with weak ordering may incur
                # memory inconsistency.
                memory_fence()
                # mark the block as written
                metadata_buffer[0] = 1
                # Memory fence ensures the write is visible to readers on other cores
                # before we proceed. Without this, readers may spin indefinitely
                # waiting for a write that's stuck in our CPU's store buffer.
                memory_fence()
                self.current_idx = (self.current_idx + 1) % self.buffer.max_chunks
                break

    class ReadTimeoutWithWarnings:
        def __init__(self, timeout: float | None, should_warn: bool) -> None:
            self.started = time.monotonic()
            self.deadline = sys.maxsize if timeout is None else self.started + timeout

            # if should_warn, we need to wake up periodically to log
            self.warning_wait_time_ms: int | None = (
                VLLM_RINGBUFFER_WARNING_INTERVAL * 1000 if should_warn else None
            )

            self._should_warn = should_warn
            self.n_warning = 1
            self.timeout = timeout

        def timeout_ms(self) -> int:
            """Returns a timeout, capped at the recheck interval, that is:
            - min(time to deadline, time to next warning) if we're logging warnings
            - time to deadline, if we're not logging warnings
            - recheck interval if the timeout is None and we're not logging warnings
            - raise TimeoutError if we are past the deadline
            """
            wait_ms = SHM_READER_RECHECK_INTERVAL_MS
            if self.warning_wait_time_ms is not None:
                wait_ms = min(wait_ms, self.warning_wait_time_ms)
            if self.timeout is None:
                return wait_ms
            time_left_ms = int((self.deadline - time.monotonic()) * 1000)
            if time_left_ms <= 0:
                raise TimeoutError
            return min(wait_ms, time_left_ms)

        def timeout_s(self) -> float | None:
            """The next wait in seconds on the futex backend, which needs no
            recheck: the warning interval, cut to the deadline; None to wait for
            the next message. Endpoint.acquire() takes at most 1e9 s."""
            wait_ms = self.warning_wait_time_ms
            wait_s = None if wait_ms is None else wait_ms / 1000
            if self.timeout is not None:
                remaining = max(0.0, self.deadline - time.monotonic())
                wait_s = remaining if wait_s is None else min(wait_s, remaining)
            return None if wait_s is None else min(wait_s, 1e9)

        def expired(self) -> bool:
            return self.timeout is not None and time.monotonic() >= self.deadline

        def should_warn(self) -> bool:
            """Returns true if it's time to log a warning for a timeout that is not
            indefinite"""
            if self._should_warn:
                elapsed = time.monotonic() - self.started
                if elapsed >= VLLM_RINGBUFFER_WARNING_INTERVAL * self.n_warning:
                    self.n_warning += 1
                    return True
            return False

    def _wait_until_readable(
        self,
        metadata_buffer,
        read_timeout: ReadTimeoutWithWarnings,
    ) -> bool:
        """Wait for the current block to be readable by this reader."""

        def check_readable() -> bool:
            return self._is_readable(metadata_buffer)

        if SPINLOOP_EXT_ENABLED and not check_readable():
            spinloop(
                metadata_buffer[0 : self.local_reader_rank + 1],
                check_readable,
                timeout=SPINLOOP_TIMEOUT_SECONDS,
            )

        if check_readable():
            return True

        # this block is either
        # (1) not written
        # (2) already read by this reader

        # for readers, `self.current_idx` is the next block to read
        # if this block is not ready,
        # we need to wait until it is written
        assert self._spin_condition is not None
        self._spin_condition.wait(timeout_ms=read_timeout.timeout_ms())

        if self.shutting_down:
            raise RuntimeError("cancelled")

        # if we wait for a long time, log a message
        if read_timeout.should_warn():
            logger.info(LONG_WAIT_TIME_LOG_MSG, VLLM_RINGBUFFER_WARNING_INTERVAL)
        return False

    def _is_readable(self, metadata_buffer) -> bool:
        """Whether the current block is written and not yet read by this reader."""
        memory_fence()
        read_flag = metadata_buffer[self.local_reader_rank + 1]
        written_flag = metadata_buffer[0]
        return bool(written_flag) and not read_flag

    @property
    def is_remote_reader(self) -> bool:
        """Whether this handle reads from another node, over ZMQ."""
        return self._is_remote_reader

    def readable(self) -> bool:
        """Non-blocking check for whether a message is ready to be dequeued, or on
        the futex backend whether the writer has closed (the dequeue then raises
        BrokenPipeError). Raises RuntimeError if the queue has been shut down."""
        if self.shutting_down:
            raise RuntimeError("cancelled")
        if self._is_local_reader:
            if self._pending_overflow:
                return bool(self.local_socket.poll(timeout=0))
            if self._event_queue is not None:
                return self._event_queue.readable()
            with self.buffer.get_metadata(self.current_idx) as metadata_buffer:
                return self._is_readable(metadata_buffer)
        if self._is_remote_reader:
            return bool(self.remote_socket.poll(timeout=0))
        raise RuntimeError("Only readers can check readability")

    def spin_until_readable(
        self, pending: Sized, deadline: float, doorbell: Any = None
    ) -> None:
        """Wait until a message is ready to be dequeued, `pending` is non-empty or
        time.monotonic() reaches `deadline`. Callers must recheck readable().

        Iterations are kept minimal, since each holds the GIL until it yields. A
        remote reader instead sleeps briefly on its socket, without the GIL.

        `doorbell` (a vllm._shm_wait.Doorbell, see shm_doorbell) must be rung by
        the producer of `pending` after every append. With it, a futex-mode local
        reader parks without the GIL until a message is published, the doorbell
        rings or the deadline passes, and a remote reader waits on its socket and
        the doorbell's eventfd together, instead of spinning or waking every
        millisecond.
        """
        if doorbell is not None and self._wait_with_doorbell(
            pending, deadline, doorbell
        ):
            return
        if self._is_remote_reader:
            self.remote_socket.poll(timeout=REMOTE_POLL_WAIT_MS)
            return
        if self._pending_overflow:
            self.local_socket.poll(timeout=REMOTE_POLL_WAIT_MS)
            return
        if self._event_queue is not None:
            # An active-output wait: it must also see the caller's pending work.
            while not pending and time.monotonic() < deadline:
                if self.readable():
                    return
                sched_yield()
            return
        read_flag_idx = self.local_reader_rank + 1
        monotonic = time.monotonic
        with self.buffer.get_metadata(self.current_idx) as metadata_buffer:
            while not pending and monotonic() < deadline:
                memory_fence()
                if metadata_buffer[0] and not metadata_buffer[read_flag_idx]:
                    return
                sched_yield()

    def _wait_with_doorbell(self, pending: Sized, deadline: float, doorbell) -> bool:
        """spin_until_readable() with a doorbell. False if this queue cannot park
        on it here, so the caller keeps the doorbell-less wait."""
        # Read the doorbell BEFORE checking `pending`: an append after the check
        # rings it, so the wait below cannot miss that input.
        seen = doorbell.value()
        if pending:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        if self._is_remote_reader:
            poller = self._remote_doorbell_poller(doorbell)
            if poller is None:
                return False
            from vllm.distributed.device_communicators.shm_doorbell import (
                poll_with_doorbell,
            )

            poll_with_doorbell(poller, doorbell, seen, math.ceil(remaining * 1000))
            return True
        if self._pending_overflow:
            # The owed overflow payload comes on the local socket, which the
            # park below does not watch: keep the doorbell-less socket wait.
            return False
        if self._event_queue is None or not _FUTEX_WAITV_USABLE:
            return False
        if self.shutting_down:
            raise RuntimeError("cancelled")
        try:
            self._event_queue.endpoint.wait_readable(doorbell, seen, remaining)
        except OSError as e:
            if e.errno not in (errno.ENOSYS, errno.EPERM):
                raise
            _disable_futex_waitv(e)
            return False
        return True

    def _remote_doorbell_poller(self, doorbell) -> zmq.Poller | None:
        """A poller over the remote socket and the doorbell's eventfd, built once
        per doorbell. None if the doorbell has no eventfd."""
        cached = getattr(self, "_doorbell_poller", None)
        if cached is not None and cached[0] is doorbell:
            return cached[1]
        try:
            fd = doorbell.fileno()
        except ValueError:
            return None
        poller = zmq.Poller()
        poller.register(self.remote_socket, zmq.POLLIN)
        poller.register(fd, zmq.POLLIN)
        self._doorbell_poller = (doorbell, poller)
        return poller

    @contextmanager
    def acquire_read(
        self,
        timeout: float | None = None,
        indefinite: bool = False,
    ):
        assert self._is_local_reader, "Only readers can acquire read"
        if self._event_queue is not None:
            assert self.buffer is not None
            index = self._event_acquire(timeout, not indefinite, self._read_linger)
            try:
                with self.buffer.get_data(index) as buf:
                    yield buf
            finally:
                self._event_queue.release(True)
            return
        assert self._spin_condition is not None
        read_timeout = self.ReadTimeoutWithWarnings(
            timeout=timeout, should_warn=not indefinite
        )
        with self.buffer.get_metadata(self.current_idx) as metadata_buffer:
            while True:
                if not self._wait_until_readable(metadata_buffer, read_timeout):
                    continue
                # found a block that is not read by this reader
                # let caller read from the buffer
                with self.buffer.get_data(self.current_idx) as buf:
                    try:
                        yield buf
                    finally:
                        # caller has read from the buffer; set the read flag.
                        metadata_buffer[self.local_reader_rank + 1] = 1
                        # Memory fence ensures the read flag is visible to the writer.
                        # Without this, writer may not see our read completion and
                        # could wait indefinitely for all readers to finish.
                        memory_fence()
                        next_idx = self.current_idx + 1
                        self.current_idx = next_idx % self.buffer.max_chunks
                        self._spin_condition.record_read()
                break

    def enqueue(self, obj, timeout: float | None = None):
        """Write to message queue with optional timeout (in seconds)"""
        assert self._is_writer, "Only writers can enqueue"
        all_buffers: list[SizedBuffer] = [b""]
        total_bytes = 6  # 2 bytes for oob buffer count, 4 for main buffer size

        def oob_callback(buf: PickleBuffer) -> bool:
            raw_buf = buf.raw()
            if len(raw_buf) < 1024 * 1024:
                # In-line buffers smaller than 1MiB.
                return True
            all_buffers.append(raw_buf)
            nonlocal total_bytes
            total_bytes += len(raw_buf) + 4
            return False

        # CPU tensors are routed through `_reduce_tensor` so that their
        # bytes are emitted as out-of-band buffers instead of being
        # copied into the pickle stream by torch's default reducer.
        # Start from `copyreg.dispatch_table` to preserve globally
        # registered reducers (e.g. `re.Pattern`); the per-pickler
        # dispatch table would otherwise shadow them.
        dispatch_table = dict(copyreg.dispatch_table)
        dispatch_table[torch.Tensor] = _reduce_tensor
        arena = self.tensor_arena
        with io.BytesIO() as bio:
            pickler: pickle.Pickler
            if arena is not None:
                from vllm.distributed.device_communicators.shm_tensor_arena import (
                    _ArenaPickler,
                )

                pickler = _ArenaPickler(bio, arena, buffer_callback=oob_callback)
            else:
                pickler = pickle.Pickler(
                    bio,
                    protocol=pickle.HIGHEST_PROTOCOL,
                    buffer_callback=oob_callback,
                )
            pickler.dispatch_table = dispatch_table
            pickler.dump(obj)
            all_buffers[0] = bio.getvalue()
        if self.n_local_reader > 0:
            if total_bytes + len(all_buffers[0]) >= self.buffer.max_chunk_bytes:
                with self.acquire_write(timeout) as buf:
                    buf[0] = 1  # overflow
                self.local_socket.send_multipart(all_buffers, copy=False)
            else:
                # Byte 0: 0
                # Bytes 1-2: Count of buffers
                # Then each buffer follows, preceded by 4 bytes containing its length:
                # [4 byte int L][L bytes of buffer content] ...
                with self.acquire_write(timeout) as buf:
                    buf[0] = 0  # not overflow
                    offset = 3
                    buf[1:offset] = to_bytes_big(len(all_buffers), 2)  # oob buf count
                    for buffer in all_buffers:
                        buf_len = len(buffer)
                        # prepend each buffer with 4 bytes containing its size.
                        buf_offset = offset + 4
                        buf[offset:buf_offset] = to_bytes_big(buf_len, 4)
                        buf[buf_offset : (offset := buf_offset + buf_len)] = buffer

            if self._spin_condition is not None:
                self._spin_condition.notify()

        if self.n_remote_reader > 0:
            self.remote_socket.send_multipart(all_buffers, copy=False)

    def dequeue(
        self,
        timeout: float | None = None,
        indefinite: bool = False,
    ):
        """Read from message queue with optional timeout (in seconds)"""
        if self._is_local_reader:
            # See ShmTensorArena.flush_releases for what this retires and why.
            if self.tensor_arena is not None:
                self.tensor_arena.flush_releases()
            if not self._pending_overflow:
                with self.acquire_read(timeout, indefinite) as buf:
                    overflow = buf[0] == 1
                    if not overflow:
                        offset = 3
                        buf_count = from_bytes_big(buf[1:offset])
                        all_buffers = []
                        for i in range(buf_count):
                            buf_offset = offset + 4
                            buf_len = from_bytes_big(buf[offset:buf_offset])
                            offset = buf_offset + buf_len
                            buffer = buf[buf_offset:offset]
                            # Out-of-band arrays may outlive this reusable ring slot.
                            all_buffers.append(buffer if i == 0 else bytearray(buffer))
                        obj = pickle.loads(all_buffers[0], buffers=all_buffers[1:])
                if overflow:
                    self._pending_overflow = True
            if self._pending_overflow:
                obj = MessageQueue.recv(self.local_socket, timeout)
                self._pending_overflow = False
        elif self._is_remote_reader:
            obj = MessageQueue.recv(self.remote_socket, timeout)
        else:
            raise RuntimeError("Only readers can dequeue")
        return obj

    @staticmethod
    def recv(socket: zmq.Socket, timeout: float | None) -> Any:
        # Ensure non-negative timeout passed to zmq poll.
        timeout_ms = None if timeout is None else max(0, int(timeout * 1000))
        if not socket.poll(timeout=timeout_ms):
            raise TimeoutError
        recv, *recv_oob = socket.recv_multipart(copy=False)
        return pickle.loads(recv, buffers=recv_oob)

    def broadcast_object(self, obj=None):
        if self._is_writer:
            self.enqueue(obj)
            return obj
        return self.dequeue()

    @staticmethod
    def create_from_process_group_single_reader(
        pg: ProcessGroup,
        max_chunk_bytes,
        max_chunks,
        reader_rank: int = 0,
        blocking: bool = False,
    ) -> tuple["MessageQueue", list[Handle]]:
        """Creates a MessageQueue for a process group with a single reader.

        This method is designed for scenarios where only one process (the reader)
        will consume messages, and all other processes are writers. It sets up
        the shared memory buffer and communication handles accordingly, and
        gathers the handles from all processes to the reader.

        Args:
            pg (ProcessGroup): The torch distributed process group.
            max_chunk_bytes (int): Maximum size in bytes for each chunk in the buffer.
            max_chunks (int): Maximum number of chunks in the buffer.
            reader_rank (int, optional): The global rank that will act as the reader.
                Defaults to 0.
            blocking (bool, optional): If True, blocks until all processes are ready.
                Defaults to False.

        Returns:
            tuple[MessageQueue, list[Handle]]:
            The MessageQueue instance for the calling process,
            and a list of handles (only non-empty for the reader process).

        """
        from vllm.platforms.interface import get_assigned_physical_gpu_ids

        assigned_physical_gpu_ids = get_assigned_physical_gpu_ids()
        if assigned_physical_gpu_ids is not None:
            local_size = len(assigned_physical_gpu_ids)
        else:
            local_size = current_platform.device_count()
        rank = dist.get_rank()
        same_node = rank // local_size == reader_rank // local_size
        buffer_io = MessageQueue(
            n_reader=1,
            n_local_reader=1 if same_node else 0,
            max_chunk_bytes=max_chunk_bytes,
            max_chunks=max_chunks,
        )
        handle = buffer_io.export_handle()
        handles = [None] * dist.get_world_size(pg) if rank == reader_rank else None
        dist.gather_object(handle, handles, dst=reader_rank, group=pg)
        if blocking:
            buffer_io.wait_until_ready()
        return buffer_io, cast(list[Handle], handles or [])

    @staticmethod
    def create_from_process_group(
        pg: ProcessGroup | StatelessProcessGroup,
        max_chunk_bytes,
        max_chunks,
        writer_rank: int = 0,
        external_writer_handle=None,
        blocking: bool = True,
    ) -> "MessageQueue":
        """Creates a MessageQueue for a distributed process group with one writer and
        multiple readers.

        This method is designed for scenarios where one process (the writer) sends
        messages, and all other processes (the readers) receive messages. It sets up
        the shared memory buffer and socket communication handles accordingly, and
        broadcasts the handle from the writer to all readers.

        Args:
            pg (ProcessGroup | StatelessProcessGroup): The torch distributed process
                group.
            max_chunk_bytes (int): Maximum size in bytes for each chunk in the buffer.
            max_chunks (int): Maximum number of chunks in the buffer.
            writer_rank (int, optional): The global rank that will act as the writer.
                Defaults to 0.
            external_writer_handle (Handle, optional): Used when there is a handle
                from an external Message Queue. If provided, use this handle to init
                PG writer message queue instead of creating a new one. Defaults to None.
            blocking (bool, optional): If True, blocks until all processes are ready.
                Defaults to True.

        Returns:
            MessageQueue: The MessageQueue instance for the calling process.

        """
        if isinstance(pg, ProcessGroup):
            group_rank = dist.get_rank(pg)
            group_world_size = dist.get_world_size(pg)
            global_ranks = dist.get_process_group_ranks(pg)
        else:
            group_rank = pg.rank
            group_world_size = pg.world_size
            global_ranks = list(range(pg.world_size))
        from vllm.distributed.parallel_state import in_the_same_node_as

        status = in_the_same_node_as(pg, source_rank=writer_rank)
        if group_rank == writer_rank:
            if external_writer_handle is not None:
                buffer_io = MessageQueue.create_from_handle(
                    external_writer_handle, group_rank
                )
            else:
                same_node_ranks = [i for i, s in enumerate(status) if s]
                n_reader = group_world_size - 1
                n_local_reader = len(same_node_ranks) - 1
                local_reader_ranks = [i for i in same_node_ranks if i != writer_rank]
                buffer_io = MessageQueue(
                    n_reader=n_reader,
                    n_local_reader=n_local_reader,
                    local_reader_ranks=local_reader_ranks,
                    max_chunk_bytes=max_chunk_bytes,
                    max_chunks=max_chunks,
                )
            handle = buffer_io.export_handle()
            if isinstance(pg, ProcessGroup):
                dist.broadcast_object_list(
                    [handle], src=global_ranks[writer_rank], group=pg
                )
            else:
                pg.broadcast_obj(handle, writer_rank)
        else:
            if isinstance(pg, ProcessGroup):
                recv = [None]
                dist.broadcast_object_list(
                    recv, src=global_ranks[writer_rank], group=pg
                )
                handle = recv[0]
            else:
                handle = pg.broadcast_obj(None, writer_rank)
            buffer_io = MessageQueue.create_from_handle(handle, group_rank)
        if blocking:
            buffer_io.wait_until_ready()
        return buffer_io
