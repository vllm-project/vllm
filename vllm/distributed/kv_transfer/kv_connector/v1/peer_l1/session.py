# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer control messages and scheduler channels."""

import hmac
import os
import stat
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import ExitStack, suppress
from itertools import count
from math import ceil
from pathlib import Path
from threading import Event, Lock, Thread, Timer
from time import monotonic
from typing import Annotated
from uuid import uuid4

import msgspec
import zmq

from vllm.utils.network_utils import get_open_zmq_inproc_path

CREDENTIAL_BYTES = 32
MAX_KEYS = 65536
_IN_FLIGHT = 64
_RETRY_S = 0.1

RPC_TIMEOUT_MS = 50
_MAX_DESCRIPTOR_BYTES = 512 << 10
_sequences = count(1)
Reader = tuple[str, int, int]  # Instance, rank, epoch.

Key = tuple[bytes, Annotated[int, msgspec.Meta(ge=0, le=0xFFFFFFFF)]]


class Header(msgspec.Struct, array_like=True):
    credential: bytes
    reader: Reader
    epoch: int
    sequence: int


class Acquire(msgspec.Struct, tag=True):
    keys: Annotated[list[Key], msgspec.Meta(min_length=1, max_length=MAX_KEYS)]
    leased: bool = False


class Release(msgspec.Struct, tag=True):
    pass


class Hello(msgspec.Struct, tag=True):
    pass


class Members(msgspec.Struct, tag=True):
    pass


Request = Acquire | Release


class _Reply(msgspec.Struct, tag=True):
    epoch: int
    sequence: int


class Descriptor(_Reply):
    data: bytes


class Granted(_Reply):
    block_ids: tuple[int, ...]


class Missed(_Reply):
    pass


class Busy(_Reply):
    pass


class CapacityLimit(_Reply):
    available_blocks: Annotated[int, msgspec.Meta(ge=0)]


class Gated(_Reply):
    pass


class Rejected(_Reply):
    reason: str
    requested_epoch: int | None = None


class Queued(_Reply):
    pass


Reply = Granted | Missed | Busy | CapacityLimit | Gated | Rejected | Queued

_decode_descriptor = msgspec.msgpack.Decoder(Descriptor | Rejected).decode
_decode_header = msgspec.msgpack.Decoder(Header).decode
_decode_request = msgspec.msgpack.Decoder(Request | Hello | Members).decode
_decode_reply = msgspec.msgpack.Decoder(Reply).decode
_encode = msgspec.msgpack.encode


def ipc_endpoint() -> str:
    # /tmp's sticky bit protects the directory entry against other users.
    directory = Path("/tmp") / f"vllm-peer-l1-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    return f"ipc://{directory}/{uuid4().hex}"


def _ipc_path(endpoint: str) -> Path:
    path = Path(endpoint.removeprefix("ipc://"))
    if not endpoint.startswith("ipc:///") or path.parent.parent != Path("/tmp"):
        raise ValueError("Expected a peer IPC endpoint in a private directory in /tmp.")
    info = path.parent.lstat()
    if info.st_uid != os.getuid() or info.st_mode != stat.S_IFDIR | 0o700:
        raise ValueError("Peer IPC directory must be owned by the user with mode 0700.")
    return path


def _socket(kind: int) -> zmq.Socket:
    # Set limits before bind/connect so that every pipe inherits them.
    sock = zmq.Context.instance().socket(kind)
    sock.setsockopt(zmq.MAXMSGSIZE, 8 << 20)
    sock.linger = 0
    sock.set_hwm(256)
    return sock


class OwnerServer:
    def __init__(
        self,
        endpoint: str,
        epoch: int,
        credential: bytes,
        *,
        tcp_endpoint: str = "",
        descriptor: bytes = b"",
        members: bytes = b"",
    ):
        if max(len(descriptor), len(members)) > _MAX_DESCRIPTOR_BYTES - 8:
            raise ValueError("Peer L1 descriptor and length field exceed 512 KiB.")
        self.descriptor = descriptor
        self.members = members
        self.deadline: float | None = None
        if len(credential) != CREDENTIAL_BYTES:
            raise ValueError("Peer owner requires a 32-byte handshake credential.")
        self.epoch = epoch
        self._path = _ipc_path(endpoint)
        self._requests: deque[tuple[bytes, Header, Request]] = deque()
        self._cleanups: set[tuple[Reader, int]] = set()
        self._lock = Lock()
        self._stop = Event()
        self.wakeup: Callable[[], None] | None = None
        address = get_open_zmq_inproc_path()
        self._replies = _socket(zmq.PUSH)
        self._replies.bind(address)
        ready: Future[None] = Future()
        self._thread = Thread(
            target=self._run,
            args=(endpoint, tcp_endpoint, address, credential, ready),
            daemon=True,
            name="peer-l1-owner",
        )
        self._thread.start()
        try:
            ready.result()
        except Exception:
            self._replies.close()
            raise

    def _run(
        self,
        endpoint: str,
        tcp_endpoint: str,
        address: str,
        credential: bytes,
        ready: Future,
    ):
        with ExitStack() as stack:
            try:
                router = stack.enter_context(_socket(zmq.ROUTER))
                replies = stack.enter_context(_socket(zmq.PULL))
                router.bind(endpoint)
                if tcp_endpoint:
                    router.bind(tcp_endpoint)
                replies.connect(address)
            except Exception as exc:
                ready.set_exception(exc)
                return
            ready.set_result(None)
            poller = zmq.Poller()
            poller.register(router, zmq.POLLIN)
            poller.register(replies, zmq.POLLIN)
            notified = None
            while not self._stop.is_set():
                timeout_ms = 50
                deadline = self.deadline
                if deadline is not None and deadline != notified:
                    remaining_ms = ceil((deadline - monotonic()) * 1000)
                    if remaining_ms > 0:
                        timeout_ms = min(timeout_ms, remaining_ms)
                    else:
                        notified = deadline
                        if self.wakeup:
                            self.wakeup()
                for sock, _ in poller.poll(timeout_ms):
                    frames = sock.recv_multipart()
                    if sock is router:
                        if len(frames) != 3:
                            continue
                        route, raw_header, body = frames
                        try:
                            header = _decode_header(raw_header)
                        except msgspec.DecodeError:
                            continue
                        reply = self._receive(route, header, body, credential)
                        if reply is None:
                            continue
                        frames = [route, _encode(reply)]
                    # An undeliverable grant is cancelled at the reader deadline.
                    # An undeliverable cleanup ack triggers a resend.
                    with suppress(zmq.Again):
                        router.send_multipart(frames, zmq.NOBLOCK)

    def _receive(
        self, route: bytes, header: Header, body: bytes, credential: bytes
    ) -> Reply | Descriptor | None:
        identity = self.epoch, header.sequence
        if not hmac.compare_digest(header.credential, credential):
            return Rejected(*identity, "credential")
        try:
            request = _decode_request(body)
        except msgspec.DecodeError:
            return Rejected(*identity, "invalid request")
        if header.epoch != self.epoch and not (
            isinstance(request, Members) and header.epoch == 0
        ):
            return Rejected(*identity, "epoch", header.epoch)
        if isinstance(request, Hello):
            return Descriptor(*identity, self.descriptor)
        if isinstance(request, Members):
            return Descriptor(*identity, self.members)
        key = header.reader, header.sequence
        with self._lock:
            if isinstance(request, Acquire):
                if len(self._requests) >= _IN_FLIGHT:
                    return Busy(*identity)
            elif key in self._cleanups:
                return Queued(*identity)
            elif len(self._cleanups) >= _IN_FLIGHT:
                return None
            else:
                self._cleanups.add(key)
            wake = not self._requests
            self._requests.append((route, header, request))
        if wake and self.wakeup:
            self.wakeup()
        return None if isinstance(request, Acquire) else Queued(*identity)

    def pending(self) -> bool:
        return bool(self._requests)

    def batch(self) -> Iterator[tuple[bytes, Header, Request]]:
        for _ in range(_IN_FLIGHT):
            with self._lock:
                if not self._requests:
                    break
                route, header, request = self._requests.popleft()
                if not isinstance(request, Acquire):
                    self._cleanups.discard((header.reader, header.sequence))
            yield route, header, request

    def reply(self, route: bytes, reply: Reply) -> None:
        with suppress(zmq.Again):
            self._replies.send_multipart([route, _encode(reply)], zmq.NOBLOCK)

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self._replies.close()
        self._path.unlink(missing_ok=True)


def fetch_descriptor(
    endpoint: str,
    epoch: int,
    *,
    credential: bytes,
    members: bool = False,
    timeout_ms: int = RPC_TIMEOUT_MS,
) -> bytes:
    if not endpoint.startswith("tcp://"):
        raise ValueError("Peer discovery requires a TCP endpoint.")
    with suppress(zmq.ZMQError, msgspec.DecodeError), _socket(zmq.DEALER) as sock:
        # Leave room for the tagged reply around the descriptor payload.
        sock.maxmsgsize = _MAX_DESCRIPTOR_BYTES + 128
        sock.connect(endpoint)
        sock.send_multipart(
            [
                _encode(Header(credential, ("", 0, 0), epoch, 0)),
                _encode(Members() if members else Hello()),
            ],
            zmq.NOBLOCK,
        )
        if sock.poll(timeout_ms):
            reply = _decode_descriptor(sock.recv())
            if (
                isinstance(reply, Descriptor)
                and reply.data
                and (not epoch or reply.epoch == epoch)
            ):
                return reply.data
    raise ConnectionError("Peer descriptor unavailable or unauthorized.")


class ReaderChannel:
    def __init__(
        self,
        endpoint: str,
        epoch: int,
        reader: Reader,
        credential: bytes,
        wakeup: Callable[[], None],
        lease_s: float | None = None,
    ):
        if lease_s is None:
            _ipc_path(endpoint)
        elif not endpoint.startswith("tcp://"):
            raise ValueError("Leased peer reads require a TCP endpoint.")
        self.endpoint = endpoint
        self.epoch = epoch
        self._reader = reader
        self._credential = credential
        self._socket = _socket(zmq.DEALER)
        try:
            self._socket.connect(endpoint)
        except BaseException:
            self._socket.close(0)
            raise
        self.retired = False
        self.lease_s = lease_s
        self._active: dict[int, float] = {}
        self._received: dict[int, Reply] = {}
        self._cleanups: dict[int, list[bytes]] = {}
        self._timer: Timer | None = None
        self._due = Event()
        self._wakeup = wakeup

    def retire(self) -> None:
        self.retired = True
        self._active.clear()
        self._received.clear()
        self._cleanups.clear()

    def active(self) -> bool:
        return bool(self._active)

    def _frames(self, sequence: int, request: Request) -> list[bytes]:
        header = Header(self._credential, self._reader, self.epoch, sequence)
        return [_encode(header), _encode(request)]

    def acquire(self, keys: list[Key]) -> int | None:
        if self.retired or len(self._active) >= _IN_FLIGHT:
            return None
        # A reconnected channel can still target the same live owner epoch.
        sequence = next(_sequences)
        expiry = (
            monotonic() + self.lease_s if self.lease_s is not None else float("inf")
        )
        self._socket.send_multipart(
            self._frames(sequence, Acquire(keys, self.lease_s is not None)), zmq.NOBLOCK
        )
        self._active[sequence] = expiry
        return sequence

    def cleanup(self, sequence: int) -> None:
        if sequence in self._active and sequence not in self._cleanups:
            self._received.pop(sequence, None)
            if monotonic() >= self._active[sequence]:
                del self._active[sequence]
                return
            frames = self._cleanups[sequence] = self._frames(sequence, Release())
            with suppress(zmq.Again):
                self._socket.send_multipart(frames, zmq.NOBLOCK)
            self._arm_retry()

    def _arm_retry(self) -> None:
        if self._timer is None and self._cleanups:
            self._timer = Timer(_RETRY_S, self._retry_ready)
            self._timer.daemon = True
            self._timer.start()

    def _retry_ready(self) -> None:
        self._due.set()
        if self.retry_due():
            self._wakeup()

    def retry_due(self) -> bool:
        return bool(self._cleanups) and self._due.is_set()

    def drain(self) -> None:
        while True:
            try:
                reply = _decode_reply(self._socket.recv(zmq.NOBLOCK))
            except zmq.Again:
                break
            except msgspec.DecodeError:
                continue
            seq = reply.sequence
            if seq not in self._active:
                continue
            if reply.epoch != self.epoch:
                if isinstance(reply, Rejected) and reply.requested_epoch == self.epoch:
                    self.retire()
                continue
            if seq in self._cleanups:
                if isinstance(reply, Queued):
                    del self._cleanups[seq]
                    del self._active[seq]
            elif not isinstance(reply, Queued):
                self._received[seq] = reply
        if self._due.is_set():
            self._timer = None
            self._due.clear()
            self._resend_cleanups()
            self._arm_retry()

    def _resend_cleanups(self) -> None:
        for sequence, frames in list(self._cleanups.items()):
            if monotonic() >= self._active[sequence]:
                del self._cleanups[sequence], self._active[sequence]
                continue
            with suppress(zmq.Again):
                self._socket.send_multipart(frames, zmq.NOBLOCK)

    def collect(self, sequence: int) -> Reply | None:
        reply = self._received.pop(sequence, None)
        if reply is not None and not isinstance(reply, Granted):
            del self._active[sequence]
        return reply

    def close(self) -> None:
        if self._socket.closed:
            return
        if self._timer:
            self._timer.cancel()
        # Give a serving owner a chance to release its pins. A departed owner has none.
        self._resend_cleanups()
        self._cleanups.clear()
        self._socket.close(linger=1000)
