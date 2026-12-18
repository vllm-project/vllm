# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned memfd pages, mapped by Workers without a payload copy."""

from __future__ import annotations

import array
import fcntl
import json
import mmap
import os
import socket
import struct
import threading
import uuid
from dataclasses import dataclass

import torch

_RETAINED_REGIONS = []


@dataclass(frozen=True)
class MemfdDescriptor:
    engine_id: str
    size: int
    address: str


class MemfdRegion:
    """One shared CPU allocation. No CUDA calls on the creator/Scheduler."""

    def __init__(self, size):
        if type(size) is not int or size <= 0:
            raise ValueError("memfd size must be positive")
        identity = uuid.uuid4().hex
        self.descriptor = MemfdDescriptor(identity, size, "\0ec-store-" + identity)
        self._fd = os.memfd_create(
            "ec-store-" + identity, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING
        )
        self._mapping = self.blocks = None
        self._is_pinned = False
        self._stop = threading.Event()
        self._server = self._thread = None
        try:
            os.ftruncate(self._fd, size)
            fcntl.fcntl(
                self._fd,
                fcntl.F_ADD_SEALS,
                fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL,
            )
            self._map(size)
            self._server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self._server.bind(self.descriptor.address)
            self._server.listen(8)
            self._server.settimeout(0.2)
            self._thread = threading.Thread(
                target=self._serve, name="ec-memfd-handles", daemon=True
            )
            self._thread.start()
        except BaseException:
            self.cleanup()
            raise

    def _map(self, size):
        self._mapping = mmap.mmap(self._fd, size, access=mmap.ACCESS_WRITE)
        self.blocks = torch.frombuffer(self._mapping, dtype=torch.uint8, count=size)

    def _serve(self):
        while not self._stop.is_set():
            try:
                connection, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._stop.is_set():
                    return
                raise
            with connection:
                connection.settimeout(2)
                try:
                    _, uid, _ = struct.unpack(
                        "3i",
                        connection.getsockopt(
                            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
                        ),
                    )
                    if uid != os.getuid():
                        continue
                    request = json.loads(connection.recv(1024))
                    if request != {"engine_id": self.descriptor.engine_id}:
                        continue
                    payload = json.dumps(
                        {
                            "engine_id": self.descriptor.engine_id,
                            "size": self.descriptor.size,
                        }
                    ).encode()
                    connection.sendmsg(
                        [payload],
                        [
                            (
                                socket.SOL_SOCKET,
                                socket.SCM_RIGHTS,
                                array.array("i", [self._fd]),
                            )
                        ],
                    )
                except (OSError, ValueError):
                    continue

    @classmethod
    def attach(cls, descriptor):
        result = cls.__new__(cls)
        result.descriptor = descriptor
        result._fd = None
        result._mapping = result.blocks = None
        result._server = result._thread = None
        result._stop = threading.Event()
        result._is_pinned = False
        received = []
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as connection:
                connection.settimeout(10)
                connection.connect(descriptor.address)
                connection.send(
                    json.dumps({"engine_id": descriptor.engine_id}).encode()
                )
                payload, ancillary, flags, _ = connection.recvmsg(
                    1024,
                    socket.CMSG_SPACE(4 * array.array("i").itemsize),
                    socket.MSG_CMSG_CLOEXEC,
                )
                for level, kind, data in ancillary:
                    if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                        values = array.array("i")
                        values.frombytes(
                            data[: len(data) - len(data) % values.itemsize]
                        )
                        received.extend(values)
                if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(received) != 1:
                    raise RuntimeError("Invalid memfd descriptor reply")
                if json.loads(payload) != {
                    "engine_id": descriptor.engine_id,
                    "size": descriptor.size,
                }:
                    raise RuntimeError("Memfd identity mismatch")
                result._fd = received.pop()
                if os.fstat(result._fd).st_size != descriptor.size:
                    raise RuntimeError("Memfd size mismatch")
                seals = fcntl.fcntl(result._fd, fcntl.F_GET_SEALS)
                if (
                    seals & (fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK)
                    != fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
                ):
                    raise RuntimeError("Unsealed shared region")
                result._map(descriptor.size)
            return result
        except BaseException:
            for fd in received:
                os.close(fd)
            result.cleanup()
            raise

    def pin_memory(self):
        if self._is_pinned:
            return
        code = torch.cuda.cudart().cudaHostRegister(
            self.blocks.data_ptr(), self.descriptor.size, 0
        )
        if code != 0:
            raise RuntimeError(f"memfd CUDA host registration failed: {code}")
        self._is_pinned = True

    def cleanup(self):
        self._stop.set()
        if self._server is not None:
            self._server.close()
        if self._thread is not None:
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                raise RuntimeError("Memfd handle server did not stop")
        if self._is_pinned:
            code = torch.cuda.cudart().cudaHostUnregister(self.blocks.data_ptr())
            if code != 0:
                if self not in _RETAINED_REGIONS:
                    _RETAINED_REGIONS.append(self)
                raise RuntimeError(
                    f"memfd CUDA unregister failed; retaining mapping: {code}"
                )
            self._is_pinned = False
        self.blocks = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
