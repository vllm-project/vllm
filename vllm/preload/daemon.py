# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-CUDA WeightVault keepalive server for `vllm preload`."""

import errno
import fcntl
import os
import socket
from collections.abc import Callable
from contextlib import suppress

from vllm.logger import init_logger
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.protocol import (
    VaultEntry,
    VaultRequest,
    VaultResponse,
    VaultSlot,
    WeightCacheKey,
    WeightCacheUnavailableError,
    ensure_private_socket_dir,
    get_vault_socket_path,
    verify_peer_is_owner,
)

logger = init_logger(__name__)
_CLIENT_TIMEOUT_S = 10.0


class WeightVault:
    def __init__(
        self,
        socket_path: str | None = None,
        *,
        socket_dir: str | None = None,
        strict_perms: bool | None = None,
    ) -> None:
        raw = socket_path or get_vault_socket_path(socket_dir)
        self.socket_path = os.path.abspath(raw)
        auto = socket_path is None and socket_dir is None
        self.strict_perms = auto if strict_perms is None else strict_perms
        self.entries: dict[VaultSlot, VaultEntry] = {}
        self._handlers: dict[str, Callable[[VaultRequest], VaultResponse]] = {
            "put": self._put,
            "get": self._get,
            "memory": self._memory,
        }
        self._server: socket.socket | None = None
        self._lock_fd: int | None = None
        self._stopped = False

    def __enter__(self) -> "WeightVault":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def start(self) -> str:
        path = self.socket_path
        if self._server is not None:
            return path
        ensure_private_socket_dir(os.path.dirname(path), self.strict_perms)
        lock_fd = os.open(f"{path}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(lock_fd)
            raise WeightCacheUnavailableError(f"Vault locked: {path}") from exc
        self._lock_fd, self._stopped = lock_fd, False
        try:
            with suppress(FileNotFoundError):
                os.unlink(path)
            self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._server.bind(path)
            os.chmod(path, 0o600)
            self._server.listen(64)
            self._server.settimeout(0.5)
        except BaseException:
            self.close()
            raise
        return path

    def serve_forever(self) -> None:
        self.start()
        while not self._stopped and self._server is not None:
            try:
                conn, _ = self._server.accept()
            except OSError as exc:
                if self._stopped or exc.errno in (errno.EBADF, errno.EINVAL):
                    break
                if not isinstance(exc, TimeoutError):
                    logger.warning("Transient error accepting client: %s", exc)
            else:
                self.handle_connection(conn)

    def stop(self) -> None:
        self._stopped = True

    def close(self) -> None:
        self._stopped = True
        if self._server is not None:
            with suppress(OSError):
                self._server.close()
        while self.entries:
            self.entries.popitem()[1].close()
        if self._lock_fd is not None:
            with suppress(OSError):
                os.unlink(self.socket_path)
            with suppress(OSError):
                os.close(self._lock_fd)
        self._server = self._lock_fd = None

    def handle_connection(self, conn: socket.socket) -> None:
        req: VaultRequest | None = None
        with conn:
            try:
                conn.settimeout(_CLIENT_TIMEOUT_S)
                verify_peer_is_owner(conn)
                raw = recv_msg(conn)
                assert isinstance(raw, VaultRequest)
                req = raw
                send_msg(conn, self._handlers[req.op](req))
            except (ConnectionError, EOFError, TimeoutError):
                logger.warning("Weight vault client disconnected or timed out")
            except Exception as e:
                logger.exception("Error handling weight vault client; continuing")
                with suppress(OSError):
                    send_msg(conn, RuntimeError(str(e)))
            finally:
                if (
                    req is not None
                    and req.entry is not None
                    and self.entries.get(req.slot) is not req.entry
                ):
                    req.entry.close()

    def _put(self, req: VaultRequest) -> None:
        assert req.entry is not None
        if (old := self.entries.pop(req.slot, None)) is not None:
            old.close()
        self.entries[req.slot] = req.entry

    def _get(self, req: VaultRequest) -> VaultEntry | WeightCacheKey | None:
        entry = self.entries.get(req.slot)
        if entry is None:
            return None
        return entry if entry.cache_key == req.cache_key else entry.cache_key

    def _memory(self, req: VaultRequest) -> int:
        entry = self.entries.get(req.slot)
        return entry.memory_bytes if entry is not None else 0
