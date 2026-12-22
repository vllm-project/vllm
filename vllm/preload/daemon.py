# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-CUDA WeightVault keepalive server for `vllm preload`."""

import fcntl
import os
import selectors
import socket
import threading
from contextlib import suppress
from typing import Any

from vllm.logger import init_logger
from vllm.preload.ipc_backends.serial_utils import (
    SharedFileDescriptor,
    recv_msg,
    send_msg,
)
from vllm.preload.protocol import (
    WeightCacheKey,
    WeightCacheUnavailableError,
    ensure_private_socket_dir,
    get_vault_socket_path,
    verify_peer_is_owner,
)

logger = init_logger(__name__)


def _close_entry(entry: dict[str, Any] | None) -> None:
    if entry is None:
        return
    for storage in entry.get("storages", ()):
        if isinstance(fd := getattr(storage, "fd", None), SharedFileDescriptor):
            fd.close()


class WeightVault:
    """Zero-CUDA FD holder serving VMM weight snapshots over an AF_UNIX socket."""

    def __init__(
        self,
        socket_path: str | None = None,
        *,
        socket_dir: str | None = None,
        strict_perms: bool | None = None,
    ) -> None:
        self.socket_path = socket_path or get_vault_socket_path(socket_dir)
        auto_socket = socket_path is None and socket_dir is None
        self.strict_perms = auto_socket if strict_perms is None else strict_perms
        self.entries: dict[tuple[str, str], dict[str, Any]] = {}
        self._watchers: list[socket.socket] = []
        self._selector: selectors.BaseSelector | None = None
        self._server: socket.socket | None = None
        self._lock_fd: int | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def __enter__(self) -> "WeightVault":
        if self._server is None:
            self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def start(self) -> str:
        """Acquire the per-socket lock, bind the AF_UNIX socket, and start serving."""
        ensure_private_socket_dir(
            os.path.dirname(self.socket_path), strict_perms=self.strict_perms
        )
        lock_fd = os.open(f"{self.socket_path}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(lock_fd)
            raise WeightCacheUnavailableError(
                f"Another weight vault already owns {self.socket_path}"
            ) from exc

        with suppress(FileNotFoundError):
            os.unlink(self.socket_path)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(self.socket_path)
            os.chmod(self.socket_path, 0o600)
            server.listen()
        except BaseException:
            server.close()
            os.close(lock_fd)
            raise

        selector = selectors.DefaultSelector()
        selector.register(server, selectors.EVENT_READ, data="accept")
        self._lock_fd = lock_fd
        self._server = server
        self._selector = selector
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._serve_loop, name="vllm-weight-vault", daemon=True
        )
        self._thread.start()
        return self.socket_path

    def _serve_loop(self) -> None:
        with suppress(OSError):
            while (
                not self._stop.is_set()
                and self._selector is not None
                and self._server is not None
            ):
                for key, _ in self._selector.select(timeout=0.5):
                    if key.data == "accept":
                        conn, _ = self._server.accept()
                        self.handle_connection(conn)
                    else:
                        watcher = key.fileobj
                        assert isinstance(watcher, socket.socket)
                        self._drop_watcher(watcher)

    def _drop_watcher(self, watcher: socket.socket) -> None:
        if self._selector is not None:
            with suppress(KeyError, ValueError):
                self._selector.unregister(watcher)
        with suppress(ValueError):
            self._watchers.remove(watcher)
        with suppress(OSError):
            watcher.close()

    def _dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        gpu_uuid = request.get("gpu_uuid")
        role = request.get("role", "target")
        if not isinstance(gpu_uuid, str) or not isinstance(role, str):
            return {"status": "error", "message": "Missing gpu_uuid or role"}
        key = (gpu_uuid, role)
        entry = self.entries.get(key)
        match request.get("cmd"):
            case "put_state":
                _close_entry(self.entries.pop(key, None))
                self.entries[key] = request
                return {"status": "ok"}
            case "get_state":
                client_key = request.get("cache_key")
                if entry is None:
                    return {"status": "miss"}
                if not isinstance(client_key, WeightCacheKey):
                    return {"status": "error", "message": "Missing cache_key"}
                if mismatched := entry["cache_key"].mismatched_fields(client_key):
                    return {"status": "mismatch", "fields": mismatched}
                return {**entry, "status": "ok"}
            case "get_memory":
                memory_bytes = entry["memory_bytes"] if entry is not None else 0
                return {
                    "status": "ok",
                    "memory_bytes": memory_bytes,
                    "gpu_uuid": key[0],
                }
            case "evict":
                _close_entry(self.entries.pop(key, None))
                return {"status": "ok", "evicted": entry is not None}
            case cmd:
                return {"status": "error", "message": f"Unknown command {cmd!r}"}

    def handle_connection(self, conn: socket.socket) -> None:
        keep_open = False
        try:
            verify_peer_is_owner(conn)
            request = recv_msg(conn)
            if request.get("cmd") == "watch":
                send_msg(conn, {"status": "ok"})
                self._watchers.append(conn)
                if self._selector is not None:
                    self._selector.register(conn, selectors.EVENT_READ, data="watch")
                keep_open = True
                return
            send_msg(conn, self._dispatch(request))
        except (ConnectionError, EOFError):
            logger.warning("Weight vault client disconnected mid-request")
        except Exception as exc:
            logger.exception("Error handling weight vault client; continuing")
            with suppress(OSError):
                send_msg(conn, {"status": "error", "message": str(exc)})
        finally:
            if not keep_open:
                with suppress(OSError):
                    conn.close()

    def close(self) -> None:
        """Stop serving and release all held VMM file descriptors."""
        self._stop.set()
        if self._server is not None:
            with suppress(OSError):
                self._server.shutdown(socket.SHUT_RDWR)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        for handle in (self._selector, self._server, *self._watchers):
            if handle is not None:
                with suppress(OSError):
                    handle.close()
        for entry in self.entries.values():
            _close_entry(entry)
        self.entries.clear()
        self._watchers.clear()
        if self._lock_fd is not None:
            with suppress(OSError):
                os.unlink(self.socket_path)
            with suppress(OSError):
                os.close(self._lock_fd)
        self._selector = None
        self._server = None
        self._thread = None
        self._lock_fd = None
