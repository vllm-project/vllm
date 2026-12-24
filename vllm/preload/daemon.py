# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-CUDA WeightVault keepalive server for `vllm preload`."""

import errno
import fcntl
import os
import socket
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
_CLIENT_TIMEOUT_S = 10.0


def _close_entry(entry: dict[str, Any] | None) -> None:
    for s in (entry or {}).get("storages", ()):
        if isinstance(fd := getattr(s, "fd", None), SharedFileDescriptor):
            with suppress(OSError):
                fd.close()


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
        self.entries: dict[tuple[str, str], dict[str, Any]] = {}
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
            _close_entry(self.entries.popitem()[1])
        if self._lock_fd is not None:
            with suppress(OSError):
                os.unlink(self.socket_path)
            with suppress(OSError):
                os.close(self._lock_fd)
        self._server = self._lock_fd = None

    def handle_connection(self, conn: socket.socket) -> None:
        request: Any = None
        with conn:
            try:
                conn.settimeout(_CLIENT_TIMEOUT_S)
                verify_peer_is_owner(conn)
                request = recv_msg(conn)
                send_msg(conn, self._dispatch(request))
            except (ConnectionError, EOFError, TimeoutError):
                logger.warning("Weight vault client disconnected or timed out")
            except Exception as e:
                logger.exception("Error handling weight vault client; continuing")
                with suppress(OSError):
                    send_msg(conn, {"status": "error", "message": str(e)})
            finally:
                _close_entry(request if isinstance(request, dict) else None)

    def _dispatch(self, request: Any) -> dict[str, Any]:
        req = request if isinstance(request, dict) else {}
        gpu_uuid, role = req.get("gpu_uuid"), req.get("role", "target")
        if not isinstance(gpu_uuid, str) or not isinstance(role, str):
            return {"status": "error", "message": "Missing gpu_uuid or role"}
        key, entry = (gpu_uuid, role), self.entries.get((gpu_uuid, role))
        match req.get("cmd"):
            case "put_state":
                _close_entry(self.entries.pop(key, None))
                self.entries[key] = {k: v for k, v in req.items() if k != "cmd"}
                req.clear()
                return {"status": "ok"}
            case "get_state":
                if entry is None:
                    return {"status": "miss"}
                if not isinstance(ck := req.get("cache_key"), WeightCacheKey):
                    return {"status": "error", "message": "Missing cache_key"}
                if diff := entry["cache_key"].mismatched_fields(ck):
                    return {"status": "mismatch", "fields": diff}
                return {**entry, "status": "ok"}
            case "get_memory":
                mem = entry["memory_bytes"] if entry else 0
                return {"status": "ok", "memory_bytes": mem, "gpu_uuid": gpu_uuid}
            case "evict":
                _close_entry(self.entries.pop(key, None))
                return {"status": "ok", "evicted": entry is not None}
            case cmd:
                return {"status": "error", "message": f"Unknown command {cmd!r}"}
