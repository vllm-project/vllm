# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-CPU Unix-socket FD holder for `--weight-cache-backend host_shm`.

Kept in its own lightweight module free of `vllm.distributed` / FlashInfer /
CUDA runtime imports so the spawned FD-holder process forks its short-lived GPU
builder child before any CUDA context is created and serves `/dev/shm` FDs with
0 MiB of resident GPU VRAM.
"""

from __future__ import annotations

import contextlib
import fcntl
import multiprocessing
import os
import select
import signal
import socket
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from vllm.logger import configure_logging, init_logger
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.protocol import (
    WeightCacheKey,
    WeightCacheUnavailableError,
    ensure_private_socket_dir,
    verify_peer_is_owner,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.preload.ipc_backends.base import StorageEntry
    from vllm.preload.transport import SeedConfig
    from vllm.preload.utils import DaemonRole

logger = init_logger(__name__)


def _acquire_socket_lock(socket_path: str) -> int:
    lock_fd = os.open(f"{socket_path}.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        os.close(lock_fd)
        raise WeightCacheUnavailableError(
            f"Another weight cache daemon already owns {socket_path}"
        ) from e
    return lock_fd


class GpuFreeHostShmServer:
    """Pure-CPU Unix-socket FD holder for `host_shm` (0 MiB resident GPU VRAM)."""

    def __init__(self, payload: dict) -> None:
        self.role: DaemonRole = payload["role"]
        self.global_rank: int = payload["global_rank"]
        self.socket_dir: str | None = payload["socket_dir"]
        self.socket_path: str = payload["socket_path"]
        self.gpu_uuid: str = payload["gpu_uuid"]
        self.cache_key: WeightCacheKey = payload["cache_key"]
        self.loaded_rope_parameters_hash: str | None = payload[
            "loaded_rope_parameters_hash"
        ]
        self.backend_name: str = payload["backend_name"]
        self.storages: list[StorageEntry] = payload["storages"]
        self.manifest: dict = payload["manifest"]
        self.aliases: dict[str, str] = payload["aliases"]
        self.attrs: dict[str, bool] = payload["attrs"]
        self._watchers: list[socket.socket] = []

    def _close_fds(self) -> None:
        for entry in self.storages:
            fd = getattr(entry, "fd", None)
            if fd is not None:
                with contextlib.suppress(OSError):
                    fd.close()

    def serve_forever(self, ready_callback: Callable[[], None] | None = None) -> None:
        def _shutdown(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        ensure_private_socket_dir(
            os.path.dirname(self.socket_path), strict_perms=self.socket_dir is None
        )
        lock_fd = _acquire_socket_lock(self.socket_path)
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(self.socket_path)
        os.chmod(self.socket_path, 0o600)
        server.listen()
        logger.info(
            "GPU-free host_shm weight cache %s daemon rank %d serving on %s "
            "(0 MiB GPU VRAM)",
            self.role,
            self.global_rank,
            self.socket_path,
        )
        if ready_callback is not None:
            ready_callback()
        try:
            while True:
                conn, _ = server.accept()
                with conn:
                    try:
                        verify_peer_is_owner(conn)
                        self._handle_connection(conn)
                    except (ConnectionError, EOFError):
                        logger.warning("Client disconnected mid-request")
                    except Exception as e:
                        logger.exception(
                            "Error handling weight cache client; continuing"
                        )
                        with contextlib.suppress(OSError):
                            send_msg(conn, {"status": "error", "message": str(e)})
        finally:
            server.close()
            for watcher in self._watchers:
                watcher.close()
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
            os.close(lock_fd)
            self._close_fds()

    def _handle_connection(self, conn: socket.socket) -> None:
        request = recv_msg(conn)
        cmd = request.get("cmd")
        if cmd == "get_state":
            client_key = request.get("cache_key")
            if not isinstance(client_key, WeightCacheKey):
                send_msg(conn, {"status": "error", "message": "Missing cache_key"})
                return
            mismatched = self.cache_key.mismatched_fields(client_key)
            if (
                request.get("is_reload")
                and mismatched == ["rope_parameters_hash"]
                and self.loaded_rope_parameters_hash is not None
                and client_key.rope_parameters_hash == self.loaded_rope_parameters_hash
            ):
                mismatched = []
            if mismatched:
                logger.warning("WeightCacheKey mismatch on fields: %s", mismatched)
                send_msg(conn, {"status": "mismatch", "fields": mismatched})
                return
            send_msg(
                conn,
                {
                    "status": "ok",
                    "backend": self.backend_name,
                    "storages": self.storages,
                    "manifest": self.manifest,
                    "aliases": self.aliases,
                    "attrs": self.attrs,
                    "gpu_uuid": self.gpu_uuid,
                },
            )
            logger.info_once(
                "Weight cache %s daemon rank %d sent %d host_shm storages "
                "(+%d aliases) to engine",
                self.role,
                self.global_rank,
                len(self.storages),
                len(self.aliases),
            )
        elif cmd == "get_memory":
            send_msg(
                conn,
                {
                    "status": "ok",
                    "memory_bytes": 0,
                    "gpu_uuid": self.gpu_uuid,
                },
            )
        elif cmd == "watch":
            alive = []
            for watcher in self._watchers:
                readable, _, _ = select.select([watcher], [], [], 0)
                if readable:
                    watcher.close()
                else:
                    alive.append(watcher)
            self._watchers = alive
            self._watchers.append(conn.dup())
            send_msg(conn, {"status": "ok"})
        else:
            send_msg(conn, {"status": "error", "message": f"Unknown command {cmd!r}"})


def run_host_shm_gpu_free_daemon(
    global_rank: int,
    local_rank: int,
    vllm_config: VllmConfig,
    distributed_init_method: str,
    socket_dir: str | None,
    ready_queue: multiprocessing.Queue[tuple[DaemonRole, int]],
    *,
    is_draft: bool = False,
    seed_config: SeedConfig | None = None,
    device_index: int | None = None,
    warmup_cache_stores: Iterable[str] = (),
    weight_cache_backend: str = "host_shm",
) -> None:
    """Fork a short-lived GPU builder child before importing CUDA runtime
    modules, keeping the serving parent at 0 MiB GPU VRAM."""
    if logging_config := getattr(vllm_config, "logging_config", None):
        configure_logging(logging_config)

    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    child_pid = os.fork()
    if child_pid == 0:
        parent_sock.close()
        exit_code = 1
        try:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            from vllm.preload.daemon import WeightCacheDaemon, get_current_device_uuid
            from vllm.preload.model_share import abort_async_model_load

            daemon = WeightCacheDaemon(
                vllm_config,
                global_rank,
                local_rank,
                distributed_init_method,
                socket_dir,
                is_draft=is_draft,
                seed_config=seed_config,
                device_index=device_index,
                warmup_cache_stores=warmup_cache_stores,
                weight_cache_backend=weight_cache_backend,
            )
            daemon.load_model()
            if not daemon.serves_model:
                daemon.release_distributed()
                send_msg(child_sock, {"status": "no_serve"})
                exit_code = 0
            else:
                try:
                    daemon.warmup()
                    daemon.capture_state()
                except BaseException:
                    abort_async_model_load(daemon.model)
                    raise
                daemon.release_distributed()
                gpu_uuid = get_current_device_uuid()
                socket_path = daemon._socket_path
                storages, manifest, aliases, attrs = daemon._export_state()
                send_msg(
                    child_sock,
                    {
                        "status": "ok",
                        "role": daemon.role,
                        "global_rank": daemon.global_rank,
                        "socket_dir": daemon.socket_dir,
                        "socket_path": socket_path,
                        "gpu_uuid": gpu_uuid,
                        "cache_key": daemon.cache_key,
                        "loaded_rope_parameters_hash": (
                            daemon.loaded_rope_parameters_hash
                        ),
                        "backend_name": daemon.backend_name,
                        "storages": storages,
                        "manifest": manifest,
                        "aliases": aliases,
                        "attrs": attrs,
                    },
                )
                exit_code = 0
        except BaseException as exc:
            logger.exception("host_shm builder child rank %d failed", global_rank)
            with contextlib.suppress(OSError):
                send_msg(child_sock, {"status": "error", "message": str(exc)})
        finally:
            with contextlib.suppress(OSError):
                child_sock.close()
            os._exit(exit_code)

    child_sock.close()

    def _forward_shutdown(signum, frame):
        with contextlib.suppress(ProcessLookupError):
            os.kill(child_pid, signum)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(child_pid, 0)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, _forward_shutdown)
    signal.signal(signal.SIGTERM, _forward_shutdown)
    payload: dict | None = None
    try:
        with parent_sock:
            payload = recv_msg(parent_sock)
    except EOFError:
        payload = None
    _, wait_status = os.waitpid(child_pid, 0)
    if not os.WIFEXITED(wait_status) or os.WEXITSTATUS(wait_status) != 0:
        msg = (
            payload.get("message")
            if isinstance(payload, dict) and payload.get("message")
            else f"host_shm builder child exited with status {wait_status}"
        )
        raise RuntimeError(msg)
    if payload is None or payload.get("status") == "error":
        msg = (
            payload.get("message", "Unknown builder error")
            if isinstance(payload, dict)
            else "Missing builder payload"
        )
        raise RuntimeError(msg)
    if payload.get("status") == "no_serve":
        return

    holder = GpuFreeHostShmServer(payload)
    holder.serve_forever(
        ready_callback=lambda: ready_queue.put((holder.role, holder.global_rank))
    )
