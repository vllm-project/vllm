# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Daemon-to-daemon seeding over authenticated JSON/TCP or local pickle.

A `Seedable` is one kind of state a daemon can seed to or from a peer
daemon, including warmup caches and weight shards. The target names what it
wants by kind and key fields; the source resolves the key to a payload; the
target validates and installs it:

    request:  {"kind": "flashinfer_autotune", <key fields>..., "token": "..."}
    response: {"status": "ok", "payload": <kind-specific>}
              {"status": "miss"} | {"status": "error", "message": "..."}

Remote payloads are JSON values. Large binary state (weights) must not be
inlined: the payload then describes the transfer (e.g. a storage manifest), and
the caller drives the data plane itself.

The TCP connection is unencrypted beyond the shared token; keep the listener
on a trusted network.
"""

import contextlib
import hmac
import socket
import threading
import time
from collections.abc import Iterable
from typing import Any, NamedTuple, Protocol

from vllm.logger import init_logger
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.protocol import (
    WeightCacheUnavailableError,
    recv_json,
    send_json,
    verify_socket_owner,
)

logger = init_logger(__name__)

# Requests carry a kind and small key fields; payloads flow in responses.
_MAX_REMOTE_REQUEST_SIZE = 64 << 10
_REQUEST_TIMEOUT_S = 30.0
# Whole-message deadline for unauthenticated peers: a per-read timeout
# would let a peer trickle bytes forever and stall the serial accept loop.
_REMOTE_REQUEST_TIMEOUT_S = 10.0
_AUTHENTICATED_TIMEOUT_S = 300.0


class Seedable(Protocol):
    """One kind of state that can flow between peer daemons, both ways."""

    kind: str

    def request_params(self, ctx: Any) -> dict[str, Any]:
        """Target side: the key fields identifying what this rank needs."""
        ...

    def resolve(self, request: dict[str, Any]) -> Any | None:
        """Source side: produce the payload named by `request`.

        Validate the wire key first — raise an error on any malformed field
        (`ValueError` for bad values, `KeyError` for missing ones), before
        touching local state. The transport turns it into an error response.
        Return None on a miss.
        """
        ...

    def validate_remote(self, request: dict[str, Any]) -> None:
        """Raise ValueError to refuse the request on the remote JSON plane."""
        return None

    def validate_payload(self, payload: Any) -> Any:
        """Target side: validate the fetched payload, or raise ValueError."""
        ...

    def install(self, ctx: Any, payload: Any) -> None:
        """Target side: install a validated payload."""
        return None


class SeedConfig(NamedTuple):
    """A daemon's D2D endpoints and shared token (Unix paths need none)."""

    listen: tuple[str, int] | None = None
    source: str | tuple[str, int] | None = None
    token: str | None = None
    seed_weights: bool = False


class SeedTransport:
    """The D2D / peer seeding endpoint: serves and fetches seedables."""

    def __init__(
        self,
        seedables: Iterable[Seedable] = (),
        seed_config: SeedConfig | None = None,
        *,
        max_workers: int = 1,
        reuse_port: bool = False,
    ):
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        seed_config = seed_config or SeedConfig()
        listen, source, token, _ = seed_config
        remote_source = source is not None and not isinstance(source, str)
        if (listen is not None or remote_source) and not token:
            raise ValueError("A daemon-to-daemon listener/source requires a token")
        self._seedables = list(seedables)
        self._seed_config = seed_config
        self._max_workers = max_workers
        self._reuse_port = reuse_port
        self._worker_sem: threading.BoundedSemaphore | None = (
            threading.BoundedSemaphore(max_workers) if max_workers > 1 else None
        )
        self._server: socket.socket | None = None

    def fetch(
        self,
        seedable: Seedable,
        ctx: Any,
        *,
        timeout_s: float | None = None,
        source: str | tuple[str, int] | None = None,
    ) -> Any | None:
        """Fetch and validate a seed payload; None on a miss, else raise."""
        response = self.request(
            {"kind": seedable.kind, **seedable.request_params(ctx)},
            timeout_s=timeout_s,
            source=source,
        )
        if response is None:
            target = self._seed_config.source if source is None else source
            raise RuntimeError(
                f"Could not fetch the {seedable.kind} seed from "
                f"{target}; the transport logged the reason"
            )
        status = response.get("status")
        if status == "miss":
            return None
        if status != "ok":
            raise RuntimeError(
                f"Source daemon refused the {seedable.kind} seed request "
                f"(status {status}): {response.get('message', response)}"
            )
        return seedable.validate_payload(response.get("payload"))

    @property
    def source(self) -> str | tuple[str, int] | None:
        """The configured source daemon address, if any."""
        return self._seed_config.source

    @property
    def address(self) -> tuple[str, int] | None:
        """The bound `(host, port)` of the listener socket, if started."""
        server = self._server
        if server is None:
            return None
        host, port = server.getsockname()[:2]
        return str(host), int(port)

    @property
    def seeds_weights(self) -> bool:
        return self._seed_config.seed_weights

    def adopt(self, seedable: Seedable, ctx: Any) -> None:
        """Best-effort: fetch and install `seedable` from the source daemon.

        Any failure degrades to the local path with a log line.
        """
        try:
            payload = self.fetch(seedable, ctx)
        except Exception as e:
            logger.warning(
                "No remote %s seed adopted; using the local path: %s",
                seedable.kind,
                e,
            )
            return
        if payload is None:
            logger.info(
                "No remote %s seed adopted (miss); using the local path",
                seedable.kind,
            )
            return
        try:
            seedable.install(ctx, payload)
        except Exception as e:
            logger.warning(
                "Rejected the remote %s seed; using the local path: %s",
                seedable.kind,
                e,
            )
            return
        logger.info("Adopted remote %s seed", seedable.kind)

    def handle_request(self, request: Any, *, remote: bool = False) -> dict[str, Any]:
        """Source side: answer one request; remote=True applies validate_remote."""
        kind_name = request.get("kind") if isinstance(request, dict) else None
        seedable = next((s for s in self._seedables if s.kind == kind_name), None)
        if seedable is None:
            return {"status": "error", "message": "unsupported seed kind"}
        try:
            if remote:
                seedable.validate_remote(request)
            payload = seedable.resolve(request)
        except (OSError, KeyError, TypeError, ValueError) as e:
            return {"status": "error", "message": str(e)}
        if payload is None:
            return {"status": "miss"}
        return {"status": "ok", "payload": payload}

    def request(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float | None = None,
        source: str | tuple[str, int] | None = None,
    ) -> dict[str, Any] | None:
        """Send one request to the source peer; None with a log line on failure."""
        target = self._seed_config.source if source is None else source
        if target is None:
            return None
        if not isinstance(target, str) and not self._seed_config.token:
            raise ValueError("A daemon-to-daemon listener/source requires a token")
        label = payload.get("kind", "payload")
        connect_timeout = _REQUEST_TIMEOUT_S if timeout_s is None else timeout_s
        recv_timeout = _AUTHENTICATED_TIMEOUT_S if timeout_s is None else timeout_s
        try:
            if isinstance(target, str):
                response = self._request_local(
                    target,
                    payload,
                    connect_timeout=connect_timeout,
                    recv_timeout=recv_timeout,
                )
            else:
                with socket.create_connection(target, timeout=connect_timeout) as sock:
                    send_json(sock, {**payload, "token": self._seed_config.token})
                    sock.settimeout(recv_timeout)
                    deadline = (
                        time.monotonic() + recv_timeout
                        if timeout_s is not None
                        else None
                    )
                    response = recv_json(sock, deadline=deadline)
        except (OSError, ValueError, WeightCacheUnavailableError) as e:
            logger.warning(
                "Cannot fetch %s from %s over D2D; falling back locally: %s",
                label,
                target,
                e,
            )
            return None
        if not isinstance(response, dict):
            logger.warning(
                "Source %s sent a malformed response for %s; falling back locally",
                target,
                label,
            )
            return None
        return response

    def _request_local(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        connect_timeout: float = _REQUEST_TIMEOUT_S,
        recv_timeout: float = _AUTHENTICATED_TIMEOUT_S,
    ) -> Any:
        """Fetch over the source's owner-verified Unix socket (pickle)."""
        verify_socket_owner(path, strict_perms=False)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(connect_timeout)
            sock.connect(path)
            # Authenticated by ownership: seed handlers may be slow.
            sock.settimeout(recv_timeout)
            send_msg(sock, {"cmd": "seed", **payload})
            return recv_msg(sock)

    def start_listener(self) -> tuple[str, int] | None:
        """Serve this rank's seedables to peers; None when unconfigured."""
        listen = self._seed_config.listen
        if listen is None:
            return None
        if self._server is not None:
            return self._server.getsockname()[:2]
        family = socket.AF_INET6 if ":" in listen[0] else socket.AF_INET
        if self._reuse_port and listen[1] != 0:
            try:
                self._server = socket.create_server(
                    listen, family=family, reuse_port=True
                )
            except (OSError, ValueError):
                self._server = socket.create_server(listen, family=family)
        else:
            self._server = socket.create_server(listen, family=family)
        threading.Thread(
            target=self._serve,
            name="vllm-weight-cache-d2d",
            daemon=True,
        ).start()
        host, port = self._server.getsockname()[:2]
        return host, port

    def close(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            with contextlib.suppress(OSError):
                server.close()

    def __enter__(self) -> "SeedTransport":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _serve(self) -> None:
        assert self._server is not None
        # Bound once: close() nils self._server out from under the accept loop.
        server = self._server
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            if self._worker_sem is None:
                self._handle_remote_connection(conn)
                continue
            if not self._worker_sem.acquire(blocking=False):
                with contextlib.suppress(OSError):
                    conn.close()
                logger.warning("Rejecting seed peer: too many concurrent connections")
                continue
            try:
                threading.Thread(
                    target=self._run_worker,
                    args=(conn,),
                    name="vllm-seed-peer",
                    daemon=True,
                ).start()
            except BaseException:
                self._worker_sem.release()
                with contextlib.suppress(OSError):
                    conn.close()
                raise

    def _run_worker(self, conn: socket.socket) -> None:
        assert self._worker_sem is not None
        try:
            self._handle_remote_connection(conn)
        finally:
            self._worker_sem.release()

    def _handle_remote_connection(self, conn: socket.socket) -> None:
        with conn:
            try:
                request = recv_json(
                    conn,
                    max_size=_MAX_REMOTE_REQUEST_SIZE,
                    deadline=time.monotonic() + _REMOTE_REQUEST_TIMEOUT_S,
                )
                presented = request.get("token") if isinstance(request, dict) else None
                if (
                    not self._seed_config.token
                    or not isinstance(presented, str)
                    or not hmac.compare_digest(presented, self._seed_config.token)
                ):
                    send_json(
                        conn,
                        {"status": "error", "message": "Unauthorized request"},
                    )
                    return
                # Authenticated handlers (e.g. weight manifests) may be slow.
                conn.settimeout(_AUTHENTICATED_TIMEOUT_S)
                send_json(conn, self.handle_request(request, remote=True))
            except (OSError, ValueError) as e:
                with contextlib.suppress(OSError):
                    send_json(conn, {"status": "error", "message": str(e)})
            except Exception as e:
                # A handler bug or a payload json.dumps cannot serialize
                # must answer the peer and leave the listener serving.
                logger.exception("Error handling seed peer; continuing")
                with contextlib.suppress(OSError):
                    send_json(conn, {"status": "error", "message": str(e)})
