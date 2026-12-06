# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded NIXL weight transfer engine (trainer side).

The NIXL transport of `sharded_trainer`: every trainer rank's server is a
child process of the rank that shares the rank's GPU over CUDA IPC, and the
rank calls it over a socket that only the two of them hold.
"""

import contextlib
import itertools
import json
import os
import socket
import subprocess
import sys
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from typing import Any, ClassVar

import torch

from vllm.distributed.weight_transfer.base import TrainerInitInfo
from vllm.distributed.weight_transfer.packed_tensor import dtype_name
from vllm.distributed.weight_transfer.sharded_nixl_engine import (
    ShardedNIXLWeightTransferInitInfo,
    ShardedNIXLWeightTransferUpdateInfo,
    _NIXLAgent,
    blob_to_text,
    text_to_blob,
)
from vllm.distributed.weight_transfer.sharded_trainer import (
    ShardedTrainerInitInfo,
    ShardedTrainerWeightTransferEngine,
    _TrainerServer,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

# Calls of its rank a server runs at once: the publishes not yet confirmed,
# one wait for released units, and the reports of a failed sync.
_LINK_CALLS = 8
_STOP_TIMEOUT_S = 30.0
_SERVER_PROGRAM = (
    "from vllm.distributed.weight_transfer.sharded_nixl_trainer import "
    "_run_server; _run_server()"
)
_GONE = "Sharded NIXL: the trainer server stopped"


@dataclass
class ShardedNIXLTrainerInitInfo(ShardedTrainerInitInfo, TrainerInitInfo):
    """Trainer init info for the sharded-NIXL backend; the same on every rank
    except `rank` (rank 0 is the sender)."""

    backend: ClassVar[str] = "sharded_nixl"


# On the link, a call is `(id, method, args)` and its answer is
# `(id, error, result)`, where `error` is None or the server's words.


class _ServerLink:
    """A trainer rank's end of the socket to its server. Any thread may call
    it, and the answers come back in any order."""

    def __init__(
        self, sock: socket.socket, process: subprocess.Popen | None = None
    ) -> None:
        self._sock = sock
        self._process = process
        # its own descriptor: `close` ends its reads through `_sock`
        self._conn = Connection(os.dup(sock.fileno()))
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._ids = itertools.count()
        self._calls: dict[int, tuple[str, Future]] = {}
        self._down = False
        self._reader = threading.Thread(
            target=self._read, name="server-link", daemon=True
        )
        self._reader.start()

    def call(self, method: str, *args: Any) -> Future:
        """Send one call to the server; return the future of its answer.

        Raises:
            RuntimeError: the server stopped.

        """
        future: Future = Future()
        with self._lock:
            if self._down:
                raise RuntimeError(_GONE)
            call_id = next(self._ids)
            self._calls[call_id] = (method, future)
        try:
            with self._send_lock:
                self._conn.send((call_id, method, args))
        except BaseException as e:
            with self._lock:
                self._calls.pop(call_id, None)
            if isinstance(e, OSError):
                raise RuntimeError(_GONE) from e
            raise
        return future

    def _read(self) -> None:
        try:
            while True:
                call_id, error, result = self._conn.recv()
                with self._lock:
                    method, future = self._calls.pop(call_id)
                if error is None:
                    future.set_result(result)
                else:
                    future.set_exception(
                        RuntimeError(
                            f"Sharded NIXL: the trainer server failed in "
                            f"{method}: {error}"
                        )
                    )
        except (EOFError, OSError):
            pass
        except BaseException:
            logger.exception("Sharded NIXL: the link to the trainer server failed")
        with self._lock:
            self._down = True
            calls, self._calls = self._calls, {}
        for _, future in calls.values():
            future.set_exception(RuntimeError(_GONE))

    def close(self) -> int | None:
        """Close the rank's end, which stops the server; return the exit code
        of the server's process, if this link started one."""
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        self._reader.join(timeout=5)
        self._conn.close()
        self._sock.close()
        if self._process is None:
            return None
        try:
            return self._process.wait(_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            logger.warning("Sharded NIXL: the trainer server did not stop; killing it")
            self._process.kill()
            return self._process.wait()


def _start_server() -> _ServerLink:
    """Start the server's program as a child of this process; return the link
    to it. The child gets only the other end of the link's socket."""
    ours, theirs = socket.socketpair()
    try:
        process = subprocess.Popen(
            [sys.executable, "-c", _SERVER_PROGRAM, str(theirs.fileno())],
            pass_fds=[theirs.fileno()],
            stdin=subprocess.DEVNULL,
        )
    except BaseException:
        ours.close()
        raise
    finally:
        theirs.close()
    return _ServerLink(ours, process)


def _serve_calls(conn: Connection, server: Any) -> None:
    """Run the rank's calls on `server`, several at a time, until the rank's
    end of the socket closes."""
    send_lock = threading.Lock()

    def run(call_id: int, method: str, args: tuple) -> None:
        error, result = None, None
        try:
            result = getattr(server, method)(*args)
        except BaseException as e:
            logger.exception("Sharded NIXL: the trainer server failed in %s", method)
            error = repr(e)
        with send_lock, contextlib.suppress(OSError):
            try:
                conn.send((call_id, error, result))
            except OSError:
                raise
            except Exception as e:
                conn.send((call_id, f"its answer was not sent: {e!r}", None))

    with ThreadPoolExecutor(_LINK_CALLS, thread_name_prefix="rank-call") as pool:
        with contextlib.suppress(EOFError, OSError):
            while True:
                pool.submit(run, *conn.recv())
        # the rank is gone: wake its calls that still wait on the workers
        server.set_gather_error("the trainer rank closed its link")


class _NIXLTrainerServer(_TrainerServer):
    """One trainer rank's server on NIXL: a process of its own, with its own
    NIXL agent, which its arena is registered with."""

    backend_label = "Sharded NIXL"
    backend_tag = "nixl"

    def __init__(self, *, name: str, pull_threads: int, **settings: Any) -> None:
        super().__init__(**settings)
        self._name = name
        self._agent: _NIXLAgent | None = None
        self._pinned: Any = None
        self._peers: dict[int, str] = {}  # registered workers, by consumer id
        self._others: list[str] = []  # the other ranks' trainer servers
        # A pull waits for its unit and for arena room, so each runs on a
        # thread of its own, off the reader thread.
        self._pulls = ThreadPoolExecutor(pull_threads, thread_name_prefix="pull")

    def warmup_nixl(self) -> bytes:  # unref: ignore[unused-method]
        """Create the NIXL agent and register the arena with it, while the
        rank's GPU is idle; return the blob a worker reaches this server by."""
        device = torch.device("cuda", self._device_index)
        return self._serve(
            torch.empty(self._arena_bytes, dtype=torch.uint8, device=device)
        )

    def _serve(self, arena: torch.Tensor) -> bytes:
        self._arena = arena
        self._agent = _NIXLAgent(self._name, self._on_message)
        self._pinned = self._agent.pin(arena)  # before the blob names it
        return self._agent.blob

    def _on_message(
        self, sender: str, kind: str, fields: list[int], body: bytes
    ) -> None:
        if kind == "issue":
            self._pulls.submit(self._serve_pull, sender, *fields)
        elif kind == "release":
            self.release(fields[0])
        elif kind == "abort":
            self.set_gather_error(body.decode(), fields[0])
        elif kind == "register":
            self._take_registration(fields[0], json.loads(body))
        else:
            raise ValueError(f"Sharded NIXL: unknown message {kind!r} from {sender}")

    def meet_servers(self, blobs: list[str]) -> None:
        """Load the other ranks' trainer servers, to tell them of a failed
        sync."""
        assert self._agent is not None
        self._others = [self._agent.add_peer(text_to_blob(text)) for text in blobs]

    def fail_sync(self, message: str, sync_idx: int) -> None:
        """Fail sync `sync_idx` here, and tell every other trainer server."""
        self.set_gather_error(message, sync_idx)
        for peer in self._others:
            try:
                assert self._agent is not None
                self._agent.send(peer, "abort", sync_idx, body=message.encode())
            except Exception:
                logger.exception(
                    "Sharded NIXL: %s was not told that sync %d failed", peer, sync_idx
                )

    def _take_registration(self, consumer_id: int, request: dict) -> None:
        """Load the worker from the blob its registration carries, record its
        buckets, and answer it: whom it should meet, or why it is refused."""
        assert self._agent is not None
        peer = self._agent.add_peer(text_to_blob(request["blob"]))
        buckets = [
            [(name, tuple(map(tuple, box))) for name, box in bucket]
            for bucket in request["buckets"]
        ]
        address = request["blob"] if request["serves"] else None
        try:
            met = self.register_consumer(consumer_id, buckets, address)
        except ValueError as e:
            self._agent.send(peer, "refused", consumer_id, body=str(e).encode())
            return
        self._peers[consumer_id] = peer
        answer = json.dumps(met).encode()
        self._agent.send(peer, "registered", consumer_id, body=answer)

    def _serve_pull(self, peer: str, consumer_id: int, seq: int, sync_idx: int) -> None:
        """Pack one bucket and tell its reader where it is, or why not."""
        assert self._agent is not None and self._arena is not None
        try:
            try:
                (flat,) = self.bucket(consumer_id, seq, sync_idx)
            except Exception as e:
                self._agent.send(peer, "failed", seq, sync_idx, body=repr(e).encode())
                return
            self._agent.send(
                peer,
                "ready",
                seq,
                sync_idx,
                flat.data_ptr(),
                flat.numel(),
                flat.device.index or 0,
                flat.data_ptr() - self._arena.data_ptr(),
            )
        except Exception:
            logger.exception("Sharded NIXL: a pull's answer was not sent")

    def _track_free(self, flat: torch.Tensor, offset: int) -> None:
        """Nothing to arrange: the worker's read carries the release, which
        comes back as a message."""

    def begin_sync(self, live_consumer_ids: list[int], sync_idx: int) -> None:
        super().begin_sync(live_consumer_ids, sync_idx)
        if self._agent is not None:
            self._agent.set_in_sync(True)

    def end_sync(self) -> list[int]:
        try:
            return super().end_sync()
        finally:
            if self._agent is not None:
                self._agent.set_in_sync(False)

    def shutdown(self) -> None:
        self._pulls.shutdown(wait=False, cancel_futures=True)
        if self._agent is not None:
            with contextlib.suppress(Exception):
                self._agent.unpin(self._pinned)
            self._agent.close()
            self._agent = None
        self._arena = None


def _run_server() -> None:  # unref: ignore[unused-function]
    """The trainer server's program. Its rank starts it as a child process
    with the server's end of their socket as the argument; the rank's first
    call makes the server, on the rank's GPU."""
    conn = Connection(int(sys.argv[1]))
    try:
        call_id, _, (device_index, settings) = conn.recv()
    except (EOFError, OSError):
        return
    try:
        if device_index is not None:
            torch.accelerator.set_device_index(device_index)
        server = _NIXLTrainerServer(**settings)
    except BaseException as e:
        conn.send((call_id, repr(e), None))
        raise
    conn.send((call_id, None, None))
    try:
        _serve_calls(conn, server)
    finally:
        server.shutdown()


class ShardedNIXLTrainerWeightTransferEngine(
    ShardedTrainerWeightTransferEngine[ShardedNIXLTrainerInitInfo]
):
    """Trainer-side engine for the sharded-NIXL backend, on every trainer rank."""

    init_info_cls = ShardedNIXLTrainerInitInfo
    backend_label = "Sharded NIXL"
    backend_tag = "nixl"

    def _remote(self, method: str, *args: Any) -> Any:
        return self._server.call(method, *args)

    def _rpc(self, method: str, *args: Any) -> Any:
        return self._remote(method, *args).result()

    def _wait(self, handle: Any) -> Any:
        return handle.result()

    def get_worker_init_payload(self) -> dict:
        """The worker-side init payload, from retained state; no collective,
        so a restarted inference engine can rejoin between syncs.

        Raises:
            RuntimeError: before `trainer_init` gathered the servers' blobs.

        """
        if self._server_names is None:
            raise RuntimeError("get_worker_init_payload needs trainer_init first.")
        ii = self._init_info
        return asdict(
            ShardedNIXLWeightTransferInitInfo(
                trainer_blobs=self._server_names,
                names=[m.name for m in self._meta],
                dtype_names=[dtype_name(m.dtype) for m in self._meta],
                shapes=[list(m.shape) for m in self._meta],
                owner_sets=self._owner_sets,
                name_owner_class=self._name_owner_class,
                num_consumers=ii.num_consumers,
                workers_per_replica=ii.workers_per_replica,
                buffer_bytes=ii.buffer_bytes,
                num_buffers=ii.num_buffers,
                retransmit=bool(ii.retransmit),
                stall_timeout_s=ii.stall_timeout_s,
            )
        )

    def _spawn_server(self) -> None:
        ii = self._init_info
        name = f"vllm_nixl_producer_{uuid.uuid4().hex[:12]}_rk{ii.rank}"
        served = {
            m.name: (dtype_name(m.dtype), tuple(m.shape))
            for m in self._meta
            if m.name in self._owned_names
        }
        units = {
            m.name: u
            for m, u in zip(self._meta, self._units)
            if m.name in self._owned_names
        }
        # The child has the rank's environment, so the same device index is
        # the same GPU there.
        device_index = (
            torch.accelerator.current_device_index()
            if torch.cuda.is_available()
            else None
        )
        settings = dict(
            name=name,
            # every pull in flight may wait in the server for its unit
            pull_threads=max(1, len(self._pullers()) * ii.num_buffers),
            served=served,
            units=units,
            arena_bytes=self._arena_bytes(),
            bucket_bytes=ii.buffer_bytes,
            stall_timeout_s=ii.stall_timeout_s,
            workers_per_replica=ii.workers_per_replica,
        )
        self._server = _start_server()
        try:
            self._rpc("start", device_index, settings)
            # what a worker reaches this server by: on NIXL, its blob as text
            self._server_name = blob_to_text(self._rpc("warmup_nixl"))
        except BaseException:
            self.shutdown()
            raise

    def _update_payload(self, route: list[int] | None) -> dict:
        info = ShardedNIXLWeightTransferUpdateInfo(sync_idx=self._sync_idx, route=route)
        # no route: every deployment pulls from the trainer, as the default
        return {k: v for k, v in asdict(info).items() if v is not None}

    def _all_gather_server_names(self, world: int, rank: int) -> list[str]:
        names = super()._all_gather_server_names(world, rank)
        self._meet_servers(names)
        return names

    def _meet_servers(self, names: list[str]) -> None:
        """Hand this rank's server the other ranks' servers, by their blobs,
        so that it can tell them of a failed sync."""
        self._rpc("meet_servers", [n for r, n in enumerate(names) if r != self.rank])

    def _fail_producers(self, message: str) -> None:
        """Fail this sync on every producer: this rank's server is told, and
        it tells the others."""
        with contextlib.suppress(Exception):
            self._rpc("fail_sync", message, self._sync_idx)

    def shutdown(self) -> None:
        if self._server is None:
            return
        with contextlib.suppress(Exception):
            self._rpc("shutdown")
        self._server.close()
        self._server = None
        self._inflight.clear()
