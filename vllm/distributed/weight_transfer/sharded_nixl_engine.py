# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded NIXL weight transfer engine (consumer side).

The NIXL transport of `sharded_engine`: a pull is a message to its source
and a NIXL read into a slot of the worker's receive arena.

This file also holds what both sides of the transport share: the one NIXL
agent of a process, with the thread that reads its incoming messages.
"""

import threading
from collections.abc import Callable
from typing import Any

import torch

from vllm.distributed import nixl_utils
from vllm.logger import init_logger

logger = init_logger(__name__)

# The agent's `sync_mode` and the calls below were run on this version.
NIXL_MIN_VERSION = "1.5.0"

# Seconds the reader thread sleeps between polls: during a sync, where every
# pull waits on it, and between syncs.
_POLL_SYNC_S = 200e-6
_POLL_IDLE_S = 10e-3


def encode(kind: str, *fields: int, body: bytes = b"") -> bytes:
    """One message: a line of `kind` and integer `fields`, then `body`."""
    head = " ".join([kind, *(str(int(f)) for f in fields)])
    return head.encode("ascii") + b"\n" + body


def decode(raw: bytes | str) -> tuple[str, list[int], bytes]:
    """The `kind`, `fields` and `body` of a message `encode` made.

    Raises:
        ValueError: `raw` is not such a message.

    """
    data = raw.encode("latin-1") if isinstance(raw, str) else bytes(raw)
    head, sep, body = data.partition(b"\n")
    kind, *fields = head.decode("ascii").split(" ")
    if not sep or not kind:
        raise ValueError(f"Sharded NIXL: not a message: {data[:64]!r}")
    return kind, [int(f) for f in fields], body


def _memory_kind(device: torch.device) -> str:
    return "VRAM" if device.type == "cuda" else "DRAM"


class _NIXLAgent:
    """The NIXL agent of this process and the thread that reads its incoming
    messages. Any thread may call it: the agent is in NIXL's strict mode."""

    def __init__(
        self, name: str, on_message: Callable[[str, str, list[int], bytes], None]
    ) -> None:
        """Make the agent and start its reader thread.

        Args:
            name: this agent's name; a peer sees it as the sender.
            on_message: called on the reader thread with the sender, the
                kind, the fields and the body of each incoming message.

        Raises:
            RuntimeError: NIXL is not installed, or is older than
                `NIXL_MIN_VERSION`.

        """
        wrapper = nixl_utils.NixlWrapper
        config = nixl_utils.nixl_agent_config
        sync = nixl_utils.nixl_thread_sync_t
        if wrapper is None or config is None or sync is None:
            raise RuntimeError("Sharded NIXL: the NIXL package is not installed")
        nixl_utils.check_nixl_version(NIXL_MIN_VERSION)
        self._agent = wrapper(
            name, config(backends=[], sync_mode=sync.NIXL_THREAD_SYNC_STRICT)
        )
        self._agent.create_backend("UCX", {})
        self._on_message = on_message
        self._in_sync = False
        self._closed = False
        self._wake = threading.Event()
        self._error: BaseException | None = None
        self._reader = threading.Thread(
            target=self._read, name=f"{name}-reader", daemon=True
        )
        self._reader.start()

    def _read(self) -> None:
        while not self._closed:
            try:
                for sender, messages in (self._agent.get_new_notifs() or {}).items():
                    for raw in messages:
                        self._on_message(str(sender), *decode(raw))
            except BaseException as e:
                logger.exception("Sharded NIXL: the reader thread failed")
                self._error = e
                return
            self._wake.wait(_POLL_SYNC_S if self._in_sync else _POLL_IDLE_S)
            self._wake.clear()

    def check(self) -> None:
        """Raise if the reader thread failed; no message arrives after that.

        Raises:
            RuntimeError: the reader thread failed.

        """
        if self._error is not None:
            raise RuntimeError(
                "Sharded NIXL: the reader thread failed"
            ) from self._error

    def set_in_sync(self, in_sync: bool) -> None:
        """Poll at the sync's pace from now on, or at the idle pace."""
        self._in_sync = in_sync
        self._wake.set()

    @property
    def blob(self) -> bytes:
        """What a peer needs to reach this agent and to read its memory. It
        names the memory pinned so far: pin before handing it out."""
        return self._agent.get_agent_metadata()

    def add_peer(self, blob: bytes) -> str:
        """Load the agent `blob` describes; return the name to reach it by."""
        peer = self._agent.add_remote_agent(blob)
        if isinstance(peer, bytes):  # NIXL names a loaded agent in bytes
            peer = peer.decode()
        self._agent.make_connection(peer)
        return peer

    def send(self, peer: str, kind: str, *fields: int, body: bytes = b"") -> None:
        """Send one message to `peer`."""
        self.check()
        self._agent.send_notif(peer, encode(kind, *fields, body=body))

    def pin(self, memory: torch.Tensor) -> Any:
        """Register `memory` for reads; return what `unpin` takes."""
        registration = self._agent.get_reg_descs(memory)
        self._agent.register_memory(registration)
        return registration

    def unpin(self, registration: Any) -> None:
        """Drop a registration `pin` took."""
        self._agent.deregister_memory(registration)

    def read(
        self,
        peer: str,
        target: torch.Tensor,
        address: int,
        device_index: int,
        release: bytes,
    ) -> Any:
        """Start reading `target.numel()` bytes at `address` of `peer` into
        `target`; `peer` gets the message `release` when the read is done.
        Both ends are pinned memory on the same kind of device. Returns the
        handle `read_done` takes.

        Raises:
            RuntimeError: NIXL refused the read.

        """
        self.check()
        kind = _memory_kind(target.device)
        index = target.device.index or 0
        local = self._agent.get_xfer_descs(
            [(target.data_ptr(), target.numel(), index)], kind
        )
        remote = self._agent.get_xfer_descs(
            [(address, target.numel(), device_index)], kind
        )
        handle = self._agent.initialize_xfer("READ", local, remote, peer, release)
        state = self._agent.transfer(handle)
        if state not in ("PROC", "DONE"):
            self._agent.release_xfer_handle(handle)
            raise RuntimeError(f"Sharded NIXL: a read from {peer} failed: {state}")
        return handle

    def read_done(self, handle: Any) -> bool:
        """Whether the read behind `handle` is done; the handle is spent then.

        Raises:
            RuntimeError: the read failed.

        """
        state = self._agent.check_xfer_state(handle)
        if state == "PROC":
            return False
        self._agent.release_xfer_handle(handle)
        if state != "DONE":
            raise RuntimeError(f"Sharded NIXL: a read failed: {state}")
        return True

    def close(self) -> None:
        """Stop the reader thread."""
        self._closed = True
        self._wake.set()
        if threading.current_thread() is not self._reader:
            self._reader.join(timeout=5)
