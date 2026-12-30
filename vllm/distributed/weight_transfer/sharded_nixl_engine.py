# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded NIXL weight transfer engine (consumer side).

The NIXL transport of `sharded_engine`: a pull is a message to its source
and a NIXL read into a slot of the worker's receive arena.

This file also holds what both sides of the transport share: the one NIXL
agent of a process, which reads its incoming messages.
"""

import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pybase64 as base64
import torch

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed import nixl_utils
from vllm.distributed.weight_transfer.sharded_common import (
    DEFAULT_STALL_TIMEOUT_S,
    WireBucket,
)
from vllm.distributed.weight_transfer.sharded_engine import (
    ConsumerAPI,
    ShardedWeightTransferEngine,
    ShardedWeightTransferInitInfo,
    ShardedWeightTransferUpdateInfo,
    _Bucket,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# The agent's `sync_mode` and the calls below were run on this version.
NIXL_MIN_VERSION = "1.5.0"

# Seconds between polls for messages: during a sync, where every pull waits
# on them, and a trainer server's reader thread between syncs.
_POLL_SYNC_S = 200e-6
_POLL_IDLE_S = 10e-3

# Arenas, with their agent and reads, that a read may still write into. NIXL
# cannot stop a read, so they are never freed.
_stuck: list[tuple[Any, torch.Tensor, list[Any]]] = []


def blob_to_text(blob: bytes) -> str:
    """A NIXL blob as text, for a payload that must survive JSON."""
    return base64.b64encode(blob).decode("ascii")


def text_to_blob(text: str) -> bytes:
    """The blob `blob_to_text` made text of."""
    return base64.b64decode(text, validate=True)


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
    """The NIXL agent of this process, and optionally a thread that reads its
    incoming messages. Any thread may call it: the agent is in NIXL's strict
    mode."""

    def __init__(
        self,
        name: str,
        on_message: Callable[[str, str, list[int], bytes], None],
        *,
        reader: bool = True,
    ) -> None:
        """Make the agent and start its reader thread.

        Args:
            name: this agent's name; a peer sees it as the sender.
            on_message: called with the sender, the kind, the fields and the
                body of each incoming message.
            reader: whether a thread polls for messages; otherwise the
                caller does, with `poll`.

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
        self._peers: set[str] = set()
        self._in_sync = False
        self._closed = False
        self._wake = threading.Event()
        self._error: BaseException | None = None
        self._reader: threading.Thread | None = None
        if reader:
            self._reader = threading.Thread(
                target=self._read, name=f"{name}-reader", daemon=True
            )
            self._reader.start()

    def poll(self) -> None:
        """Hand every message that arrived to `on_message`, skipping bad ones."""
        for sender, messages in (self._agent.get_new_notifs() or {}).items():
            for raw in messages:
                try:
                    self._on_message(str(sender), *decode(raw))
                except Exception:
                    logger.exception("Sharded NIXL: dropped a message from %s", sender)

    def _read(self) -> None:
        while not self._closed:
            try:
                self.poll()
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
        if peer not in self._peers:  # a peer's newer blob needs no new connection
            self._agent.make_connection(peer)
            self._peers.add(peer)
        return peer

    def send(self, peer: str, kind: str, *fields: int, body: bytes = b"") -> None:
        """Send one message to `peer`; works without the reader thread, so a
        broken agent can still send `abort`."""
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
        """Start a read of `peer`'s pinned bytes at `address` into `target`;
        `peer` gets `release` once it is done. Returns what `read_done` takes.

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
        reader = self._reader
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=5)


@dataclass
class ShardedNIXLWeightTransferInitInfo(ShardedWeightTransferInitInfo):
    """Initialization info for the sharded NIXL backend, built by the trainer
    (`ShardedNIXLTrainerWeightTransferEngine`)."""

    trainer_blobs: list[str] = field(default_factory=list)
    """The trainer servers' NIXL blobs as text, ordered by trainer rank."""


class _Pull:
    """One pull in flight: whom it asks, and what came back."""

    __slots__ = ("peer", "seq", "sync_idx", "issued", "place", "error")

    def __init__(self, peer: str, seq: int, sync_idx: int) -> None:
        self.peer, self.seq, self.sync_idx = peer, seq, sync_idx
        self.issued = time.monotonic()
        # where the bucket is at its source: address, length, device, offset
        self.place: list[int] | None = None
        self.error: str | None = None


class NIXLConsumerAPI(ConsumerAPI):
    """The NIXL transport of a worker: its own NIXL agent, which its receive
    arena is registered with, and messages to the trainer servers. It polls
    for answers only while it waits for them, in `register` and `wait`."""

    def __init__(self) -> None:
        self._agent: _NIXLAgent | None = None
        self._producers: list[str] = []
        self._consumer_id = -1
        self._pinned: Any = None
        self._arena: torch.Tensor | None = None
        # started and not done yet; kept here so a failed `get` loses none
        self._reads: list[Any] = []
        self._answers: list[tuple[str, str, bytes]] = []
        # pulls in flight by (source, bucket, sync), filled in by their answers
        self._pulls: dict[tuple[str, int, int], _Pull] = {}
        # seconds a source may stay silent while this worker waits on it,
        # and when each source was last heard
        self._stall_s = DEFAULT_STALL_TIMEOUT_S
        self._heard: dict[str, float] = {}

    def _on_message(
        self, sender: str, kind: str, fields: list[int], body: bytes
    ) -> None:
        self._heard[sender] = time.monotonic()
        if kind in ("registered", "refused"):
            self._answers.append((sender, kind, body))
        elif kind in ("ready", "failed"):
            seq, sync_idx, *place = fields
            pull = self._pulls.get((sender, seq, sync_idx))
            if pull is None:  # of a sync this worker left
                return
            if kind == "ready":
                pull.place = place
            else:
                pull.error = body.decode()
        else:
            raise ValueError(f"Sharded NIXL: unknown message {kind!r} from {sender}")

    def connect(self, init_info: Any, consumer_id: int) -> None:
        if not init_info.trainer_blobs:
            raise RuntimeError("Sharded NIXL: the init info names no trainer server")
        self.close()
        name = f"vllm_nixl_worker_{uuid.uuid4().hex[:12]}_c{consumer_id}"
        self._agent = _NIXLAgent(name, self._on_message, reader=False)
        self._producers = [
            self._agent.add_peer(text_to_blob(text)) for text in init_info.trainer_blobs
        ]
        self._consumer_id = consumer_id
        self._stall_s = float(init_info.stall_timeout_s)

    def num_producers(self, init_info: Any) -> int:
        return len(init_info.trainer_blobs)

    def close(self) -> None:
        self._settle_reads()  # only this agent can poll them
        if self._agent is not None:
            self._agent.close()
            self._agent = None
        self._producers, self._pinned, self._arena = [], None, None

    def pin(self, arena: torch.Tensor) -> None:
        assert self._agent is not None
        self._pinned = self._agent.pin(arena)
        self._arena = arena

    def unpin(self, arena: torch.Tensor) -> None:
        self._settle_reads()
        if self._agent is not None and self._pinned is not None:
            self._agent.unpin(self._pinned)
        self._pinned = self._arena = None

    def _settle_reads(self) -> None:
        """Wait for unfinished reads before their arena or agent goes away. If
        they do not end, keep the arena allocated and registered for good."""
        if self._finish_reads(self._stall_s):
            return
        assert self._arena is not None
        logger.error(
            "Sharded NIXL: %d read(s) are still not done; keeping the "
            "%d B receive arena allocated",
            len(self._reads),
            self._arena.numel(),
        )
        _stuck.append((self._agent, self._arena, self._reads))
        self._reads, self._pinned, self._arena = [], None, None

    def register(self, per_producer: list[list[WireBucket]]) -> None:
        agent = self._agent
        assert agent is not None
        self._answers.clear()  # left by a registration that failed
        # made after `pin`, so it names the receive arena
        blob = blob_to_text(agent.blob)
        for peer, buckets in zip(self._producers, per_producer):
            body = json.dumps({"buckets": buckets, "blob": blob})
            agent.send(peer, "register", self._consumer_id, body=body.encode())
        waiting = set(self._producers)
        deadline = time.monotonic() + self._stall_s
        while waiting:
            agent.poll()
            for sender, kind, body in self._answers:
                if kind == "refused":
                    raise ValueError(body.decode())
                waiting.discard(sender)
            self._answers.clear()
            if waiting and time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Sharded NIXL: {len(waiting)} trainer server(s) did not "
                    "answer the registration"
                )
            time.sleep(_POLL_SYNC_S)

    def issue(self, bucket: _Bucket, sync_idx: int, target: torch.Tensor) -> Any:
        agent = self._agent
        assert agent is not None
        if not self._finish_reads(0.0):
            raise RuntimeError(
                f"Sharded NIXL: {len(self._reads)} read(s) of a failed sync are "
                "still writing into the receive arena"
            )
        pull = _Pull(self._producers[bucket.producer], bucket.seq, sync_idx)
        for key in [k for k in self._pulls if k[2] != sync_idx]:
            del self._pulls[key]  # left by a sync that failed
        self._pulls[(pull.peer, pull.seq, sync_idx)] = pull
        agent.send(pull.peer, "issue", self._consumer_id, pull.seq, sync_idx)
        return pull

    def wait(self, handles: list[Any]) -> list[Any]:
        agent = self._agent
        assert agent is not None
        while True:
            agent.poll()
            failed = next((h for h in handles if h.error is not None), None)
            if failed is not None:
                raise RuntimeError(
                    f"Sharded NIXL: the pull of bucket {failed.seq} in sync "
                    f"{failed.sync_idx} failed at its source: {failed.error}"
                )
            ready = [h for h in handles if h.place is not None]
            if ready:
                return ready
            now = time.monotonic()
            for pull in handles:
                quiet = now - max(pull.issued, self._heard.get(pull.peer, 0.0))
                if quiet >= self._stall_s:
                    raise RuntimeError(
                        f"Sharded NIXL stall: the pull of bucket {pull.seq} "
                        f"in sync {pull.sync_idx} is out and its source was "
                        f"silent for {quiet:.0f}s; it most likely died"
                    )
            time.sleep(_POLL_SYNC_S)

    def get(self, handles: list[Any], targets: list[torch.Tensor]) -> None:
        agent = self._agent
        assert agent is not None
        for pull, target in zip(handles, targets, strict=True):
            address, nbytes, device_index, offset = pull.place
            if nbytes != target.numel():
                raise RuntimeError(
                    f"Sharded NIXL: bucket {pull.seq} is {nbytes} B at its source "
                    f"and {target.numel()} B here"
                )
            # the source frees the bucket's block when this read is done
            release = encode("release", offset, pull.sync_idx)
            self._reads.append(
                agent.read(pull.peer, target, address, device_index, release)
            )
        deadline = time.monotonic() + self._stall_s
        while self._reads:
            self._poll_reads()
            if self._reads and time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Sharded NIXL stall: {len(self._reads)} read(s) of sync "
                    f"{handles[0].sync_idx} were not done for "
                    f"{self._stall_s:.0f}s; their source most likely died"
                )
            if self._reads:
                time.sleep(_POLL_SYNC_S)
        for pull in handles:
            self._pulls.pop((pull.peer, pull.seq, pull.sync_idx), None)

    def _poll_reads(self) -> None:
        """Drop the reads that are done.

        Raises:
            Exception: a read failed, as reported by `read_done` or by NIXL's
                own errors; it is dropped too.

        """
        agent = self._agent
        assert agent is not None
        for read in list(self._reads):
            try:
                done = agent.read_done(read)
            except Exception:
                self._reads.remove(read)
                raise
            if done:
                self._reads.remove(read)

    def _finish_reads(self, timeout_s: float) -> bool:
        """Wait up to `timeout_s` for the reads of a failed `get`; return
        whether none is left."""
        deadline = time.monotonic() + timeout_s
        while self._reads:
            try:
                self._poll_reads()
            except Exception:
                logger.exception("Sharded NIXL: a read of a failed sync")
                continue
            if self._reads:
                if time.monotonic() >= deadline:
                    return False
                time.sleep(_POLL_SYNC_S)
        return True


class ShardedNIXLWeightTransferEngine(
    ShardedWeightTransferEngine[
        ShardedNIXLWeightTransferInitInfo,
        ShardedWeightTransferUpdateInfo,
    ]
):
    """Pull-based NIXL backend that moves only the boxes each worker's load
    plan needs. Requires direct reload (`VLLM_RELOAD_MODE` auto or direct)
    and `nixl`.
    """

    init_info_cls = ShardedNIXLWeightTransferInitInfo
    update_info_cls = ShardedWeightTransferUpdateInfo
    backend_label = "Sharded NIXL"

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(config, vllm_config, device, model, api=NIXLConsumerAPI())
