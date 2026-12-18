# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Maintain peer placement hints from vLLM KV cache events."""

from threading import Event, Lock, Thread
from time import monotonic
from typing import NamedTuple

import msgspec
import zmq

from vllm.distributed.kv_events import MEDIUM_GPU, AllBlocksCleared, EventBatch
from vllm.v1.core.kv_cache_utils import ExternalBlockHash


class PlacementReplica:
    """Per-rank placement hints updated by the event listener."""

    def __init__(self, num_peers: int):
        self.slots: list[set[int]] = [set() for _ in range(num_peers)]

    def first_misses(
        self, keys: list[int], starts: list[int], peers: list[int]
    ) -> list[int]:
        misses = []
        for peer in peers:
            slot = self.slots[peer]
            misses.append(
                next((starts[i] for i, key in enumerate(keys) if key not in slot), -1)
            )
        return misses


def placement_key(block_hash: ExternalBlockHash, group: int) -> int:
    # KV events may already contain just the low 64 bits of the block hash.
    if isinstance(block_hash, bytes):
        block_hash = int.from_bytes(block_hash[-8:], "big")
    return block_hash ^ group


class _Stored(msgspec.Struct, tag="BlockStored"):
    block_hashes: list[ExternalBlockHash]
    medium: str | None
    group_idx: int | None = None


class _Removed(msgspec.Struct, tag="BlockRemoved"):
    block_hashes: list[ExternalBlockHash]
    medium: str | None
    group_idx: int | None = None


class _Batch(EventBatch):
    events: list[_Stored | _Removed | AllBlocksCleared]


class PlacementSlot(NamedTuple):
    endpoint: str
    replica: PlacementReplica
    index: int


class PlacementListener:
    def __init__(self, local: tuple[PlacementSlot, ...], groups: tuple[int, ...]):
        self._local = frozenset(local)
        self._peers = self._local
        self._lock = Lock()
        self._clear_count = 0
        self._groups = groups
        self._decoder = msgspec.msgpack.Decoder(_Batch)
        self._sequences: dict[PlacementSlot, int] = {}
        self._stop = Event()
        self._thread = Thread(target=self._run, name="peer-l1-placement", daemon=True)
        self._thread.start()

    def set_remotes(self, slots: tuple[PlacementSlot, ...]) -> None:
        peers = self._local.union(slots)
        with self._lock:
            for slot in self._peers - peers:
                self._clear(slot)
            self._peers = peers

    def _run(self) -> None:
        poller = zmq.Poller()
        sockets: dict[PlacementSlot, zmq.Socket] = {}
        slots: dict[zmq.Socket, PlacementSlot] = {}
        active = frozenset()
        try:
            while not self._stop.is_set():
                peers = self._peers
                if peers is not active:
                    for slot in active - peers:
                        sock = sockets.pop(slot)
                        poller.unregister(sock)
                        del slots[sock]
                        sock.close(linger=0)
                    for slot in peers - active:
                        sock = zmq.Context.instance().socket(zmq.SUB)
                        sockets[slot] = sock
                        slots[sock] = slot
                        sock.subscribe(b"")
                        sock.connect(slot.endpoint)
                        poller.register(sock, zmq.POLLIN)
                    active = peers
                for sock, _ in poller.poll(50):
                    slot = slots[sock]
                    frames = sock.recv_multipart()
                    # A membership refresh can retire this socket while poll waits.
                    with self._lock:
                        if slot not in self._peers:
                            continue
                        self._receive(slot, frames)
        finally:
            for sock in sockets.values():
                sock.close(linger=0)

    def query_copies(
        self, replica: PlacementReplica, keys: list[int]
    ) -> tuple[int, list[bool] | None]:
        # A concurrent clear must not turn a missing hint into an observed removal.
        if not self._lock.acquire(blocking=False):
            return self._clear_count, None
        try:
            return self._clear_count, [
                any(key in slot for slot in replica.slots) for key in keys
            ]
        finally:
            self._lock.release()

    def _clear(self, slot: PlacementSlot) -> None:
        self._clear_count += 1
        slot.replica.slots[slot.index].clear()
        self._sequences.pop(slot, None)

    def _receive(self, slot: PlacementSlot, frames: list[bytes]) -> None:
        try:
            _, seq, payload = frames
            sequence = int.from_bytes(seq, "big")
            batch = self._decoder.decode(payload)
        except (ValueError, msgspec.DecodeError):
            self._clear(slot)
            return
        previous = self._sequences.get(slot)
        if previous is not None and sequence != previous + 1:
            self._clear(slot)
        for event in batch.events:
            if isinstance(event, AllBlocksCleared):
                self._clear(slot)
            elif event.medium == MEDIUM_GPU and event.group_idx in self._groups:
                keys = slot.replica.slots[slot.index]
                update = keys.add if isinstance(event, _Stored) else keys.discard
                for block_hash in event.block_hashes:
                    update(placement_key(block_hash, event.group_idx))
        self._sequences[slot] = sequence

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


class ForwardedPlacement(PlacementListener):
    def __init__(self, endpoint: str, groups: tuple[int, ...]):
        self._endpoint = endpoint
        self._session = 0
        self._routes: dict[tuple[str, int], PlacementSlot] = {}
        super().__init__((), groups)

    def set_routes(
        self, session: int, routes: dict[tuple[str, int], PlacementSlot]
    ) -> None:
        with self._lock:
            for owner, slot in self._routes.items():
                if session != self._session or routes.get(owner) != slot:
                    self._clear(slot)
            self._routes = routes
            self._session = session

    def _outage(self) -> None:
        for slot in self._routes.values():
            self._clear(slot)

    def _run(self) -> None:
        last = None
        deadline = 0.0
        with zmq.Context.instance().socket(zmq.SUB) as sock:
            sock.linger = 0
            sock.ipv6 = 1
            sock.subscribe(b"")
            sock.connect(self._endpoint)
            while not self._stop.is_set():
                frames = sock.recv_multipart() if sock.poll(50) else None
                now = monotonic()
                with self._lock:
                    if last is not None and now >= deadline:
                        self._outage()
                        last = None
                    if frames is None:
                        continue
                    if len(frames) not in (2, 4, 7) or any(
                        len(f) != 8 for f in frames[:2]
                    ):
                        self._outage()
                        last = None
                        continue
                    session, seq = (int.from_bytes(f, "big") for f in frames[:2])
                    if last is not None and last != (session, seq - 1):
                        self._outage()
                    last = session, seq
                    deadline = now + 3
                    if session != self._session or len(frames) == 2:
                        continue
                    try:
                        owner = (
                            frames[2].decode("ascii"),
                            int.from_bytes(frames[3], "big"),
                        )
                    except UnicodeDecodeError:
                        continue
                    slot = self._routes.get(owner)
                    if slot is None:
                        continue
                    if len(frames) == 4:
                        self._clear(slot)
                    else:
                        self._receive(slot, frames[4:])
