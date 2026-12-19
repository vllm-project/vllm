# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Maintain peer placement hints from vLLM KV cache events."""

from threading import Event, Lock, Thread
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
        self._groups = groups
        self._stop = Event()
        self._thread = Thread(target=self._run, name="peer-l1-placement", daemon=True)
        self._thread.start()

    def set_remotes(self, slots: tuple[PlacementSlot, ...]) -> None:
        peers = self._local.union(slots)
        with self._lock:
            for slot in self._peers - peers:
                slot.replica.slots[slot.index].clear()
            self._peers = peers

    def _run(self) -> None:
        decoder = msgspec.msgpack.Decoder(_Batch)
        poller = zmq.Poller()
        sockets: dict[PlacementSlot, zmq.Socket] = {}
        slots: dict[zmq.Socket, PlacementSlot] = {}
        sequences: dict[zmq.Socket, int] = {}
        active = frozenset()
        try:
            while not self._stop.is_set():
                peers = self._peers
                if peers is not active:
                    for slot in active - peers:
                        sock = sockets.pop(slot)
                        poller.unregister(sock)
                        del slots[sock]
                        sequences.pop(sock, None)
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
                        try:
                            _, seq, payload = frames
                            sequence = int.from_bytes(seq, "big")
                            batch = decoder.decode(payload)
                        except (ValueError, msgspec.DecodeError):
                            slot.replica.slots[slot.index].clear()
                            sequences.pop(sock, None)
                            continue
                        previous = sequences.get(sock)
                        if previous is not None and sequence != previous + 1:
                            slot.replica.slots[slot.index].clear()
                        sequences[sock] = sequence
                        self._apply(slot, batch)
        finally:
            for sock in sockets.values():
                sock.close(linger=0)

    def _apply(self, slot: PlacementSlot, batch: _Batch) -> None:
        for event in batch.events:
            if isinstance(event, AllBlocksCleared):
                slot.replica.slots[slot.index].clear()
            elif event.medium == MEDIUM_GPU and event.group_idx in self._groups:
                keys = slot.replica.slots[slot.index]
                update = keys.add if isinstance(event, _Stored) else keys.discard
                for block_hash in event.block_hashes:
                    update(placement_key(block_hash, event.group_idx))

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
