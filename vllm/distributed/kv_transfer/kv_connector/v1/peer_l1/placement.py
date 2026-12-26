# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Maintain peer placement hints from vLLM KV cache events."""

from contextlib import ExitStack
from threading import Event, Thread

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


class PlacementListener:
    def __init__(
        self, replica: PlacementReplica, endpoints: list[str], groups: tuple[int, ...]
    ):
        self._replica = replica
        self._groups = groups
        self._stop = Event()
        self._thread = Thread(
            target=self._run, args=(endpoints,), name="peer-l1-placement", daemon=True
        )
        self._thread.start()

    def _run(self, endpoints: list[str]) -> None:
        decoder = msgspec.msgpack.Decoder(_Batch)
        poller = zmq.Poller()
        slots = {}
        sequences: list[int | None] = [None] * len(endpoints)
        with ExitStack() as stack:
            for slot, endpoint in enumerate(endpoints):
                sock = zmq.Context.instance().socket(zmq.SUB)
                stack.callback(sock.close, linger=0)
                sock.subscribe(b"")
                sock.connect(endpoint)
                poller.register(sock, zmq.POLLIN)
                slots[sock] = slot
            while not self._stop.is_set():
                for sock, _ in poller.poll(50):
                    slot = slots[sock]
                    frames = sock.recv_multipart()
                    try:
                        _, seq, payload = frames
                        sequence = int.from_bytes(seq, "big")
                        batch = decoder.decode(payload)
                    except (ValueError, msgspec.DecodeError):
                        self._replica.slots[slot] = set()
                        sequences[slot] = None
                        continue
                    previous = sequences[slot]
                    if previous is not None and sequence != previous + 1:
                        self._replica.slots[slot] = set()
                    sequences[slot] = sequence
                    self._apply(slot, batch)

    def _apply(self, slot: int, batch: _Batch) -> None:
        for event in batch.events:
            if isinstance(event, AllBlocksCleared):
                self._replica.slots[slot] = set()
            elif event.medium == MEDIUM_GPU and event.group_idx in self._groups:
                keys = self._replica.slots[slot]
                update = keys.add if isinstance(event, _Stored) else keys.discard
                for block_hash in event.block_hashes:
                    update(placement_key(block_hash, event.group_idx))

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
