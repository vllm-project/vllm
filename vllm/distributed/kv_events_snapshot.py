# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache snapshots for routers that join a ZMQ KV event stream late.

A router builds its prefix index from KV events, and replay only keeps recent
batches. A snapshot gives a joining router the publisher's current cache
state, plus the sequence of the last live batch it covers.

How it works:

- The publisher thread encodes each event of a batch once, publishes the
  batch built from those bytes, and hands the batch and the bytes to
  `KVEventSnapshotRecorder.record()`, which queues them.
- The recorder thread folds queued batches into a `KVCacheSnapshot`: a live
  reference count per scope (medium, KV cache group, locality, ownership) and
  hash, and the published bytes of the stores that teach blocks' hash inputs.
- On a request, the recorder folds everything queued so far and replies with
  the last folded sequence, the publisher identity, and event batches that
  rebuild the live state: the kept stores as they were published, then
  generated removals and token-less stores. The router applies them like live
  events, then follows the live stream from the next sequence.

A store is kept while it is the latest store of its cache spec to teach a
live block, while a kept store names one of its blocks as parent, and for
`RING_BATCHES` event-carrying batches after that, because an offload store can
complete after its GPU copy was evicted.

Snapshots are best effort. A block cannot be rebuilt when no kept store teaches
its tokens: a token-less offload store that lands after its block's store left,
a store that skips blocks (sliding window, Mamba) for a hash no other store
taught, or a store whose parent no kept store teaches. The export leaves such
blocks out, and routers learn them when they are stored again. A hash restated
with other inputs is taught as the stream last stated it.

Any recorder error, including a full input queue or an exceeded limit, stops
the recorder: it logs, frees its state, and answers every request as
unavailable until the engine restarts. Live publishing is unaffected.
"""

import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterable, Iterator
from contextlib import suppress
from itertools import count
from typing import Any

import msgspec
import zmq

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    EventBatch,
    KVEventBatch,
    ZmqEventPublisher,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    ExternalBlockHash,
    maybe_convert_block_hash,
)

logger = init_logger(__name__)
SNAPSHOT_REQUEST = b"snapshot"
SNAPSHOT_UNAVAILABLE_SEQ = -2
# medium, group_idx, locality, ownership
_Scope = tuple[str | None, int | None, str | None, str | None]
# kv_cache_spec_kind, sliding window
_Spec = tuple[str | None, int | None]


class _Store(msgspec.Struct, gc=False):  # type: ignore[call-arg]
    """A published store that states one token span per block.

    A store names another store only as its parent's teacher, an older store,
    so stores cannot form reference cycles and stay out of the cyclic garbage
    collector.
    """

    key: int
    # The event as the publisher encoded it.
    encoded: bytes
    scope: _Scope
    spec: _Spec
    hashes: tuple[ExternalBlockHash, ...]
    # The kept store that taught this store's parent.
    parent: "_Store | None"
    # Live blocks this store is the latest teacher of in its cache spec.
    live: int = 0
    # Kept stores whose parent this store taught.
    children: int = 0
    # Ring generation while recently dead, else 0.
    death: int = 0


class KVCacheSnapshot:
    """Live residency and the published stores needed to reconstruct it."""

    # A block's offload store can complete after its GPU eviction: reusing a
    # block flushes its pending store in the same scheduler step, and the
    # completion is published with that step's or the next step's batch. A
    # GPU-only prefix cache reset does not flush pending stores, so they can
    # land tens of batches later. Dead stores are kept for this many batches
    # that carry events, at most MAX_RING_BLOCKS blocks of them; beyond that
    # the oldest leave early.
    RING_BATCHES = 64
    MAX_RING_BLOCKS = 65_536

    def __init__(self, max_blocks: int = 1_000_000) -> None:
        # Limits blocks of kept stores and, separately, live references.
        self.max_blocks = max_blocks
        self._live: dict[_Scope, dict[ExternalBlockHash, int]] = {}
        # Each live block's references summed over all scopes.
        self._total: dict[ExternalBlockHash, int] = {}
        # Per cache spec, the latest kept store that taught each hash.
        self._teachers: dict[_Spec, dict[ExternalBlockHash, _Store]] = {}
        # Kept stores in publish order.
        self._stores: dict[int, _Store] = {}
        # group_idx -> (kv_cache_spec_kind, sliding window) as last announced.
        self._groups: dict[int | None, _Spec] = {}
        self._ring: deque[tuple[int, int, int]] = deque()
        self._ring_size = 0
        self._generation = 0
        self._batch = 0
        self._references = 0
        self._blocks = 0
        self._keys = count()
        self._encoder = msgspec.msgpack.Encoder()

    def __len__(self) -> int:
        return sum(len(live) for live in self._live.values())

    @staticmethod
    def _hash(h: ExternalBlockHash) -> ExternalBlockHash:
        # Offloading may emit raw bytes where GPU events use integer hashes.
        if isinstance(h, bytes):
            return maybe_convert_block_hash(BlockHash(h))
        return h

    def apply(self, events: list[Any], encoded: list[bytes] | None = None) -> None:
        """Fold one published batch, given each event as it was published.

        Retention is decided after the batch. Heartbeats carry no events and
        do not age the ring.
        """
        if not events:
            return
        if encoded is None:
            encoded = [self._encoder.encode(event) for event in events]
        self._batch += 1
        for event, raw in zip(events, encoded):
            if isinstance(event, BlockStored):
                self._store(event, raw)
            elif isinstance(event, BlockRemoved):
                live = self._live.get(self._scope(event))
                if not live:
                    continue
                total = self._total
                for h in self._hashes(event.block_hashes):
                    refs = live.get(h)
                    if refs is None:
                        continue
                    self._references -= 1
                    if refs > 1:
                        live[h] = refs - 1
                    else:
                        del live[h]
                    n = total[h]
                    if n > 1:
                        total[h] = n - 1
                    else:
                        del total[h]
                        self._release(h)
            elif isinstance(event, AllBlocksCleared):
                cleared = [
                    self._live.pop(s)
                    for s in [s for s in self._live if s[0] in (MEDIUM_GPU, None)]
                ]
                total = self._total
                for live in cleared:
                    self._references -= sum(live.values())
                    for h, refs in live.items():
                        n = total[h] - refs
                        if n:
                            total[h] = n
                        else:
                            del total[h]
                # A block held in several GPU groups is released once.
                for h in dict.fromkeys(h for live in cleared for h in live):
                    if h not in total:
                        self._release(h)
            else:
                raise ValueError(f"Unsupported KV event: {type(event).__name__}")
        self._collect()

    @staticmethod
    def _scope(event: BlockStored | BlockRemoved) -> _Scope:
        return (event.medium, event.group_idx, event.locality, event.ownership)

    def _store(self, event: BlockStored, raw: bytes) -> None:
        if not event.block_hashes:
            return
        if event.kv_cache_spec_kind is not None:
            self._groups[event.group_idx] = (
                event.kv_cache_spec_kind,
                event.kv_cache_spec_sliding_window,
            )
        hashes = tuple(self._hashes(event.block_hashes))
        if self._references + len(hashes) > self.max_blocks:
            raise ValueError("Snapshot reference budget exceeded")
        # A token-less offload store, or a store that skips null or masked
        # blocks (sliding window, Mamba), does not give each block its own
        # token span. It only adds residency to blocks other stores taught.
        taught = None
        if event.block_size > 0 and len(event.token_ids) == event.block_size * len(
            hashes
        ):
            taught = self._teach(event, raw, hashes)
        live = self._live.setdefault(self._scope(event), {})
        total = self._total
        # Blocks that were not live in any scope.
        born = []
        for h in hashes:
            live[h] = live.get(h, 0) + 1
            n = total.get(h, 0)
            total[h] = n + 1
            if not n:
                born.append(h)
        self._references += len(hashes)
        for spec, teachers in self._teachers.items():
            if taught is not None and spec == taught.spec:
                # A new store teaches every block it stores.
                taught.live += len(born)
                continue
            for h in born:
                if (store := teachers.get(h)) is not None:
                    store.live += 1
                    if store.death:
                        store.death = 0
                        self._ring_size -= len(store.hashes)

    def _hashes(self, hashes: list[ExternalBlockHash]) -> list[ExternalBlockHash]:
        if hashes and isinstance(hashes[0], bytes):
            return [self._hash(h) for h in hashes]
        return hashes

    def _teach(
        self, event: BlockStored, raw: bytes, hashes: tuple[ExternalBlockHash, ...]
    ) -> _Store | None:
        """Keep a store as the latest teacher of its blocks in its cache spec.

        A store whose parent no kept store teaches cannot be rebuilt, nor can
        its blocks' descendants. It is not kept, and its blocks are no longer
        taught in its cache spec, as the stream last stated them with that
        parent.
        """
        spec = self._groups.get(event.group_idx, (None, None))
        teachers = self._teachers.setdefault(spec, {})
        parent = None
        if event.parent_block_hash is not None:
            p = self._hash(event.parent_block_hash)
            parent = teachers.get(p) or next(
                (t[p] for t in self._teachers.values() if p in t), None
            )
            if parent is None:
                for h in hashes:
                    previous = teachers.pop(h, None)
                    if previous is not None and h in self._total:
                        self._release_store(previous)
                return None
        if self._blocks + len(hashes) > self.max_blocks:
            raise ValueError("Snapshot block budget exceeded")
        if event.session_id is not None:
            # session_id attributes the request, not the block.
            raw = self._encoder.encode(msgspec.structs.replace(event, session_id=None))
        if parent is not None:
            parent.children += 1
        store = _Store(next(self._keys), raw, self._scope(event), spec, hashes, parent)
        self._stores[store.key] = store
        self._blocks += len(hashes)
        for h in hashes:
            previous = teachers.get(h)
            if previous is store:
                continue
            teachers[h] = store
            if h in self._total:
                store.live += 1
                if previous is not None:
                    self._release_store(previous)
        return store

    def _release(self, h: ExternalBlockHash) -> None:
        """Called when the last reference to a block in any scope goes."""
        for teachers in self._teachers.values():
            if (store := teachers.get(h)) is not None:
                self._release_store(store)

    def _release_store(self, store: _Store) -> None:
        store.live -= 1
        if store.live == 0:
            self._generation += 1
            store.death = self._generation
            self._ring.append((store.key, self._generation, self._batch))
            self._ring_size += len(store.hashes)

    def _collect(self) -> None:
        oldest = self._batch - self.RING_BATCHES
        while self._ring and (
            self._ring[0][2] <= oldest or self._ring_size > self.MAX_RING_BLOCKS
        ):
            key, generation, _ = self._ring.popleft()
            store = self._stores.get(key)
            if store is None or store.death != generation:
                continue
            store.death = 0
            self._ring_size -= len(store.hashes)
            self._drop(store)
        # Revived and dropped stores leave stale entries behind.
        if len(self._ring) > 2 * len(self._stores) + 1024:
            self._ring = deque(
                (k, g, b)
                for k, g, b in self._ring
                if (s := self._stores.get(k)) is not None and s.death == g
            )

    def _drop(self, store: _Store | None) -> None:
        while store is not None and not (store.live or store.children or store.death):
            del self._stores[store.key]
            self._blocks -= len(store.hashes)
            teachers = self._teachers[store.spec]
            for h in store.hashes:
                if teachers.get(h) is store:
                    del teachers[h]
            store = store.parent
            if store is not None:
                store.children -= 1

    def export(
        self, max_blocks_per_event: int = 1024
    ) -> Iterator[msgspec.Raw | BlockStored | BlockRemoved]:
        """Teach every kept block, clear the dead, then set live residency.

        Kept stores come first, as published and in publish order, so a
        store's parent is taught before it. Removals then drop their blocks
        that are no longer live. Token-less stores bring every live scope of a
        taught block to its exact count, and a last removal drops the kept
        stores' references to live blocks. The consumer counts references per
        scope and hash, so that removal never evicts, a live block keeps its
        engine hash resolvable throughout, and a dead block the consumer keys
        like a live one is removed before the live residency is set.
        """
        stores = list(self._stores.values())
        yield from (msgspec.Raw(store.encoded) for store in stores)
        live_anywhere = self._total
        yield from self._removals(
            (
                (s.scope, [h for h in s.hashes if h not in live_anywhere])
                for s in stores
            ),
            max_blocks_per_event,
        )
        specs = list(self._teachers.values())
        taught = specs[0] if len(specs) == 1 else set().union(*specs)
        # Every live scope reaches its exact count, one reference per round.
        for (medium, group, locality, ownership), live in self._live.items():
            kind, window = self._groups.get(group, (None, None))
            owed = [h for h in live if h in taught]
            round_ = 1
            while owed:
                for start in range(0, len(owed), max_blocks_per_event):
                    # The shape of an offloading placeholder store: the
                    # consumer resolves each hash. The group's kind lets a
                    # consumer that has not seen the group classify it.
                    yield BlockStored(
                        block_hashes=owed[start : start + max_blocks_per_event],
                        parent_block_hash=None,
                        token_ids=[],
                        block_size=0,
                        lora_id=None,
                        medium=medium,
                        lora_name=None,
                        group_idx=group,
                        kv_cache_spec_kind=kind,
                        kv_cache_spec_sliding_window=window,
                        locality=locality,
                        ownership=ownership,
                    )
                owed = [h for h in owed if live[h] > round_]
                round_ += 1
        yield from self._removals(
            ((s.scope, [h for h in s.hashes if h in live_anywhere]) for s in stores),
            max_blocks_per_event,
        )

    @staticmethod
    def _removals(
        scoped: Iterable[tuple[_Scope, list[ExternalBlockHash]]], max_blocks: int
    ) -> Iterator[BlockRemoved]:
        merged: dict[_Scope, list[ExternalBlockHash]] = {}
        for scope, hashes in scoped:
            if hashes:
                merged.setdefault(scope, []).extend(hashes)
        for (medium, group, locality, ownership), blocks in merged.items():
            for start in range(0, len(blocks), max_blocks):
                yield BlockRemoved(
                    block_hashes=blocks[start : start + max_blocks],
                    medium=medium,
                    group_idx=group,
                    locality=locality,
                    ownership=ownership,
                )


class KVEventSnapshotRecorder:
    """Folds published batches on its own thread and serves snapshots.

    `publisher_id` identifies the publisher until it restarts. Any recorder
    error stops the recorder for the rest of the publisher's life, and live
    publishing continues.
    """

    # The publisher waits this long for queue room before the recorder stops.
    MAX_RECORD_WAIT_S = 1.0
    MAX_PENDING_BATCHES = 4096
    POLL_INTERVAL_MS = 20
    # Bounds replies queued for one requester that stopped reading.
    MAX_QUEUED_REPLIES = 4
    EVENTS_PER_CHUNK = 256
    BLOCKS_PER_EVENT = 1024

    def __init__(
        self,
        endpoint: str,
        data_parallel_rank: int,
        max_blocks: int = 1_000_000,
        max_response_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self._dp_rank = data_parallel_rank
        self._max_response_bytes = max_response_bytes
        self.publisher_id = uuid.uuid4().bytes
        self._inbox: queue.Queue[tuple[int, EventBatch, list[bytes] | None]] = (
            queue.Queue(self.MAX_PENDING_BATCHES)
        )
        # None once the recorder has stopped.
        self._snapshot: KVCacheSnapshot | None = KVCacheSnapshot(max_blocks)
        self._seq = -1
        self._failed = threading.Event()
        self._stop = threading.Event()
        # Bound on the caller's thread so a bind error raises to the caller,
        # as ZmqEventPublisher does; the recorder thread owns it afterwards.
        self._router = zmq.Context.instance().socket(zmq.ROUTER)
        self._router.setsockopt(zmq.LINGER, 0)
        self._router.setsockopt(zmq.SNDHWM, self.MAX_QUEUED_REPLIES)
        try:
            self.endpoint = ZmqEventPublisher._bind(self._router, endpoint)
        except Exception:
            self._router.close()
            raise
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="kv-snapshot-recorder"
        )
        self._thread.start()

    def record(
        self, seq: int, batch: EventBatch, encoded: list[bytes] | None = None
    ) -> None:
        """Queue a published batch and its encoded events, waiting for room."""
        if self._failed.is_set():
            return
        try:
            self._inbox.put((seq, batch, encoded), timeout=self.MAX_RECORD_WAIT_S)
        except queue.Full:
            logger.error(
                "KV snapshot recorder is %d batches behind at sequence %d; "
                "snapshots are unavailable until the engine restarts",
                self.MAX_PENDING_BATCHES,
                seq,
            )
            self._failed.set()

    def shutdown(self, timeout: float) -> None:
        self._stop.set()
        self._thread.join(timeout=timeout)

    def _run(self) -> None:
        with self._router as router:
            while not self._stop.is_set():
                requested = router.poll(self.POLL_INTERVAL_MS)
                # Fold before replying, so a snapshot covers every batch
                # published before the request, which the requester may
                # already hold from the live stream.
                self._drain()
                if requested:
                    self._serve(router)

    def _drain(self) -> None:
        # A finite cut: batches published while folding wait for the next call.
        for _ in range(self._inbox.qsize()):
            seq, batch, encoded = self._inbox.get_nowait()
            if self._snapshot is None:
                continue
            try:
                self._snapshot.apply(batch.events, encoded)
            except Exception:
                logger.exception(
                    "KV snapshot fold failed at sequence %d; snapshots are "
                    "unavailable until the engine restarts",
                    seq,
                )
                self._failed.set()
            else:
                self._seq = seq
        if self._failed.is_set():
            self._snapshot = None

    def _serve(self, router: zmq.Socket) -> None:
        # A REQ request arrives on the ROUTER as [peer identity, empty
        # delimiter, request]; the reply goes back under the same two frames.
        frames = router.recv_multipart()
        if len(frames) != 3 or frames[1] or frames[2] != SNAPSHOT_REQUEST:
            logger.warning(
                "Ignoring a malformed KV snapshot request of %d frames", len(frames)
            )
            return
        reply = [
            SNAPSHOT_UNAVAILABLE_SEQ.to_bytes(8, "big", signed=True),
            self.publisher_id,
        ]
        if self._snapshot is not None:
            try:
                chunks, size = [], 0
                for chunk in self._encode_chunks(self._snapshot):
                    size += len(chunk)
                    if size > self._max_response_bytes:
                        raise ValueError("Snapshot response budget exceeded")
                    chunks.append(chunk)
                reply[0] = self._seq.to_bytes(8, "big", signed=True)
                reply.extend(chunks)
            except Exception:
                logger.exception(
                    "KV snapshot export failed; snapshots are unavailable "
                    "until the engine restarts"
                )
                self._failed.set()
                self._snapshot = None
        # A requester that stopped reading retries; it cannot hold this thread.
        with suppress(zmq.Again):
            router.send_multipart(frames[:2] + reply, flags=zmq.DONTWAIT, copy=False)

    def _encode_chunks(self, snapshot: KVCacheSnapshot) -> Iterator[bytes]:
        encoder = msgspec.msgpack.Encoder()
        ts = time.time()
        events: list[msgspec.Raw | BlockStored | BlockRemoved] = []
        for event in snapshot.export(self.BLOCKS_PER_EVENT):
            events.append(event)
            if len(events) == self.EVENTS_PER_CHUNK:
                yield encoder.encode(self._chunk(ts, events))
                events = []
                # Let the engine threads take the GIL between chunks.
                time.sleep(0)
        if events:
            yield encoder.encode(self._chunk(ts, events))

    def _chunk(
        self, ts: float, events: list[msgspec.Raw | BlockStored | BlockRemoved]
    ) -> KVEventBatch:
        return KVEventBatch(
            ts=ts,
            events=events,  # type: ignore[arg-type]
            data_parallel_rank=self._dp_rank,
        )
