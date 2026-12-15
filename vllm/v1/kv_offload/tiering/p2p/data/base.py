# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Abstract base class for the P2P data-plane transport.

The data plane handles RDMA (or similar) block transfers between peers.
It is independent of the control plane — the control plane establishes
who can talk to whom, then the data plane moves blocks at wire speed.

Architecture
------------

    DataTransport (one per node)
        ├── owns the local KV block memory region
        ├── registers remote peers (add_remote_peer / remove_remote_peer)
        ├── submits block writes (write_blocks → transfer_id)
        ├── polls for completion (poll → done/failed IDs)
        └── cancels inflight transfers (cancel)

Memory model
------------

The local node exposes a contiguous block region:

    base_addr ──► ┌─────────────┐  block 0
                  ├─────────────┤  block 1
                  ├─────────────┤  ...
                  └─────────────┘  block (num_blocks - 1)

    Each block is block_len bytes.

A node may also expose extra regions (e.g. the HiSparse host pool) whose
rows are split into pieces at fixed strides. Their rows continue the block
index space after the contiguous region's blocks, so an index names a row
of any region; a row moves as its pieces, in order. Peers must agree on
each extra region's piece sizes (checked during the handshake).

Remote peers expose the same layout. write_blocks() copies local
blocks to a remote peer's block region by index:

    write_blocks("peer:1", local_idxs=[0, 3], remote_idxs=[5, 7])
    → writes local block 0 → remote block 5
              local block 3 → remote block 7

Transfer lifecycle
------------------

1. Register remote peer: add_remote_peer(peer_id, metadata, ...)
   - Provides the remote memory layout so transfers can target it
2. Submit: write_blocks(peer_id, local_idxs, remote_idxs) → int
   - Returns a transfer_id (opaque int) for tracking
   - Returns None if peer not registered or submission fails
3. Poll: poll() → PollResult(done=[...], failed=[...])
   - Returns transfer_ids that completed or failed since last poll
   - Completed transfers are automatically cleaned up
4. Cancel: cancel(transfer_ids, mode="immediate" | "wait")
   - Best-effort cancellation of inflight transfers
   - mode="wait" returns ids still in PROC/PEND so the caller can poll
     them to completion

Failure model
-------------

The transport decides each failure's scope:

- Transfer: write_blocks() returned None or poll() listed the id in
  `failed`. The caller fails that round; the peer recomputes.
- Peer: the registration for a peer is unusable (one decisive error, such
  as any failed state check of an inflight transfer, or repeated transfer
  failures with no success between). poll(peer_id) reports the cause in
  `PollResult.peer_fault` until remove_remote_peer(). A transfer whose
  state check failed stays inflight unless the failure proves it can no
  longer write, so the peer's teardown is what bounds it.

remove_remote_peer() does not stop a transfer that is still running: the
transport retires it instead. A retired transfer leaves every poll(), so
a reconnected peer under the same id never sees it; poll_retired()
reports it once it has stopped, and only then are its handle and the
removed peer's registration released. The caller keeps the transfer's
source pins until then, or until it gives up and calls
force_release_retired().

The transport never recovers a peer itself. The session turns a peer
fault into the same connection death as a missed heartbeat, so the
manager's reap is the only teardown: DisconnectMsg makes the peer tear
down too, and the next connection re-registers both sides.

write_blocks() and poll() report failures through their return values
and must not raise for them.

Implementor contracts
---------------------

- write_blocks() must not block. The transfer runs asynchronously.
- poll() must be called periodically. It drives completion checking.
- transfer_ids are unique across the lifetime of the transport.
- add_remote_peer() must be called before write_blocks() to that peer.
- get_agent_metadata() returns opaque bytes that the remote peer
  needs to call add_remote_peer() (e.g., RDMA connection info).
- config_fingerprint is a content hash of the model configuration.
  Peers with different fingerprints are incompatible and must not
  exchange blocks (validated during the control-plane handshake).
- close() releases all resources (memory registrations, handles).
  After close(), no other methods may be called.

Threading model: no background Python threads. All I/O driven by poll(). More
than one caller thread may drive a transport over its lifetime, but never
concurrently -- callers serialize themselves (the tiering manager does so with
its lock). Note that serialization alone is not obviously sufficient for a
backend that binds state to the thread that created it; see NixlTransport.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from concurrent.futures import Future
from typing import Literal, NamedTuple

import numpy as np

from vllm.v1.kv_offload.region import KVRegion

CancelMode = Literal["immediate", "wait"]


class ConnectCompatField(NamedTuple):
    """A ConnectMsg field peers must agree on to exchange blocks.

    value: What this transport runs.
    absent_default: What a peer that omits the field from its ConnectMsg
        is assumed to run — the behavior of peers predating the field.
    """

    value: str
    absent_default: str


class PollResult(NamedTuple):
    """Result of polling inflight transfers.

    Attributes:
        done: Transfer IDs that completed successfully.
        failed: Transfer IDs that failed (error, timeout, etc.).
        peer_fault: Set only on a peer-scoped poll() once the transport
            has judged the peer unusable (see "Failure model"); a short
            human-readable cause. None while the peer is healthy.

    """

    done: Sequence[int]
    failed: Sequence[int]
    peer_fault: str | None = None


class RegionLayout(NamedTuple):
    """Wire description of an extra region: ``num_rows`` rows, each the
    concatenation of one piece per segment; segment ``s``'s piece of row
    ``r`` sits at ``segments[s][0] + r * segments[s][1]`` and spans
    ``segments[s][2]`` bytes."""

    num_rows: int
    segments: list[tuple[int, int, int]]

    @classmethod
    def of(cls, region: KVRegion) -> RegionLayout:
        return cls(
            region.num_rows,
            [
                (region.base_addr + seg.offset, seg.stride, seg.nbytes)
                for seg in region.segments
            ],
        )

    @property
    def piece_nbytes(self) -> tuple[int, ...]:
        return tuple(nbytes for _, _, nbytes in self.segments)


class RowDescriptors:
    """Maps rows of the block index space to their pieces' descriptors: row
    ``i``'s pieces are descriptors ``start[i] .. start[i + 1] - 1``."""

    def __init__(
        self,
        base_addr: int,
        num_blocks: int,
        block_len: int,
        extra_regions: Sequence[RegionLayout],
    ) -> None:
        addrs = [base_addr + np.arange(num_blocks, dtype=np.uint64) * block_len]
        lens = [np.full(num_blocks, block_len, dtype=np.uint64)]
        counts = [np.ones(num_blocks, dtype=np.int64)]
        regions = [np.zeros(num_blocks, dtype=np.int32)]
        for index, layout in enumerate(extra_regions, start=1):
            seg_addr, seg_stride, seg_nbytes = np.array(
                layout.segments, dtype=np.uint64
            ).T
            rows = np.arange(layout.num_rows, dtype=np.uint64)[:, None]
            addrs.append((seg_addr + rows * seg_stride).ravel())
            lens.append(np.tile(seg_nbytes, layout.num_rows))
            counts.append(np.full(layout.num_rows, len(layout.segments)))
            regions.append(np.full(layout.num_rows, index, dtype=np.int32))
        # (address, nbytes, device) of each piece, row by row.
        self.descs = np.stack(
            [
                np.concatenate(addrs),
                np.concatenate(lens),
                np.zeros(sum(map(len, addrs)), dtype=np.uint64),
            ],
            axis=1,
        )
        self.contiguous = not extra_regions
        self.start = np.zeros(sum(map(len, counts)) + 1, dtype=np.int64)
        np.cumsum(np.concatenate(counts), out=self.start[1:])
        self.region = np.concatenate(regions)

    @property
    def num_rows(self) -> int:
        return len(self.region)

    def expand(self, rows: np.ndarray) -> np.ndarray:
        """Descriptor indexes of ``rows``' pieces, row by row."""
        if self.contiguous:
            return rows.astype(np.int32, copy=False)
        starts = self.start[rows]
        counts = self.start[rows + 1] - starts
        offsets = np.repeat(starts - np.cumsum(counts) + counts, counts)
        return (offsets + np.arange(counts.sum())).astype(np.int32)


class DataTransport(ABC):
    """Abstract data-plane transport for RDMA-style block transfers.

    Owns the local KV block memory region and manages transfers to/from
    registered remote peers.

    Construction:
        view: A 2D memoryview (num_blocks × block_len bytes) over the
              local KV cache block storage.
        config_fields: Dict of model config values used to compute the
                       compatibility fingerprint. None → empty fingerprint
                       (compatible with any peer).
        extra_regions: Regions of split rows that continue the block
                       index space after the view's blocks.
    """

    def __init__(
        self,
        view: memoryview,
        config_fields: dict | None = None,
        extra_regions: Sequence[KVRegion] = (),
    ) -> None:
        assert view.shape is not None
        self._view = view
        self._base_addr = ctypes.addressof(ctypes.c_char.from_buffer(view))
        self._num_blocks = view.shape[0]
        self._block_len = view.shape[1]
        self._config_fingerprint = self._compute_fingerprint(config_fields)
        self._extra_regions = tuple(extra_regions)

    @property
    def extra_region_layouts(self) -> list[RegionLayout]:
        """Wire description of the extra regions, for the handshake."""
        return [RegionLayout.of(region) for region in self._extra_regions]

    @property
    def base_addr(self) -> int:
        """Base address of the local block memory region."""
        return self._base_addr

    @property
    def num_blocks(self) -> int:
        """Number of blocks in the local region."""
        return self._num_blocks

    @property
    def block_len(self) -> int:
        """Size of each block in bytes."""
        return self._block_len

    @property
    def config_fingerprint(self) -> str:
        """Content-hash of the model configuration (hex string).

        Peers must have matching fingerprints to exchange blocks.
        Empty string means no fingerprint (always compatible).
        """
        return self._config_fingerprint

    @property
    def connect_compat_fields(self) -> dict[str, ConnectCompatField]:
        """Values peers must agree on, keyed by their wire name.

        Each entry carries the value this transport runs and the value a
        peer that omits the key is assumed to run. The session advertises
        the mapping in ConnectMsg.TRANSPORT_COMPAT and rejects a peer whose
        advertised or assumed value differs. Transports with no such
        requirement report an empty mapping.
        """
        return {}

    @staticmethod
    def _compute_fingerprint(config_fields: dict | None) -> str:
        if not config_fields:
            return ""
        canonical = json.dumps(config_fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    @abstractmethod
    def get_agent_metadata(self) -> bytes:
        """Return opaque metadata needed by remote peers to connect.

        The returned bytes are sent during the control-plane handshake
        and passed to the remote peer's add_remote_peer().
        """
        ...

    @abstractmethod
    def add_remote_peer(
        self,
        peer_id: str,
        agent_metadata: bytes,
        base_addr: int,
        num_blocks: int,
        block_len: int,
        extra_regions: Sequence[RegionLayout] = (),
    ) -> None:
        """Register a remote peer for block transfers.

        Must be called before write_blocks() to this peer.

        Args:
            peer_id: Unique identifier for the remote peer.
            agent_metadata: Opaque bytes from the peer's get_agent_metadata().
            base_addr: Base address of the peer's block memory region.
            num_blocks: Number of blocks in the peer's region.
            block_len: Size of each block (must match local block_len).
            extra_regions: The peer's extra regions, whose piece sizes must
                match the local ones.

        Raises:
            ValueError: If the peer's extra regions' piece sizes differ.

        """
        ...

    def add_remote_peer_async(
        self,
        peer_id: str,
        agent_metadata: bytes,
        base_addr: int,
        num_blocks: int,
        block_len: int,
        extra_regions: Sequence[RegionLayout] = (),
    ) -> Future[None]:
        """Register a remote peer without blocking the caller.

        Registration is O(num_blocks) and can take seconds for a large
        secondary tier, so the session starts it here and sends
        `ConnectAckMsg` only once the returned future resolves. The
        acknowledgement is therefore the peer's guarantee that this side
        is ready to serve, and no `write_blocks` can arrive before it.

        The default implementation runs `add_remote_peer` inline and
        returns an already-resolved future; transports whose registration
        is cheap need not override it.

        Args:
            peer_id: Unique identifier for the remote peer.
            agent_metadata: Opaque bytes from the peer's get_agent_metadata().
            base_addr: Base address of the peer's block memory region.
            num_blocks: Number of blocks in the peer's region.
            block_len: Size of each block (must match local block_len).
            extra_regions: The peer's extra regions (see add_remote_peer).

        Returns:
            A future resolving to None on success. A failed future means
            the peer must be rejected rather than acknowledged.

        """
        future: Future[None] = Future()
        try:
            self.add_remote_peer(
                peer_id,
                agent_metadata=agent_metadata,
                base_addr=base_addr,
                num_blocks=num_blocks,
                block_len=block_len,
                extra_regions=extra_regions,
            )
        except Exception as exc:
            future.set_exception(exc)
        else:
            future.set_result(None)
        return future

    @abstractmethod
    def remove_remote_peer(self, peer_id: str) -> None:
        """Unregister a remote peer and release associated resources.

        Transfers to this peer still inflight are retired, not released
        (see "Failure model"); the peer's registration is released once
        they have stopped.
        """
        ...

    def poll_retired(self) -> list[int]:
        """Release retired transfers that have stopped; return their ids.

        Must be called periodically while any transfer is retired. The
        default transport retires nothing.
        """
        return []

    def force_release_retired(self, transfer_ids: Iterable[int]) -> None:
        """Release retired transfers that have not stopped.

        Unsafe while one may still be writing; for a bounded hold only.
        """
        self.cancel(transfer_ids, mode="immediate")

    @abstractmethod
    def write_blocks(
        self,
        peer_id: str,
        local_idxs: list[int],
        remote_idxs: list[int],
    ) -> int | None:
        """Submit a WRITE transfer: local blocks → remote peer's blocks.

        Args:
            peer_id: Target peer (must be registered via add_remote_peer).
            local_idxs: Indexes of local blocks to read from.
            remote_idxs: Indexes of remote blocks to write to.
                         Must be same length as local_idxs, and each
                         remote row must be in the same region as its
                         local row.

        Returns:
            A unique transfer_id (int) to track this transfer, or
            None if the peer is not registered or submission failed.

        """
        ...

    @abstractmethod
    def poll(self, peer_id: str | None = None) -> PollResult:
        """Poll inflight transfers for completion.

        Args:
            peer_id: If given, only poll (and drain) transfers submitted for
                this peer_id — the value passed to `write_blocks`. This is
                required when a single transport is shared across multiple
                peer sessions: `poll()` pops completed handles, so an
                unscoped poll by one session would consume and discard the
                completions of its siblings, starving them. `None` polls
                every peer's transfers (used only for the shutdown drain).

        Returns:
            PollResult with lists of completed and failed transfer_ids.
            Completed/failed transfers are removed from the inflight set.

        Must be called periodically to drive progress checking.

        """
        ...

    @abstractmethod
    def cancel(
        self,
        transfer_ids: Iterable[int],
        mode: CancelMode = "immediate",
    ) -> list[int]:
        """Cancel inflight transfers by their IDs.

        Best-effort: transfers that already completed are ignored.

        Args:
            transfer_ids: IDs to cancel. Unknown IDs are ignored.
            mode:
                "immediate" (default): pop and release each handle and
                    return []. Matches the legacy fire-and-forget
                    behavior — the caller does not wait for the
                    underlying transfer to drain.
                "wait": release only transfers that have stopped. A
                    transfer still PROC/PEND (or whose release fails)
                    stays in the inflight set and its id is included in
                    the returned list. The caller is expected to keep
                    calling poll() until every returned id surfaces in
                    done/failed.

        Returns:
            For mode="wait", the subset of *transfer_ids* still
            tracked as inflight after the cancel attempt. For
            mode="immediate", always [].

        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Release all resources (registrations, handles, memory).

        Cancels any remaining inflight transfers. Idempotent.
        After close(), no other methods may be called.
        """
        ...
