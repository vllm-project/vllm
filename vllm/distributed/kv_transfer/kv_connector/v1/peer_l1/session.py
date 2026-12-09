# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer block identities, grants, and native owner authorization."""

import hashlib
import time
from dataclasses import dataclass

import numpy as np

from .native import (
    CONTROL_REPLY_BASE,
    CONTROL_REPLY_WORDS,
    GRANT_GATED,
    GRANT_QUEUED,
    RPC_TIMEOUT_MS,
    CleanupQueue,
    Operation,
    RpcResult,
    credential_array,
    key_array,
    library,
)


def peer_key(identity: bytes) -> bytes:
    """Hash the entire vLLM block identity, including its four-byte group ID."""
    return hashlib.sha256(identity).digest()


@dataclass(frozen=True)
class Grant:
    """Identify source pins requiring explicit release, with an optional RDMA lease."""

    endpoint: str
    epoch: int
    reader: int
    sequence: int
    rows: tuple[int, ...]
    acquired_before: float
    lease_s: float | None = None


def _enqueue_release(
    cleanup: CleanupQueue,
    endpoint: str,
    epoch: int,
    reader: int,
    sequence: int,
    lease_s: float | None,
    *,
    consumed: bool = False,
) -> None:
    cleanup.enqueue(
        cleanup.create(
            endpoint,
            epoch,
            reader,
            sequence,
            consumed=consumed,
            lease_ms=int((lease_s or 0) * 1000),
        )
    )


def release_grant(cleanup: CleanupQueue, grant: Grant, consumed: bool = True) -> None:
    """Release a drained grant, marking whether the reader copied its rows."""
    _enqueue_release(
        cleanup,
        grant.endpoint,
        grant.epoch,
        grant.reader,
        grant.sequence,
        grant.lease_s,
        consumed=consumed,
    )


class OwnerBusy(Exception):
    def __init__(self, generation: int, window: int):
        self.generation = generation
        self.window = window
        super().__init__(generation, window)


class OwnerDeferred(Exception):
    def __init__(self, generation: int, sequence: int, acquired_before: float):
        super().__init__(generation, sequence)
        self.generation = generation
        self.sequence = sequence
        self.acquired_before = acquired_before


class OwnerGated(Exception):
    """The decode owner is not accepting new readers."""


class OwnerTransportError(ConnectionError):
    """A control reply was lost or came from a replacement epoch."""

    def __init__(self, *, epoch_changed: bool):
        self.epoch_changed = epoch_changed


class NativeOwnerChannel:
    """Issue scheduler-thread RPCs for one owner epoch and reader identity.

    Calls are synchronous and bounded by `timeout_ms`; sequence numbers make
    retries and queued cleanup refer to the same grant.
    """

    def __init__(
        self,
        endpoint: str,
        epoch: int,
        reader: int,
        cleanup: CleanupQueue,
        timeout_ms: int = RPC_TIMEOUT_MS,
        *,
        lease_s: float | None = None,
    ):
        self.endpoint = endpoint
        self.epoch = epoch
        self.reader = reader
        self.cleanup = cleanup
        self.timeout_ms = timeout_ms
        self.lease_s = lease_s
        self._sequence = 0
        self._lib = library()
        self._credential = credential_array(cleanup.credential)

    def _rpc(
        self, op: Operation, seq: int, keys: list[bytes], timeout_ms: int
    ) -> tuple[int, np.ndarray]:
        identities = key_array(keys)
        out = np.empty(max(CONTROL_REPLY_WORDS, len(keys)), dtype=np.int64)
        result = self._lib.l1_owner_rpc(
            self.endpoint.encode(),
            op,
            self.epoch,
            self.reader,
            seq,
            identities.ctypes.data,
            out.ctypes.data,
            len(keys),
            timeout_ms,
            self._credential.ctypes.data,
        )
        return result, out

    def acquire_exact(
        self,
        keys: list[bytes],
        *,
        defer: bool = False,
        sequence: int | None = None,
        acquired_before: float | None = None,
        timeout_ms: int | None = None,
    ) -> Grant | None:
        """Pin every key or return no grant; never authorize a partial copy.

        Busy, deferred and gated replies raise the corresponding owner status.
        Deferred retries must reuse sequence and original acquisition time.
        """
        started = time.monotonic() if acquired_before is None else acquired_before
        if sequence is None:
            self._sequence += 1
            sequence = self._sequence
        if defer:
            op = (
                Operation.ACQUIRE_DEFERRED_LEASED
                if self.lease_s is not None
                else Operation.ACQUIRE_DEFERRED
            )
        else:
            op = (
                Operation.ACQUIRE_LEASED
                if self.lease_s is not None
                else Operation.ACQUIRE_EXACT
            )
        n, out = self._rpc(
            op, sequence, keys, self.timeout_ms if timeout_ms is None else timeout_ms
        )
        if n == CONTROL_REPLY_WORDS and out[0] <= CONTROL_REPLY_BASE:
            generation = CONTROL_REPLY_BASE - int(out[0])
            if out[1] == GRANT_GATED:
                raise OwnerGated()
            if out[1] == GRANT_QUEUED:
                raise OwnerDeferred(generation, sequence, started)
            raise OwnerBusy(generation, int(out[1]))
        if n != len(keys):
            if n == RpcResult.FAILED:
                self.cancel_unsubmitted(sequence)
            if n in (RpcResult.FAILED, RpcResult.EPOCH_CHANGED):
                raise OwnerTransportError(epoch_changed=n == RpcResult.EPOCH_CHANGED)
            return None
        return Grant(
            endpoint=self.endpoint,
            epoch=self.epoch,
            reader=self.reader,
            sequence=sequence,
            rows=tuple(int(row) for row in out[:n]),
            acquired_before=started,
            lease_s=self.lease_s,
        )

    def cancel_unsubmitted(self, seq: int) -> None:
        """Queue cleanup of a grant before any copy can post."""
        _enqueue_release(
            self.cleanup, self.endpoint, self.epoch, self.reader, seq, self.lease_s
        )
