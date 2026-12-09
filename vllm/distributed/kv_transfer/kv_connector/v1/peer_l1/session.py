# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Acquire and release peer grants for cached prefix blocks."""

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
    library,
    peer_key_array,
)


def make_peer_key(block_hash: bytes) -> bytes:
    return hashlib.sha256(block_hash).digest()


@dataclass(frozen=True)
class Grant:
    """Identifies a reader's grant and the owner blocks it covers."""

    endpoint: str
    epoch: int
    reader: int
    sequence: int
    rows: tuple[int, ...]  # Serialized field in scheduler-to-worker copy jobs.
    acquired_before: float
    lease_s: float | None = None

    @property
    def block_ids(self) -> tuple[int, ...]:
        return self.rows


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
    def __init__(self, generation: int, pin_window: int):
        self.generation = generation
        self.pin_window = pin_window
        super().__init__(generation, pin_window)


class OwnerDeferred(Exception):
    def __init__(self, generation: int, sequence: int, acquired_before: float):
        super().__init__(generation, sequence)
        self.generation = generation
        self.sequence = sequence
        self.acquired_before = acquired_before


class OwnerGated(Exception):
    """The decode owner is not accepting new readers."""


class OwnerTransportError(ConnectionError):
    """The control RPC failed or reached a replacement owner."""

    def __init__(self, *, epoch_changed: bool):
        self.epoch_changed = epoch_changed


class NativeOwnerChannel:
    """Send scheduler RPCs for one reader and owner epoch."""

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
        self, op: Operation, sequence: int, peer_keys: list[bytes], timeout_ms: int
    ) -> tuple[int, np.ndarray]:
        peer_key_words = peer_key_array(peer_keys)
        out = np.empty(max(CONTROL_REPLY_WORDS, len(peer_keys)), dtype=np.int64)
        result = self._lib.l1_owner_rpc(
            self.endpoint.encode(),
            op,
            self.epoch,
            self.reader,
            sequence,
            peer_key_words.ctypes.data,
            out.ctypes.data,
            len(peer_keys),
            timeout_ms,
            self._credential.ctypes.data,
        )
        return result, out

    def acquire_exact(
        self,
        peer_keys: list[bytes],
        *,
        defer: bool = False,
        sequence: int | None = None,
        acquired_before: float | None = None,
        timeout_ms: int | None = None,
    ) -> Grant | None:
        """Acquire every requested block or return no grant.

        Retry a deferred request with its original sequence and acquisition time.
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
            op,
            sequence,
            peer_keys,
            self.timeout_ms if timeout_ms is None else timeout_ms,
        )
        if n == CONTROL_REPLY_WORDS and out[0] <= CONTROL_REPLY_BASE:
            generation = CONTROL_REPLY_BASE - int(out[0])
            if out[1] == GRANT_GATED:
                raise OwnerGated()
            if out[1] == GRANT_QUEUED:
                raise OwnerDeferred(generation, sequence, started)
            raise OwnerBusy(generation, int(out[1]))
        if n != len(peer_keys):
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
            rows=tuple(int(block_id) for block_id in out[:n]),
            acquired_before=started,
            lease_s=self.lease_s,
        )

    def cancel_unsubmitted(self, sequence: int) -> None:
        _enqueue_release(
            self.cleanup, self.endpoint, self.epoch, self.reader, sequence, self.lease_s
        )
