# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import weakref
from collections.abc import AsyncGenerator
from types import TracebackType
from typing import Any, Protocol, TypeVar, cast

_T = TypeVar("_T")


class AdmissionCounterBuffer(Protocol):
    def __getitem__(self, index: int) -> int: ...

    def __setitem__(self, index: int, value: int) -> None: ...


class _AdmissionSlotOwner(Protocol):
    """Internal protocol implemented by `OutputProcessor`."""

    def _consume_reserved_slot(self) -> None: ...

    def _release_reserved_slots(self, n: int) -> None: ...


class SharedAdmissionStats:
    """Lock-free admission stats shared by API server processes.

    Each process writes exclusively to its own cache-line-sized slot. Readers
    aggregate the slots, avoiding both inter-process locks and cache-line
    contention on the request path.
    """

    # Space per-process counters 64 bytes apart to avoid false sharing on CPUs
    # with 64-byte cache lines: one process's writes would otherwise invalidate
    # the cache line containing another process's counter.
    CACHE_LINE_BYTES = 64
    COUNTER_BYTES = 8
    COUNTERS_PER_SLOT = CACHE_LINE_BYTES // COUNTER_BYTES

    def __init__(
        self,
        client_addresses: dict[str, Any],
        client_count: int = 1,
        client_index: int = 0,
    ):
        self._counters = cast(
            AdmissionCounterBuffer,
            client_addresses.pop("mp_admission_counters"),
        )
        self._client_count = client_count
        self._slot_offset = client_index * self.COUNTERS_PER_SLOT

    @classmethod
    def num_counters(cls, client_count: int) -> int:
        return client_count * cls.COUNTERS_PER_SLOT

    def set_num_requests(self, count: int) -> None:
        self._counters[self._slot_offset] = count

    def get_num_requests(self) -> int:
        return sum(
            self._counters[client_index * self.COUNTERS_PER_SLOT]
            for client_index in range(self._client_count)
        )


class AdmissionReservation:
    """Explicit, request-scoped handle for pre-registration admission slots.

    Holds a reference only to the `OutputProcessor` (never `AsyncLLM`) so it
    cannot create a reference cycle with the background output handler task.
    Slots are transferred to `OutputProcessor` upon request registration, or
    returned via `release()` if the request fails, is cancelled, or closes
    before registration.
    """

    __slots__ = ("_owner", "_remaining")

    def __init__(self, owner: _AdmissionSlotOwner, count: int) -> None:
        if count < 0:
            raise ValueError(f"Reservation count must be non-negative: {count}")
        self._owner = owner
        self._remaining = count

    @property
    def remaining(self) -> int:
        return self._remaining

    def belongs_to(self, owner: object) -> bool:
        return self._owner is owner

    def _consume_for_registration(self) -> None:
        """Transfer one slot to `OutputProcessor` during request registration.

        The caller (`OutputProcessor.add_request`) publishes the updated
        `unfinished + reserved` total immediately afterwards in a single write.
        """
        if self._remaining <= 0:
            raise ValueError(
                "Cannot consume admission slot with 0 remaining in reservation"
            )
        self._remaining -= 1
        self._owner._consume_reserved_slot()

    def release(self) -> None:
        remaining = self._remaining
        if remaining > 0:
            self._remaining = 0
            self._owner._release_reserved_slots(remaining)

    def __enter__(self) -> "AdmissionReservation":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def _release_reservation_from_finalizer(
    loop: asyncio.AbstractEventLoop,
    reservation: AdmissionReservation,
) -> None:
    if reservation.remaining == 0:
        return
    with contextlib.suppress(RuntimeError):
        loop.call_soon_threadsafe(reservation.release)


class AdmissionReleasingStream(AsyncGenerator[_T, None]):
    """Single-consumer async generator wrapper that releases an unconsumed
    admission reservation on exhaustion, error, `aclose()`, or GC finalization.

    Inherits `collections.abc.AsyncGenerator` so callers and tests checking
    `isinstance(stream, AsyncGenerator)` continue to see a standard async
    generator; HTTP routers additionally close deterministically on response
    exit via `ClosingStreamingResponse`.
    """

    def __init__(
        self,
        stream: AsyncGenerator[_T, None],
        reservation: AdmissionReservation,
    ) -> None:
        self._stream = stream
        self._reservation = reservation
        self._running = False
        loop = asyncio.get_running_loop()
        self._finalizer = weakref.finalize(
            self,
            _release_reservation_from_finalizer,
            loop,
            reservation,
        )

    def _release_now(self) -> None:
        self._finalizer.detach()
        self._reservation.release()

    async def asend(self, value: None) -> _T:
        if value is not None:
            raise TypeError("can't send non-None value to AdmissionReleasingStream")
        if self._running:
            raise RuntimeError("anext(): asynchronous generator is already running")
        self._running = True
        try:
            return await self._stream.asend(value)
        except BaseException:
            self._release_now()
            raise
        finally:
            self._running = False

    async def athrow(
        self,
        typ: type[BaseException] | BaseException,
        val: object = None,
        tb: TracebackType | None = None,
    ) -> _T:
        if self._running:
            raise RuntimeError("athrow(): asynchronous generator is already running")
        if not (
            isinstance(typ, BaseException)
            or (isinstance(typ, type) and issubclass(typ, BaseException))
        ):
            raise TypeError(
                "exceptions must be classes deriving from BaseException or "
                "instances of such a class"
            )
        if isinstance(typ, BaseException) and val is not None:
            raise TypeError("instance exception may not have a separate value")
        if tb is not None and not isinstance(tb, TracebackType):
            raise TypeError("third argument must be a traceback object")

        if val is None and tb is None:
            operation = self._stream.athrow(typ)
        elif isinstance(typ, BaseException):
            operation = self._stream.athrow(typ, None, tb)
        else:
            operation = self._stream.athrow(typ, val, tb)

        self._running = True
        try:
            return await operation
        except BaseException:
            self._release_now()
            raise
        finally:
            self._running = False

    async def aclose(self) -> None:
        if self._running:
            raise RuntimeError("aclose(): asynchronous generator is already running")
        self._running = True
        try:
            await self._stream.aclose()
        finally:
            self._running = False
            self._release_now()
