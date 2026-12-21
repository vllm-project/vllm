# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared contracts for externally stored multimodal tensor bundles."""

import asyncio
import contextlib
import hashlib
import weakref
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from concurrent.futures import Executor
from typing import Any, Literal, Protocol, TypeVar
from urllib.parse import urlsplit

import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load as load_safetensors

from vllm.exceptions import VLLMUnprocessableEntityError
from vllm.logger import init_logger

logger = init_logger(__name__)

MM_TENSOR_FORMAT = "safetensors-v1"

_T = TypeVar("_T")


def parse_object_storage_uri(
    uri: str,
    *,
    scheme: str,
    store_name: str,
    uri_example: str,
    allow_empty_key: bool = False,
) -> tuple[str, str]:
    """Parse `<scheme>://<container_or_bucket>/<key>` and reject traversal."""
    parsed = urlsplit(uri)
    key = parsed.path.removeprefix("/")
    if (
        parsed.scheme.lower() != scheme
        or not parsed.netloc
        or (not key and not allow_empty_key)
        or parsed.query
        or parsed.fragment
        or any(part in (".", "..") for part in key.split("/"))
    ):
        raise ValueError(f"Invalid {store_name} URI {uri!r}; expected {uri_example}")
    return parsed.netloc, key


class BaseMMTensorReference(BaseModel):
    """Common metadata for one externally stored tensor bundle."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["safetensors-v1"]
    nbytes: int = Field(gt=0)
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    """Lowercase hex SHA-256 of the object bytes."""


class ObjectStorageMMReference(BaseMMTensorReference):
    """Reference to one processed multimodal tensor bundle in object storage."""

    uri: str = Field(min_length=1, max_length=2048)
    """Object storage URI (e.g. `s3://bucket/key` or `az://container/blob`)."""


class MMTensorReader(Protocol):
    """Store-specific reader for `ObjectStorageMMReference` objects."""

    def validate(self, reference: ObjectStorageMMReference) -> Any: ...

    def read(self, reference: ObjectStorageMMReference) -> dict[str, torch.Tensor]: ...


class ObjectStorageMMReader(ABC):
    """Shared validation, error hiding, digest, and decode flow for object stores."""

    _scheme: str
    _store_name: str
    _uri_example: str

    def __init__(self, allowed_uri_prefix: str, max_object_bytes: int) -> None:
        container, prefix = parse_object_storage_uri(
            allowed_uri_prefix,
            scheme=self._scheme,
            store_name=self._store_name,
            uri_example=self._uri_example,
            allow_empty_key=True,
        )
        self._allowed_container = container
        self._allowed_prefix = prefix.rstrip("/")
        self._max_object_bytes = max_object_bytes

    def validate(self, reference: ObjectStorageMMReference) -> tuple[str, str]:
        """Validate a reference and return its server-approved container and key."""
        container, key = parse_object_storage_uri(
            reference.uri,
            scheme=self._scheme,
            store_name=self._store_name,
            uri_example=self._uri_example,
        )
        if container != self._allowed_container or (
            self._allowed_prefix and not key.startswith(f"{self._allowed_prefix}/")
        ):
            raise ValueError(
                f"{self._store_name} URI must be under the configured prefix"
            )
        if reference.nbytes > self._max_object_bytes:
            raise ValueError(
                f"Multimodal tensor object declares {reference.nbytes} bytes, "
                f"exceeding the configured limit of {self._max_object_bytes} bytes"
            )
        return container, key

    @abstractmethod
    def _fetch_bytes(
        self,
        container: str,
        key: str,
        reference: ObjectStorageMMReference,
        unavailable: Callable[[str], "MMTensorTransportError"],
    ) -> bytes:
        """Fetch and bound the raw payload bytes from the backing object store."""

    def read(self, reference: ObjectStorageMMReference) -> dict[str, torch.Tensor]:
        """Fetch, bound, verify, and decode one referenced tensor bundle.

        A missing, inaccessible or mismatched object raises the same error, so
        a caller can't learn about objects it doesn't already know.
        """
        container, key = self.validate(reference)

        def unavailable(detail: str) -> MMTensorTransportError:
            logger.info("Could not load %r: %s", reference.uri, detail)
            return MMTensorTransportError(
                f"Could not load multimodal tensor object {reference.uri!r}"
            )

        payload = self._fetch_bytes(container, key, reference, unavailable)
        if len(payload) != reference.nbytes:
            raise unavailable(
                f"read {len(payload)} bytes, reference declares {reference.nbytes}"
            )
        if not verify_mm_tensor_digest(payload, reference.digest):
            raise unavailable("SHA-256 digest mismatch")
        return decode_mm_tensor_bundle(payload, location=repr(reference.uri))


class MultiStoreMMReader:
    """Dispatch object-storage tensor references to the configured backend."""

    def __init__(self, readers: Mapping[str, MMTensorReader]) -> None:
        if not readers:
            raise ValueError("At least one object-storage reader must be configured")
        self._readers = {scheme.lower(): reader for scheme, reader in readers.items()}

    def _reader_for(self, reference: ObjectStorageMMReference) -> MMTensorReader:
        scheme = urlsplit(reference.uri).scheme.lower()
        reader = self._readers.get(scheme)
        if reader is None:
            supported = ", ".join(f"{s}://" for s in sorted(self._readers))
            raise ValueError(
                f"Unsupported multimodal tensor URI scheme for {reference.uri!r}; "
                f"configured scheme(s): {supported}"
            )
        return reader

    def validate(self, reference: ObjectStorageMMReference) -> Any:
        return self._reader_for(reference).validate(reference)

    def read(self, reference: ObjectStorageMMReference) -> dict[str, torch.Tensor]:
        return self._reader_for(reference).read(reference)


class MMTensorTransportError(VLLMUnprocessableEntityError):
    """Raised when an external multimodal tensor bundle cannot be used."""


def validate_mm_tensor_request_size(
    references: Iterable[BaseMMTensorReference],
    max_nbytes: int,
) -> int:
    """Check and return the total declared size of one request's objects."""
    nbytes = sum(reference.nbytes for reference in references)
    if nbytes > max_nbytes:
        raise ValueError(
            f"Multimodal tensor objects in one request declare {nbytes} bytes, "
            f"exceeding the configured limit of {max_nbytes} bytes"
        )
    return nbytes


class MMTensorReservation:
    """Bytes reserved from an `MMTensorMemoryBudget`, returned by the last holder."""

    def __init__(self, budget: "MMTensorMemoryBudget", nbytes: int) -> None:
        self._budget = budget
        self._nbytes = nbytes
        self._holders = 1

    def hold(self) -> None:
        self._holders += 1

    def release(self) -> None:
        self._holders -= 1
        if self._holders == 0:
            self._budget._release(self._nbytes)


class MMTensorMemoryBudget:
    """Bytes one API server may hold for referenced multimodal tensors.

    Requests wait in arrival order until their reservation fits. All methods
    must be called from the event loop thread.
    """

    def __init__(self, max_nbytes: int) -> None:
        self.max_nbytes = max_nbytes
        self.used_nbytes = 0
        self._waiters: deque[tuple[int, asyncio.Future[None]]] = deque()

    async def reserve(self, nbytes: int) -> MMTensorReservation:
        if nbytes > self.max_nbytes:
            raise ValueError(
                f"Reserving {nbytes} bytes for multimodal tensors exceeds "
                f"max_reserved_bytes ({self.max_nbytes})"
            )
        if not self._waiters and self.used_nbytes + nbytes <= self.max_nbytes:
            self.used_nbytes += nbytes
            return MMTensorReservation(self, nbytes)

        waiter = asyncio.get_running_loop().create_future()
        self._waiters.append((nbytes, waiter))
        try:
            await waiter
        except asyncio.CancelledError:
            if waiter.done() and not waiter.cancelled():
                # Granted just before the cancellation.
                self._release(nbytes)
            else:
                self._wake()
            raise
        return MMTensorReservation(self, nbytes)

    def _release(self, nbytes: int) -> None:
        self.used_nbytes -= nbytes
        self._wake()

    def _wake(self) -> None:
        while self._waiters:
            nbytes, waiter = self._waiters[0]
            if waiter.done():
                self._waiters.popleft()
            elif self.used_nbytes + nbytes <= self.max_nbytes:
                self._waiters.popleft()
                self.used_nbytes += nbytes
                waiter.set_result(None)
            else:
                break


class ReleasingStream(AsyncIterator[_T]):
    """Iterate `stream` and release `reservations` once it's done with.

    That's when the stream ends or fails, when it's closed, or when it's
    dropped without ever being iterated, which an async generator's
    `finally` would miss.
    """

    def __init__(
        self,
        stream: AsyncGenerator[_T, None],
        reservations: Iterable[MMTensorReservation],
    ) -> None:
        self._stream = stream
        self._release = weakref.finalize(
            self,
            _release_soon,
            asyncio.get_running_loop(),
            tuple(reservations),
        )

    def __aiter__(self) -> "ReleasingStream[_T]":
        return self

    async def __anext__(self) -> _T:
        try:
            return await self._stream.__anext__()
        except BaseException:
            self._release()
            raise

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        finally:
            self._release()


def _release_soon(
    loop: asyncio.AbstractEventLoop, reservations: tuple[MMTensorReservation, ...]
) -> None:
    # A finalizer can run on any thread; the budget belongs to the loop's.
    def release() -> None:
        for reservation in reservations:
            reservation.release()

    with contextlib.suppress(RuntimeError):  # The loop has closed.
        loop.call_soon_threadsafe(release)


async def run_in_read_slot(
    semaphore: asyncio.Semaphore,
    fn: Callable[[], _T],
    reservation: MMTensorReservation | None = None,
    executor: Executor | None = None,
) -> _T:
    """Run `fn` in `executor` while holding a slot of `semaphore`.

    The slot, and a hold on `reservation`, are released only when `fn`
    returns, even if the caller is cancelled first, because the executor
    thread keeps running.
    """
    await semaphore.acquire()
    return await asyncio.shield(_start(fn, reservation, executor, semaphore))


async def run_in_executor_holding(
    fn: Callable[[], _T],
    reservation: MMTensorReservation | None,
    executor: Executor | None = None,
) -> _T:
    """Run `fn` in `executor`, holding `reservation` until `fn` returns."""
    return await asyncio.shield(_start(fn, reservation, executor))


def _start(
    fn: Callable[[], _T],
    reservation: MMTensorReservation | None,
    executor: Executor | None,
    taken_slot: asyncio.Semaphore | None = None,
) -> asyncio.Future[_T]:
    try:
        future = asyncio.get_running_loop().run_in_executor(executor, fn)
    except BaseException:
        if taken_slot is not None:
            taken_slot.release()
        raise
    if reservation is not None:
        reservation.hold()

    def release(done: asyncio.Future[_T]) -> None:
        if taken_slot is not None:
            taken_slot.release()
        if reservation is not None:
            reservation.release()
        if not done.cancelled():
            # Mark the exception retrieved when the caller was cancelled.
            done.exception()

    future.add_done_callback(release)
    return future


class MMTensorReadSlots(asyncio.Semaphore):
    """A semaphore whose next release can be awaited without queueing."""

    def __init__(self, value: int) -> None:
        super().__init__(value)
        self._next_release: asyncio.Future[None] | None = None

    def release(self) -> None:
        super().release()
        if self._next_release is not None:
            self._next_release.set_result(None)
            self._next_release = None

    def next_release(self) -> asyncio.Future[None]:
        if self._next_release is None:
            self._next_release = asyncio.get_running_loop().create_future()
        return self._next_release


async def run_in_read_slots(
    slots: MMTensorReadSlots,
    fns: Sequence[Callable[[], _T]],
    reservation: MMTensorReservation | None = None,
    executor: Executor | None = None,
) -> list[_T]:
    """Run each of one request's `fns` like `run_in_read_slot`, returning
    their results in order.

    The first one waits for a slot like any other read, and so does a later
    one while none of the request's reads is running. Otherwise a later one
    starts only while a slot is free and no other read is waiting, so a
    request with many objects never queues ahead of other requests. Once one
    is seen to fail, no further ones start, and the first failure in order is
    raised after the started ones finish.
    """
    reads: list[asyncio.Future[_T]] = []
    for fn in fns:
        while (running := [r for r in reads if not r.done()]) and slots.locked():
            await asyncio.wait(
                [*running, slots.next_release()], return_when=asyncio.FIRST_COMPLETED
            )
        if any(r.done() and r.exception() is not None for r in reads):
            break
        await slots.acquire()
        reads.append(_start(fn, reservation, executor, slots))
    results = await asyncio.gather(*map(asyncio.shield, reads), return_exceptions=True)
    items: list[_T] = []
    for result in results:
        if isinstance(result, BaseException):
            raise result
        items.append(result)
    return items


def verify_mm_tensor_digest(payload: bytes, expected_digest: str) -> bool:
    return hashlib.sha256(payload).hexdigest() == expected_digest


def decode_mm_tensor_bundle(
    payload: bytes, *, location: str
) -> dict[str, torch.Tensor]:
    """Decode one SafeTensors bundle whose digest has been verified."""
    try:
        tensors = load_safetensors(payload)
    except Exception as e:
        raise MMTensorTransportError(
            f"Could not decode multimodal tensor object {location} "
            f"as {MM_TENSOR_FORMAT}"
        ) from e
    if not tensors:
        raise MMTensorTransportError(
            f"Multimodal tensor object {location} contains no tensors"
        )
    return tensors
