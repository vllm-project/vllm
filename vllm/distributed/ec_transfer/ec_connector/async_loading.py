# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend-independent coordination of demand-loaded encoder outputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    import torch

    from vllm.distributed.ec_transfer.ec_connector.base import EncoderCacheReservation
    from vllm.v1.request import Request

Spec = TypeVar("Spec")
Copy = TypeVar("Copy")


@dataclass
class ECAsyncLoad(Generic[Spec]):
    load_id: str
    identifier: str
    spec: Spec
    request_id: str
    waiters: set[str] = field(default_factory=set)
    releases: dict[str, list[Callable[[bool], None]]] = field(default_factory=dict)
    dispatched: bool = False


class ECAsyncLoadScheduler(Generic[Spec], ABC):
    """Share pending loads and settle Manager reservations at safe completion.

    Backends describe supported inputs, look up remote hits, and dispatch the
    admitted loads through their own worker metadata. Report True only when the
    GPU output is usable, or False after a failed transfer has safely stopped.
    """

    def __init__(self) -> None:
        self._sequence = 0
        self._entries: dict[str, ECAsyncLoad[Spec]] = {}
        self._tried: dict[str, set[str]] = {}
        self._query: Callable[[Request, int], int | None] = lambda request, i: None
        self._reserve: EncoderCacheReservation | None = None

    @abstractmethod
    def describe_input(self, request: Request, input_id: int) -> Spec | None:
        """Describe a supported input, or return None to use local encoding."""

    @abstractmethod
    def lookup(self, expected: Mapping[str, Spec]) -> set[str]:
        """Return remote hits; safely rejected lookups should return no hits."""

    def can_load(self, spec: Spec) -> bool:
        return True

    def bind_encoder_cache_query(
        self, query: Callable[[Request, int], int | None]
    ) -> None:
        self._query = query

    def bind_encoder_cache_reservation(self, reserve: EncoderCacheReservation) -> None:
        self._reserve = reserve

    def prepare(
        self,
        request: Request,
        input_ids: list[int],
        blocked_input_id: int | None = None,
    ) -> bool:
        if any(request.request_id in entry.waiters for entry in self._entries.values()):
            return False
        if blocked_input_id is not None and (
            request.mm_features[blocked_input_id].identifier in self._entries
        ):
            input_ids = [*input_ids, blocked_input_id]
        inputs = {
            request.mm_features[i].identifier: i
            for i in input_ids
            if request.mm_features[i].identifier in self._entries
            or self._query(request, i) != request.get_num_encoder_embeds(i)
        }
        expected = {
            key: spec
            for key, i in inputs.items()
            if (spec := self.describe_input(request, i)) is not None
        }
        if not expected:
            return True
        tried = self._tried.setdefault(request.request_id, set())
        candidates = {
            key: spec
            for key, spec in expected.items()
            if key not in tried and key not in self._entries
        }
        if candidates:
            hits = self.lookup(candidates)
            tried.update(candidates.keys() - hits)
        shared = expected.keys() & self._entries.keys()
        for key in shared:
            entry = self._entries[key]
            if entry.spec != expected[key]:
                raise ValueError("Conflicting encoder output specifications")
            entry.waiters.add(request.request_id)
            tried.add(key)
        new = set()
        for key, spec in expected.items():
            if key in tried:
                continue
            tried.add(key)
            if not self.can_load(spec):
                continue
            load_id = str(self._sequence)
            self._sequence += 1
            self._entries[key] = ECAsyncLoad(
                load_id, key, spec, request.request_id, {request.request_id}
            )
            new.add(key)
        if new or shared:
            selected = new | shared
            releases = (
                self._reserve(
                    request, [i for key, i in inputs.items() if key in selected]
                )
                if self._reserve is not None
                else None
            )
            if releases is None:
                for key in new:
                    del self._entries[key]
                for key in shared:
                    self._entries[key].waiters.discard(request.request_id)
            else:
                for key, release in releases.items():
                    self._entries[key].releases.setdefault(
                        request.request_id, []
                    ).append(release)
        return not any(key in self._entries for key in expected)

    def take_loads(self) -> list[ECAsyncLoad[Spec]]:
        """Dispatch queued loads; backends may restrict dispatch to fit staging."""
        loads = [entry for entry in self._entries.values() if not entry.dispatched]
        for entry in loads:
            entry.dispatched = True
        return loads

    def complete(self, results: Mapping[str, bool]) -> set[str]:
        loaded = set()
        for key, entry in tuple(self._entries.items()):
            if entry.load_id in results:
                success = results[entry.load_id]
                self._drop(key, success)
                if success:
                    loaded.add(key)
        return loaded

    def discard_load(self, load_id: str) -> None:
        """Release backend scheduling resources after safe completion/cancel."""

    def _drop(self, key: str, success: bool = False) -> None:
        entry = self._entries.pop(key)
        self.discard_load(entry.load_id)
        for releases in entry.releases.values():
            for release in releases:
                release(success)

    def request_finished(self, request_id: str) -> None:
        self._tried.pop(request_id, None)
        for key, entry in tuple(self._entries.items()):
            if entry.request_id != request_id:
                for release in entry.releases.pop(request_id, ()):
                    release(False)
            entry.waiters.discard(request_id)
            if not entry.waiters and not entry.dispatched:
                self._drop(key)

    def has_pending(self) -> bool:
        return bool(self._entries)

    def reset(self) -> None:
        """Reset at a paused boundary after worker transfers have drained."""
        self._entries.clear()
        self._tried.clear()


class ECAsyncLoadWorker(Generic[Spec, Copy], ABC):
    """Run reads in the background and publish outputs after device-copy completion.

    Only read() runs on a background thread. Backend hooks must return False
    only for safely completed failures and propagate uncertain I/O errors.
    Submit, progress, reset and shutdown run on the worker's calling thread.
    """

    def __init__(
        self, max_workers: int = 4, thread_name_prefix: str = "ec-load"
    ) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=thread_name_prefix
        )
        self._reads: dict[str, tuple[Spec, Future[bool]]] = {}
        self._copying: dict[str, Copy] = {}
        self._closed = False

    def prepare_read(self, spec: Spec, device: torch.device | str) -> bool:
        """Validate and prepare backend resources before submitting a read."""
        return True

    @abstractmethod
    def read(self, spec: Spec) -> bool:
        """Read into backend staging; False permits local encoding fallback."""

    @abstractmethod
    def start_copy(self, spec: Spec, device: torch.device | str) -> Copy:
        """Start a device copy and retain its output and completion handle."""

    @abstractmethod
    def copy_completed(self, copy: Copy, *, wait: bool = False) -> bool:
        """Check completion without blocking, or drain at a paused boundary."""

    @abstractmethod
    def get_output(self, spec: Spec, copy: Copy) -> tuple[str, torch.Tensor]:
        """Return the completed output's cache identifier and tensor."""

    def submit(self, load_id: str, spec: Spec, device: torch.device | str) -> None:
        if self._closed:
            raise RuntimeError("EC loader is closed")
        if load_id in self._reads:
            return
        if not self.prepare_read(spec, device):
            rejected: Future[bool] = Future()
            rejected.set_result(False)
            self._reads[load_id] = spec, rejected
            return
        self._reads[load_id] = spec, self._executor.submit(self.read, spec)

    def poll(
        self,
        cache: dict[str, torch.Tensor] | None = None,
        on_loaded: Callable[[torch.Tensor, str], None] | None = None,
    ) -> tuple[dict[str, bool], set[str]]:
        copied: set[str] = set()
        for load_id, copy in tuple(self._copying.items()):
            if self.copy_completed(copy) and cache is not None:
                spec, _ = self._reads[load_id]
                identifier, tensor = self.get_output(spec, copy)
                cache[identifier] = tensor
                if on_loaded is not None:
                    on_loaded(tensor, identifier)
                del self._copying[load_id]
                del self._reads[load_id]
                copied.add(load_id)
        results = {
            load_id: future.result()
            for load_id, (_, future) in self._reads.items()
            if future.done()
        }
        for load_id, success in results.items():
            if not success:
                del self._reads[load_id]
        return results, copied

    def consume(self, load_ids: set[str], device: torch.device | str) -> None:
        for load_id in load_ids - self._copying.keys():
            spec, future = self._reads[load_id]
            if not future.done() or not future.result():
                raise RuntimeError("EC input was admitted before its read completed")
            self._copying[load_id] = self.start_copy(spec, device)

    def progress(
        self,
        cache: dict[str, torch.Tensor],
        device: torch.device | str,
        on_loaded: Callable[[torch.Tensor, str], None],
    ) -> tuple[dict[str, bool], set[str]]:
        self.consume(
            {
                load_id
                for load_id, (_, future) in self._reads.items()
                if future.done() and future.result()
            },
            device,
        )
        return self.poll(cache, on_loaded)

    def reset(self) -> None:
        """Drain reads/copies and clear tasks at a paused dispatch boundary."""
        for _, future in self._reads.values():
            future.result()
        for copy in self._copying.values():
            self.copy_completed(copy, wait=True)
        self._copying.clear()
        self._reads.clear()

    def shutdown(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=True)
        self.reset()
