# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend-independent coordination of demand-loaded encoder outputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from vllm.distributed.ec_transfer.ec_connector.base import EncoderCacheReservation
    from vllm.v1.request import Request

Spec = TypeVar("Spec")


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
