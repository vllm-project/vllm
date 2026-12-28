# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend-independent coordination of demand-loaded encoder outputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import torch

    from vllm.distributed.ec_transfer.ec_connector.base import EncoderCacheReservation
    from vllm.v1.request import Request


@dataclass
class ECAsyncLoad:
    load_id: str
    identifier: str
    request_id: str
    waiters: set[str] = field(default_factory=set)
    releases: dict[str, list[Callable[[bool], None]]] = field(default_factory=dict)
    dispatched: bool = False


class ECAsyncLoadScheduler:
    """Share pending loads and settle Manager reservations at safe completion.

    Connectors select load candidates and dispatch admitted loads through their
    own worker metadata. Report True only when the
    GPU output is usable, or False after a failed transfer has safely stopped.
    """

    def __init__(self) -> None:
        self._sequence = 0
        self._entries: dict[str, ECAsyncLoad] = {}
        self._tried: dict[str, set[str]] = {}
        self._query: Callable[[Request, int], int | None] = lambda request, i: None
        self._reserve: EncoderCacheReservation | None = None

    def select_loads(self, identifiers: list[str]) -> set[str]:
        """Select all candidates by default; override to filter before reservation."""
        return set(identifiers)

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
        if not inputs:
            return True
        tried = self._tried.setdefault(request.request_id, set())
        candidates = [
            key for key in inputs if key not in tried and key not in self._entries
        ]
        if candidates:
            selected = self.select_loads(candidates)
            tried.update(set(candidates) - selected)
        shared = inputs.keys() & self._entries.keys()
        for key in shared:
            entry = self._entries[key]
            entry.waiters.add(request.request_id)
            tried.add(key)
        new = set()
        for key in inputs:
            if key in tried:
                continue
            tried.add(key)
            load_id = str(self._sequence)
            self._sequence += 1
            self._entries[key] = ECAsyncLoad(
                load_id, key, request.request_id, {request.request_id}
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
        return not any(key in self._entries for key in inputs)

    def take_loads(self) -> list[ECAsyncLoad]:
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

    def discard_load(self, load: ECAsyncLoad) -> None:
        """Release backend scheduling resources after safe completion/cancel."""
        return None

    def _drop(self, key: str, success: bool = False) -> None:
        entry = self._entries.pop(key)
        self.discard_load(entry)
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


class ECAsyncLoadWorker(ABC):
    """Run connector loads in the background and publish only usable outputs.

    Only load() runs on a background thread. Preparation, output polling and
    draining run on the caller. Connectors own transfer stages and resources;
    report failure only after I/O has safely stopped, and propagate uncertainty.
    """

    def __init__(
        self, max_workers: int = 4, thread_name_prefix: str = "ec-load"
    ) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=thread_name_prefix
        )
        self._loads: dict[str, tuple[Any, Future[Any]]] = {}
        self._closed = False

    def prepare_load(self, spec: Any, device: torch.device | str) -> Any:
        """Use the input as task state; override to prepare or safely reject it."""
        return spec

    @abstractmethod
    def load(self, load: Any, device: torch.device | str) -> Any:
        """Return (identifier, usable tensor), False, or data for custom polling."""

    def poll_load(
        self, load: Any, result: Any
    ) -> tuple[str, torch.Tensor] | Literal[False] | None:
        """Use the background result; override to advance unfinished transfers."""
        return result

    def drain_load(self, load: Any, result: Any) -> None:
        """Override to wait for transfers still active after background work ends."""
        return None

    def submit(self, load_id: str, spec: Any, device: torch.device | str) -> None:
        if self._closed:
            raise RuntimeError("EC loader is closed")
        if load_id in self._loads:
            return
        load = self.prepare_load(spec, device)
        if load is None:
            rejected: Future[Any] = Future()
            rejected.set_result(False)
            self._loads[load_id] = None, rejected
            return
        self._loads[load_id] = load, self._executor.submit(self.load, load, device)

    def progress(
        self,
        cache: dict[str, torch.Tensor],
        on_loaded: Callable[[torch.Tensor, str], None] | None = None,
    ) -> tuple[dict[str, bool], set[str]]:
        """Publish completed outputs and report only terminal failures/successes."""
        failures: dict[str, bool] = {}
        loaded: set[str] = set()
        for load_id, (load, future) in tuple(self._loads.items()):
            if not future.done():
                continue
            result = future.result()
            output = self.poll_load(load, result) if result is not False else False
            if output is None:
                continue
            if output is False:
                failures[load_id] = False
            else:
                identifier, tensor = output
                cache[identifier] = tensor
                if on_loaded is not None:
                    on_loaded(tensor, identifier)
                loaded.add(load_id)
            del self._loads[load_id]
        return failures, loaded

    def reset(self) -> None:
        """Drain connector transfers before clearing task state."""
        for _, future in self._loads.values():
            future.result()
        for load, future in self._loads.values():
            if load is not None:
                self.drain_load(load, future.result())
        self._loads.clear()

    def shutdown(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=True)
        self.reset()
