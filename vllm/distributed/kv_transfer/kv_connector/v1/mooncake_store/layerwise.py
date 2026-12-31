# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One Session per read step or write job, using the original Store objects."""

from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise
from threading import Event
from time import monotonic, perf_counter
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

# Bound host waits. An outstanding SDK call still owns its buffers on timeout.
TRANSFER_TIMEOUT = 60.0


def record_safely(callback: Callable[..., None], *args: Any, **kwargs: Any) -> None:
    # An observer must not hide an unknown SDK result or trigger a revoke.
    try:
        callback(*args, **kwargs)
    except Exception:
        logger.warning_once("Failed to record Mooncake Store metrics")


class SessionStateError(RuntimeError):
    """Do not release GPU blocks when the SDK outcome is unknown."""


class PutStartError(RuntimeError):
    """A completed reservation with at least one explicit failure."""

    def __init__(self, codes: Sequence[int]) -> None:
        self.codes = tuple(codes)
        super().__init__(f"PUT session start failed: {sorted(set(codes))}")


def _session_call(operation: Callable[..., Any], *args: Any) -> Any:
    try:
        reply = operation(*args)
    except Exception as exc:
        raise SessionStateError("Unknown Mooncake Session outcome") from exc
    if not isinstance(reply, (list, tuple)):
        raise SessionStateError("Invalid Mooncake range result or Session status")
    return reply


def _flag(extra: dict[str, Any], key: str, default: bool) -> bool:
    value = str(extra.get(key, default)).strip().lower()
    if value not in ("true", "false"):
        raise ValueError(f"{key} expects a boolean")
    return value == "true"


@dataclass(frozen=True, slots=True)
class LayerwiseConfig:
    get: bool
    put: bool

    @staticmethod
    def normalized(extra: dict[str, Any]) -> dict[str, Any]:
        """Use one interpretation on both sides without mutating shared config."""
        if str(extra.get("use_layerwise", False)).strip().lower() != "true":
            return extra
        options = extra.copy()
        for key in ("enable_lookup", "save_decode_cache", "load_async", "lookup_async"):
            if key in options:
                options[key] = _flag(extra, key, False)
        return options

    @classmethod
    def parse(cls, extra: dict[str, Any], role: str | None = None) -> "LayerwiseConfig":
        if not _flag(extra, "use_layerwise", False):
            return cls(False, False)
        options = ("layerwise_get", "layerwise_put")
        for key in extra:
            if key.startswith("layerwise_") and key not in options:
                raise ValueError(f"Unsupported layerwise option: {key}")
        return cls(
            _flag(extra, "layerwise_get", True) and _flag(extra, "enable_lookup", True),
            _flag(extra, "layerwise_put", True) and role != "kv_consumer",
        )

    @property
    def enabled(self) -> bool:
        return self.get or self.put

    def load_async(self, extra: dict[str, Any]) -> bool:
        return not self.get and extra.get("load_async", True)

    def check_sdk(self, store: Any, *, can_put: bool) -> None:
        methods = []
        if self.get:
            methods += [
                "batch_get_session_start",
                "batch_get_into_multi_buffer_ranges",
                "batch_get_session_end",
            ]
        if self.put and can_put:
            methods += [
                "batch_put_session_start",
                "batch_put_from_multi_buffer_ranges",
                "batch_put_session_end",
                "batch_put_session_revoke",
            ]
        missing = [name for name in methods if not callable(getattr(store, name, None))]
        if missing:
            raise RuntimeError(f"Missing Mooncake Session API: {missing}")


def require_approval(gates: tuple[Future[bool], ...]) -> None:
    for gate in gates:
        if not gate.result(timeout=TRANSFER_TIMEOUT):
            raise RuntimeError("Cross-rank GET validation rejected PUT")


@dataclass(slots=True)
class Ranges:
    keys: list[str] = field(default_factory=list)
    addresses: list[list[int]] = field(default_factory=list)
    sizes: list[list[int]] = field(default_factory=list)
    offsets: list[list[int]] = field(default_factory=list)

    @classmethod
    def merge(cls, rows: list["Ranges"]) -> "Ranges":
        """One SDK entry per key. Shared prefixes can have distinct targets."""
        if len(rows) == 1:
            return rows[0]
        result = cls()
        slots: dict[str, int] = {}
        seen: dict[str, set[tuple[int, int, int]]] = {}
        addrs, sizes, offsets = result.addresses, result.sizes, result.offsets
        for row in rows:
            for key, ptrs, lengths, starts in zip(
                row.keys, row.addresses, row.sizes, row.offsets, strict=True
            ):
                i = slots.get(key)
                if i is None:
                    slots[key] = len(result.keys)
                    result.keys.append(key)
                    addrs.append(ptrs)
                    sizes.append(lengths)
                    offsets.append(starts)
                    continue
                if key not in seen:
                    # Only shared keys need private lists and deduplication.
                    for column in (addrs, sizes, offsets):
                        column[i] = column[i].copy()
                    seen[key] = set(zip(addrs[i], sizes[i], offsets[i], strict=True))
                for item in zip(ptrs, lengths, starts, strict=True):
                    if item not in seen[key]:
                        seen[key].add(item)
                        addrs[i].append(item[0])
                        sizes[i].append(item[1])
                        offsets[i].append(item[2])
        return result

    def subset(self, indices: list[int]) -> "Ranges":
        return Ranges(
            [self.keys[i] for i in indices],
            [self.addresses[i] for i in indices],
            [self.sizes[i] for i in indices],
            [self.offsets[i] for i in indices],
        )

    def transfer(
        self,
        op: Callable[..., list[int]],
        record: Callable[..., None] | None = None,
        operation: str = "load_get_range",
    ) -> list[int]:
        """Record the SDK range call separately from event and approval waits."""
        start = perf_counter()
        failed = []
        status = "error"
        try:
            result = _session_call(
                op, self.keys, self.addresses, self.sizes, self.offsets
            )
            if len(result) != len(self.keys):
                raise SessionStateError("Invalid Mooncake range result count")
            for i, actual in enumerate(result):
                expected = sum(self.sizes[i])
                if type(actual) is not int or actual > expected:
                    raise SessionStateError("Invalid Mooncake range result")
                if actual != expected:
                    failed.append(i)
            status = "partial_failure" if failed else "ok"
            return failed
        finally:
            if record is not None:
                record_safely(
                    record,
                    operation,
                    start,
                    len(self.keys),
                    num_bytes=sum(map(sum, self.sizes)),
                    status=status,
                    num_failed_keys=len(self.keys)
                    if status == "error"
                    else len(failed),
                )


@dataclass(slots=True)
class Plan:
    keys: list[str]
    totals: list[int]
    ranges: dict[str, Ranges]

    @classmethod
    def split(
        cls,
        keys: list[str],
        addresses: list[list[int]],
        sizes: list[list[int]],
        owners: Sequence[tuple[str, ...]],
    ) -> "Plan":
        """Split prepared Bulk descriptors without changing object byte order."""
        ranges: dict[str, Ranges] = defaultdict(Ranges)
        totals = []
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate key in one request's object plan")
        for key, ptrs, lengths, names in zip(
            keys, addresses, sizes, owners, strict=True
        ):
            offset = 0
            for ptr, length, point in zip(ptrs, lengths, names, strict=True):
                if ptr <= 0 or length <= 0:
                    raise ValueError("Invalid Store range")
                row = ranges[point]
                # Keys are unique, so the last slot groups all segments of this key.
                if not row.keys or row.keys[-1] != key:
                    row.keys.append(key)
                    row.addresses.append([])
                    row.sizes.append([])
                    row.offsets.append([])
                row.addresses[-1].append(ptr)
                row.sizes[-1].append(length)
                row.offsets[-1].append(offset)
                offset += length
            if not offset:
                raise ValueError("Empty Store object")
            totals.append(offset)
        return cls(keys, totals, dict(ranges))


def _check_destinations(rows: dict[str, list[Ranges]]) -> None:
    """Debug-only physical address check. Exact duplicates are shared prefixes."""
    spans = sorted(
        (ptr, ptr + length, key, offset, point)
        for point, parts in rows.items()
        for row in parts
        for key, ptrs, lengths, offsets in zip(
            row.keys, row.addresses, row.sizes, row.offsets, strict=True
        )
        for ptr, length, offset in zip(ptrs, lengths, offsets, strict=True)
    )
    for a, b in pairwise(spans):
        if b[0] < a[1] and a != b:
            raise ValueError("Conflicting layerwise GET destinations")


class ReadStep:
    """One FIFO reader. A point is ready only after all its destinations complete."""

    def __init__(
        self,
        pool: ThreadPoolExecutor,
        store: Any,
        points: tuple[str, ...],
        prepare: Callable[[], dict[str, Plan]],
        scrub: Callable[[Ranges], None],
        *,
        timeout: float = TRANSFER_TIMEOUT,
        check_destinations: bool = False,
        record: Callable[..., None] | None = None,
    ) -> None:
        self.record = record
        self.check_destinations = check_destinations
        self.timeout = timeout
        self.scrub = scrub
        self.failed_requests: set[str] = set()
        self._ready: dict[str, Future[Ranges | None]] = {p: Future() for p in points}
        self._active: Future[dict[str, int]] = Future()
        self._users: dict[str, set[str]] = {}
        self._consumed = 0
        self._cancel = Event()
        self._closed = False
        self._done = pool.submit(self._run, store, prepare)

    def _run(self, store: Any, prepare: Callable[[], dict[str, Plan]]) -> None:
        opened: list[str] = []
        try:
            if self._cancel.is_set():
                return
            sizes: dict[str, int] = {}
            rows: dict[str, list[Ranges]] = defaultdict(list)
            for req_id, plan in prepare().items():
                for key, size in zip(plan.keys, plan.totals, strict=True):
                    if sizes.setdefault(key, size) != size:
                        raise ValueError("Inconsistent size for shared GET key")
                    self._users.setdefault(key, set()).add(req_id)
                for point, row in plan.ranges.items():
                    rows[point].append(row)
            if self.check_destinations:
                _check_destinations(rows)
            if rows.keys() - self._ready.keys():
                raise ValueError("Unmapped GET source")
            order = {p: i for i, p in enumerate(p for p in self._ready if p in rows)}
            self._active.set_result(order)
            if not sizes or self._cancel.is_set():
                return
            keys = list(sizes)
            status = _session_call(store.batch_get_session_start, keys)
            opened = [
                k
                for k, c in zip(keys, status, strict=False)
                if type(c) is int and c == 0
            ]
            if len(status) != len(keys) or any(
                type(c) is not int or c > 0 for c in status
            ):
                raise SessionStateError("Invalid GET start status")
            missing = sizes.keys() - set(opened)
            for point in order:
                if self._cancel.is_set():
                    return
                row = Ranges.merge(rows[point])
                selected = row
                if missing:
                    valid = [i for i, key in enumerate(row.keys) if key not in missing]
                    selected = row.subset(valid)
                if selected.keys:
                    read = store.batch_get_into_multi_buffer_ranges
                    failed = selected.transfer(read, self.record)
                    missing.update(selected.keys[i] for i in failed)
                bad = [i for i, key in enumerate(row.keys) if key in missing]
                self._ready[point].set_result(row.subset(bad) if bad else None)
        except Exception as exc:
            # Without an SDK reply, keep the session open until teardown.
            if isinstance(exc, SessionStateError) and exc.__cause__ is not None:
                opened = []
            # Wake the model even if SDK cleanup subsequently blocks.
            for future in (self._active, *self._ready.values()):
                if not future.done():
                    future.set_exception(exc)
            raise
        finally:
            if opened:
                rc = store.batch_get_session_end(opened)
                if type(rc) is not int or rc != 0:
                    raise SessionStateError("GET session close failed")

    def wait(self, point: str) -> None:
        if self._closed or point not in self._ready:
            raise RuntimeError("Stale or unmapped layer wait")
        index = self._active.result(timeout=self.timeout).get(point)
        if index is None or index < self._consumed:
            return
        if index != self._consumed:
            raise RuntimeError("Out-of-order KV source")
        bad = self._ready[point].result(timeout=self.timeout)
        if bad is not None:
            # Finish TP on placeholders. The scheduler drops affected outputs and KV.
            self.scrub(bad)
            for key in bad.keys:
                self.failed_requests.update(self._users[key])
        self._consumed += 1

    def close(self, *, abort: bool = False) -> None:
        if abort:
            self._cancel.set()
        self._closed = True
        # Only the reader closes the session, including after abort or timeout.
        self._done.result(timeout=self.timeout)
        if not abort and self._consumed != len(self._active.result(self.timeout)):
            raise RuntimeError("Missing KV source wait")


class WriteStep:
    """Publish recorded CUDA events to the sender; never reuse them across steps."""

    def __init__(
        self,
        points: tuple[str, ...],
        gates: tuple[Future[bool], ...] = (),
        *,
        replay: frozenset[str] = frozenset(),
        tail: str | None = None,
    ) -> None:
        if tail is not None and (not points or tail != points[-1] or tail in replay):
            raise ValueError("Invalid checkpoint tail")
        self.tail = tail
        self.replay = replay
        if not replay.issubset(points):
            raise ValueError("Unknown replay source")
        self.gates = gates
        self._wake: Event | None = None
        self.points = points
        self.events: dict[str, Future[Any]] = {point: Future() for point in points}
        self.seen: set[str] = set()
        self.sealed: Future[None] = Future()

    def bind_sender(self, wake: Event) -> None:
        if self._wake is None:
            self._wake = wake
            for gate in self.gates:
                gate.add_done_callback(lambda _: wake.set())
        elif self._wake is not wake:
            raise RuntimeError("Write step already belongs to another sender")

    def record(self, point: str, record_event: Callable[[], Any]) -> None:
        if point not in self.events or point == self.tail or self.sealed.done():
            raise RuntimeError("Stale or unmapped producer event")
        if point in self.seen and point not in self.replay:
            raise RuntimeError("Unexpected rewrite of a released source")
        self.seen.add(point)
        if point not in self.replay:
            self.events[point].set_result(record_event())
            if self._wake:
                self._wake.set()

    def finish(self, record_event: Callable[[], Any]) -> None:
        # The last source may be written by forward_kv and replayed by forward.
        expected = set(self.points)
        if self.tail is not None:
            expected.remove(self.tail)
        if self.seen != expected:
            self.abort()
            raise RuntimeError("Missing KV producer hook")
        if self.tail is not None:
            self.events[self.tail].set_result(record_event())
        for point in self.replay:
            self.events[point].set_result(record_event())
        self.sealed.set_result(None)
        if self._wake:
            self._wake.set()

    def abort(self) -> None:
        for event in self.events.values():
            event.cancel()
        self.sealed.cancel()
        if self._wake:
            self._wake.set()

    def iter_put(
        self,
        store: Any,
        plan: Plan,
        config: Any,
        live: Callable[[], bool],
        *,
        record: Callable[..., None] | None = None,
    ) -> Generator[bool, None, list[int]]:
        """Yield after one range or whenever this job cannot make progress."""
        if plan.ranges.keys() - self.events.keys():
            raise RuntimeError("Unmapped PUT source")
        if not live():
            raise RuntimeError("Retired store job")
        # Only the sender can reserve keys and resume jobs on this rank.
        active: list[str] = []
        try:
            start = _session_call(
                store.batch_put_session_start, plan.keys, plan.totals, config
            )
            active = [
                k
                for k, c in zip(plan.keys, start, strict=False)
                if type(c) is int and c == 0
            ]
            if len(start) != len(plan.keys) or any(
                type(c) is not int or c > 0 for c in start
            ):
                raise SessionStateError("Invalid PUT start status")
            if len(active) != len(plan.keys):
                raise PutStartError(start)
            deadline = monotonic() + TRANSFER_TIMEOUT
            for point in self.points:
                if point not in plan.ranges:
                    continue
                future = self.events[point]
                while not future.done():
                    if not live() or monotonic() >= deadline:
                        raise RuntimeError("Retired or timed out waiting for producer")
                    yield False
                event = future.result()
                # Poll without blocking peers, then synchronize once for visibility.
                query = getattr(event, "query", None)
                while query is not None and not query():
                    if self.sealed.cancelled() or not live() or monotonic() >= deadline:
                        raise RuntimeError("Cancelled store job")
                    yield False
                event.synchronize()
                if self.sealed.cancelled():
                    self.sealed.result()
                if not live():
                    raise RuntimeError("Retired store job")
                row = plan.ranges[point]
                try:
                    failed = row.transfer(
                        store.batch_put_from_multi_buffer_ranges,
                        record,
                        "save_put_range",
                    )
                except SessionStateError:
                    # Never race a possibly outstanding write with a revoke.
                    active = []
                    raise
                if failed:
                    raise RuntimeError("Incomplete Mooncake range PUT")
                yield True
            while not self.sealed.done():
                if not live() or monotonic() >= deadline:
                    raise RuntimeError("Retired or timed out waiting for seal")
                yield False
            self.sealed.result()
            deadline = monotonic() + TRANSFER_TIMEOUT
            while not all(gate.done() for gate in self.gates):
                if not live() or monotonic() >= deadline:
                    raise RuntimeError("Retired or timed out waiting for validation")
                if any(g.done() and not g.result() for g in self.gates):
                    raise RuntimeError("Cross-rank GET validation rejected PUT")
                yield False
            require_approval(self.gates)
            if not live():
                raise RuntimeError("Retired store job")
            # A missing status may hide a commit. Revoke only explicit failures.
            active = []
            result = _session_call(store.batch_put_session_end, plan.keys)
            statuses = zip(plan.keys, result, strict=False)
            active = [k for k, c in statuses if type(c) is int and c < 0]
            if len(result) != len(plan.keys):
                raise SessionStateError("Invalid PUT commit result count")
            if any(type(c) is not int or c > 0 for c in result):
                raise SessionStateError("Invalid PUT commit status")
            return result
        finally:
            if active:
                rc = _session_call(store.batch_put_session_revoke, active)
                if len(rc) != len(active) or any(
                    type(c) is not int or c != 0 for c in rc
                ):
                    raise SessionStateError(
                        "PUT revoke failed; reconcile session state"
                    )
