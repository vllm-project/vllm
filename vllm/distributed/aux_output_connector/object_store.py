# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared object stores that deliver auxiliary outputs to other processes."""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import quote

import numpy as np

from vllm.distributed.aux_output_connector._codec import (
    AuxObjectCorrupted as AuxObjectCorrupted,
)
from vllm.distributed.aux_output_connector._codec import (
    _load,
    _metadata_checksum_algo,
    _resolve_checksum_algo,
    _serialize_object,
    _serialize_object_to_slice,
)
from vllm.distributed.aux_output_connector._mooncake import (
    _MR_MIN_SLAB_BYTES,
    _READ_MR_PIPE_CHUNK,
    _align_up,
    _set_mr_bytes_hook,
)
from vllm.distributed.aux_output_connector._mooncake import (
    MooncakeAuxObjectStore as MooncakeAuxObjectStore,
)
from vllm.distributed.aux_output_connector.store import BlockObjectStoreError
from vllm.logger import init_logger

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)


def _pool_map_wait(
    pool: ThreadPoolExecutor, fn: Any, items: Sequence[Any]
) -> list[Any]:
    """Submit `fn` across `items` and always drain running tasks on failure.

    Unlike `ThreadPoolExecutor.map`, waits for already-running sibling tasks to
    complete before re-raising so callers never release shared RDMA MR slabs or
    recycle host buffers while a worker thread is still accessing them.
    """
    futs = [pool.submit(fn, item) for item in items]
    try:
        return [f.result() for f in futs]
    except BaseException:
        for f in futs:
            f.cancel()
        wait(futs)
        raise


class AuxOutputMetrics:
    """Lightweight, thread-safe observability counters for AuxOutput I/O."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.write_bytes: int = 0
        self.dedup_checked: int = 0
        self.dedup_hits: int = 0
        self.mr_slab_bytes: int = 0
        self.cp_fetched_tokens: int = 0
        self.cp_requested_tokens: int = 0
        self.dropped_count: int = 0

    def record_write(self, nbytes: int) -> None:
        if nbytes > 0:
            with self._lock:
                self.write_bytes += nbytes

    def record_dedup(self, checked: int, hits: int) -> None:
        if checked > 0:
            with self._lock:
                self.dedup_checked += checked
                self.dedup_hits += hits

    def record_mr_slab_delta(self, delta_bytes: int) -> None:
        if delta_bytes:
            with self._lock:
                self.mr_slab_bytes = max(0, self.mr_slab_bytes + delta_bytes)

    def record_cp_read(self, fetched_tokens: int, requested_tokens: int) -> None:
        if requested_tokens > 0:
            with self._lock:
                self.cp_fetched_tokens += fetched_tokens
                self.cp_requested_tokens += requested_tokens

    def record_dropped(self, count: int) -> None:
        if count > 0:
            with self._lock:
                self.dropped_count += count

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "aux_write_bytes": self.write_bytes,
                "aux_dedup_hit_ratio": (
                    self.dedup_hits / self.dedup_checked if self.dedup_checked else 0.0
                ),
                "aux_mr_slab_bytes": self.mr_slab_bytes,
                "aux_cp_read_amp": (
                    self.cp_fetched_tokens / self.cp_requested_tokens
                    if self.cp_requested_tokens
                    else 1.0
                ),
                "aux_dropped_count": self.dropped_count,
            }

    def reset(self) -> None:
        with self._lock:
            self.write_bytes = self.dedup_checked = self.dedup_hits = 0
            self.mr_slab_bytes = self.cp_fetched_tokens = 0
            self.cp_requested_tokens = self.dropped_count = 0


_AUX_METRICS = AuxOutputMetrics()
_set_mr_bytes_hook(_AUX_METRICS.record_mr_slab_delta)


def get_aux_output_metrics() -> dict[str, int | float]:
    """Return a snapshot of process-wide AuxOutput observability counters."""
    return _AUX_METRICS.snapshot()


def reset_aux_output_metrics() -> None:
    """Reset process-wide AuxOutput observability counters (for tests/steps)."""
    _AUX_METRICS.reset()


class AuxObjectStore(Protocol):
    """A store of immutable objects that outlive the processes writing and
    reading them. Keys are opaque strings. Writing a key that exists succeeds
    and keeps the object written first. A refusal that may succeed later
    raises `vllm.distributed.aux_output_connector.store.BlockObjectStoreError`
    and is retried until the batch's deadline;
    any other exception drops the batch. The class connects with the
    classmethod `create(**object_store_extra_config)`; the engine calls
    `put_batch`, `remove_prefix` and `close` from one writer thread."""

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None: ...

    def get(self, key: str) -> bytes | None:
        """Return the object, or `None` if it does not exist (yet)."""

    def remove_prefix(self, prefix: str) -> None:
        """Remove the objects whose keys start with `prefix`, as built by
        `aux_prefix` or `aux_salt_prefix`."""

    def remove(self, keys: Sequence[str]) -> None:
        """Remove the objects `keys`; keys that do not exist are skipped."""

    def close(self) -> None: ...


def create_aux_object_store(name: str, extra_config: dict[str, Any]) -> AuxObjectStore:
    """Connect the object store `name`: `"mooncake"`, or the qualified name of
    a class that implements `AuxObjectStore`, with `extra_config` as the
    keyword arguments of its `create`."""
    if name == "mooncake":
        return MooncakeAuxObjectStore.create(**extra_config)
    if not all(name.split(".")) or "." not in name:
        raise ValueError(
            f"object_store {name!r} is neither 'mooncake' nor a qualified class name."
        )
    from vllm.utils.import_utils import resolve_obj_by_qualname

    return resolve_obj_by_qualname(name).create(**extra_config)


def aux_prefix(key_prefix: str) -> str:
    """Key prefix of every object under `key_prefix`."""
    return f"{key_prefix}/"


DEFAULT_AUX_SALT_DIR = "@none"
"""The key directory of the objects of requests without a cache salt, shared
by all of them; `aux_salt_dir` never returns it for a salt."""

EMPTY_AUX_SALT_DIR = "@empty"
"""The key directory of the objects of requests with the empty cache salt
`""`, so that every key directory is non-empty."""


def aux_salt_dir(cache_salt: str | None) -> str:
    """The key directory of the objects of requests with the client cache salt
    `cache_salt`: the salt percent-encoded (`urllib.parse.quote` with no safe
    characters), so that a directory is non-empty, holds no `/` and no
    directory's keys start with another's; `EMPTY_AUX_SALT_DIR` for `""` and
    `DEFAULT_AUX_SALT_DIR` without a salt."""
    if cache_salt is None:
        return DEFAULT_AUX_SALT_DIR
    return quote(cache_salt, safe="") if cache_salt else EMPTY_AUX_SALT_DIR


def aux_salt_prefix(key_prefix: str, cache_salt: str | None) -> str:
    """Key prefix of every object of the requests with the client cache salt
    `cache_salt`."""
    return f"{key_prefix}/{aux_salt_dir(cache_salt)}/"


_SALT_MARKER = "@"


def aux_object_cache_salt(key_prefix: str, cache_salt: str | None) -> str:
    """The cache salt a request that writes objects under `key_prefix` runs
    with: requests share KV only with the same client cache salt and key
    prefix, never with requests that write no objects or write under another
    prefix."""
    return _SALT_MARKER + json.dumps([key_prefix, cache_salt])


def client_cache_salt(cache_salt: str | None) -> str | None:
    """The client cache salt `aux_object_cache_salt` folded into `cache_salt`.
    A salt that is no such fold is its own client salt."""
    if cache_salt is None or not cache_salt.startswith(_SALT_MARKER):
        return cache_salt
    try:
        _, salt = json.loads(cache_salt[len(_SALT_MARKER) :])
    except (TypeError, ValueError):
        return cache_salt
    return salt if salt is None or isinstance(salt, str) else cache_salt


class AuxRowsMisaligned(ValueError):
    """Rows that are not those of the tokens they were placed next to.

    `index` is the first misaligned row, `position` the position the trainer
    placed it at, and `offset` the position it was computed for minus
    `position`: nonzero for rows shifted against their tokens, 0 for rows of
    other tokens at the same position, such as another sample's."""

    def __init__(self, message: str, index: int, position: int, offset: int):
        super().__init__(message)
        self.index = index
        self.position = position
        self.offset = offset

    def __reduce__(self):
        return type(self), (self.args[0], self.index, self.position, self.offset)


class _ReaderAborted(Exception):
    """Internal signal to unwind background MR prefetch on consumer exit."""


def _sleep_or_abort(delay: float, stop_event: threading.Event | None) -> None:
    if stop_event is None:
        time.sleep(delay)
    elif stop_event.wait(delay):
        raise _ReaderAborted


def _get_batch(
    store: AuxObjectStore,
    keys: Sequence[str],
    deadline: float,
    timeout_s: float,
    *,
    mr_slot: int | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, bytes]:
    """Fetch all `keys` in vectorized batches when the store supports `get_batch`
    (or zero-copy `batch_get_into` into registered Read MR `mr_slot`), falling
    back to per-key `store.get`."""
    unique_keys = list(dict.fromkeys(keys))
    if not unique_keys:
        return {}
    mr_fn = (
        getattr(store, "get_batch_into_mr", None)
        if (mr_slot is not None and getattr(store, "_supports_mr_get", False))
        else None
    )
    raw_batch_fn = getattr(store, "get_batch_views", None) or getattr(
        store, "get_batch", None
    )

    def _single_get_batch(ks: Sequence[str]) -> list[bytes | None]:
        return [store.get(k) for k in ks]

    batch_fn = raw_batch_fn if callable(raw_batch_fn) else _single_get_batch
    results: dict[str, bytes] = {}
    missing = unique_keys
    sleep_s = 0.001
    used_mr_once = False
    while missing:
        if stop_event is not None and stop_event.is_set():
            raise _ReaderAborted
        if callable(mr_fn) and not used_mr_once and mr_slot is not None:
            values = mr_fn(missing, mr_slot)
            used_mr_once = True
        else:
            values = batch_fn(missing)
        still_missing: list[str] = []
        for k, v in zip(missing, values, strict=True):
            if v is not None:
                results[k] = v
            else:
                still_missing.append(k)
        if not still_missing:
            break
        markers = batch_fn([_drop_marker(k) for k in still_missing])
        for k, reason in zip(still_missing, markers, strict=True):
            if reason is not None:
                if (retry := store.get(k)) is not None:
                    results[k] = retry
                else:
                    raise BlockObjectStoreError(
                        f"auxiliary-output object {k!r} is missing, and the engine "
                        f"dropped it: {bytes(reason).decode(errors='replace')}"
                    )
        missing = [k for k in still_missing if k not in results]
        if not missing:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BlockObjectStoreError(
                f"auxiliary-output object {missing[0]!r} is missing after {timeout_s}s"
            )
        _sleep_or_abort(min(sleep_s, remaining), stop_event)
        sleep_s = min(sleep_s * 4.0, 0.05)
    return results


def read_aux_rows(
    store: AuxObjectStore,
    keys: Sequence[str],
    field: str,
    timeout_s: float = 600.0,
) -> np.ndarray:
    """Concatenate `field` of the objects `keys`; wait up to `timeout_s` in
    total for objects still being written, unless the engine dropped them."""
    if not keys:
        return np.empty(0)
    raw = _get_batch(store, keys, time.monotonic() + timeout_s, timeout_s)
    return np.concatenate([_load(key, raw[key])[0][field] for key in keys])


def cp_token_ranges(
    seq_len: int,
    cp_rank: int,
    cp_size: int,
    *,
    zigzag: bool = True,
) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping `[start, end)` token ranges owned by
    `cp_rank` out of `cp_size` Context Parallel ranks.

    With `zigzag=True` (Megatron load-balanced CP), partitions `[0, seq_len)`
    into `2 * cp_size` equal chunks and assigns `(cp_rank, 2*cp_size-1-cp_rank)`.
    With `zigzag=False`, partitions into `cp_size` contiguous chunks."""
    if cp_size < 1 or not (0 <= cp_rank < cp_size):
        raise ValueError(f"Invalid CP rank/size: cp_rank={cp_rank}, cp_size={cp_size}")
    if seq_len <= 0:
        return []
    if cp_size == 1:
        return [(0, seq_len)]
    num_chunks = 2 * cp_size if zigzag else cp_size
    if seq_len % num_chunks != 0:
        raise ValueError(
            f"seq_len ({seq_len}) must be divisible by "
            f"{'2 * cp_size' if zigzag else 'cp_size'} ({num_chunks})"
        )
    chunk = seq_len // num_chunks
    indices = (cp_rank, num_chunks - 1 - cp_rank) if zigzag else (cp_rank,)
    return [(idx * chunk, (idx + 1) * chunk) for idx in indices]


def slice_aux_spans(
    spans: Sequence[tuple[str, int, int]],
    token_ranges: Sequence[tuple[int, int]],
) -> list[tuple[str, int, int]]:
    """Intersect `aux_objects` `(key, start, end)` spans against sorted,
    non-overlapping `[r_start, r_end)` token ranges, pruning every object
    that does not overlap a requested range so only needed RDMA objects are
    fetched."""
    if not spans or not token_ranges:
        return []
    ranges = sorted((int(a), int(b)) for a, b in token_ranges if int(b) > int(a))
    if not ranges:
        return []
    for i in range(1, len(ranges)):
        if ranges[i][0] < ranges[i - 1][1]:
            raise ValueError(
                f"token_ranges must be non-overlapping, got "
                f"{ranges[i - 1]} and {ranges[i]}"
            )
    sliced: list[tuple[str, int, int]] = []
    r_idx = 0
    n_ranges = len(ranges)
    for key, start, end in spans:
        while r_idx < n_ranges and ranges[r_idx][1] <= start:
            r_idx += 1
        j = r_idx
        while j < n_ranges and ranges[j][0] < end:
            lo = max(start, ranges[j][0])
            hi = min(end, ranges[j][1])
            if hi > lo:
                sliced.append((key, lo, hi))
            j += 1
    return sliced


def read_aux_spans(
    store: AuxObjectStore,
    spans: Sequence[tuple[str, int, int]],
    field: str = "routed_experts",
    timeout_s: float = 600.0,
    *,
    token_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read positions `[start, end)` of object `key` for each `(key, start,
    end)`, in order: an `aux_objects` listing as returned, or as spliced onto
    a trajectory. The spans must abut: a gap masks the sample. When
    `token_ranges` is provided (e.g., from `cp_token_ranges`), only objects
    overlapping those ranges are fetched from the store. Return the rows of
    `field`, the token ids they were computed for, and their positions, for
    `verify_aux_rows`. Waits up to `timeout_s` in total for objects that are
    still being written."""
    rows, token_ids, positions, _ = read_aux_spans_batch(
        store,
        [spans],
        field=field,
        timeout_s=timeout_s,
        token_ranges_list=[token_ranges] if token_ranges is not None else None,
    )[0]
    return rows, token_ids, positions


def _tensor_out_to_numpy(
    buf: torch.Tensor | np.ndarray,
) -> tuple[np.ndarray, bool | None]:
    """View a caller-provided CPU `torch.Tensor` (including `bfloat16`) or
    NumPy array as a C-contiguous, writable NumPy destination buffer expected
    by `_read_aux_fields_batch`.

    Also returns a `bfloat16` expectation for 16-bit integer-backed buffers:
    `True` for `torch.bfloat16`, `False` for `torch.int16`, and `None`
    otherwise.
    """
    if isinstance(buf, np.ndarray):
        if not buf.flags.c_contiguous or not buf.flags.writeable:
            raise ValueError(
                "Pre-allocated `out` array must be C-contiguous and writable."
            )
        return buf, None
    import torch

    if buf.device.type != "cpu" or not buf.is_contiguous():
        raise ValueError("Pre-allocated `out` tensor must be contiguous on CPU.")
    if buf.dtype == torch.bfloat16:
        return buf.view(torch.int16).numpy(), True
    return buf.numpy(), (False if buf.dtype == torch.int16 else None)


def _rows_to_tensor(
    rows: np.ndarray,
    metadata: dict[str, str],
    field: str,
    *,
    orig_out: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    import torch

    if len(rows) == 0 and isinstance(orig_out, torch.Tensor):
        return orig_out[:0]
    tensor = torch.from_numpy(np.ascontiguousarray(rows))
    target = getattr(torch, metadata.get(f"{field}_dtype", ""), None)
    if isinstance(target, torch.dtype) and tensor.dtype != target:
        if target.itemsize != tensor.element_size():
            raise AuxObjectCorrupted(
                f"auxiliary-output field {field!r} metadata dtype {target} "
                f"is incompatible with stored dtype {tensor.dtype}"
            )
        return tensor.view(target)
    return tensor


def read_aux_tensors(
    store: AuxObjectStore,
    spans: Sequence[tuple[str, int, int]],
    field: str,
    timeout_s: float = 600.0,
    *,
    out: torch.Tensor | np.ndarray | None = None,
    token_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Read `field` spans as a CPU `torch.Tensor` with its original dtype
    restored from `f"{field}_dtype"` metadata (e.g. `bfloat16` stored as
    `int16` bit patterns), plus bound `token_ids` and `positions`."""
    return read_aux_tensors_batch(
        store,
        [spans],
        field,
        timeout_s=timeout_s,
        out=[out] if out is not None else None,
        token_ranges_list=[token_ranges] if token_ranges is not None else None,
    )[0]


def _validate_abutting_spans(spans: Sequence[tuple[str, int, int]]) -> None:
    for index, (key, start, end) in enumerate(spans):
        if end < start:
            raise ValueError(
                f"auxiliary-output span {key!r} has invalid range [{start}, {end})"
            )
        if index and start != spans[index - 1][2]:
            raise ValueError(
                f"auxiliary-output span {key!r} starts at {start}, not at the "
                f"end of the span before it, {spans[index - 1][2]}"
            )


def _validate_token_object_fields(
    key: str,
    fields: dict[str, np.ndarray],
    metadata: dict[str, str],
    field_names: Sequence[str],
) -> tuple[np.ndarray, int, int]:
    if (
        _metadata_checksum_algo(metadata) is None
        or "start" not in metadata
        or "token_ids" not in fields
    ):
        raise AuxObjectCorrupted(
            f"auxiliary-output object {key!r} has no token ids or checksum"
        )
    tids = fields["token_ids"]
    if tids.ndim != 1:
        raise AuxObjectCorrupted(
            f"auxiliary-output object {key!r} has {tids.ndim}D token_ids; expected 1D"
        )
    for name in field_names:
        if name not in fields:
            raise AuxObjectCorrupted(
                f"auxiliary-output object {key!r} has no field {name!r}"
            )
        arr = fields[name]
        if arr.ndim < 1:
            raise AuxObjectCorrupted(
                f"auxiliary-output object {key!r} has 0D field {name!r}; "
                f"expected at least 1D"
            )
        if len(arr) != len(tids):
            raise AuxObjectCorrupted(
                f"auxiliary-output object {key!r} holds {len(arr)} rows of "
                f"{name!r} for {len(tids)} token ids"
            )
    first = int(metadata["start"])
    return tids, first, first + len(tids)


_MR_ITER_STOP = object()


def _iter_mr_chunks(
    store: AuxObjectStore,
    all_keys: Sequence[str],
    deadline: float,
    timeout_s: float,
) -> Generator[tuple[list[str], dict[str, bytes]], None, None]:
    """Double-buffered background RDMA `batch_get_into` chunk iterator.

    Yields `(chunk_keys, raw_map)` while the backing Read MR slot is held; the
    slot is returned automatically before advancing to the next chunk or on
    error, so callers must finish decoding/copying within each loop body.
    """
    chunk_fn = getattr(store, "read_pipe_chunk_size", None)
    pipe_chunk = chunk_fn(all_keys) if callable(chunk_fn) else _READ_MR_PIPE_CHUNK
    chunks = [
        list(all_keys[i : i + pipe_chunk]) for i in range(0, len(all_keys), pipe_chunk)
    ]
    ready_q: queue.Queue[Any] = queue.Queue()
    stop_event = threading.Event()
    mr_store: Any = store
    rent_fn = mr_store.rent_read_mr_slot
    ret_fn = mr_store.return_read_mr_slot

    def _fetcher() -> None:
        try:
            for chunk_keys in chunks:
                if stop_event.is_set():
                    break
                slot = rent_fn()
                if stop_event.is_set():
                    ret_fn(slot)
                    break
                try:
                    raw_map = _get_batch(
                        store,
                        chunk_keys,
                        deadline,
                        timeout_s,
                        mr_slot=slot,
                        stop_event=stop_event,
                    )
                except _ReaderAborted:
                    ret_fn(slot)
                    break
                except BaseException as exc:
                    ret_fn(slot)
                    ready_q.put(exc)
                    return
                ready_q.put((slot, chunk_keys, raw_map))
        except BaseException as exc:
            ready_q.put(exc)
        finally:
            ready_q.put(_MR_ITER_STOP)

    ft = threading.Thread(target=_fetcher, daemon=True, name="vllm-aux-mr-reader")
    ft.start()
    saw_stop = False
    try:
        while True:
            item = ready_q.get()
            if item is _MR_ITER_STOP:
                saw_stop = True
                break
            if isinstance(item, BaseException):
                raise item
            slot, chunk_keys, raw_map = item
            try:
                yield chunk_keys, raw_map
            except BaseException:
                stop_event.set()
                raise
            finally:
                ret_fn(slot)
    finally:
        stop_event.set()
        while not saw_stop:
            rem = ready_q.get()
            if rem is _MR_ITER_STOP:
                saw_stop = True
            elif not isinstance(rem, BaseException):
                ret_fn(rem[0])
        ft.join()


def _empty_fields_result(
    field_names: Sequence[str],
    out_map: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, str]]:
    return (
        {
            name: (
                out_map[name][:0]
                if out_map is not None and name in out_map
                else np.empty(0)
            )
            for name in field_names
        },
        np.empty(0, np.int32),
        np.empty(0, np.int64),
        {},
    )


def _read_aux_fields_batch(
    store: AuxObjectStore,
    spans_list: Sequence[Sequence[tuple[str, int, int]]],
    field_names: tuple[str, ...],
    timeout_s: float = 600.0,
    *,
    out: Sequence[Mapping[str, np.ndarray] | None] | None = None,
    out_bf16: Sequence[Mapping[str, bool | None] | None] | None = None,
    flat_out: bool = False,
    token_ranges_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
) -> list[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, str]]]:
    """Batch-read one or more `field_names` per sequence in a single object-store
    fetch and decode pass."""
    if not field_names:
        raise ValueError("fields must be non-empty.")
    if token_ranges_list is not None and len(token_ranges_list) != len(spans_list):
        raise ValueError(
            f"token_ranges_list length ({len(token_ranges_list)}) must match "
            f"spans_list length ({len(spans_list)})"
        )
    if out is not None and len(out) != len(spans_list):
        raise ValueError(
            f"out length ({len(out)}) must match spans_list length ({len(spans_list)})"
        )
    if not spans_list:
        return []
    key_targets: dict[str, list[tuple[int, int, int, int]]] = {}
    seq_total_rows: list[int] = []
    all_keys: list[str] = []
    for seq_idx, spans in enumerate(spans_list):
        _validate_abutting_spans(spans)
        seq_ranges = (
            token_ranges_list[seq_idx] if token_ranges_list is not None else None
        )
        eff = slice_aux_spans(spans, seq_ranges) if seq_ranges is not None else spans
        cur = 0
        for key, start, end in eff:
            if end == start:
                continue
            if key not in key_targets:
                all_keys.append(key)
                key_targets[key] = []
            key_targets[key].append((seq_idx, cur, start, end))
            cur += end - start
        seq_total_rows.append(cur)

    seq_rows: list[dict[str, np.ndarray]] = [
        {name: out_i[name] for name in field_names if name in out_i}
        if out_i is not None
        else {}
        for out_i in (out if out is not None else (None,) * len(spans_list))
    ]
    if not all_keys:
        return [_empty_fields_result(field_names, r_map) for r_map in seq_rows]

    # Each sequence publishes an immutable (r_map, t_buf, p_buf, field_dtypes)
    # tuple under alloc_lock once validated/allocated, avoiding unlocked races.
    seq_ready: list[
        tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, str | None]]
        | None
    ] = [None] * len(spans_list)
    seq_meta: list[dict[str, str]] = [{} for _ in spans_list]
    alloc_lock = threading.Lock()
    fetched_tokens_by_key: dict[str, int] = {}

    def _ensure_seq_buffers(
        seq_idx: int,
        key: str,
        fields: dict[str, np.ndarray],
        metadata: dict[str, str],
        tid_dtype: np.dtype[Any],
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        ready = seq_ready[seq_idx]
        if ready is None:
            with alloc_lock:
                ready = seq_ready[seq_idx]
                if ready is None:
                    n_rows = seq_total_rows[seq_idx]
                    r_map = seq_rows[seq_idx]
                    bf16_map = out_bf16[seq_idx] if out_bf16 is not None else None
                    field_dtypes: dict[str, str | None] = {}
                    for name in field_names:
                        val_arr = fields[name]
                        row_dtype = val_arr.dtype
                        row_tail = val_arr.shape[1:]
                        meta_dtype = metadata.get(f"{name}_dtype")
                        field_dtypes[name] = meta_dtype
                        r_buf = r_map.get(name)
                        if r_buf is None:
                            r_map[name] = np.empty((n_rows, *row_tail), dtype=row_dtype)
                        else:
                            label = (
                                f"out[{seq_idx}]"
                                if flat_out
                                else f"out[{seq_idx}][{name!r}]"
                            )
                            if not r_buf.flags.writeable:
                                raise ValueError(f"{label} must be writable.")
                            if (
                                r_buf.ndim != 1 + len(row_tail)
                                or r_buf.shape[0] < n_rows
                                or r_buf.shape[1:] != row_tail
                                or r_buf.dtype != row_dtype
                            ):
                                raise ValueError(
                                    f"{label} has shape {r_buf.shape} and dtype "
                                    f"{r_buf.dtype}, expected "
                                    f"(>= {n_rows}, *{row_tail}) and {row_dtype}"
                                )
                            expect_bf16 = (
                                bf16_map.get(name) if bf16_map is not None else None
                            )
                            if expect_bf16 is True and meta_dtype != "bfloat16":
                                raise ValueError(
                                    f"{label} has dtype bfloat16, expected "
                                    f"{meta_dtype or row_dtype}"
                                )
                            if expect_bf16 is False and meta_dtype == "bfloat16":
                                raise ValueError(
                                    f"{label} has dtype int16, expected bfloat16"
                                )
                    t_buf = np.empty(n_rows, dtype=tid_dtype)
                    p_buf = np.empty(n_rows, dtype=np.int64)
                    ready = seq_ready[seq_idx] = (r_map, t_buf, p_buf, field_dtypes)
                    return r_map, t_buf, p_buf

        r_map, t_buf, p_buf, field_dtypes = ready
        if tid_dtype != t_buf.dtype:
            raise AuxObjectCorrupted(
                f"auxiliary-output object {key!r} has token_ids dtype "
                f"{tid_dtype}, expected {t_buf.dtype}"
            )
        for name in field_names:
            val_arr = fields[name]
            r_buf = r_map[name]
            if (
                val_arr.ndim != r_buf.ndim
                or val_arr.shape[1:] != r_buf.shape[1:]
                or val_arr.dtype != r_buf.dtype
                or metadata.get(f"{name}_dtype") != field_dtypes[name]
            ):
                raise AuxObjectCorrupted(
                    f"auxiliary-output object {key!r} field {name!r} has "
                    f"shape {val_arr.shape}, dtype {val_arr.dtype}, "
                    f"metadata dtype {metadata.get(f'{name}_dtype')!r}; "
                    f"expected trailing shape {r_buf.shape[1:]}, "
                    f"dtype {r_buf.dtype}, metadata dtype {field_dtypes[name]!r}"
                )
        return r_map, t_buf, p_buf

    deadline = time.monotonic() + timeout_s
    use_mr_pipe = (
        bool(getattr(store, "_supports_mr_get", False))
        and len(all_keys) >= _PARALLEL_OBJECT_MIN_COUNT
    )
    chunk_iter = (
        _iter_mr_chunks(store, all_keys, deadline, timeout_s)
        if use_mr_pipe
        else iter(((all_keys, _get_batch(store, all_keys, deadline, timeout_s)),))
    )
    for chunk_keys, raw_map in chunk_iter:

        def _decode_and_scatter(k: str, raw_map: dict[str, bytes] = raw_map) -> None:
            fields, metadata = _load(k, raw_map[k])
            tid_arr, first, last = _validate_token_object_fields(
                k, fields, metadata, field_names
            )
            fetched_tokens_by_key[k] = len(tid_arr)
            for seq_idx, dst_off, start, end in key_targets[k]:
                if not first <= start <= end <= last:
                    raise ValueError(
                        f"positions [{start}, {end}) are not in "
                        f"auxiliary-output object {k!r}, which holds [{first}, {last})"
                    )
                r_map, t_buf, p_buf = _ensure_seq_buffers(
                    seq_idx, k, fields, metadata, tid_arr.dtype
                )
                n = end - start
                for name in field_names:
                    np.copyto(
                        r_map[name][dst_off : dst_off + n],
                        fields[name][start - first : end - first],
                        casting="no",
                    )
                np.copyto(
                    t_buf[dst_off : dst_off + n],
                    tid_arr[start - first : end - first],
                    casting="no",
                )
                p_buf[dst_off : dst_off + n] = np.arange(start, end, dtype=np.int64)
                if dst_off == 0:
                    seq_meta[seq_idx] = metadata

        if use_mr_pipe or (
            len(chunk_keys) >= _PARALLEL_OBJECT_MIN_COUNT
            and sum(len(raw_map[k]) for k in chunk_keys) >= _PARALLEL_READ_MIN_BYTES
        ):
            _pool_map_wait(_get_read_pool(), _decode_and_scatter, chunk_keys)
        else:
            for k in chunk_keys:
                _decode_and_scatter(k)

    _AUX_METRICS.record_cp_read(
        sum(fetched_tokens_by_key.values()), sum(seq_total_rows)
    )
    results: list[
        tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, str]]
    ] = []
    for ready, r_orig, meta, n_rows in zip(
        seq_ready, seq_rows, seq_meta, seq_total_rows, strict=True
    ):
        if ready is None:
            results.append(_empty_fields_result(field_names, r_orig))
        else:
            r_map, t_buf, p_buf, _ = ready
            results.append(
                (
                    {name: r_map[name][:n_rows] for name in field_names},
                    t_buf,
                    p_buf,
                    meta,
                )
            )
    return results


def read_aux_spans_batch(
    store: AuxObjectStore,
    spans_list: Sequence[Sequence[tuple[str, int, int]]],
    *,
    field: str,
    timeout_s: float = 600.0,
    out: Sequence[np.ndarray] | np.ndarray | None = None,
    token_ranges_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]]:
    """Batch-read `field` for one or more sequences using double-buffered RDMA
    `batch_get_into` pipelined with parallel decode, optional CP `token_ranges`
    pruning, and scatter-copy into optional pre-allocated `out` buffers."""
    out_maps = [{field: b} for b in out] if out is not None else None
    raw = _read_aux_fields_batch(
        store,
        spans_list,
        (field,),
        timeout_s=timeout_s,
        out=out_maps,
        flat_out=True,
        token_ranges_list=token_ranges_list,
    )
    return [(rows[field], tids, pos, meta) for rows, tids, pos, meta in raw]


def read_aux_tensors_batch(
    store: AuxObjectStore,
    spans_list: Sequence[Sequence[tuple[str, int, int]]],
    field: str,
    timeout_s: float = 600.0,
    *,
    out: Sequence[torch.Tensor | np.ndarray] | torch.Tensor | np.ndarray | None = None,
    token_ranges_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """Batch-read `field` as CPU `torch.Tensor`s using double-buffered RDMA
    `batch_get_into`, optional CP `token_ranges_list`, and pre-allocated
    CPU `torch.Tensor` (including `bfloat16`) or NumPy `out` buffers."""
    out_maps: list[dict[str, np.ndarray]] | None = None
    bf16_maps: list[dict[str, bool | None]] | None = None
    if out is not None:
        out_maps = []
        bf16_maps = []
        for b in out:
            arr, is_bf16 = _tensor_out_to_numpy(b)
            out_maps.append({field: arr})
            bf16_maps.append({field: is_bf16})
    raw = _read_aux_fields_batch(
        store,
        spans_list,
        (field,),
        timeout_s=timeout_s,
        out=out_maps,
        out_bf16=bf16_maps,
        flat_out=True,
        token_ranges_list=token_ranges_list,
    )
    return [
        (
            _rows_to_tensor(
                rows[field],
                meta,
                field,
                orig_out=out[i] if out is not None else None,
            ),
            tids,
            pos,
        )
        for i, (rows, tids, pos, meta) in enumerate(raw)
    ]


def read_aux_fields(
    store: AuxObjectStore,
    spans: Sequence[tuple[str, int, int]],
    fields: Iterable[str],
    timeout_s: float = 600.0,
    *,
    out: Mapping[str, torch.Tensor | np.ndarray] | None = None,
    token_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    """Read multiple `fields` as CPU `torch.Tensor`s in a single object-store
    fetch and decode pass (e.g. `(TOPK_TOKEN_IDS, TOPK_LOGPROBS)`), restoring
    dtypes from `f"{field}_dtype"` metadata. Duplicate field names are
    deduplicated, and `out` may pre-allocate all or a subset of `fields`."""
    return read_aux_fields_batch(
        store,
        [spans],
        fields,
        timeout_s=timeout_s,
        out=[out] if out is not None else None,
        token_ranges_list=[token_ranges] if token_ranges is not None else None,
    )[0]


def read_aux_fields_batch(
    store: AuxObjectStore,
    spans_list: Sequence[Sequence[tuple[str, int, int]]],
    fields: Iterable[str],
    timeout_s: float = 600.0,
    *,
    out: Sequence[Mapping[str, torch.Tensor | np.ndarray] | None] | None = None,
    token_ranges_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
) -> list[tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]]:
    """Batch-read multiple `fields` as CPU `torch.Tensor`s in a single RDMA
    fetch and decode pass, with optional CP `token_ranges_list` pruning and
    per-field pre-allocated CPU `out` buffers (all or a subset of `fields`)."""
    if isinstance(fields, (str, bytes, bytearray)):
        raise TypeError(
            "fields must be an iterable of field names, not a str; "
            "use read_aux_tensors_batch for a single field."
        )
    field_names = tuple(dict.fromkeys(fields))
    if not field_names:
        raise ValueError("fields must be non-empty.")
    if any(not isinstance(f, str) or not f for f in field_names):
        raise TypeError("Every entry in fields must be a non-empty str.")
    if isinstance(out, Mapping):
        raise TypeError(
            "out must be a sequence of per-sequence mappings, not a mapping; "
            "use read_aux_fields for a single sequence."
        )
    if out is not None and len(out) != len(spans_list):
        raise ValueError(
            f"out length ({len(out)}) must match spans_list length ({len(spans_list)})"
        )
    allowed = set(field_names)
    np_out: list[dict[str, np.ndarray] | None] | None = None
    bf16_out: list[dict[str, bool | None] | None] | None = None
    if out is not None:
        np_out = []
        bf16_out = []
        for idx, m in enumerate(out):
            if m is None:
                np_out.append(None)
                bf16_out.append(None)
                continue
            if not isinstance(m, Mapping):
                raise TypeError(
                    f"out[{idx}] must be a mapping or None, got {type(m).__name__}."
                )
            if unknown := set(m) - allowed:
                raise ValueError(
                    f"out[{idx}] contains unknown field(s): {sorted(unknown)}"
                )
            arr_map: dict[str, np.ndarray] = {}
            bf16_map: dict[str, bool | None] = {}
            for k, v in m.items():
                arr_map[k], bf16_map[k] = _tensor_out_to_numpy(v)
            np_out.append(arr_map)
            bf16_out.append(bf16_map)
    raw = _read_aux_fields_batch(
        store,
        spans_list,
        field_names,
        timeout_s=timeout_s,
        out=np_out,
        out_bf16=bf16_out,
        token_ranges_list=token_ranges_list,
    )
    results: list[tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]] = []
    for i, (rows, tids, pos, meta) in enumerate(raw):
        out_i = out[i] if out is not None else None
        results.append(
            (
                {
                    name: _rows_to_tensor(
                        rows[name],
                        meta,
                        name,
                        orig_out=out_i.get(name) if out_i is not None else None,
                    )
                    for name in field_names
                },
                tids,
                pos,
            )
        )
    return results


_PARALLEL_OBJECT_MIN_COUNT = 4
_PARALLEL_READ_MIN_BYTES = 4 * 1024 * 1024
_MAX_LOAD_WORKERS = max(1, int(os.environ.get("VLLM_AUX_OUTPUT_READ_WORKERS", "8")))
_READ_POOL_LOCK = threading.Lock()
_READ_POOL: ThreadPoolExecutor | None = None


def _get_read_pool() -> ThreadPoolExecutor:
    global _READ_POOL
    pool = _READ_POOL
    if pool is not None:
        return pool
    with _READ_POOL_LOCK:
        if _READ_POOL is None:
            _READ_POOL = ThreadPoolExecutor(
                max_workers=_MAX_LOAD_WORKERS, thread_name_prefix="vllm-aux-load"
            )
            atexit.register(_shutdown_read_pool)
        return _READ_POOL


def _shutdown_read_pool() -> None:
    global _READ_POOL
    with _READ_POOL_LOCK:
        pool, _READ_POOL = _READ_POOL, None
    if pool is not None:
        pool.shutdown(wait=False)


def _as_writable_tensor(
    value: torch.Tensor | np.ndarray, device: torch.device | None = None
) -> torch.Tensor:
    import torch

    if isinstance(value, np.ndarray) and not value.flags.writeable:
        value = np.array(value, copy=True)
    return torch.as_tensor(value, device=device)


def verify_aux_rows(
    token_ids: torch.Tensor | np.ndarray,
    positions: torch.Tensor | np.ndarray,
    row_token_ids: torch.Tensor | np.ndarray,
    row_positions: torch.Tensor | np.ndarray,
    *,
    mask: torch.Tensor | np.ndarray | None = None,
) -> None:
    """Check that the rows placed at `token_ids` and `positions` (a trainer
    rank's inputs, after splicing, packing or context-parallel sharding) were
    computed for these tokens at these positions. `row_token_ids` and
    `row_positions` come from `read_aux_spans` and must go through every step
    that moves the rows, as the rows do. Positions are indices into the token
    sequence the engine was sent. Only the rows where `mask` is true are
    checked, such as the replay mask; all by default. Raises
    `AuxRowsMisaligned`."""
    _torch = sys.modules.get("torch")
    torch_inputs = (
        [
            x
            for x in (token_ids, positions, row_token_ids, row_positions, mask)
            if isinstance(x, _torch.Tensor)
        ]
        if _torch is not None
        else []
    )
    use_torch = bool(torch_inputs)
    if use_torch:
        assert _torch is not None
        dev = next(
            (t.device for t in torch_inputs if t.device.type != "cpu"),
            torch_inputs[0].device,
        )
        expected: Any = _as_writable_tensor(token_ids, device=dev).reshape(-1)
        position: Any = _as_writable_tensor(positions, device=dev).reshape(-1)
        row_token: Any = _as_writable_tensor(row_token_ids, device=dev).reshape(-1)
        row_position: Any = _as_writable_tensor(row_positions, device=dev).reshape(-1)
        selected: Any = (
            _torch.ones_like(expected, dtype=_torch.bool)
            if mask is None
            else _as_writable_tensor(mask, device=dev).reshape(-1).bool()
        )
        lengths = [
            t.numel() for t in (expected, position, row_token, row_position, selected)
        ]
    else:
        expected = np.asarray(token_ids).reshape(-1)
        position = np.asarray(positions).reshape(-1)
        row_token = np.asarray(row_token_ids).reshape(-1)
        row_position = np.asarray(row_positions).reshape(-1)
        selected = (
            np.ones(expected.shape, dtype=bool)
            if mask is None
            else np.asarray(mask).reshape(-1).astype(bool, copy=False)
        )
        lengths = [
            a.size for a in (expected, position, row_token, row_position, selected)
        ]

    if len(set(lengths)) > 1:
        raise ValueError(
            f"{lengths[0]} token ids, {lengths[1]} positions, "
            f"{lengths[2]} rows bound to {lengths[3]} positions "
            f"and a mask of {lengths[4]}"
        )
    bad = selected & ((row_token != expected) | (row_position != position))
    if not bool(bad.any()):
        return
    num_mismatched = int(bad.sum())
    index = int(bad.nonzero()[0, 0]) if use_torch else int(np.flatnonzero(bad)[0])
    at = int(position[index])
    offset = int(row_position[index]) - at
    raise AuxRowsMisaligned(
        f"{num_mismatched} auxiliary-output rows are misaligned; the first, "
        f"row {index} at position {at}, was computed for token "
        f"{int(row_token[index])} at position {at + offset} (offset {offset}), "
        f"not token {int(expected[index])}",
        index,
        at,
        offset,
    )


def _drop_marker(key: str) -> str:
    return f"{key}.dropped"


def _is_private_tail_key(key: str) -> bool:
    """Whether `key` is a request-private `tail-<uuid>` object never indexed in
    the prefix cache (safe to delete as soon as its owner sample is released)."""
    return key.rpartition("/")[2].startswith("tail-")


class AuxSampleReleaser:
    """Release the objects of a cache salt shared by `num_samples` samples one
    sample at a time.

    Tracks per-key reference counts for objects at `start >= num_shared_tokens`;
    releasing a sample removes its unreferenced objects, and the final release
    (`len(released) + 1 >= num_samples`) removes the entire salt prefix.
    Callers are expected to register all sibling samples sharing a salt before
    releasing them (or release the group with `remove_prefix` at completion).
    """

    def __init__(
        self,
        store: AuxObjectStore,
        key_prefix: str,
        cache_salt: str | None,
        num_samples: int,
        num_shared_tokens: int,
    ) -> None:
        if cache_salt is None:
            raise ValueError(
                "AuxSampleReleaser requires an explicit non-None cache_salt "
                "to avoid removing the shared '@none' namespace."
            )
        self._store = store
        self._prefix = aux_salt_prefix(key_prefix, cache_salt)
        self._num_samples = num_samples
        self._num_shared_tokens = num_shared_tokens
        self._lock = threading.Lock()
        self._keys: dict[Any, set[str]] = {}
        self._counts: dict[str, int] = {}
        self._released: set[Any] = set()

    def add(self, sample: Any, objects: Sequence[Sequence[Any]] | None) -> None:
        """Register the `[key, start, end]` entries of a response of `sample`."""
        with self._lock:
            if sample in self._released:
                return
            own = self._keys.setdefault(sample, set())
            for key, start, _ in objects or ():
                if start >= self._num_shared_tokens and key not in own:
                    own.add(key)
                    self._counts[key] = self._counts.get(key, 0) + 1

    def release(self, sample: Any) -> None:
        """Release `sample` and remove the objects no remaining sample lists."""
        with self._lock:
            if sample in self._released:
                return
            if len(self._released) + 1 >= self._num_samples:
                self._store.remove_prefix(self._prefix)
            elif removable := [
                key for key in self._keys.get(sample, ()) if self._counts[key] == 1
            ]:
                self._store.remove(removable)
            self._released.add(sample)
            for key in self._keys.pop(sample, ()):
                self._counts[key] -= 1
                if not self._counts[key]:
                    del self._counts[key]


_RETRY_INTERVAL_S = 0.2
_FULL_WARNING_INTERVAL_S = 10.0
_MAX_QUEUED_BATCHES = 256

AuxObjects = list[tuple[str, dict[str, np.ndarray], dict[str, str]]]
"""`(key, fields, metadata)`; the writer adds the checksum to the metadata."""


@dataclass(slots=True)
class _Batch:
    objects: AuxObjects
    deadline: float
    on_done: Any = None


@dataclass(slots=True)
class _PreparedBatch:
    batch: _Batch
    slot: int | None
    keys: list[str]
    ptrs: list[int] | None = None
    sizes: list[int] | None = None
    values: list[Any] | None = None


_MR_OBJ_HEADER_SLACK = 8192
_MR_COALESCE_MAX_OBJECTS = 32
_MR_WRITE_CHUNK_BYTES = _MR_MIN_SLAB_BYTES


def _batch_nbytes(objects: AuxObjects) -> int:
    return sum(a.nbytes for _, fields, _ in objects for a in fields.values())


def _split_mr_chunks(objects: AuxObjects, max_bytes: int) -> list[AuxObjects]:
    """Split a large write batch into chunks capped at `max_bytes` so Write MR
    slabs stay bounded and Stage 1/2 pipeline across large prefills."""
    if len(objects) <= 1:
        return [objects]
    chunks: list[AuxObjects] = []
    cur: AuxObjects = []
    cur_bytes = 0
    for obj in objects:
        obj_bytes = sum(a.nbytes for a in obj[1].values())
        if cur and cur_bytes + obj_bytes > max_bytes:
            chunks.append(cur)
            cur, cur_bytes = [], 0
        cur.append(obj)
        cur_bytes += obj_bytes
    if cur:
        chunks.append(cur)
    return chunks


class AuxObjectWriter:
    """Write objects in the background, as safetensors with one array per
    field and a checksum (XXH3-64 when `xxhash` is installed, else CRC-32) of
    the arrays in the metadata. A batch not written
    within `timeout_s` of being queued is dropped: the store refused it until
    then (refusals are retried every `_RETRY_INTERVAL_S`), or it was still
    queued behind a put that had not returned. A batch whose put fails
    otherwise is dropped at once. Each of its objects gets a drop marker that
    readers stop at, which names the cause. Once a batch the store refuses
    has waited `_FULL_WARNING_INTERVAL_S`, a warning at most that often says
    how long it has waited.
    Queuing waits while `_MAX_QUEUED_BATCHES` batches are queued or being
    written, at most until the first of them is written or misses its deadline.
    Once a batch has missed its deadline, until a put succeeds, queuing never
    waits: a full queue drops the batch."""

    def __init__(
        self,
        store: AuxObjectStore,
        *,
        timeout_s: float,
        checksum_algo: str | None = None,
        dedup_existing: bool | None = None,
    ) -> None:
        self._store = store
        self._timeout_s = timeout_s
        self._checksum_algo = _resolve_checksum_algo(
            checksum_algo
            if checksum_algo is not None
            else getattr(store, "_checksum_algo", None)
        )
        if dedup_existing is None:
            dedup_existing = os.environ.get(
                "VLLM_AUX_OUTPUT_DEDUP_EXISTING", "1"
            ).lower() in ("1", "true", "yes")
        self._dedup_existing = bool(dedup_existing) and callable(
            getattr(store, "batch_is_exist", None)
        )
        self._cond = threading.Condition()
        # The batches not written yet, in queue order, and those in flight.
        self._pending: deque[_Batch] = deque()
        self._in_flight: deque[_Batch] = deque()
        self._active: _Batch | None = None
        self._flush_waiters: list[threading.Event] = []
        self._stopped = False
        self._closing = False
        self._failing = False
        self._markers: dict[str, bytes] = {}
        self._unwritten_markers: dict[str, bytes] = {}
        self._marked: set[str] = set()
        self._dropped: list[str] = []
        self._full_warned_at = float("-inf")
        # When the store supports pre-registered RDMA MR puts, overlap Stage 1
        # (serialization into triple-buffered MR slots) with Stage 2 (RDMA send).
        self._use_mr_pipeline = bool(getattr(store, "_supports_mr_put", False))
        self._free_mr_slots: queue.Queue[int] | None = None
        self._send_queue: (
            queue.Queue[
                _PreparedBatch | dict[str, bytes] | list[threading.Event] | None
            ]
            | None
        ) = None
        self._sender_thread: threading.Thread | None = None
        if self._use_mr_pipeline:
            self._free_mr_slots = queue.Queue()
            for mr_slot in (0, 1, 2):
                self._free_mr_slots.put(mr_slot)
            self._send_queue = queue.Queue()
            self._sender_thread = threading.Thread(
                target=self._sender_run, daemon=True, name="vllm-aux-mr-sender"
            )
            self._sender_thread.start()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="vllm-aux-object-writer"
        )
        self._thread.start()

    def put(self, objects: Sequence[Any], *, on_done: Any = None) -> None:
        """Queue `(key, fields)` or `(key, fields, metadata)` objects as one
        batch: a caller that puts once per step waits at most once per step."""
        normalized: AuxObjects = [
            (obj[0], obj[1], obj[2] if obj[2] is not None else {})
            if len(obj) == 3
            else (obj[0], obj[1], {})
            for obj in objects
        ]
        chunks = (
            _split_mr_chunks(normalized, _MR_WRITE_CHUNK_BYTES)
            if self._use_mr_pipeline
            else [normalized]
        )
        chunk_done: Any = on_done
        if on_done is not None and len(chunks) > 1:
            remaining = [len(chunks)]
            done_lock = threading.Lock()

            def _once_all_chunks_done() -> None:
                with done_lock:
                    remaining[0] -= 1
                    fire = remaining[0] == 0
                if fire:
                    on_done()

            chunk_done = _once_all_chunks_done

        with self._cond:
            self._expire(time.monotonic())
            while self._num_queued() >= _MAX_QUEUED_BATCHES and not self._failing:
                head = self._active or self._pending[0]
                self._cond.wait(head.deadline - time.monotonic())
                self._expire(time.monotonic())
            if self._num_queued() >= _MAX_QUEUED_BATCHES:
                self._drop(
                    normalized, "the queue is full after a write missed its deadline"
                )
                self._cond.notify_all()
                return
            deadline = time.monotonic() + self._timeout_s
            for chunk in chunks:
                for key, *_ in chunk:
                    self._markers.pop(_drop_marker(key), None)
                self._pending.append(_Batch(chunk, deadline, on_done=chunk_done))
            self._cond.notify_all()

    def flush(self, timeout_s: float | None = None) -> None:
        """Wait until all previously queued writes and drop markers settle."""
        event = threading.Event()
        with self._cond:
            if self._stopped:
                return
            self._flush_waiters.append(event)
            self._cond.notify_all()
        if not event.wait(timeout=timeout_s):
            raise TimeoutError(f"AuxObjectWriter.flush timed out after {timeout_s:g}s")

    def _num_queued(self) -> int:
        return len(self._pending) + len(self._in_flight)

    def _expire(self, now: float) -> None:
        """Drop the queued batches past their deadline; batches in flight
        past their deadline are settled by their send."""
        if any(b.deadline <= now for b in self._in_flight):
            self._failing = True
        while self._pending and self._pending[0].deadline <= now:
            batch = self._pending.popleft()
            self._drop(batch.objects, self._queued_too_long())
            self._failing = True

    def _existing_content_keys(self, keys: Sequence[str]) -> set[str]:
        """Query the backing store for already-present immutable content-addressed
        keys (skipping request-private `tail-*` keys which are always unique)."""
        if not self._dedup_existing:
            return set()
        check_keys = [k for k in keys if not _is_private_tail_key(k)]
        if not check_keys:
            return set()
        try:
            store_any: Any = self._store
            flags = store_any.batch_is_exist(check_keys)
        except Exception:
            return set()
        hits = {k for k, exists in zip(check_keys, flags, strict=True) if exists}
        _AUX_METRICS.record_dedup(len(check_keys), len(hits))
        return hits

    def _try_mr_slab(
        self, batch: _Batch, objects: AuxObjects, keys: list[str], slot: int, algo: str
    ) -> _PreparedBatch | None:
        offsets: list[int] = []
        caps: list[int] = []
        cursor = 0
        for _, fields, _ in objects:
            cap = _align_up(
                sum(a.nbytes for a in fields.values()) + _MR_OBJ_HEADER_SLACK
            )
            offsets.append(cursor)
            caps.append(cap)
            cursor += cap
        store_any: Any = self._store
        slab_pair = store_any.acquire_mr_slab(slot, cursor, is_read=False)
        if slab_pair is None:
            return None
        slab_arr, slab_ptr = slab_pair
        work = [
            (fields, meta, slab_arr[off : off + cap])
            for (_, fields, meta), off, cap in zip(objects, offsets, caps, strict=True)
        ]
        if (
            len(work) >= _PARALLEL_OBJECT_MIN_COUNT
            and _batch_nbytes(objects) >= _PARALLEL_READ_MIN_BYTES
        ):
            sizes_opt = _pool_map_wait(
                _get_read_pool(),
                lambda item: _serialize_object_to_slice(
                    item[0], item[1], item[2], checksum_algo=algo
                ),
                work,
            )
        else:
            sizes_opt = [
                _serialize_object_to_slice(fields, meta, dst, checksum_algo=algo)
                for fields, meta, dst in work
            ]
        if not all(sz is not None for sz in sizes_opt):
            return None
        return _PreparedBatch(
            batch,
            slot,
            keys,
            ptrs=[slab_ptr + off for off in offsets],
            sizes=[int(sz) for sz in sizes_opt if sz is not None],
        )

    def _prepare_batch(self, batch: _Batch, slot: int | None) -> _PreparedBatch:
        algo = self._checksum_algo
        objects = batch.objects
        if existing := self._existing_content_keys([k for k, _, _ in objects]):
            objects = [obj for obj in objects if obj[0] not in existing]
        if not objects:
            return _PreparedBatch(batch, None, [], ptrs=[], sizes=[])
        keys = [key for key, _, _ in objects]
        if slot is not None and (
            (slab := self._try_mr_slab(batch, objects, keys, slot, algo)) is not None
        ):
            return slab
        if (
            len(objects) >= _PARALLEL_OBJECT_MIN_COUNT
            and _batch_nbytes(objects) >= _PARALLEL_READ_MIN_BYTES
        ):
            values = _pool_map_wait(
                _get_read_pool(),
                lambda obj: _serialize_object(obj[1], obj[2], checksum_algo=algo),
                objects,
            )
        else:
            values = [
                _serialize_object(fields, meta, checksum_algo=algo)
                for _, fields, meta in objects
            ]
        return _PreparedBatch(batch, None, keys, values=values)

    def _finish_send(self, prepared: _PreparedBatch) -> None:
        batch = prepared.batch
        self._clear_markers(batch.objects)
        error: str | None = None
        written_bytes = 0
        try:
            if keys := prepared.keys:
                if prepared.ptrs is not None and prepared.sizes is not None:
                    store_any: Any = self._store
                    send_fn = partial(
                        store_any.put_batch_from_mr, keys, prepared.ptrs, prepared.sizes
                    )
                    nbytes = sum(prepared.sizes)
                else:
                    assert prepared.values is not None
                    send_fn = partial(self._store.put_batch, keys, prepared.values)
                    nbytes = sum(len(v) for v in prepared.values)
                error = self._send_with_retry(keys, batch.deadline, send_fn)
                if error is None:
                    written_bytes = nbytes
        except Exception as e:
            error = f"the object store failed the write: {e!r}"
        finally:
            if written_bytes:
                _AUX_METRICS.record_write(written_bytes)
            if prepared.slot is not None and self._free_mr_slots is not None:
                self._free_mr_slots.put(prepared.slot)
        self._settle_batch(batch, error)

    def _sender_run(self) -> None:
        assert self._send_queue is not None
        while True:
            item = self._send_queue.get()
            if item is None:
                if self._unwritten_markers:
                    markers, self._unwritten_markers = self._unwritten_markers, {}
                    self._write_markers(markers)
                return
            if isinstance(item, dict):
                self._write_markers(item)
            elif isinstance(item, list):
                for ev in item:
                    ev.set()
            else:
                self._finish_send(item)

    def _coalesce_pending_locked(self, batch: _Batch) -> _Batch:
        if not self._use_mr_pipeline:
            return batch
        merged_objs = list(batch.objects)
        merged_bytes = _batch_nbytes(merged_objs)
        merged_keys = {k for k, _, _ in merged_objs}
        callbacks = [batch.on_done] if batch.on_done is not None else []
        min_deadline = batch.deadline
        while (
            self._pending
            and len(merged_objs) + len(self._pending[0].objects)
            <= _MR_COALESCE_MAX_OBJECTS
        ):
            nxt = self._pending[0]
            nxt_bytes = _batch_nbytes(nxt.objects)
            if merged_bytes + nxt_bytes > _MR_WRITE_CHUNK_BYTES or any(
                k in merged_keys for k, _, _ in nxt.objects
            ):
                break
            self._pending.popleft()
            merged_objs.extend(nxt.objects)
            merged_bytes += nxt_bytes
            merged_keys.update(k for k, _, _ in nxt.objects)
            min_deadline = min(min_deadline, nxt.deadline)
            if nxt.on_done is not None:
                callbacks.append(nxt.on_done)
        if len(merged_objs) == len(batch.objects):
            return batch

        def _run_all(cbs: list[Any] = callbacks) -> None:
            for cb in cbs:
                cb()

        return _Batch(
            merged_objs, min_deadline, on_done=_run_all if callbacks else None
        )

    def _run(self) -> None:
        try:
            while True:
                batch: _Batch | None = None
                markers: dict[str, bytes] = {}
                waiters: list[threading.Event] = []
                closing = False
                with self._cond:
                    self._expire(time.monotonic())
                    while (
                        not self._pending
                        and not self._markers
                        and not self._flush_waiters
                        and not self._closing
                    ):
                        self._cond.wait()
                        self._expire(time.monotonic())
                    if self._pending:
                        batch = self._coalesce_pending_locked(self._pending.popleft())
                        self._in_flight.append(batch)
                        self._active = self._in_flight[0]
                        for key, *_ in batch.objects:
                            self._markers.pop(_drop_marker(key), None)
                    else:
                        markers, self._markers = self._markers, {}
                        waiters, self._flush_waiters = self._flush_waiters, []
                        closing = self._closing
                if batch is None:
                    if self._send_queue is not None:
                        if markers:
                            self._send_queue.put(markers)
                        if waiters:
                            self._send_queue.put(waiters)
                    else:
                        if closing:
                            markers = self._unwritten_markers | markers
                            self._unwritten_markers = {}
                        if markers:
                            self._write_markers(markers)
                        for ev in waiters:
                            ev.set()
                    if closing:
                        break
                    continue
                slot = (
                    self._free_mr_slots.get()
                    if self._free_mr_slots is not None
                    else None
                )
                try:
                    prepared = self._prepare_batch(batch, slot)
                except Exception as e:
                    if slot is not None and self._free_mr_slots is not None:
                        self._free_mr_slots.put(slot)
                    if batch.on_done is not None:
                        batch.on_done()
                    self._settle_batch(
                        batch,
                        f"the object store failed the write: {e!r}",
                        from_prepare=True,
                    )
                    continue
                if (
                    slot is not None
                    and prepared.slot is None
                    and self._free_mr_slots is not None
                ):
                    self._free_mr_slots.put(slot)
                if batch.on_done is not None:
                    batch.on_done()
                if self._send_queue is not None:
                    self._send_queue.put(prepared)
                else:
                    self._finish_send(prepared)
        finally:
            try:
                if self._send_queue is not None and self._sender_thread is not None:
                    self._send_queue.put(None)
                    self._sender_thread.join()
                self._store.close()
            finally:
                with self._cond:
                    self._stopped = True
                    remaining, self._flush_waiters = self._flush_waiters, []
                for ev in remaining:
                    ev.set()

    def _settle_batch(
        self, batch: _Batch, error: str | None, *, from_prepare: bool = False
    ) -> None:
        late = time.monotonic() >= batch.deadline
        with self._cond:
            with contextlib.suppress(ValueError):
                self._in_flight.remove(batch)
            self._active = self._in_flight[0] if self._in_flight else None
            if error is None:
                self._failing = False
                for key, *_ in batch.objects:
                    self._markers.pop(_drop_marker(key), None)
            else:
                active_keys = {
                    k for b in (*self._in_flight, *self._pending) for k, *_ in b.objects
                }
                self._drop(batch.objects, error, skip_markers=active_keys)
                self._failing |= late
            self._expire(time.monotonic())
            self._cond.notify_all()
            markers, self._markers = self._markers, {}
        if from_prepare and self._send_queue is not None:
            if markers:
                self._send_queue.put(markers)
            return
        if error is None:
            self._clear_markers(batch.objects)
            markers = self._unwritten_markers | markers
            self._unwritten_markers = {}
        if markers:
            self._write_markers(markers)

    def _drop(
        self,
        objects: AuxObjects,
        reason: object,
        *,
        skip_markers: set[str] | None = None,
    ) -> None:
        logger.error(
            "%d auxiliary-output objects from %r are not written: %s",
            len(objects),
            objects[0][0],
            reason,
        )
        text = str(reason).encode(errors="backslashreplace") or b"?"
        for key, *_ in objects:
            if skip_markers is None or key not in skip_markers:
                self._markers.setdefault(_drop_marker(key), text)
            self._dropped.append(key)
        _AUX_METRICS.record_dropped(len(objects))

    def take_dropped(self) -> list[str]:
        """The keys of the objects dropped since the last call."""
        with self._cond:
            dropped, self._dropped = self._dropped, []
        return dropped

    def _clear_markers(self, objects: AuxObjects) -> None:
        to_remove: list[str] = []
        for key, *_ in objects:
            marker = _drop_marker(key)
            self._unwritten_markers.pop(marker, None)
            if marker in self._marked:
                to_remove.append(marker)
        if to_remove:
            try:
                self._store.remove(to_remove)
            except Exception as e:
                logger.warning("Drop markers %r could not be removed: %s", to_remove, e)
            else:
                self._marked.difference_update(to_remove)

    def _write_markers(self, markers: dict[str, bytes]) -> None:
        self._marked.update(markers)
        try:
            self._store.put_batch(list(markers), list(markers.values()))
        except Exception as e:
            logger.error("Drop markers %s are not written yet: %s", list(markers), e)
            self._unwritten_markers.update(markers)

    def _queued_too_long(self) -> str:
        return f"still queued behind another write {self._timeout_s:g} s after queuing"

    def _send_with_retry(
        self, keys: list[str], deadline: float, send_fn: Any
    ) -> str | None:
        refusal: BlockObjectStoreError | None = None
        while (wait := deadline - time.monotonic()) > 0:
            try:
                send_fn()
                return None
            except BlockObjectStoreError as e:
                refusal = e
                self._warn_full(keys, deadline)
                time.sleep(min(_RETRY_INTERVAL_S, wait))
        if refusal is None:
            return self._queued_too_long()
        return (
            f"the object store was full until {self._timeout_s:g} s after "
            f"queuing ({refusal}); raise VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS to "
            "wait longer, as writes wait 0.8 times it"
        )

    def _warn_full(self, keys: list[str], deadline: float) -> None:
        now = time.monotonic()
        waited = now - deadline + self._timeout_s
        if min(waited, now - self._full_warned_at) < _FULL_WARNING_INTERVAL_S:
            return
        self._full_warned_at = now
        logger.warning(
            "The auxiliary-output object store is full: %d objects from %r have "
            "waited %.1f s of %g s to be written.",
            len(keys),
            keys[0],
            waited,
            self._timeout_s,
        )

    def close(self) -> None:
        """Write what is queued, waiting until the last deadline at most; the
        writer thread closes the store once it is done."""
        with self._cond:
            last = (
                self._pending[-1]
                if self._pending
                else (self._in_flight[-1] if self._in_flight else None)
            )
            deadline = last.deadline if last else time.monotonic() + self._timeout_s
            self._closing = True
            self._cond.notify_all()
        self._thread.join(max(deadline - time.monotonic(), 0.0))
