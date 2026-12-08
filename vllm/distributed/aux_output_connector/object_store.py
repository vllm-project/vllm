# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared object stores that deliver auxiliary outputs to other processes."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote

import numpy as np
import regex as re
from safetensors.numpy import load, save

from vllm.distributed.aux_output_connector.store import BlockObjectStoreError
from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname

logger = init_logger(__name__)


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
    return resolve_obj_by_qualname(name).create(**extra_config)


_NO_AVAILABLE_HANDLE = -200


class MooncakeAuxObjectStore:
    """`AuxObjectStore` on a standalone Mooncake store."""

    def __init__(self, store: Any, replicate_config: Any) -> None:
        self._store = store
        self._replicate_config = replicate_config

    @classmethod
    def create(
        cls, config_path: str | None = None, hard_pin: bool = False
    ) -> MooncakeAuxObjectStore:
        """Connect with the Mooncake configuration file `config_path`, or the
        one at `MOONCAKE_CONFIG_PATH` if it is `None`, with a master and pool
        separate from any Mooncake KV store. Objects are written hard-pinned if
        `hard_pin`, for a memory-only store; by default they are not pinned, for
        a store that offloads to SSD on eviction."""
        from mooncake.store import MooncakeDistributedStore, ReplicateConfig

        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
            rdma_utils,
        )
        from vllm.distributed.mooncake_store import (
            MooncakeStoreConfig,
            setup_mooncake_store,
        )
        from vllm.utils.network_utils import get_ip

        config = (
            MooncakeStoreConfig.load_from_config()
            if config_path is None
            else MooncakeStoreConfig.from_file(config_path)
        )
        if config.mode != "standalone-store":
            raise ValueError(
                "Auxiliary-output objects must outlive the clients that write "
                "and read them: set mode to 'standalone-store' in the Mooncake "
                "configuration."
            )
        store = MooncakeDistributedStore()
        setup_mooncake_store(
            store, config, rdma_utils.get_requester_local_hostname(get_ip())
        )
        replicate_config = ReplicateConfig()
        replicate_config.with_hard_pin = hard_pin
        return cls(store, replicate_config)

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None:
        """Write every object; raise `BlockObjectStoreError` if Mooncake has no
        room for them (`NO_AVAILABLE_HANDLE`), `RuntimeError` on other errors."""
        code = self._store.put_batch(list(keys), list(values), self._replicate_config)
        if code:
            error = (
                BlockObjectStoreError if code == _NO_AVAILABLE_HANDLE else RuntimeError
            )
            raise error(
                f"Mooncake failed to write {len(keys)} auxiliary-output "
                f"objects from {keys[0]!r}: {code}"
            )

    def get(self, key: str) -> bytes | None:
        """Return the object, or `None` if it does not exist."""
        return self._store.get(key) or None

    def remove_prefix(self, prefix: str) -> None:
        if (code := self._store.remove_by_regex(f"^{_escape(prefix)}", True)) < 0:
            raise RuntimeError(
                f"Mooncake failed to remove the objects under {prefix!r}: {code}"
            )

    def remove(self, keys: Sequence[str]) -> None:
        for key in keys:
            self._store.remove(key, True)

    def close(self) -> None:
        self._store.close()


_REGEX_SYNTAX = re.compile(r"[\\^$.*+?()[\]{}|]")


def _escape(text: str) -> str:
    return _REGEX_SYNTAX.sub(r"\\\g<0>", text)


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


def read_aux_rows(
    store: AuxObjectStore,
    keys: Sequence[str],
    field: str,
    timeout_s: float = 600.0,
) -> np.ndarray:
    """Concatenate `field` of the objects `keys`; wait up to `timeout_s` in
    total for objects still being written, unless the engine dropped them."""
    deadline = time.monotonic() + timeout_s
    parts = []
    for key in keys:
        while (data := store.get(key)) is None:
            if (reason := store.get(_drop_marker(key))) is not None:
                if (data := store.get(key)) is not None:
                    break
                raise BlockObjectStoreError(
                    f"auxiliary-output object {key!r} is missing, and the engine "
                    f"dropped it: {reason.decode()}"
                )
            if time.monotonic() >= deadline:
                raise BlockObjectStoreError(
                    f"auxiliary-output object {key!r} is missing after {timeout_s}s"
                )
            time.sleep(0.05)
        parts.append(load(data)[field])
    return np.concatenate(parts) if parts else np.empty(0)


def _drop_marker(key: str) -> str:
    return f"{key}.dropped"


class AuxSampleReleaser:
    """Release the objects of a cache salt shared by `num_samples` samples one
    sample at a time. The samples share the salt's KV, so the objects of the
    positions below `num_shared_tokens`, the longest token prefix requests of
    different samples can have in common, stay until the last sample is
    released: a sample still running can list them at any time, also in a
    retry after a partial listing.

    `add` registers the `aux_objects` of a sample's response as it arrives,
    every response of a multi-turn sample, and ignores a released sample;
    `release` releases the sample, also one that was never added (dropped
    before it returned), and removes its other objects that no unreleased
    sample has registered. The last of `num_samples` distinct releases removes
    the salt's prefix, the objects no response listed included; calling it
    again after the store raised retries the removal. Send no request with the
    salt after its first release other than the turns of its unreleased
    samples, a retry keeping its sample.
    """

    def __init__(
        self,
        store: AuxObjectStore,
        key_prefix: str,
        cache_salt: str | None,
        num_samples: int,
        num_shared_tokens: int,
    ) -> None:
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
        """Release `sample` and remove its objects no other sample registered."""
        with self._lock:
            self._released.add(sample)
            keys = self._keys.get(sample, ())
            if len(self._released) >= self._num_samples:
                self._store.remove_prefix(self._prefix)
            elif unlisted := [key for key in keys if self._counts[key] == 1]:
                self._store.remove(unlisted)
            for key in self._keys.pop(sample, ()):
                self._counts[key] -= 1
                if not self._counts[key]:
                    del self._counts[key]


_RETRY_INTERVAL_S = 0.2
_FULL_WARNING_INTERVAL_S = 10.0
_MAX_QUEUED_BATCHES = 256

AuxObjects = list[tuple[str, dict[str, np.ndarray]]]


@dataclass(slots=True)
class _Batch:
    objects: AuxObjects
    deadline: float


class AuxObjectWriter:
    """Write objects in the background, as safetensors with one array per
    field. A batch not written within `timeout_s` of being queued is dropped:
    the store refused it until then (refusals are retried every
    `_RETRY_INTERVAL_S`), or it was still queued behind a put that had not
    returned. A batch whose put fails otherwise is dropped at once. Each of
    its objects gets a drop marker that readers stop at, which names the cause.
    Once a batch the store refuses has waited `_FULL_WARNING_INTERVAL_S`, a
    warning at most that often says how long it has waited.
    Queuing waits while `_MAX_QUEUED_BATCHES` batches are queued or being
    written, at most until the first of them is written or misses its deadline.
    Once a batch has missed its deadline, until a put succeeds, queuing never
    waits: a full queue drops the batch."""

    def __init__(self, store: AuxObjectStore, *, timeout_s: float) -> None:
        self._store = store
        self._timeout_s = timeout_s
        self._cond = threading.Condition()
        # The batches not written yet, in queue order, and the one being written.
        self._pending: deque[_Batch] = deque()
        self._active: _Batch | None = None
        self._closing = False
        self._failing = False
        self._markers: dict[str, bytes] = {}
        self._unwritten_markers: dict[str, bytes] = {}
        self._marked: set[str] = set()
        self._dropped: list[str] = []
        self._full_warned_at = float("-inf")
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="vllm-aux-object-writer"
        )
        self._thread.start()

    def put(self, objects: AuxObjects) -> None:
        """Queue `(key, fields)` objects as one batch: a caller that puts once
        per step waits at most once per step."""
        with self._cond:
            self._expire(time.monotonic())
            while self._num_queued() >= _MAX_QUEUED_BATCHES and not self._failing:
                head = self._active or self._pending[0]
                self._cond.wait(head.deadline - time.monotonic())
                self._expire(time.monotonic())
            if self._num_queued() >= _MAX_QUEUED_BATCHES:
                self._drop(
                    objects, "the queue is full after a write missed its deadline"
                )
                self._cond.notify_all()
                return
            for key, _ in objects:
                self._markers.pop(_drop_marker(key), None)
            self._pending.append(_Batch(objects, time.monotonic() + self._timeout_s))
            self._cond.notify_all()

    def _num_queued(self) -> int:
        return len(self._pending) + (self._active is not None)

    def _expire(self, now: float) -> None:
        """Drop the queued batches past their deadline; the batch being written
        past its deadline is settled by its put."""
        if self._active is not None and self._active.deadline <= now:
            self._failing = True
        while self._pending and self._pending[0].deadline <= now:
            batch = self._pending.popleft()
            self._drop(batch.objects, self._queued_too_long())
            self._failing = True

    def _run(self) -> None:
        try:
            while True:
                batch: _Batch | None = None
                markers: dict[str, bytes] = {}
                closing = False
                with self._cond:
                    self._expire(time.monotonic())
                    while not self._pending and not self._markers and not self._closing:
                        self._cond.wait()
                        self._expire(time.monotonic())
                    if self._pending:
                        batch = self._active = self._pending.popleft()
                        for key, _ in batch.objects:
                            self._markers.pop(_drop_marker(key), None)
                    else:
                        markers, self._markers = self._markers, {}
                        closing = self._closing
                if batch is None:
                    if closing:
                        markers = self._unwritten_markers | markers
                        self._unwritten_markers = {}
                    if markers:
                        self._write_markers(markers)
                    if closing:
                        break
                    continue
                self._clear_markers(batch.objects)
                error: str | None = None
                try:
                    error = self._write(batch.deadline, batch.objects)
                except Exception as e:
                    error = f"the object store failed the write: {e!r}"
                late = time.monotonic() >= batch.deadline
                with self._cond:
                    self._active = None
                    if error is None:
                        self._failing = False
                        for key, _ in batch.objects:
                            self._markers.pop(_drop_marker(key), None)
                    else:
                        self._drop(batch.objects, error)
                        self._failing |= late
                    self._expire(time.monotonic())
                    self._cond.notify_all()
                    markers, self._markers = self._markers, {}
                if error is None:
                    self._clear_markers(batch.objects)
                    markers = self._unwritten_markers | markers
                    self._unwritten_markers = {}
                if markers:
                    self._write_markers(markers)
        finally:
            self._store.close()

    def _drop(self, objects: AuxObjects, reason: object) -> None:
        logger.error(
            "%d auxiliary-output objects from %r are not written: %s",
            len(objects),
            objects[0][0],
            reason,
        )
        text = str(reason).encode(errors="backslashreplace") or b"?"
        for key, _ in objects:
            self._markers.setdefault(_drop_marker(key), text)
            self._dropped.append(key)

    def take_dropped(self) -> list[str]:
        """The keys of the objects dropped since the last call."""
        with self._cond:
            dropped, self._dropped = self._dropped, []
        return dropped

    def _clear_markers(self, objects: AuxObjects) -> None:
        for key, _ in objects:
            marker = _drop_marker(key)
            self._unwritten_markers.pop(marker, None)
            if marker in self._marked:
                try:
                    self._store.remove_prefix(marker)
                except Exception as e:
                    logger.warning("Drop marker %r could not be removed: %s", marker, e)
                else:
                    self._marked.discard(marker)

    def _write_markers(self, markers: dict[str, bytes]) -> None:
        self._marked.update(markers)
        try:
            self._store.put_batch(list(markers), list(markers.values()))
        except Exception as e:
            logger.error("Drop markers %s are not written yet: %s", list(markers), e)
            self._unwritten_markers.update(markers)

    def _queued_too_long(self) -> str:
        return f"still queued behind another write {self._timeout_s:g} s after queuing"

    def _write(self, deadline: float, objects: AuxObjects) -> str | None:
        keys = [key for key, _ in objects]
        values = [save(fields) for _, fields in objects]
        refusal: BlockObjectStoreError | None = None
        while (wait := deadline - time.monotonic()) > 0:
            try:
                self._store.put_batch(keys, values)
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
            last = self._pending[-1] if self._pending else self._active
            deadline = last.deadline if last else time.monotonic() + self._timeout_s
            self._closing = True
            self._cond.notify_all()
        self._thread.join(max(deadline - time.monotonic(), 0.0))
