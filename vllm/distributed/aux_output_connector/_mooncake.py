# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake standalone-store backend with pre-registered RDMA MR slabs."""

from __future__ import annotations

import contextlib
import mmap
import queue
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import regex as re

from vllm.distributed.aux_output_connector.store import BlockObjectStoreError
from vllm.logger import init_logger

logger = init_logger(__name__)

_NO_AVAILABLE_HANDLE = -200
_MC_KEY_NOT_FOUND = -704
_MC_REPLICA_NOT_READY = -703
_MC_BUFFER_TOO_SMALL = -600
_MR_MIN_SLAB_BYTES = 64 * 1024 * 1024
_MR_ALIGN = 4096
_READ_MR_SLOTS = (0, 1)
_READ_MR_PIPE_CHUNK = 64
_READ_MR_TARGET_SLAB_BYTES = 96 * 1024 * 1024
_READ_MR_MAX_SLAB_BYTES = 512 * 1024 * 1024
_REPLICA_DESC_BATCH = 256

_REGEX_SYNTAX = re.compile(r"[\\^$.*+?()[\]{}|]")
_ON_MR_BYTES_DELTA: Callable[[int], None] | None = None


def _align_up(nbytes: int, align: int = _MR_ALIGN) -> int:
    return (nbytes + align - 1) & ~(align - 1)


def _replica_size(rep: Any) -> int:
    """Return byte size of a COMPLETE Mooncake ReplicaDescriptor, or 0."""
    status = getattr(rep, "status", None)
    if status is not None and getattr(status, "name", status) != "COMPLETE":
        return 0
    if callable(is_mem := getattr(rep, "is_memory_replica", None)) and is_mem():
        return int(rep.get_memory_descriptor().buffer_descriptor.size)
    if callable(is_disk := getattr(rep, "is_disk_replica", None)) and is_disk():
        return int(rep.get_disk_descriptor().object_size)
    if callable(is_local := getattr(rep, "is_local_disk_replica", None)) and is_local():
        get_local = getattr(rep, "get_local_disk_descriptor", None)
        if callable(get_local):
            return int(get_local().object_size)
    return 0


def _escape(text: str) -> str:
    return _REGEX_SYNTAX.sub(r"\\\g<0>", text)


def _set_mr_bytes_hook(fn: Callable[[int], None] | None) -> None:
    global _ON_MR_BYTES_DELTA
    _ON_MR_BYTES_DELTA = fn


class _MRSlab:
    """Page-aligned, pre-faulted host memory region registered as an RDMA MR."""

    def __init__(self, nbytes: int) -> None:
        aligned = _align_up(max(nbytes, _MR_MIN_SLAB_BYTES))
        self._mm: mmap.mmap | None = mmap.mmap(
            -1,
            aligned,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        )
        arr = np.frombuffer(self._mm, dtype=np.uint8)
        # Pre-fault every 4 KiB page on the local NUMA node before MR registration.
        arr[::4096] = 0
        self.arr: np.ndarray | None = arr
        self.ptr: int = int(arr.ctypes.data)
        self.nbytes: int = aligned

    def close(self, unregister_fn: Any = None) -> None:
        if self._mm is None:
            return
        if unregister_fn is not None and self.ptr:
            try:
                unregister_fn(self.ptr)
            except Exception as e:
                logger.warning("Failed to unregister Mooncake MR buffer: %s", e)
        self.arr = None
        self.ptr = 0
        with contextlib.suppress(BufferError):
            self._mm.close()
        self._mm = None


class MooncakeAuxObjectStore:
    """`AuxObjectStore` on a standalone Mooncake store."""

    def __init__(
        self,
        store: Any,
        replicate_config: Any,
        *,
        checksum_algo: str | None = None,
    ) -> None:
        self._store = store
        self._replicate_config = replicate_config
        self._checksum_algo = checksum_algo
        # Native MooncakeDistributedStore consumes Python Buffer views in C++
        # and exposes pre-registered MR RDMA (`register_buffer`/`batch_put_from`).
        self._accepts_buffer_view = type(store).__module__.startswith("mooncake")
        has_register = self._accepts_buffer_view and callable(
            getattr(store, "register_buffer", None)
        )
        self._supports_mr_put = has_register and callable(
            getattr(store, "batch_put_from", None)
        )
        self._supports_mr_get = has_register and callable(
            getattr(store, "batch_get_into", None)
        )
        self._write_mr_slabs: dict[int, _MRSlab] = {}
        self._read_mr_slabs: dict[int, _MRSlab] = {}
        self._tracked_mr_bytes: int = 0
        self._mr_lock = threading.Lock()
        self._read_mr_slots: queue.Queue[int] = queue.Queue()
        for slot in _READ_MR_SLOTS:
            self._read_mr_slots.put(slot)

    @classmethod
    def create(
        cls,
        config_path: str | None = None,
        hard_pin: bool = False,
        local_hostname: str | None = None,
        checksum_algo: str | None = None,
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
        host = local_hostname or get_ip()
        setup_mooncake_store(
            store, config, rdma_utils.get_requester_local_hostname(host)
        )
        replicate_config = ReplicateConfig()
        replicate_config.with_hard_pin = hard_pin
        return cls(store, replicate_config, checksum_algo=checksum_algo)

    def _raise_put_error(
        self, op: str, keys: Sequence[str], codes: Sequence[int]
    ) -> None:
        bad = [c for c in codes if c]
        if not bad:
            return
        # Only raise retryable capacity error if every failed code is -200.
        error = (
            BlockObjectStoreError
            if all(c == _NO_AVAILABLE_HANDLE for c in bad)
            else RuntimeError
        )
        raise error(
            f"Mooncake failed to {op} {len(keys)} auxiliary-output "
            f"objects from {keys[0]!r}: {bad[0]}"
        )

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None:
        """Write every object; raise `BlockObjectStoreError` if Mooncake has no
        room for them (`NO_AVAILABLE_HANDLE`), `RuntimeError` on other errors."""
        code = self._store.put_batch(list(keys), list(values), self._replicate_config)
        self._raise_put_error("write", keys, (code,))

    def _update_tracked_mr_bytes_locked(self) -> None:
        total_bytes = sum(
            s.nbytes
            for s in (*self._write_mr_slabs.values(), *self._read_mr_slabs.values())
            if s.ptr and s.nbytes
        )
        if total_bytes != self._tracked_mr_bytes:
            if _ON_MR_BYTES_DELTA is not None:
                _ON_MR_BYTES_DELTA(total_bytes - self._tracked_mr_bytes)
            self._tracked_mr_bytes = total_bytes

    def _acquire_slab_locked(
        self, slabs: dict[int, _MRSlab], slot: int, min_bytes: int, *, is_read: bool
    ) -> _MRSlab | None:
        slab = slabs.get(slot)
        if slab is not None and slab.nbytes >= min_bytes and slab.arr is not None:
            return slab
        new_size = max(min_bytes, slab.nbytes * 2 if slab is not None else 0)
        if slab is not None:
            slab.close(getattr(self._store, "unregister_buffer", None))
            del slabs[slot]
            self._update_tracked_mr_bytes_locked()
        new_slab: _MRSlab | None = None
        try:
            new_slab = _MRSlab(new_size)
            if (rc := self._store.register_buffer(new_slab.ptr, new_slab.nbytes)) != 0:
                raise RuntimeError(
                    f"register_buffer({new_slab.nbytes} B) returned {rc}"
                )
        except Exception as e:
            if new_slab is not None:
                new_slab.close()
            logger.warning("Mooncake MR slab registration failed (%s).", e)
            if is_read:
                self._supports_mr_get = False
            else:
                self._supports_mr_put = False
            return None
        slabs[slot] = new_slab
        self._update_tracked_mr_bytes_locked()
        return new_slab

    def acquire_mr_slab(
        self, slot: int, min_bytes: int, *, is_read: bool = False
    ) -> tuple[np.ndarray, int] | None:
        """Return a registered `(uint8_view, base_ptr)` RDMA MR slab for `slot`,
        or `None` if MR registration is unavailable."""
        enabled = self._supports_mr_get if is_read else self._supports_mr_put
        if not enabled:
            return None
        with self._mr_lock:
            slabs = self._read_mr_slabs if is_read else self._write_mr_slabs
            slab = self._acquire_slab_locked(slabs, slot, min_bytes, is_read=is_read)
            return (
                (slab.arr, slab.ptr)
                if slab is not None and slab.arr is not None
                else None
            )

    def _query_key_sizes(self, keys: Sequence[str]) -> list[int] | None:
        """Query exact object sizes in bytes (0 if missing/incomplete), or None
        if the underlying client exposes neither replica descriptors nor get_size."""
        batch_desc = getattr(self._store, "batch_get_replica_desc", None)
        if callable(batch_desc):
            sizes: list[int] = []
            for start in range(0, len(keys), _REPLICA_DESC_BATCH):
                batch = list(keys[start : start + _REPLICA_DESC_BATCH])
                descs = batch_desc(batch)
                if not isinstance(descs, dict):
                    return None
                for k in batch:
                    reps = descs.get(k) or ()
                    sizes.append(max((_replica_size(r) for r in reps), default=0))
            return sizes
        get_size = getattr(self._store, "get_size", None)
        if callable(get_size):
            sizes = []
            for k in keys:
                try:
                    sz = int(get_size(k))
                except Exception:
                    sz = 0
                sizes.append(sz if sz > 0 else 0)
            return sizes
        return None

    def plan_read_chunks(
        self, keys: Sequence[str]
    ) -> list[tuple[list[str], list[int] | None]]:
        """Pack `keys` into byte-budgeted chunks (`<= _READ_MR_TARGET_SLAB_BYTES`
        and `<= _READ_MR_PIPE_CHUNK` keys) using exact per-key sizes."""
        key_list = list(keys)
        if not key_list:
            return []
        sizes = self._query_key_sizes(key_list) if self._supports_mr_get else None
        if sizes is None:
            return [
                (key_list[i : i + _READ_MR_PIPE_CHUNK], None)
                for i in range(0, len(key_list), _READ_MR_PIPE_CHUNK)
            ]
        chunks: list[tuple[list[str], list[int] | None]] = []
        cur_keys: list[str] = []
        cur_sizes: list[int] = []
        cur_bytes = 0
        for k, sz in zip(key_list, sizes, strict=True):
            aligned = _align_up(sz) if sz > 0 else _MR_ALIGN
            if cur_keys and (
                len(cur_keys) >= _READ_MR_PIPE_CHUNK
                or cur_bytes + aligned > _READ_MR_TARGET_SLAB_BYTES
            ):
                chunks.append((cur_keys, cur_sizes))
                cur_keys, cur_sizes, cur_bytes = [], [], 0
            cur_keys.append(k)
            cur_sizes.append(sz)
            cur_bytes += aligned
        if cur_keys:
            chunks.append((cur_keys, cur_sizes))
        return chunks

    def rent_read_mr_slot(self) -> int:
        return self._read_mr_slots.get()

    def return_read_mr_slot(self, slot: int) -> None:
        self._read_mr_slots.put(slot)

    def get_batch_into_mr(
        self,
        keys: Sequence[str],
        slot: int,
        *,
        key_sizes: Sequence[int] | None = None,
    ) -> Sequence[memoryview | bytes | None]:
        """Zero-copy RDMA read packed at exact per-key offsets into pre-registered
        Read MR `slot` via `batch_get_into`. Caller MUST finish consuming the
        returned views before calling `return_read_mr_slot(slot)`."""
        key_list = list(keys)
        if not key_list:
            return []
        if not self._supports_mr_get:
            return self.get_batch_views(key_list)
        if (
            key_sizes is not None
            and len(key_sizes) == len(key_list)
            and all(sz > 0 for sz in key_sizes)
        ):
            sizes: list[int] | None = list(key_sizes)
        else:
            sizes = self._query_key_sizes(key_list)
        if sizes is None:
            return self.get_batch_views(key_list)
        views: list[memoryview | bytes | None] = [None] * len(key_list)
        present_idx: list[int] = []
        present_keys: list[str] = []
        present_sizes: list[int] = []
        offsets: list[int] = []
        cursor = 0
        for i, (k, sz) in enumerate(zip(key_list, sizes, strict=True)):
            if sz <= 0:
                continue
            present_idx.append(i)
            present_keys.append(k)
            present_sizes.append(sz)
            offsets.append(cursor)
            cursor += _align_up(sz)
        if not present_keys:
            return views
        if cursor > _READ_MR_MAX_SLAB_BYTES:
            return self.get_batch_views(key_list)
        slab_pair = self.acquire_mr_slab(slot, cursor, is_read=True)
        if slab_pair is None:
            return self.get_batch_views(key_list)
        slab_arr, slab_ptr = slab_pair
        ptrs = [slab_ptr + off for off in offsets]
        rcs = self._store.batch_get_into(present_keys, ptrs, present_sizes)
        if not isinstance(rcs, list) or len(rcs) != len(present_keys):
            return self.get_batch_views(key_list)
        oversized_idx: list[int] = []
        unexpected_err: tuple[str, int] | None = None
        for idx, k, off, cap, rc in zip(
            present_idx, present_keys, offsets, present_sizes, rcs, strict=True
        ):
            if 0 < rc <= cap:
                views[idx] = memoryview(slab_arr[off : off + rc])
            elif rc == _MC_BUFFER_TOO_SMALL or rc > cap:
                oversized_idx.append(idx)
            elif (
                rc not in (0, _MC_KEY_NOT_FOUND, _MC_REPLICA_NOT_READY)
                and unexpected_err is None
            ):
                unexpected_err = (k, rc)
        if unexpected_err is not None:
            raise RuntimeError(
                f"Mooncake batch_get_into failed on {unexpected_err[0]!r}: "
                f"{unexpected_err[1]}"
            )
        if oversized_idx:
            over_vals = self.get_batch_views([key_list[i] for i in oversized_idx])
            for i, val in zip(oversized_idx, over_vals, strict=True):
                views[i] = val
        return views

    def put_batch_from_mr(
        self, keys: Sequence[str], ptrs: Sequence[int], sizes: Sequence[int]
    ) -> None:
        """Zero-copy RDMA write from pre-registered MR addresses."""
        codes = self._store.batch_put_from(
            list(keys), list(ptrs), list(sizes), self._replicate_config
        )
        self._raise_put_error("MR-write", keys, codes)

    def batch_is_exist(self, keys: Sequence[str]) -> list[bool]:
        """Return whether each key already exists in Mooncake."""
        key_list = list(keys)
        if not key_list:
            return []
        exist_fn = getattr(self._store, "batch_is_exist", None)
        if callable(exist_fn):
            raw = exist_fn(key_list)
            if isinstance(raw, list) and len(raw) == len(key_list):
                return [v == 1 for v in raw]
        return [False] * len(key_list)

    def get(self, key: str) -> bytes | None:
        """Return the object, or `None` if it does not exist."""
        return self._store.get(key) or None

    def get_batch(self, keys: Sequence[str]) -> list[bytes | None]:
        """Return each object in `keys`, or `None` for any key not present."""
        key_list = list(keys)
        if not key_list:
            return []
        batch_fn = getattr(self._store, "get_batch", None)
        if callable(batch_fn):
            raw = batch_fn(key_list)
            if isinstance(raw, list) and len(raw) == len(key_list):
                return [item or None for item in raw]
        return [self.get(key) for key in key_list]

    def get_batch_views(
        self, keys: Sequence[str]
    ) -> Sequence[memoryview | bytes | None]:
        """Zero-copy batch read via `batch_get_buffer` when supported."""
        key_list = list(keys)
        if not key_list:
            return []
        if self._accepts_buffer_view:
            buf_fn = getattr(self._store, "batch_get_buffer", None)
            if callable(buf_fn):
                raw = buf_fn(key_list)
                if isinstance(raw, list) and len(raw) == len(key_list):
                    return [
                        mv if h is not None and len(mv := memoryview(h)) > 0 else None
                        for h in raw
                    ]
        return self.get_batch(key_list)

    def remove_prefix(self, prefix: str) -> None:
        if (code := self._store.remove_by_regex(f"^{_escape(prefix)}", True)) < 0:
            raise RuntimeError(
                f"Mooncake failed to remove the objects under {prefix!r}: {code}"
            )

    def remove(self, keys: Sequence[str]) -> None:
        key_list = list(keys)
        if not key_list:
            return
        batch_fn = getattr(self._store, "batch_remove", None)
        if callable(batch_fn):
            batch_fn(key_list, True)
            return
        for key in key_list:
            self._store.remove(key, True)

    def close(self) -> None:
        with self._mr_lock:
            unreg = getattr(self._store, "unregister_buffer", None)
            for slabs in (self._write_mr_slabs, self._read_mr_slabs):
                for slab in slabs.values():
                    slab.close(unreg)
                slabs.clear()
            self._update_tracked_mr_bytes_locked()
        self._store.close()
