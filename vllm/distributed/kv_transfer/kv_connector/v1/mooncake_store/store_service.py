# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import array
import contextlib
import ctypes
import dataclasses
import itertools
import queue
import threading
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# HIP hipMemcpyBatchAsync attribute constants (ROCm >= 7.13 / 7.16).
_HIP_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
_HIP_MEMCPY_SRC_ACCESS_ORDER_ANY = 3
_HIP_MEMCPY_FLAG_EXT_PREFER_CE = 0x100

_MIB = 1024 * 1024

_REPLICATE_CONFIG_ATTRS = (
    "replica_num",
    "preferred_segment",
    "prefer_alloc_in_same_node",
    "with_hard_pin",
    "soft_pin_ttl_ms",
    "soft_pin_action",
    "dfs_replica_num",
    "nof_replica_num",
)


class _HipMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint), ("id", ctypes.c_int)]


class _HipMemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_uint),
        ("srcLocHint", _HipMemLocation),
        ("dstLocHint", _HipMemLocation),
        ("flags", ctypes.c_uint),
    ]


@dataclasses.dataclass(frozen=True)
class _RocmStagedConfig:
    enabled: bool
    put_stage_bytes: int
    get_stage_bytes: int
    prefer_ce: bool
    max_batch_descriptors: int


_hip_batch_fn: Any = None
_hip_runtime_version: tuple[int, int] = (0, 0)
_hip_init_lock = threading.Lock()


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _resolve_rocm_staged_config(
    extra_config: Mapping[str, Any] | None,
) -> _RocmStagedConfig:
    cfg = extra_config or {}
    if "rocm_staged_transfer" in cfg:
        requested = _parse_bool(cfg["rocm_staged_transfer"])
    else:
        requested = envs.VLLM_ROCM_MOONCAKE_STAGED

    if not requested:
        return _RocmStagedConfig(
            enabled=False,
            put_stage_bytes=0,
            get_stage_bytes=0,
            prefer_ce=True,
            max_batch_descriptors=0,
        )

    if not current_platform.is_rocm():
        logger.warning(
            "ROCm staged transfer for MooncakeStoreConnector is only "
            "supported on ROCm; ignoring on non-ROCm platform."
        )
        return _RocmStagedConfig(
            enabled=False,
            put_stage_bytes=0,
            get_stage_bytes=0,
            prefer_ce=True,
            max_batch_descriptors=0,
        )

    put_stage_mb = int(
        cfg.get("rocm_put_stage_mb", envs.VLLM_ROCM_MOONCAKE_PUT_STAGE_MB)
    )
    get_stage_mb = int(
        cfg.get("rocm_get_stage_mb", envs.VLLM_ROCM_MOONCAKE_GET_STAGE_MB)
    )
    if put_stage_mb <= 0:
        raise ValueError(f"rocm_put_stage_mb must be positive, got {put_stage_mb}")
    if get_stage_mb <= 0:
        raise ValueError(f"rocm_get_stage_mb must be positive, got {get_stage_mb}")

    if "rocm_prefer_ce" in cfg:
        prefer_ce = _parse_bool(cfg["rocm_prefer_ce"])
    else:
        prefer_ce = envs.VLLM_ROCM_MOONCAKE_PREFER_CE

    max_batch_descriptors = int(
        cfg.get(
            "rocm_max_batch_descriptors",
            envs.VLLM_ROCM_MOONCAKE_MAX_BATCH_DESCRIPTORS,
        )
    )
    if max_batch_descriptors <= 0:
        raise ValueError(
            f"rocm_max_batch_descriptors must be positive, got {max_batch_descriptors}"
        )

    return _RocmStagedConfig(
        enabled=True,
        put_stage_bytes=put_stage_mb * _MIB,
        get_stage_bytes=get_stage_mb * _MIB,
        prefer_ce=prefer_ce,
        max_batch_descriptors=max_batch_descriptors,
    )


def _resolve_hip_batch_memcpy() -> tuple[Any, tuple[int, int]]:
    """Resolve `hipMemcpyBatchAsync` and HIP `(major, minor)` runtime version."""
    global _hip_batch_fn, _hip_runtime_version
    if _hip_batch_fn is not None:
        return _hip_batch_fn, _hip_runtime_version
    with _hip_init_lock:
        if _hip_batch_fn is not None:
            return _hip_batch_fn, _hip_runtime_version
        lib = None
        for soname in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
            try:
                lib = ctypes.CDLL(soname)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError(
                "Could not load libamdhip64 for ROCm staged Mooncake transfers"
            )
        fn = getattr(lib, "hipMemcpyBatchAsync", None)
        if fn is None:
            raise RuntimeError(
                "Installed HIP runtime does not export hipMemcpyBatchAsync "
                "required for ROCm staged Mooncake transfers"
            )
        fn.restype = ctypes.c_uint
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        ver = ctypes.c_int(0)
        version = (0, 0)
        with contextlib.suppress(Exception):
            if lib.hipRuntimeGetVersion(ctypes.byref(ver)) == 0:
                major = ver.value // 10_000_000
                minor = (ver.value // 100_000) % 100
                version = (major, minor)
        _hip_runtime_version = version
        _hip_batch_fn = fn
        return _hip_batch_fn, _hip_runtime_version


def _run_hip_batch_copy(
    dst_addrs: np.ndarray,
    src_addrs: np.ndarray,
    sizes: np.ndarray,
    stream_handle: int,
    src_access_order: int,
    *,
    num_attrs: int,
    flags: int,
    max_batch_descriptors: int,
) -> None:
    total = len(dst_addrs)
    if total == 0:
        return
    fn, _ = _resolve_hip_batch_memcpy()
    attrs = _HipMemcpyAttributes(srcAccessOrder=src_access_order, flags=flags)
    attrs_ptr = ctypes.addressof(attrs) if num_attrs > 0 else None
    attrs_idx = ctypes.c_size_t(0)
    attrs_idx_ptr = ctypes.byref(attrs_idx) if num_attrs > 0 else None
    fail_idx = ctypes.c_size_t(0)
    for off in range(0, total, max_batch_descriptors):
        cnt = min(max_batch_descriptors, total - off)
        err = fn(
            dst_addrs[off : off + cnt].ctypes.data,
            src_addrs[off : off + cnt].ctypes.data,
            sizes[off : off + cnt].ctypes.data,
            cnt,
            attrs_ptr,
            attrs_idx_ptr,
            num_attrs,
            ctypes.byref(fail_idx),
            stream_handle,
        )
        if err != 0:
            raise RuntimeError(
                f"hipMemcpyBatchAsync failed: err={err} "
                f"failIdx={fail_idx.value} cnt={cnt} off={off} total={total}"
            )


def _clone_replicate_config_with_group_ids(rep: Any, group_ids: list[str]) -> Any:
    new_rep = type(rep)()
    for attr in _REPLICATE_CONFIG_ATTRS:
        if hasattr(rep, attr):
            with contextlib.suppress(Exception):
                setattr(new_rep, attr, getattr(rep, attr))
    new_rep.group_ids = group_ids
    return new_rep


def _flatten_contiguous_stage_addrs(
    addr_groups: list[list[int]],
    size_groups: list[list[int]],
    stage_base: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten device slices and compute contiguous host staging offsets."""
    gpu_q = array.array("Q", itertools.chain.from_iterable(addr_groups))
    sz_q = array.array("Q", itertools.chain.from_iterable(size_groups))
    gpu_np = np.frombuffer(gpu_q, dtype=np.uint64)
    sz_np = np.frombuffer(sz_q, dtype=np.uint64)
    n = len(sz_np)
    stage_np = np.empty(n, dtype=np.uint64)
    if n > 0:
        stage_np[0] = stage_base
        if n > 1:
            np.cumsum(sz_np[:-1], out=stage_np[1:])
            stage_np[1:] += np.uint64(stage_base)
    return gpu_np, stage_np, sz_np


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain device buffer ownership."""

    def __init__(
        self,
        store: Any,
        extra_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.save_queue: queue.Queue[ReqMeta | None] = queue.Queue()
        self.load_queue: queue.Queue[ReqMeta] = queue.Queue()

        staged_cfg = _resolve_rocm_staged_config(extra_config)
        self._rocm_staged = staged_cfg.enabled
        self._put_stage_bytes = staged_cfg.put_stage_bytes
        self._get_stage_bytes = staged_cfg.get_stage_bytes
        self._max_batch_descriptors = staged_cfg.max_batch_descriptors
        self._hip_num_attrs = 0
        self._hip_flags = 0
        self._device_index = 0
        self._tls = threading.local()
        self._buf_lock = threading.Lock()
        self._registered_buffers: list[tuple[torch.Tensor, int]] = []

        if self._rocm_staged:
            _, version = _resolve_hip_batch_memcpy()
            self._hip_num_attrs = 1 if version >= (7, 13) else 0
            if staged_cfg.prefer_ce and version >= (7, 16):
                self._hip_flags = _HIP_MEMCPY_FLAG_EXT_PREFER_CE
            self._device_index = (
                torch.accelerator.current_device_index()
                if torch.cuda.is_available()
                else 0
            )
            logger.info(
                "MooncakeStoreService ROCm staged hipMemcpyBatchAsync enabled "
                "(device=%d, hip_version=%d.%d, num_attrs=%d, flags=%#x, "
                "put_stage=%d MiB, get_stage=%d MiB, max_desc=%d)",
                self._device_index,
                version[0],
                version[1],
                self._hip_num_attrs,
                self._hip_flags,
                self._put_stage_bytes // _MIB,
                self._get_stage_bytes // _MIB,
                self._max_batch_descriptors,
            )

    @property
    def rocm_staged(self) -> bool:
        return self._rocm_staged

    def _get_thread_stage(
        self, kind: str
    ) -> tuple[torch.Tensor, int, torch.cuda.Stream]:
        state = getattr(self._tls, kind, None)
        if state is not None:
            return state
        torch.accelerator.set_device_index(self._device_index)
        nbytes = self._put_stage_bytes if kind == "put" else self._get_stage_bytes
        buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
        ptr = buf.data_ptr()
        ret = self.store.register_buffer(ptr, nbytes)
        if ret != 0:
            raise RuntimeError(
                f"Mooncake register_buffer failed for {kind} staging buffer "
                f"({nbytes} bytes): ret={ret}"
            )
        stream = torch.cuda.Stream(device=self._device_index)
        with self._buf_lock:
            self._registered_buffers.append((buf, ptr))
        state = (buf, ptr, stream)
        setattr(self._tls, kind, state)
        return state

    def close(self) -> None:
        """Unregister and release any ROCm host staging buffers."""
        with self._buf_lock:
            buffers = list(self._registered_buffers)
            self._registered_buffers.clear()
        unregister = getattr(self.store, "unregister_buffer", None)
        if unregister is not None:
            for _, ptr in buffers:
                try:
                    unregister(ptr)
                except Exception as e:
                    logger.warning(
                        "Error unregistering Mooncake staging buffer %#x: %s",
                        ptr,
                        e,
                    )
        self._tls = threading.local()

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def check_save_exists(self, keys: list[str]) -> list[int]:
        results = self.store.batch_is_exist(keys)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def _staged_put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        n = len(keys)
        if n == 0:
            return []
        buf, base_ptr, stream = self._get_thread_stage("put")
        cap = buf.numel()
        out = [-1] * n
        all_group_ids = getattr(replicate_config, "group_ids", None)
        has_group_ids = bool(all_group_ids) and len(all_group_ids) == n

        i = 0
        while i < n:
            chunk_indices: list[int] = []
            chunk_keys: list[str] = []
            chunk_addr_groups: list[list[int]] = []
            chunk_size_groups: list[list[int]] = []
            stage_addrs: list[list[int]] = []
            stage_sizes: list[list[int]] = []
            off = 0

            while i < n:
                k_sizes = sizes[i]
                k_bytes = sum(k_sizes)
                if k_bytes > cap:
                    if not chunk_indices:
                        logger.error(
                            "Mooncake staged PUT key %s (%d B) exceeds stage (%d B)",
                            keys[i],
                            k_bytes,
                            cap,
                        )
                        i += 1
                    break
                if off + k_bytes > cap and chunk_indices:
                    break
                chunk_indices.append(i)
                chunk_keys.append(keys[i])
                chunk_addr_groups.append(addrs[i])
                chunk_size_groups.append(k_sizes)
                stage_addrs.append([base_ptr + off])
                stage_sizes.append([k_bytes])
                off += k_bytes
                i += 1

            if not chunk_indices:
                continue

            gpu_np, stage_np, sz_np = _flatten_contiguous_stage_addrs(
                chunk_addr_groups, chunk_size_groups, base_ptr
            )
            _run_hip_batch_copy(
                stage_np,
                gpu_np,
                sz_np,
                stream.cuda_stream,
                _HIP_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                num_attrs=self._hip_num_attrs,
                flags=self._hip_flags,
                max_batch_descriptors=self._max_batch_descriptors,
            )
            stream.synchronize()

            if has_group_ids and len(chunk_indices) != n:
                sub_gids = [all_group_ids[idx] for idx in chunk_indices]
                rep = _clone_replicate_config_with_group_ids(replicate_config, sub_gids)
            else:
                rep = replicate_config

            sub_res = self.store.batch_put_from_multi_buffers(
                chunk_keys, stage_addrs, stage_sizes, rep
            )
            if self._validate_results(sub_res, len(chunk_keys)):
                for idx, val in zip(chunk_indices, sub_res, strict=True):
                    out[idx] = val
        return out

    def _staged_get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        n = len(keys)
        if n == 0:
            return []
        buf, base_ptr, stream = self._get_thread_stage("get")
        cap = buf.numel()
        out = [-1] * n

        i = 0
        while i < n:
            chunk_indices: list[int] = []
            chunk_keys: list[str] = []
            stage_addrs: list[list[int]] = []
            stage_sizes: list[list[int]] = []
            key_stage_bases: list[int] = []
            off = 0

            while i < n:
                k_sizes = sizes[i]
                k_bytes = sum(k_sizes)
                if k_bytes > cap:
                    if not chunk_indices:
                        logger.error(
                            "Mooncake staged GET key %s (%d B) exceeds stage (%d B)",
                            keys[i],
                            k_bytes,
                            cap,
                        )
                        i += 1
                    break
                if off + k_bytes > cap and chunk_indices:
                    break
                k_base = base_ptr + off
                chunk_indices.append(i)
                chunk_keys.append(keys[i])
                stage_addrs.append([k_base])
                stage_sizes.append([k_bytes])
                key_stage_bases.append(k_base)
                off += k_bytes
                i += 1

            if not chunk_indices:
                continue

            sub_res = self.store.batch_get_into_multi_buffers(
                chunk_keys, stage_addrs, stage_sizes
            )
            if not self._validate_results(sub_res, len(chunk_keys)):
                continue

            all_ok = True
            for idx, val in zip(chunk_indices, sub_res, strict=True):
                out[idx] = val
                if val < 0:
                    all_ok = False

            if all_ok:
                gpu_np, stage_np, sz_np = _flatten_contiguous_stage_addrs(
                    [addrs[idx] for idx in chunk_indices],
                    [sizes[idx] for idx in chunk_indices],
                    base_ptr,
                )
                _run_hip_batch_copy(
                    gpu_np,
                    stage_np,
                    sz_np,
                    stream.cuda_stream,
                    _HIP_MEMCPY_SRC_ACCESS_ORDER_ANY,
                    num_attrs=self._hip_num_attrs,
                    flags=self._hip_flags,
                    max_batch_descriptors=self._max_batch_descriptors,
                )
                stream.synchronize()
            else:
                src_list: list[int] = []
                dst_list: list[int] = []
                sz_list: list[int] = []
                for idx, val, k_base in zip(
                    chunk_indices, sub_res, key_stage_bases, strict=True
                ):
                    if val < 0:
                        continue
                    cur = k_base
                    for a, s in zip(addrs[idx], sizes[idx], strict=True):
                        src_list.append(cur)
                        dst_list.append(a)
                        sz_list.append(s)
                        cur += s
                if src_list:
                    _run_hip_batch_copy(
                        np.asarray(dst_list, dtype=np.uint64),
                        np.asarray(src_list, dtype=np.uint64),
                        np.asarray(sz_list, dtype=np.uint64),
                        stream.cuda_stream,
                        _HIP_MEMCPY_SRC_ACCESS_ORDER_ANY,
                        num_attrs=self._hip_num_attrs,
                        flags=self._hip_flags,
                        max_batch_descriptors=self._max_batch_descriptors,
                    )
                    stream.synchronize()
        return out

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        if self._rocm_staged:
            return self._staged_put(keys, addrs, sizes, replicate_config)
        results = self.store.batch_put_from_multi_buffers(
            keys, addrs, sizes, replicate_config
        )
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        if self._rocm_staged:
            return self._staged_get(keys, addrs, sizes)
        results = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results
