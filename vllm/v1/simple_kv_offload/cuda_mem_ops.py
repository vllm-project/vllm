# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-level CUDA/HIP batch DMA transfers."""

import ctypes
import os
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm.envs as envs
from vllm.platforms import current_platform

# CUmemcpySrcAccessOrder values (CUDA driver API). STREAM(1): source read in
# stream order, safe when the source may still be written. ANY(3): source may
# be read early, only safe for a stable source (e.g. pinned host memory).
CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
CU_MEMCPY_SRC_ACCESS_ORDER_ANY = 3


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint), ("id", ctypes.c_int)]


class _CUmemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_uint),
        ("srcLocHint", _CUmemLocation),
        ("dstLocHint", _CUmemLocation),
        ("flags", ctypes.c_uint),
    ]


_BATCH_MEMCPY_FUNC_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_uint,  # CUresult / hipError_t
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
)

# Resolved lazily on first use: (entry point, numAttrs to pass).
_batch_memcpy: tuple[Any, int] | None = None

# hipMemcpyAttributes.flags for the batch copies, resolved with _batch_memcpy.
_batch_copy_flags = 0

# hipMemcpyFlagExtPreferCE: run host <-> device batches on the SDMA engines
# rather than as a blit kernel on the CUs (HIP 7.16+).
_HIP_MEMCPY_FLAG_EXT_PREFER_CE = 0x100

# Max copy descriptors per batch call, resolved lazily on first use.
_max_batch_descriptors: int | None = None

# ROCm hipMemcpyBatchAsync faults for count > 8192 (MI350X/gfx950), so we chunk
# at that ceiling. Override via VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS.
_ROCM_DEFAULT_MAX_BATCH_DESCRIPTORS = 8192


def _resolve_max_batch_descriptors() -> int:
    """Max copy descriptors to pass to one batch-memcpy call (0 = unlimited).

    ROCm's `hipMemcpyBatchAsync` faults above 8192 descriptors per call, so
    on ROCm we cap and chunk larger transfers. CUDA's `cuMemcpyBatchAsync`
    handles arbitrary counts and is left uncapped. Set
    `VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS` (>0) to override on any platform.
    """
    global _max_batch_descriptors
    if _max_batch_descriptors is None:
        override = envs.VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS
        if override > 0:
            _max_batch_descriptors = override
        else:
            _max_batch_descriptors = (
                _ROCM_DEFAULT_MAX_BATCH_DESCRIPTORS if current_platform.is_rocm() else 0
            )
    return _max_batch_descriptors


def _resolve_batch_memcpy() -> tuple[Any, int]:
    """Resolve the batch-memcpy entry point and its `numAttrs` (one-time).

    CUDA uses `cuMemcpyBatchAsync`; ROCm uses `hipMemcpyBatchAsync`.
    Raises `RuntimeError` if the symbol is unavailable (old CUDA driver,
    ROCm < 7.1, unusual install).
    """
    if current_platform.is_rocm():
        try:
            lib = _load_hip_runtime()
            fn = lib.hipMemcpyBatchAsync
        except (OSError, AttributeError) as e:
            raise RuntimeError(
                "hipMemcpyBatchAsync is unavailable in this ROCm install; "
                "SimpleCPUOffloadConnector requires ROCm 7.1+."
            ) from e
        fn.restype = ctypes.c_uint
        fn.argtypes = [
            ctypes.c_void_p,  # dsts
            ctypes.c_void_p,  # srcs
            ctypes.c_void_p,  # sizes
            ctypes.c_size_t,  # count
            ctypes.c_void_p,  # attrs
            ctypes.c_void_p,  # attrIdxs
            ctypes.c_size_t,  # numAttrs
            ctypes.c_void_p,  # failIdx
            ctypes.c_void_p,  # stream
        ]
        global _batch_copy_flags
        version = _hip_runtime_version(lib)
        _batch_copy_flags = _copy_flags_for_hip_version(version)
        return fn, _num_attrs_for_hip_version(version)

    from cuda.bindings import driver as drv

    err, ptr, _ = drv.cuGetProcAddress(b"cuMemcpyBatchAsync", 12080, 0)
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuGetProcAddress(cuMemcpyBatchAsync) failed: {err}")
    return _BATCH_MEMCPY_FUNC_TYPE(ptr), 1


def _load_hip_runtime() -> ctypes.CDLL:
    """Load `libamdhip64`, tolerating installs without the devel symlink.

    The unversioned `libamdhip64.so` only ships with the ROCm devel package;
    runtime-only and wheel-packaged ROCm installs provide just the versioned
    soname. `dlopen` returns the already-mapped library when asked for a
    soname the process has loaded — torch loads HIP at import — so the
    versioned names resolve even when they are not on the loader search path.
    """
    errors = []
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            return ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError as e:
            errors.append(f"{name}: {e}")
    raise OSError("could not load the HIP runtime: " + "; ".join(errors))


def _hip_runtime_version(lib: ctypes.CDLL) -> int:
    """`hipRuntimeGetVersion` of the running HIP runtime, 0 if unknown."""
    ver = ctypes.c_int(0)
    try:
        if lib.hipRuntimeGetVersion(ctypes.byref(ver)) != 0:
            ver.value = 0
    except (OSError, AttributeError):
        ver.value = 0
    return ver.value


def _num_attrs_for_hip_version(version: int) -> int:
    """`numAttrs` for `hipMemcpyBatchAsync` given a HIP runtime version int.

    ROCm 7.2.1-7.2.3 reject `numAttrs > 0` (ROCm/clr @ rocm-7.2.1
    hipamd/src/hip_memory.cpp:2819-2822); 7.13+ accept it. `version` 0
    (unknown) yields the conservative 0.
    """
    # HIP encodes version as major*10_000_000 + minor*100_000 + patch.
    major, minor = version // 10_000_000, (version // 100_000) % 100
    return 1 if (major, minor) >= (7, 13) else 0


def _copy_flags_for_hip_version(version: int) -> int:
    """`hipMemcpyAttributes.flags` for the batch copies on HIP `version`.

    Without `hipMemcpyFlagExtPreferCE`, HIP 7.16 runs the batch as a blit
    kernel (`__amd_rocclr_copyBufferBatch`) on the CUs, which slows decode
    running next to it; with the flag the batch stays on SDMA at the same
    bandwidth. Older runtimes keep flags 0.
    """
    if os.environ.get("VLLM_ROCM_KV_OFFLOAD_PREFER_CE", "1") != "1":
        return 0
    major, minor = version // 10_000_000, (version // 100_000) % 100
    return _HIP_MEMCPY_FLAG_EXT_PREFER_CE if (major, minor) >= (7, 16) else 0


class BatchMemcpyParams(NamedTuple):
    src_bases: np.ndarray  # [num_layers] uint64 — data_ptr per layer
    dst_bases: np.ndarray  # [num_layers] uint64
    bpb: np.ndarray  # [num_layers] uint64 — bytes per block
    num_layers: int
    # One attributes entry carrying srcAccessOrder. Ignored when num_attrs is
    # 0, which is what ROCm runtimes older than 7.13 require (see
    # _num_attrs_for_hip_version).
    attrs: _CUmemcpyAttributes
    attrs_idx: ctypes.c_size_t
    num_attrs: int
    # NOTE: cuMemcpyBatchAsync_v2() removed fail_idx field, but we use
    # cuMemcpyBatchAsync() with fail_idx for backward compatibility
    fail_idx: ctypes.c_size_t
    stream_handle: int  # raw cudaStream_t / CUstream


def build_params(
    src_caches: dict[str, torch.Tensor],
    dst_caches: dict[str, torch.Tensor],
    stream: torch.cuda.Stream,
    src_access_order: int = CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
) -> BatchMemcpyParams:
    global _batch_memcpy
    if _batch_memcpy is None:
        _batch_memcpy = _resolve_batch_memcpy()
    _, num_attrs = _batch_memcpy

    assert list(src_caches.keys()) == list(dst_caches.keys())
    src_tensors = list(src_caches.values())
    dst_tensors = list(dst_caches.values())

    src_bases, dst_bases, bpb = [], [], []
    for s, d in zip(src_tensors, dst_tensors):
        s_bpb = s.stride(0) * s.element_size()
        assert s_bpb == d.stride(0) * d.element_size()
        src_bases.append(s.data_ptr())
        dst_bases.append(d.data_ptr())
        bpb.append(s_bpb)

    attrs = _CUmemcpyAttributes(
        srcAccessOrder=src_access_order, flags=_batch_copy_flags
    )

    return BatchMemcpyParams(
        src_bases=np.array(src_bases, dtype=np.uint64),
        dst_bases=np.array(dst_bases, dtype=np.uint64),
        bpb=np.array(bpb, dtype=np.uint64),
        num_layers=len(src_tensors),
        attrs=attrs,
        attrs_idx=ctypes.c_size_t(0),
        num_attrs=num_attrs,
        fail_idx=ctypes.c_size_t(0),
        stream_handle=stream.cuda_stream,
    )


def _split_conflict_free(
    src_block_ids: list[int],
    dst_block_ids: list[int],
) -> list[tuple[list[int], list[int]]]:
    """Partition block pairs into passes with unique src and dst block IDs.

    ROCm 7.16 hipMemcpyBatchAsync falls back to serialized BARRIER_AND chains
    and deadlocks on NUMA-1 GPUs when duplicate source addresses appear within
    a single batch call (e.g. concurrent subagent forks loading the same
    evicted prefix blocks). Splitting into conflict-free passes keeps every
    call on the fast batched SDMA path across all 8 GPUs.
    """
    n = len(src_block_ids)
    if len(set(src_block_ids)) == n and len(set(dst_block_ids)) == n:
        return [(src_block_ids, dst_block_ids)]
    seen_s: dict[int, int] = {}
    seen_d: dict[int, int] = {}
    passes: list[tuple[list[int], list[int]]] = []
    for s, d in zip(src_block_ids, dst_block_ids):
        k = max(seen_s.get(s, 0), seen_d.get(d, 0))
        seen_s[s] = k + 1
        seen_d[d] = k + 1
        while k >= len(passes):
            passes.append(([], []))
        passes[k][0].append(s)
        passes[k][1].append(d)
    return passes


def _copy_blocks_unique(
    src_block_ids: list[int],
    dst_block_ids: list[int],
    params: BatchMemcpyParams,
) -> None:
    """Submit one batch copy with unique src and dst block IDs."""
    n = len(src_block_ids)
    assert _batch_memcpy is not None, "build_params() must run before copy_blocks()"
    fn, _ = _batch_memcpy

    src_ids = np.array(src_block_ids, dtype=np.uint64)
    dst_ids = np.array(dst_block_ids, dtype=np.uint64)

    src_all = (
        params.src_bases[:, None] + src_ids[None, :] * params.bpb[:, None]
    ).ravel()
    dst_all = (
        params.dst_bases[:, None] + dst_ids[None, :] * params.bpb[:, None]
    ).ravel()
    sz_all = np.repeat(params.bpb, n)
    total = n * params.num_layers

    # Chunk on ROCm: hipMemcpyBatchAsync faults above 8192 descriptors/call.
    # CUDA is uncapped (max_desc == 0) and issues a single call.
    max_desc = _resolve_max_batch_descriptors()
    step = total if max_desc <= 0 else max_desc
    for off in range(0, total, step):
        cnt = min(step, total - off)
        err = fn(
            dst_all[off : off + cnt].ctypes.data,
            src_all[off : off + cnt].ctypes.data,
            sz_all[off : off + cnt].ctypes.data,
            cnt,
            ctypes.addressof(params.attrs),
            ctypes.byref(params.attrs_idx),
            params.num_attrs,
            ctypes.byref(params.fail_idx),
            params.stream_handle,
        )
        if err != 0:
            raise RuntimeError(
                f"batch memcpy failed: err={err} failIdx={params.fail_idx.value}"
            )


def copy_blocks(
    src_block_ids: list[int],
    dst_block_ids: list[int],
    params: BatchMemcpyParams,
) -> None:
    """Copy blocks via cuMemcpyBatchAsync / hipMemcpyBatchAsync."""
    if not src_block_ids:
        return
    if current_platform.is_rocm():
        for ps, pd in _split_conflict_free(src_block_ids, dst_block_ids):
            _copy_blocks_unique(ps, pd, params)
    else:
        _copy_blocks_unique(src_block_ids, dst_block_ids, params)
