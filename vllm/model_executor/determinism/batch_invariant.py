# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import math
import os
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.determinism.batch_invariant_configs import (
    _get_descriptor_matmul_config,
    _get_matmul_config,
    _get_matmul_m_buckets,
    _get_matmul_split_k,
    resolve_tuned_matmul_configs,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    VllmTritonJitKernel,
    compile_triton_warmup,
    triton_scalar_specialization_rep,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.mem_utils import get_max_shared_memory_bytes
from vllm.utils.nccl import pin_nccl_env
from vllm.utils.platform_utils import num_compute_units

logger = init_logger(__name__)


def _matmul_launch_metadata(
    grid: Callable[..., Any], kernel: Any, args: dict[str, Any]
) -> dict[str, Any]:
    ret = {}
    m, n, k = args["M"], args["N"], args["K"]
    ret["name"] = f"{kernel.name} [M={m}, N={n}, K={k}]"

    bytes_per_elem = args["c_ptr"].dtype.itemsize
    ret[f"flops{bytes_per_elem * 8}"] = 2.0 * m * n * k
    ret["bytes"] = bytes_per_elem * (m * k + n * k + m * n)
    return ret


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    bias_ptr,
    M,
    N,
    K,  #
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias,
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SEGMENTS: tl.constexpr = 1,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    # Same summation order as the split-K two-pass path for SEGMENTS > 1.
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K) // SEGMENTS
    num_tiles = num_pid_m * num_pid_n

    tile_id_c = start_pid - NUM_SMS

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for seg in tl.static_range(SEGMENTS):
            seg_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for ki in range(seg * k_tiles, (seg + 1) * k_tiles):
                if A_LARGE or B_LARGE:
                    offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
                else:
                    offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
                a_ptrs = a_ptr + (
                    offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
                )
                b_ptrs = b_ptr + (
                    offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
                )

                a = tl.load(
                    a_ptrs,
                    mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K,
                    other=0.0,
                )
                b = tl.load(
                    b_ptrs,
                    mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K,
                    other=0.0,
                )
                seg_acc = tl.dot(a, b, seg_acc)
            accumulator = seg_acc if seg == 0 else accumulator + seg_acc

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(
            tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M
        )
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if HAS_BIAS:
            bias_ptrs = bias_ptr + offs_cn * stride_bias
            bias = tl.load(bias_ptrs, mask=offs_cn < N, other=0.0).to(tl.float32)
            accumulator += bias
        c = accumulator.to(c_ptr.dtype.element_ty)
        tl.store(c_ptrs, c, mask=c_mask)


@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_descriptor_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    bias_ptr,
    M,
    N,
    K,  #
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    HAS_BIAS: tl.constexpr,
):
    """Persistent matmul using tensor descriptors for 2D block I/O.

    Expects b_ptr to point to a transposed B matrix of shape [N, K] with
    row-major (K-contiguous) layout.  The dot product transposes each loaded
    B-tile back: dot(A_tile, B_tile.T).

    ~3x faster than the pointer-based persistent kernel on Intel XPU because
    tensor descriptors leverage hardware 2D block load/store with automatic
    bounds checking (no explicit masks needed).
    """
    dtype = c_ptr.dtype.element_ty
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    a_desc = tl.make_tensor_descriptor(
        a_ptr,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr,
        shape=[N, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
    )
    c_desc = tl.make_tensor_descriptor(
        c_ptr,
        shape=[M, N],
        strides=[N, 1],
        block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N],
    )

    tile_id_c = start_pid - NUM_SMS
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
        offs_am = pid_m * BLOCK_SIZE_M
        offs_bn = pid_n * BLOCK_SIZE_N

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_SIZE_K
            a = a_desc.load([offs_am, offs_k])
            b = b_desc.load([offs_bn, offs_k])
            accumulator = tl.dot(a, b.T, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(
            tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M
        )
        offs_cm = pid_m * BLOCK_SIZE_M
        offs_cn = pid_n * BLOCK_SIZE_N

        if HAS_BIAS:
            bias_offs = offs_cn + tl.arange(0, BLOCK_SIZE_N)
            bias_vals = tl.load(bias_ptr + bias_offs, mask=bias_offs < N, other=0.0).to(
                tl.float32
            )
            accumulator += bias_vals[None, :]

        c = accumulator.to(dtype)
        c_desc.store([offs_cm, offs_cn], c)


def matmul_descriptor_persistent(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Persistent matmul using tensor descriptors (Intel XPU fast path).

    Args:
        a: Input matrix [M, K], must be contiguous.
        b: Weight matrix [K, N] (standard layout — transposed internally).
        bias: Optional 1D bias vector [N].

    Returns:
        Output matrix [M, N] with dtype matching the inputs.

    """
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    assert bias is None or bias.dim() == 1, "bias must be 1D"

    M, K = a.shape
    _, N = b.shape
    dtype = a.dtype

    # Tensor descriptors require contiguous row-major layout.
    a = a.contiguous()
    # Descriptor kernel expects B in [N, K] layout (K-contiguous).
    b_t = b.t().contiguous()

    c = torch.empty((M, N), device=a.device, dtype=dtype)
    # This path is XPU-only. _NUM_SMS is set by enable_batch_invariant_mode()
    # before torch.compile traces this function, so Dynamo can lift it
    # as a compile-time constant.
    NUM_SMS = _NUM_SMS if _NUM_SMS > 0 else num_compute_units(a.device.index)

    def grid(META):
        return (
            min(
                NUM_SMS,
                triton.cdiv(M, META["BLOCK_SIZE_M"])
                * triton.cdiv(N, META["BLOCK_SIZE_N"]),
            ),
        )

    cfg = _get_descriptor_matmul_config(M, N, K, dtype)

    matmul_kernel_descriptor_persistent[grid](
        a,
        b_t,
        c,
        bias,
        M,
        N,
        K,
        NUM_SMS=NUM_SMS,
        HAS_BIAS=bias is not None,
        **cfg,
    )
    return c


@triton.jit
def matmul_kernel_split_k(
    a_ptr,
    b_ptr,
    ws_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    B_LARGE: tl.constexpr,
):
    # Chunk order matches matmul_kernel_persistent with SEGMENTS=SPLIT_K.
    tile_id = tl.program_id(axis=0)
    seg = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = K // (BLOCK_SIZE_K * SPLIT_K)
    pid_m, pid_n = _compute_pid(
        tile_id, GROUP_SIZE_M * num_pid_n, num_pid_m, GROUP_SIZE_M
    )
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_am = tl.where(offs_m < M, offs_m, 0)
    offs_bn = tl.where(offs_n < N, offs_n, 0)
    if B_LARGE:
        offs_bn = offs_bn.to(tl.int64)
    offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
    offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)
    seg_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for ki in range(seg * k_tiles, (seg + 1) * k_tiles):
        offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
        a = tl.load(a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b = tl.load(b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
        seg_acc = tl.dot(a, b, seg_acc)
    ws_ptrs = ws_ptr + (seg * M + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(ws_ptrs, seg_acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _split_k_reduce_kernel(
    ws_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    stride_cm,
    stride_cn,
    stride_bias,
    SPLIT_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    row = tl.program_id(axis=0)
    offs_n = tl.program_id(axis=1) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = offs_n < N
    total = tl.load(ws_ptr + row * N + offs_n, mask=mask)
    for seg in tl.static_range(1, SPLIT_K):
        total = total + tl.load(ws_ptr + (seg * M + row) * N + offs_n, mask=mask)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n * stride_bias, mask=mask, other=0.0)
        total += bias.to(tl.float32)
    c_ptrs = c_ptr + row * stride_cm + offs_n * stride_cn
    tl.store(c_ptrs, total.to(c_ptr.dtype.element_ty), mask=mask)


_SPLIT_K_REDUCE_BLOCK_N = 1024


def _matmul_split_k_two_pass(a, b, c, bias, config, split_k):
    M, K = a.shape
    N = b.shape[1]
    ws = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32)
    tiles = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
        N, config["BLOCK_SIZE_N"]
    )
    matmul_kernel_split_k[(tiles, split_k)](
        a,
        b,
        ws,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        SPLIT_K=split_k,
        B_LARGE=b.numel() > 2**31,
        **config,
    )
    _split_k_reduce_kernel[(M, triton.cdiv(N, _SPLIT_K_REDUCE_BLOCK_N))](
        ws,
        c,
        bias,
        M,
        N,
        c.stride(0),
        c.stride(1),
        bias.stride(0) if bias is not None else 1,
        SPLIT_K=split_k,
        HAS_BIAS=bias is not None,
        BLOCK_SIZE_N=_SPLIT_K_REDUCE_BLOCK_N,
    )
    return c


_MATMUL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _is_large_2d(rows: int, cols: int, s0: int, s1: int) -> bool:
    if "_is_large_tensor" in globals():
        return rows > 0 and cols > 0 and (rows - 1) * s0 + (cols - 1) * s1 >= 2**31
    return rows * cols > 2**31


def _uses_triton_aten_matmul() -> bool:
    return current_platform.is_rocm() or current_platform.is_device_capability_family(
        80
    )


def _default_matmul_config(dtype: torch.dtype, n: int) -> dict[str, int]:
    if not _BLOCK_SIZES_RESOLVED:
        _resolve_block_sizes()
    if dtype not in _MATMUL_DTYPES:
        raise KeyError(dtype)
    fp32_n1 = dtype == torch.float32 and n == 1
    bn = _fp16_block_size_n if dtype == torch.float16 else 128
    return {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": _fp32_block_size_n if fp32_n1 else bn,
        "BLOCK_SIZE_K": 32 if dtype == torch.float32 else 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": _fp32_num_stages if fp32_n1 else 3,
    }


def matmul_persistent(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    assert bias is None or bias.dim() == 1, (
        "Currently assuming bias is 1D, let Horace know if you run into this"
    )
    NUM_SMS = num_compute_units(a.device.index)
    M, K = a.shape
    K, N = b.shape
    dtype = a.dtype
    # Allocates output.
    c = torch.empty((M, N), device=a.device, dtype=out_dtype or dtype)

    # 1D launch kernel where each block gets its own program.
    def grid(META):
        return (
            min(
                NUM_SMS,
                triton.cdiv(M, META["BLOCK_SIZE_M"])
                * triton.cdiv(N, META["BLOCK_SIZE_N"]),
            ),
        )

    config = _get_matmul_config(M, N, K, dtype, _default_matmul_config(dtype, N))
    split_k, two_pass = _get_matmul_split_k(M, N, K, dtype)
    if two_pass:
        return _matmul_split_k_two_pass(a, b, c, bias, config, split_k)
    matmul_kernel_persistent[grid](
        a,
        b,
        c,  #
        bias,
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        b.stride(0),
        b.stride(1),  #
        c.stride(0),
        c.stride(1),  #
        bias.stride(0) if bias is not None else 1,
        NUM_SMS=NUM_SMS,  #
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        HAS_BIAS=bias is not None,
        SEGMENTS=split_k,
        **config,
    )
    return c


class BatchInvariantMatmulKernel(VllmTritonJitKernel[Any]):
    kernel: Any = staticmethod(matmul_kernel_persistent)
    _kernels: Any = {
        "persistent": matmul_kernel_persistent,
        "split_k": matmul_kernel_split_k,
        "reduce": _split_k_reduce_kernel,
    }
    _params = {
        k: tuple(getattr(fn, "arg_names", None) or inspect.signature(fn).parameters)
        for k, fn in _kernels.items()
    }
    _pos = {k: ps[:n] for (k, ps), n in zip(_params.items(), (14, 10, 8))}
    _sk_has_a = "A_LARGE" in _params["split_k"]

    @property
    def supports_parallel_compile(self) -> bool:
        return False

    def get_warmup_keys(self, shape, dtypes, max_num_tokens: int) -> list[Any]:
        if max_num_tokens <= 0:
            return []
        n, k, sbk, sbn, sbias = shape
        dtype, spec = dtypes[0], triton_scalar_specialization_rep
        dcfg = _default_matmul_config(dtype, n)
        b_l = _is_large_2d(k, n, sbk, sbn)
        sms = 0
        if current_platform.is_cuda():
            sms = num_compute_units(torch.accelerator.current_device_index())
        raw = (*_get_matmul_m_buckets(n, k, dtype), 2**31 // k, 2**31 // n)
        cuts = [*sorted({c for c in raw if 1 <= c < max_num_tokens}), max_num_tokens]
        keys: dict[Any, None] = {}
        tail = tuple(spec(v) for v in (n, k, sbk, sbn, sbias))
        lo = 1
        for hi in cuts:
            m_nd = max(lo, 2) + (max(lo, 2) % 16 == 0)
            for m in ((1,) if lo == 1 else ()) + (m_nd, ((lo + 15) // 16) * 16):
                if m <= hi:
                    split_k, two_pass = _get_matmul_split_k(m, n, k, dtype)
                    # Preserve _get_matmul_config key order (num_warps before
                    # num_stages): Triton's compute_cache_key hashes str(options).
                    c = tuple(_get_matmul_config(m, n, k, dtype, dcfg).items())
                    sm, a_l = spec(m), _is_large_2d(m, k, k, 1)
                    if two_pass:
                        sk_d = (sm, *tail[:4])
                        sk_a = a_l if self._sk_has_a else False
                        keys[("split_k", dtype, sk_d, sk_a, b_l, split_k, c)] = None
                        rd_d = (sm, tail[0], tail[4])
                        keys[("reduce", dtypes[1:], rd_d, split_k)] = None
                        continue
                    lg = (a_l, b_l, _is_large_2d(m, n, n, 1))
                    keys[(dtypes, (sm, *tail), lg, c, sms, split_k)] = None
            lo = hi + 1
        return list(keys)

    def warmup_inputs(self, compile_key: Any) -> dict[str, Any]:
        t = TritonWarmupTensor
        if compile_key[0] == "split_k":
            _, dt, (m, n, k, sbk, sbn), a_l, b_l, split_k, cfg = compile_key
            vals = (t(dt), t(dt), t(torch.float32), m, n, k, k, 1, sbk, sbn)
            kw: dict[str, Any] = {"SPLIT_K": split_k}
            if self._sk_has_a:
                kw["A_LARGE"] = a_l
            kw["B_LARGE"] = b_l
            return dict(zip(self._pos["split_k"], vals), **kw, **dict(cfg))
        if compile_key[0] == "reduce":
            _, (out_dt, b_dt), (m, n, sbias), split_k = compile_key
            b_t = t(b_dt) if b_dt is not None else None
            vals = (t(torch.float32), t(out_dt), b_t, m, n, n, 1, sbias)
            kw = {"SPLIT_K": split_k, "HAS_BIAS": b_dt is not None}
            return dict(
                zip(self._pos["reduce"], vals),
                **kw,
                BLOCK_SIZE_N=_SPLIT_K_REDUCE_BLOCK_N,
            )
        (dt, out_dt, b_dt), dims, (a_l, b_l, c_l), cfg, sms, split_k = compile_key
        m, n, k, sbk, sbn, sbias = dims
        pos = (t(dt), t(dt), t(out_dt), t(b_dt) if b_dt is not None else None)
        vals = (*pos, m, n, k, k, 1, sbk, sbn, n, 1, sbias)
        kw = {
            "NUM_SMS": sms,
            "A_LARGE": a_l,
            "B_LARGE": b_l,
            "C_LARGE": c_l,
            "HAS_BIAS": b_dt is not None,
            "SEGMENTS": split_k,
        }
        return dict(zip(self._pos["persistent"], vals), **kw, **dict(cfg))

    def compile(self, compile_key: Any) -> None:
        tag = compile_key[0] if isinstance(compile_key[0], str) else "persistent"
        grid = (1,) if tag == "persistent" else (1, 1)
        fn = self._kernels[tag]
        try:
            fn.warmup(grid=grid, **self.warmup_inputs(compile_key))
        except Exception:
            name = getattr(fn, "name", None) or getattr(fn, "__name__", tag)
            logger.warning(
                "Batch-invariant matmul warmup failed for %s key %r.",
                name,
                compile_key,
                exc_info=True,
            )

    def compile_many(self, compile_keys: Iterable[Any]) -> None:
        if not (keys := list(compile_keys)):
            return
        fn = super().compile_many
        if super().supports_parallel_compile:
            try:
                compile_triton_warmup(lambda: fn(keys), len(keys))
                return
            except Exception:
                logger.warning(
                    "Async batch-invariant matmul warmup failed; retrying %d keys.",
                    len(keys),
                    exc_info=True,
                )
        fn(keys)


_MATMUL_PERSISTENT_KERNEL = BatchInvariantMatmulKernel()


def register_batch_invariant_matmul_warmup(layer: torch.nn.Module) -> None:
    if not (envs.VLLM_BATCH_INVARIANT and current_platform.is_cuda()):
        return
    w = getattr(layer, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype not in _MATMUL_DTYPES:
        return
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe
    from vllm.model_executor.layers.linear import RowParallelLinear

    vcfg = get_current_vllm_config_or_none()
    max_tok = vcfg.scheduler_config.max_num_batched_tokens if vcfg else None
    n, k = w.shape
    if n <= 0 or k <= 0 or vcfg is None or not max_tok or max_tok <= 0:
        return
    b = getattr(layer, "bias", None)
    skip = getattr(layer, "skip_bias_add", False) or (
        isinstance(layer, RowParallelLinear) and layer.tp_rank > 0
    )
    if skip or not isinstance(b, torch.Tensor) or b.ndim != 1:
        b = None
    if b is not None and (b.shape[0] not in (1, n) or b.dtype not in _MATMUL_DTYPES):
        b = None
    sbk, sbn = w.stride(1), w.stride(0)
    sbias = b.expand(n).stride(0) if b is not None else 1
    variants = [((w.dtype, w.dtype, b.dtype if b is not None else None), sbias)]
    if (
        isinstance(layer, vpe.VocabParallelEmbedding)
        and vcfg.model_config
        and _uses_triton_aten_matmul()
    ):
        hd = vcfg.model_config.head_dtype
        if hd == torch.float32 and w.dtype in (torch.bfloat16, torch.float16):
            variants.append(((w.dtype, hd, None), 1))
        elif hd in _MATMUL_DTYPES and hd != w.dtype:
            variants.append(((hd, hd, hd if b is not None else None), sbias))
    for dtypes, sb in variants:
        _MATMUL_PERSISTENT_KERNEL.register_warmup((n, k, sbk, sbn, sb), dtypes, max_tok)


@triton.jit
def bmm_kernel(
    a_ptr,  # (*, ) pointer to A, (B, M, K)
    b_ptr,  # (*, ) pointer to B, (B, K, N)
    c_ptr,  # (*, ) pointer to C, (B, M, N)
    B,  # int, batch size
    M,  # int, output rows
    N,  # int, output cols
    K,  # int, reduction dim
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    EVEN_NK: tl.constexpr,
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
):
    """Batched GEMM: (B, M, K) x (B, K, N) -> (B, M, N).

    Each program computes one (batch_idx, tile_m, tile_n) tile, accumulating
    along K in a fixed order to preserve batch invariance.
    """
    pid_b = tl.program_id(0)
    pid = tl.program_id(1)

    if pid_b >= B:
        return

    # number of tiles along M / N
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    if pid_m >= num_pid_m or pid_n >= num_pid_n:
        return

    # offs_m / offs_n: raw global row/col indices for this tile
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    # masks for valid logical rows/cols within (M, N)
    mask_m = offs_m < M  # [BLOCK_SIZE_M]
    mask_n = offs_n < N  # [BLOCK_SIZE_N]

    if A_LARGE or B_LARGE or C_LARGE:
        offs_m = offs_m.to(tl.int64)
        offs_n = offs_n.to(tl.int64)

    offs_m = tl.where(mask_m, offs_m, 0)
    offs_n = tl.where(mask_n, offs_n, 0)

    # hint for triton contiguous memory
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_SIZE_M), BLOCK_SIZE_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_SIZE_N), BLOCK_SIZE_N)

    # base pointers for current batch, shape-wise:
    #   a_batch_ptr points to A[pid_b, 0, 0]
    #   b_batch_ptr points to B[pid_b, 0, 0]
    #   c_batch_ptr points to C[pid_b, 0, 0]
    a_batch_ptr = a_ptr + pid_b * stride_ab
    b_batch_ptr = b_ptr + pid_b * stride_bb
    c_batch_ptr = c_ptr + pid_b * stride_cb

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    # number of K-blocks this tile iterates over
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    offs_k_mask = tl.arange(0, BLOCK_SIZE_K)
    offs_k = offs_k_mask.to(tl.int64) if (A_LARGE or B_LARGE) else offs_k_mask
    a_ptrs = a_batch_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_batch_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    for ki in range(k_tiles):
        if EVEN_NK:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs)
        else:
            k_valid = offs_k_mask < (K - ki * BLOCK_SIZE_K)
            a = tl.load(a_ptrs, mask=mask_m[:, None] & k_valid[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_valid[:, None] & mask_n[None, :], other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # c_m / c_n: [BLOCK_SIZE_M] / [BLOCK_SIZE_N], row/col indices for C
    c_m = offs_m
    c_n = offs_n
    if C_LARGE:
        c_m = c_m.to(tl.int64)
        c_n = c_n.to(tl.int64)

    # c_ptrs: [BLOCK_SIZE_M, BLOCK_SIZE_N]
    #   element (i, j) points to C[pid_b, c_m[i], c_n[j]]
    c_ptrs = c_batch_ptr + stride_cm * c_m[:, None] + stride_cn * c_n[None, :]
    # mask out elements that fall outside logical (M, N) range
    c_mask = mask_m[:, None] & mask_n[None, :]
    # cast FP32 accumulator back to original dtype of C
    c = accumulator.to(c_ptr.dtype.element_ty)
    tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def _softmax_kernel(
    input_ptr,
    output_ptr,
    input_row_stride,
    input_col_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    LOG: tl.constexpr = False,
):
    """Compute softmax, or log_softmax when `LOG`, along the last dimension of a
    2D tensor. Each block handles one row of the input tensor, in a fixed block
    order, so the result never depends on the row count.
    """
    # Get the row index for this block
    row_idx = tl.program_id(0).to(tl.int64)

    # Compute base pointers for input and output rows
    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    # Step 1: Find maximum value in the row for numerical stability
    max_val = -float("inf")
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(
            row_start_ptr + col_idx * input_col_stride, mask=mask, other=-float("inf")
        )

        # Update maximum
        max_val = tl.max(tl.maximum(vals, max_val))

    # Step 2: Compute sum of exp(x - max_val)
    sum_exp = 0.0
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(row_start_ptr + col_idx * input_col_stride, mask=mask, other=0.0)

        # Compute exp(x - max_val) and accumulate
        exp_vals = tl.exp(vals - max_val)
        sum_exp += tl.sum(tl.where(mask, exp_vals, 0.0))

    log_sum_exp = tl.log(sum_exp) if LOG else 0.0

    # Step 3: normalise
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(row_start_ptr + col_idx * input_col_stride, mask=mask)

        if LOG:
            output = vals - max_val - log_sum_exp
        else:
            output = tl.exp(vals - max_val) / sum_exp

        # Store results
        tl.store(output_row_start_ptr + col_idx, output, mask=mask)


def log_softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute log_softmax using Triton kernel.

    Args:
        input: Input tensor
        dim: Dimension along which to compute log_softmax
             (only -1 or last dim supported)

    Returns:
        Tensor with log_softmax applied along the specified dimension

    """
    if dim != -1 and dim != input.ndim - 1:
        raise ValueError(
            "This implementation only supports log_softmax along the last dimension"
        )

    # Flatten all dimensions except the last one
    original_shape = input.shape
    input_2d = input.reshape(-1, input.shape[-1])

    n_rows, n_cols = input_2d.shape

    # Allocate output tensor
    output = torch.empty((n_rows, n_cols), dtype=input_2d.dtype, device=input_2d.device)

    # Choose block size based on the number of columns
    BLOCK_SIZE = 1024

    # Launch kernel with one block per row
    grid = (n_rows,)
    _softmax_kernel[grid](
        input_2d,
        output,
        input_2d.stride(0),
        input_2d.stride(1),
        output.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        LOG=True,
    )
    # Reshape output back to original shape
    return output.reshape(original_shape)


def softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute softmax along the last dimension using a Triton kernel."""
    if dim != -1 and dim != input.ndim - 1:
        raise ValueError(
            "This implementation only supports softmax along the last dimension"
        )

    original_shape = input.shape
    input_2d = input.reshape(-1, input.shape[-1])
    n_rows, n_cols = input_2d.shape
    output = torch.empty((n_rows, n_cols), dtype=input_2d.dtype, device=input_2d.device)

    _softmax_kernel[(n_rows,)](
        input_2d,
        output,
        input_2d.stride(0),
        input_2d.stride(1),
        output.stride(0),
        n_cols,
        BLOCK_SIZE=1024,
    )
    return output.reshape(original_shape)


@triton.jit
def mean_kernel(
    input_ptr,
    output_ptr,
    input_stride0,
    input_stride1,
    input_stride2,
    output_stride0,
    output_stride1,
    M,  # size before reduction dim
    N,  # size of reduction dim
    K,  # size after reduction dim
    BLOCK_SIZE: tl.constexpr,
):
    """Kernel for computing mean along a single dimension.
    Input is viewed as (M, N, K) where N is the dimension being reduced.
    """
    # Program ID gives us which output element we're computing
    pid = tl.program_id(0)

    # Compute output indices
    m_idx = pid // K
    k_idx = pid % K

    # Bounds check
    if m_idx >= M or k_idx >= K:
        return

    # Accumulate sum across reduction dimension
    acc = 0.0
    for n_start in range(0, N, BLOCK_SIZE):
        n_offsets = n_start + tl.arange(0, BLOCK_SIZE)
        mask = n_offsets < N

        # Calculate input indices
        input_idx = (
            m_idx * input_stride0 + n_offsets * input_stride1 + k_idx * input_stride2
        )

        # Load and accumulate
        vals = tl.load(input_ptr + input_idx, mask=mask, other=0.0)
        acc += tl.sum(vals)

    # Compute mean and store
    mean_val = acc / N
    output_idx = m_idx * output_stride0 + k_idx * output_stride1
    tl.store(output_ptr + output_idx, mean_val)


def mean_dim(
    input: torch.Tensor,
    dim: int,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Triton implementation of torch.mean with single dimension reduction.

    Args:
        input: Input tensor
        dim: Single dimension along which to compute mean
        keepdim: Whether to keep the reduced dimension
        dtype: Output dtype. If None, uses input dtype
               (or float32 for integer inputs)

    Returns:
        Tensor with mean values along specified dimension

    """
    # Validate inputs
    assert -input.ndim <= dim < input.ndim, (
        f"Invalid dimension {dim} for tensor with {input.ndim} dimensions"
    )

    # Handle negative dim
    if dim < 0:
        dim = dim + input.ndim

    # Handle dtype
    if dtype is None:
        if input.dtype in [torch.int8, torch.int16, torch.int32, torch.int64]:
            dtype = torch.float32
        else:
            dtype = input.dtype

    # Convert input to appropriate dtype if needed
    if input.dtype != dtype:
        input = input.to(dtype)

    # Get input shape and strides
    shape = list(input.shape)

    # Calculate dimensions for kernel
    M = 1
    for i in range(dim):
        M *= shape[i]

    N = shape[dim]

    K = 1
    for i in range(dim + 1, len(shape)):
        K *= shape[i]

    # Reshape input to 3D view (M, N, K)
    input_3d = input.reshape(M, N, K)

    # Create output shape
    if keepdim:
        output_shape = shape.copy()
        output_shape[dim] = 1
    else:
        output_shape = shape[:dim] + shape[dim + 1 :]

    # Create output tensor
    output = torch.empty(output_shape, dtype=dtype, device=input.device)

    # Reshape output for kernel
    output_2d = output.reshape(M, 1, K).squeeze(1) if keepdim else output.reshape(M, K)

    # Launch kernel
    grid = (M * K,)
    BLOCK_SIZE = 1024

    mean_kernel[grid](
        input_3d,
        output_2d,
        input_3d.stride(0),
        input_3d.stride(1),
        input_3d.stride(2),
        output_2d.stride(0),
        output_2d.stride(1) if output_2d.ndim > 1 else 0,
        M,
        N,
        K,
        BLOCK_SIZE,
    )

    return output


def mm_batch_invariant(a, b, bias=None):
    if a.device.type == "xpu":
        # The descriptor kernel reads the bias at unit stride.
        if bias is not None:
            bias = bias.contiguous()
        return matmul_descriptor_persistent(a, b, bias=bias)
    return matmul_persistent(a, b, bias=bias)


def mm_dtype_batch_invariant(a, b, out_dtype, *, out=None):
    # Same dtype checks as ATen's CUDA mm.dtype / mm.dtype_out.
    if a.dtype != b.dtype:
        raise RuntimeError("input dtypes must be the same")
    if out_dtype != a.dtype and not (
        out_dtype == torch.float32 and a.dtype in (torch.float16, torch.bfloat16)
    ):
        raise RuntimeError(
            "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs"
        )
    if out is not None and out.dtype != out_dtype:
        raise RuntimeError(
            "out_dtype must be the same as the dtype of the provided out tensor"
        )
    result = matmul_persistent(a, b, out_dtype=out_dtype)
    return result if out is None else out.copy_(result)


def matmul_batch_invariant(a, b, *, out=None):
    # torch.matmul can handle various dimensions
    # For 2D x 2D, it's the same as mm
    if a.ndim == 2 and b.ndim == 2:
        result = mm_batch_invariant(a, b)
        if out is not None:
            out.copy_(result)
            return out
        return result
    elif b.ndim == 2:
        # Handle ND x 2D: Common for linear layers
        # (..., batch, seq, hidden) @ (hidden, out) -> (..., batch, seq, out)
        batch_dims = a.shape[:-1]
        hidden = a.shape[-1]
        out_dim = b.shape[-1]
        a_2d = a.reshape(-1, hidden)
        result_2d = mm_batch_invariant(a_2d, b)
        result = result_2d.reshape(batch_dims + (out_dim,))
        if out is not None:
            out.copy_(result)
            return out
        return result
    elif a.ndim >= 2 and b.ndim >= 3:
        # Generic handler for 2D x ND and ND x ND (except 1D)
        # Broadcast dims to ensure both matrices have the same shape
        # If 2D x ND, then unsqueeze to add a dim to a
        if a.ndim == 2:
            a = a.unsqueeze(0)
        broadcast_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        a = a.expand(broadcast_shape + a.shape[-2:])
        b = b.expand(broadcast_shape + b.shape[-2:])
        batch_dim = math.prod(broadcast_shape)
        # Reuse broadcast shape to get all dims except mm dims
        a_3d = a.reshape(batch_dim, a.shape[-2], a.shape[-1])
        b_3d = b.reshape(batch_dim, b.shape[-2], b.shape[-1])
        # Do batched matmul
        result_3d = bmm_batch_invariant(a_3d, b_3d)
        # Reshape back to [broadcast_shape, seq_a, seq_b]
        result = result_3d.reshape(broadcast_shape + (a.shape[-2], b.shape[-1]))
        if out is not None:
            out.copy_(result)
            return out
        return result
    else:
        raise ValueError(
            f"matmul_batch_invariant requires both inputs be at least 2D "
            f"got shapes {a.shape} and {b.shape}"
        )


def bmm_batch_invariant(a, b, *, out=None):
    # Batched matrix multiply: (B, M, K) x (B, K, N) -> (B, M, N)
    if not (a.ndim == 3 and b.ndim == 3):
        raise ValueError(
            f"bmm_batch_invariant expects 3D tensors, "
            f"got shapes {a.shape} and {b.shape}"
        )

    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"Batch dimensions of tensors must match, "
            f"but got {a.shape[0]} and {b.shape[0]}."
        )
    if a.shape[2] != b.shape[1]:
        raise ValueError(
            f"Incompatible inner dimensions for matmul: got {a.shape} and {b.shape}."
        )
    if a.dtype != b.dtype:
        raise ValueError(f"Incompatible dtypes: got {a.dtype} and {b.dtype}.")

    B, M, K = a.shape
    _, _, N = b.shape
    dtype = a.dtype

    if out is None:
        c = torch.empty((B, M, N), device=a.device, dtype=dtype)
    else:
        assert out.shape == (B, M, N), "out tensor has incorrect shape"
        assert out.dtype == dtype and out.device == a.device, "out tensor mismatch"
        c = out

    if not _BLOCK_SIZES_RESOLVED:
        _resolve_block_sizes()
    configs = {
        torch.bfloat16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": _fp16_block_size_n,
            "BLOCK_SIZE_K": 64,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float32: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": _fp32_block_size_n if N == 1 else 128,
            "BLOCK_SIZE_K": 32,
            "num_stages": _fp32_num_stages if N == 1 else 3,
            "num_warps": 8,
        },
    }

    cfg = configs[dtype]
    if current_platform.is_cuda() and M > 0:
        # Keep BLOCK_SIZE_K fixed so each element's K-reduction order is
        # invariant across (BLOCK_SIZE_M, BLOCK_SIZE_N, num_warps) choices.
        block_m = 16
        while block_m < min(M, 128):
            block_m *= 2
        num_sms = _NUM_SMS if _NUM_SMS > 0 else num_compute_units(a.device.index)
        num_pid_m = triton.cdiv(M, block_m)
        block_n = cfg["BLOCK_SIZE_N"]
        while block_n > 32 and (
            block_n // 2 >= N or B * num_pid_m * triton.cdiv(N, block_n // 2) <= num_sms
        ):
            block_n //= 2
        cfg["BLOCK_SIZE_M"] = block_m
        cfg["BLOCK_SIZE_N"] = block_n
        if block_m <= 64 and block_n <= 64:
            cfg["num_warps"] = 4
        max_sum = 192 if B * num_pid_m * triton.cdiv(N, block_n) <= num_sms else 128
        if (
            dtype != torch.float32
            and cfg["BLOCK_SIZE_K"] * 3 < K
            and block_m + block_n <= max_sum
        ):
            cfg["num_stages"] = 4
    # grid = (B, num_tiles_per_matrix)
    grid = (
        B,
        triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),
    )

    bmm_kernel[grid](
        a,
        b,
        c,
        B,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        EVEN_NK=(N % cfg["BLOCK_SIZE_N"] == 0) and (K % cfg["BLOCK_SIZE_K"] == 0),
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        **cfg,
    )

    return c


def _addmm_fused_bias(bias, beta, alpha, n):
    # The kernel adds bias into its fp32 accumulator indexed by output column,
    # so it can only absorb a row vector of width n, unscaled by alpha.
    if beta == 0 or alpha != 1:
        return None
    if bias.dim() != 1 or bias.shape[0] != n:
        return None
    # fp32 keeps the scaling exact; the kernel casts the bias to fp32 anyway.
    return bias if beta == 1 else bias.float() * beta


def _addmm_impl(bias, a, b, beta, alpha, out):
    fused_bias = _addmm_fused_bias(bias, beta, alpha, b.shape[1])
    result = mm_batch_invariant(a, b, bias=fused_bias)
    if fused_bias is None:
        if alpha != 1:
            result = result * alpha
        if beta != 0:
            result = result + (bias if beta == 1 else beta * bias)
    if out is None:
        return result
    return out.copy_(result)


def addmm_batch_invariant(bias, a, b, *, beta=1, alpha=1):
    return _addmm_impl(bias, a, b, beta, alpha, None)


# Inductor lowers mm/addmm/bmm to ``extern_kernels.<op>(..., out=buf)``, which
# dispatches the ``.out`` overload rather than the default one. Registering only
# the default leaves the compiled path on the vendor GEMM, so a compiled
# ``torch.addmm`` is batch variant while the eager one is not.


def mm_out_batch_invariant(a, b, *, out):
    return matmul_batch_invariant(a, b, out=out)


def addmm_out_batch_invariant(bias, a, b, *, beta=1, alpha=1, out):
    return _addmm_impl(bias, a, b, beta, alpha, out)


def bmm_out_batch_invariant(a, b, *, out):
    return bmm_batch_invariant(a, b, out=out)


def _log_softmax_batch_invariant(input, dim, _half_to_float):
    if _half_to_float:
        return log_softmax(input.float(), dim=dim)
    return log_softmax(input, dim=dim)


def softmax_batch_invariant(input, dim, half_to_float=False):
    if half_to_float:
        input = input.float()
    if dim == -1 or dim == input.ndim - 1:
        return softmax(input, dim=-1)

    # Off the last dimension this falls back to torch ops, whose reduction split
    # depends on the tensor shape.
    input_max = torch.amax(input, dim=dim, keepdim=True)
    # First subtract max for numerical stability (standard practice)
    input = input - input_max
    exp_x = torch.exp(input)
    sum_exp_x = torch.sum(exp_x, dim=dim, keepdim=True)
    return exp_x / sum_exp_x


def mean_batch_invariant(input, dim, keepdim=False, dtype: torch.dtype | None = None):
    assert dtype is None or dtype == torch.float32, f"unsupported dtype: {dtype}"

    result = input.to(torch.float32)

    if len(dim) == 0:
        dim = [i for i in range(len(input.shape))]

    # Sort dimensions to reduce from largest to smallest to handle shifting dims
    # during iterative reduction.
    sorted_dims = sorted([d % input.ndim for d in dim], reverse=True)

    # Iteratively apply a deterministic mean.
    for d in sorted_dims:
        result = mean_dim(result, dim=d, keepdim=True)

    if not keepdim:
        # Squeeze the reduced dimensions.
        for d in sorted_dims:
            result = result.squeeze(d)

    return result if dtype is not None else result.to(input.dtype)


@triton.jit
def _rms_norm_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    """Compute RMS normalization along the last dimension of a 2D tensor.
    RMS Norm: y = x / sqrt(mean(x^2) + eps) * weight
    Each block handles one row of the input tensor.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    # Step 1: Compute sum of squares in float32 to avoid overflow
    sum_sq = tl.zeros([1], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        # Convert to float32 for accumulation to prevent overflow
        vals_f32 = vals.to(tl.float32)
        sq_vals = vals_f32 * vals_f32
        sum_sq += tl.sum(tl.where(mask, sq_vals, 0.0))

    # Step 2: Compute RMS (root mean square) in float32
    mean_sq = sum_sq / n_cols
    rms = tl.sqrt(mean_sq + eps)
    inv_rms = 1.0 / rms

    # Step 3: Normalize and apply weight
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        # Compute in float32 then convert back to input dtype
        vals_f32 = vals.to(tl.float32)
        output_f32 = vals_f32 * inv_rms
        if HAS_WEIGHT:
            weight = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
            output_f32 = output_f32 * weight.to(tl.float32)
        output = output_f32.to(vals.dtype)
        tl.store(output_row_start_ptr + col_idx, output, mask=mask)


def rms_norm_batch_invariant(
    input: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute RMS normalization using Triton kernel.

    Args:
        input: Input tensor of shape (..., hidden_size)
        weight: Weight tensor of shape (hidden_size,), or None to skip the
            per-channel multiply (`RMSNorm(has_weight=False)`)
        eps: Small constant for numerical stability
        residual: Optional residual tensor fused into the normalization path

    Returns:
        RMS normalized tensor, or `(output, residual_out)` when `residual`
        is provided

    """
    if residual is not None:
        assert input.shape == residual.shape, (
            f"Input shape {input.shape} must match residual shape {residual.shape}"
        )
        import vllm._custom_ops as ops

        ops.fused_add_rms_norm(input, residual, weight, eps)
        return input, residual

    if weight is not None:
        assert weight.dim() == 1, "Weight must be 1-dimensional"
        assert input.shape[-1] == weight.shape[0], (
            f"Input last dimension ({input.shape[-1]}) must match "
            f"weight dimension ({weight.shape[0]})"
        )
        weight = weight.contiguous()

    # Flatten all dimensions except the last one
    original_shape = input.shape
    input_2d = input.reshape(-1, input.shape[-1])
    input_2d = input_2d.contiguous()

    n_rows, n_cols = input_2d.shape

    output = torch.empty_like(input_2d)
    BLOCK_SIZE = 1024
    grid = (n_rows,)
    _rms_norm_kernel[grid](
        input_2d,
        weight if weight is not None else input_2d,
        output,
        input_2d.stride(0),
        output.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        HAS_WEIGHT=weight is not None,
    )
    return output.reshape(original_shape)


@triton.jit
def _layer_norm_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    mean_ptr,
    rstd_ptr,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """LayerNorm over the last dim of a contiguous 2D tensor, one program per
    row, fixed reduction order, so a row's result does not depend on how many
    rows are in the batch."""
    row_idx = tl.program_id(0).to(tl.int64)
    row_ptr = input_ptr + row_idx * n_cols
    out_ptr = output_ptr + row_idx * n_cols

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        acc += tl.load(row_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(acc, axis=0) / n_cols

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        x = tl.load(row_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
        d = tl.where(mask, x - mean, 0.0)
        acc += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(acc, axis=0) / n_cols + eps)
    tl.store(mean_ptr + row_idx, mean)
    tl.store(rstd_ptr + row_idx, rstd)

    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        x = tl.load(row_ptr + col_idx, mask=mask, other=0.0)
        y = (x.to(tl.float32) - mean) * rstd
        if HAS_WEIGHT:
            y = y * tl.load(weight_ptr + col_idx, mask=mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(bias_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + col_idx, y.to(x.dtype), mask=mask)


def native_layer_norm_batch_invariant(input, normalized_shape, weight, bias, eps):
    """Batch-invariant replacement for `aten::native_layer_norm`.
    Returns `(output, mean, rstd)` like the native op; mean/rstd are fp32."""
    n_norm = len(normalized_shape)
    n_cols = math.prod(normalized_shape)
    x = input.contiguous().reshape(-1, n_cols)
    n_rows = x.shape[0]
    out = torch.empty_like(x)
    mean = torch.empty(n_rows, dtype=torch.float32, device=x.device)
    rstd = torch.empty(n_rows, dtype=torch.float32, device=x.device)
    if n_rows > 0:
        _layer_norm_kernel[(n_rows,)](
            x,
            weight.contiguous() if weight is not None else x,
            bias.contiguous() if bias is not None else x,
            out,
            mean,
            rstd,
            n_cols,
            eps,
            BLOCK_SIZE=1024,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
        )
    stat_shape = tuple(input.shape[: input.dim() - n_norm]) + (1,) * n_norm
    return out.reshape(input.shape), mean.reshape(stat_shape), rstd.reshape(stat_shape)


def linear_batch_invariant(input, weight, bias=None):
    if bias is not None:
        bias = bias.expand(weight.shape[0])
    output = mm_batch_invariant(
        input.reshape(-1, input.shape[-1]), weight.t(), bias=bias
    )
    return output.view(*input.shape[:-1], output.shape[-1])


def dequantize_gptq_weight(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    num_bits: int,
    group_size: int,
    zero_bias: int,
) -> torch.Tensor:
    """Unpack a symmetric GPTQ weight (no act-order) to `scales.dtype`.

    `qweight` is in the checkpoint layout: `[K // pack_factor, N]` int32
    with `pack_factor` consecutive input rows packed into each element,
    lowest bits first. Returns `(q - zero_bias) * scale` of shape `[K, N]`.
    """
    packed_rows, output_size = qweight.shape
    pack_factor = 32 // num_bits
    input_size = packed_rows * pack_factor
    if group_size == -1:
        group_size = input_size
    num_groups = input_size // group_size
    assert scales.shape == (num_groups, output_size), (
        f"Unexpected GPTQ scales shape {tuple(scales.shape)} for "
        f"K={input_size}, N={output_size}, group_size={group_size}"
    )

    shifts = (
        torch.arange(pack_factor, device=qweight.device, dtype=torch.int32) * num_bits
    )
    mask = (1 << num_bits) - 1
    unpacked = (qweight.unsqueeze(1) >> shifts.view(1, -1, 1)) & mask
    weight = unpacked.to(scales.dtype) - zero_bias
    weight = weight.view(num_groups, group_size, output_size) * scales.unsqueeze(1)
    return weight.view(input_size, output_size)


def gptq_linear_batch_invariant(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    num_bits: int,
    group_size: int,
    zero_bias: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """GPTQ linear without Marlin: the Marlin GEMM picks its tiling and K-split
    from the number of tokens, so dequantize the checkpoint weight and use the
    batch-invariant matmul instead."""
    weight = dequantize_gptq_weight(
        qweight,
        scales,
        num_bits=num_bits,
        group_size=group_size,
        zero_bias=zero_bias,
    )
    output = matmul_batch_invariant(x, weight.to(x.dtype))
    if bias is not None:
        output.add_(bias)
    return output


@triton.jit
def _fixed_order_sum_kernel(
    src_ptr,  # (WORLD_SIZE, numel) gathered contributions, rank-major
    out_ptr,  # (numel,)
    numel,
    stride_rank,
    WORLD_SIZE,
    BLOCK_SIZE: tl.constexpr,
    LARGE: tl.constexpr,
):
    """Sum `WORLD_SIZE` contributions in ascending rank order.

    Keep `WORLD_SIZE` as a runtime loop bound rather than `tl.constexpr` so LLVM
    does not reorder unrolled fp16/bf16 additions across vectorization widths.
    """
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
        stride_rank = stride_rank.to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    acc_dtype = tl.float64 if src_ptr.dtype.element_ty == tl.float64 else tl.float32
    acc = tl.load(src_ptr + offs, mask=mask, other=0.0).to(acc_dtype)
    for r in range(1, WORLD_SIZE):
        vals = tl.load(src_ptr + r * stride_rank + offs, mask=mask, other=0.0)
        acc += vals.to(acc_dtype)

    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def all_reduce_batch_invariant(
    input_: torch.Tensor,
    group: "torch.distributed.ProcessGroup | None" = None,
    pynccl_comm: Any = None,
) -> torch.Tensor:
    """Sum all-reduce whose result does not depend on the message size.

    Library all-reduces (NCCL/RCCL) pick their algorithm, channel count and chunk
    boundaries from the message size, so the order in which a given element's
    contributions are summed changes with the number of tokens in the batch.

    Instead, all-gather the contributions -- pure data movement, so bitwise
    reproducible at any size -- and reduce them with `_fixed_order_sum_kernel`.
    Pass `pynccl_comm` on CUDA for CUDA-graph-capturable `all_gather`.
    """
    use_pynccl = pynccl_comm is not None and not pynccl_comm.disabled
    world_size = pynccl_comm.world_size if use_pynccl else dist.get_world_size(group)
    if world_size == 1:
        return input_

    x = input_.contiguous()
    numel = x.numel()
    if numel == 0:
        return x.clone()
    gathered = torch.empty((world_size, numel), dtype=x.dtype, device=x.device)
    if use_pynccl:
        pynccl_comm.all_gather(gathered, x.view(-1))
    else:
        dist.all_gather_into_tensor(gathered, x.view(-1), group=group)

    out = torch.empty_like(x)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(numel, BLOCK_SIZE),)
    _fixed_order_sum_kernel[grid](
        gathered,
        out.view(-1),
        numel,
        numel,
        WORLD_SIZE=world_size,
        BLOCK_SIZE=BLOCK_SIZE,
        LARGE=gathered.numel() > 2**31,
    )
    return out


def reduce_scatter_batch_invariant(
    input_: torch.Tensor,
    group: "torch.distributed.ProcessGroup | None" = None,
    sizes: list[int] | None = None,
    pynccl_comm: Any = None,
) -> torch.Tensor:
    """Sum reduce-scatter over dim 0 whose result does not depend on the size.

    `ncclReduceScatter` picks its chunking from the message size just as
    `ncclAllReduce` does. Route around it the same way
    `all_reduce_batch_invariant` does: an all-to-all sends rank `d` exactly
    the rows it owns from every rank -- pure data movement, so bitwise
    reproducible however the library chunks it -- and lands them rank-major,
    which is the layout `_fixed_order_sum_kernel` already consumes.

    `sizes` (the reduce-scatterv case) changes only *which* rows a rank
    receives, never how the received contributions are summed, so variable
    shard sizes are invariant for the same reason.

    Args:
        input_: Contiguous full-size input; dim 0 is the scattered axis.
        group: Process group, defaults to the world group.
        sizes: Per-rank row counts. Uniform split when `None`.
        pynccl_comm: Optional PyNcclCommunicator for CUDA-graph-capturable
            `all_to_all_single` on CUDA.

    Returns:
        This rank's shard of the sum.

    """
    world_size = (
        pynccl_comm.world_size
        if pynccl_comm is not None
        else dist.get_world_size(group)
    )
    if world_size == 1:
        return input_

    x = input_.contiguous()
    if sizes is None:
        assert x.shape[0] % world_size == 0
        sizes = [x.shape[0] // world_size] * world_size
    else:
        assert len(sizes) == world_size
        assert x.shape[0] == sum(sizes)

    rank = pynccl_comm.rank if pynccl_comm is not None else dist.get_rank(group)
    rows = sizes[rank]
    out = torch.empty((rows, *x.shape[1:]), dtype=x.dtype, device=x.device)
    if x.shape[0] == 0:
        return out
    recv = torch.empty(
        (world_size * rows, *x.shape[1:]), dtype=x.dtype, device=x.device
    )
    # Every rank takes part even when its own shard is empty: it still has rows
    # to send to the others.
    if pynccl_comm is not None:
        pynccl_comm.all_to_all_single(
            recv,
            x,
            output_split_sizes=[rows] * world_size,
            input_split_sizes=sizes,
        )
    else:
        dist.all_to_all_single(
            recv,
            x,
            output_split_sizes=[rows] * world_size,
            input_split_sizes=sizes,
            group=group,
        )

    numel = out.numel()
    if numel == 0:
        return out
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(numel, BLOCK_SIZE),)
    _fixed_order_sum_kernel[grid](
        recv.view(-1),
        out.view(-1),
        numel,
        numel,
        WORLD_SIZE=world_size,
        BLOCK_SIZE=BLOCK_SIZE,
        LARGE=recv.numel() > 2**31,
    )
    return out


_batch_invariant_MODE = False
_batch_invariant_LIB = None
_fp16_block_size_n = 256
_fp32_block_size_n = 128
_fp32_num_stages = 3
_BLOCK_SIZES_RESOLVED = False
_NUM_SMS: int = 0


def _resolve_block_sizes():
    """Size the tiles to the shared memory, to avoid triton OutOfResources.

    Runs when the mode is enabled, or on first use by a caller that never
    enables it, such as a kernel unit test.
    """
    global _fp16_block_size_n, _fp32_block_size_n, _fp32_num_stages
    global _BLOCK_SIZES_RESOLVED, _NUM_SMS
    _BLOCK_SIZES_RESOLVED = True
    if not current_platform.is_cuda_alike():
        return
    if current_platform.is_cuda():
        _NUM_SMS = num_compute_units()
    if get_max_shared_memory_bytes() > 106496:
        _fp16_block_size_n = 256
        _fp32_block_size_n = 128
        _fp32_num_stages = 3
    else:
        _fp16_block_size_n = 128
        # SM89 N=1 fp32 128/stages=3 compiles to 131072B (>101376).
        # Only N=1 OORs; keep 128/stages=3 for every other N.
        _fp32_block_size_n = 32
        _fp32_num_stages = 2


def enable_batch_invariant_mode():
    global _batch_invariant_MODE, _batch_invariant_LIB
    global _fp16_block_size_n, _fp32_block_size_n, _fp32_num_stages
    global _NUM_SMS

    if _batch_invariant_MODE:
        return

    _batch_invariant_MODE = True
    _batch_invariant_LIB = torch.library.Library("aten", "IMPL")

    key = current_platform.dispatch_key
    if current_platform.is_cuda_alike():
        if _uses_triton_aten_matmul():
            # Neither cuBLASLt on SM80 (Ampere) nor hipBLASLt can be made batch
            # invariant; install the triton persistent matmul overrides for
            # mm/addmm/matmul/linear.
            _batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, key)
            _batch_invariant_LIB.impl("aten::mm.dtype", mm_dtype_batch_invariant, key)
            _batch_invariant_LIB.impl(
                "aten::mm.dtype_out", mm_dtype_batch_invariant, key
            )
            _batch_invariant_LIB.impl("aten::addmm", addmm_batch_invariant, key)
            _batch_invariant_LIB.impl("aten::mm.out", mm_out_batch_invariant, key)
            _batch_invariant_LIB.impl("aten::addmm.out", addmm_out_batch_invariant, key)
            _batch_invariant_LIB.impl("aten::matmul", matmul_batch_invariant, key)
            _batch_invariant_LIB.impl("aten::linear", linear_batch_invariant, key)
        else:
            # Hopper (SM90) and Blackwell (SM100): aten matmuls are not
            # overridden here; the cuBLAS workspace config below disables
            # split-k. That alone does not make cuBLAS batch invariant for
            # every shape (e.g. narrow MoE router projections), so unquantized
            # Linear layers use the Triton linear_batch_invariant on every
            # CUDA device (see #35404).
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            os.environ["CUBLASLT_WORKSPACE_SIZE"] = "1"

        _resolve_block_sizes()
    elif current_platform.is_xpu():
        # Tensor descriptors need a global-memory allocator; must be set outside
        # torch.compile regions (triton.set_allocator modifies global state).
        def _triton_alloc_fn(size: int, alignment: int, stream: int | None):
            return torch.empty(size, device="xpu", dtype=torch.int8)

        triton.set_allocator(_triton_alloc_fn)

        _NUM_SMS = num_compute_units(0)
        _batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::addmm", addmm_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::mm.out", mm_out_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::addmm.out", addmm_out_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::matmul", matmul_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::linear", linear_batch_invariant, key)
        # Native XPU layer_norm changes its reduction once a call has >= 256
        # rows (seen on torch 2.14), so a row's result depends on batch size.
        _batch_invariant_LIB.impl(
            "aten::native_layer_norm", native_layer_norm_batch_invariant, key
        )

        _fp16_block_size_n = 128

    # Native mean can change reduction order with the row count on XPU too.
    _batch_invariant_LIB.impl("aten::mean.dim", mean_batch_invariant, key)

    # Softmax, log_softmax, and bmm are already batch-invariant on XPU
    # (oneDNN backend produces bitwise-identical results regardless of batch
    # context). Only register these overrides on CUDA where they are needed.
    if not current_platform.is_xpu():
        _batch_invariant_LIB.impl(
            "aten::_log_softmax", _log_softmax_batch_invariant, key
        )
        _batch_invariant_LIB.impl("aten::softmax", softmax_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::_softmax", softmax_batch_invariant, key)
        # torch 2.12+ registers a built-in Triton bmm kernel for CUDA
        # (torch._native.ops.bmm_outer_product), so we need allow_override
        # to replace it at the dispatcher level.
        _batch_invariant_LIB.impl(
            "aten::bmm", bmm_batch_invariant, key, allow_override=True
        )
        _batch_invariant_LIB.impl(
            "aten::bmm.out", bmm_out_batch_invariant, key, allow_override=True
        )

    reduced_precision_val = (False, False)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
        reduced_precision_val
    )
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
        reduced_precision_val
    )
    if current_platform.is_cuda():
        torch.backends.cuda.preferred_blas_library(backend="cublaslt")


def override_envs_for_invariance():
    os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    if current_platform.is_rocm():
        # The skinny GEMMs pick their split of K from the batch size.
        os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] = "0"
        # MIOpen's split-K forward conv solver accumulates with atomics.
        # TODO: Replace with torch.backends.cudnn.deterministic = True once the
        # ROCm base image is on ROCm 10.3; on 10.0, MIOpen's deterministic mode
        # finds no solver for some forward convs.
        os.environ["MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS_NHWC"] = "0"
    else:
        # NCCL determinism settings. NCCL keeps the launch mode process-wide, so,
        # unlike the pins below, it also applies to communicators shared with other
        # processes.
        os.environ["NCCL_LAUNCH_MODE"] = "GROUP"
        pin_nccl_env(
            {
                "NCCL_COLLNET_ENABLE": "0",
                "NCCL_NVLS_ENABLE": "0",
                "NCCL_P2P_NET_DISABLE": "1",
                "NCCL_MIN_NCHANNELS": "1",
                "NCCL_MAX_NCHANNELS": "1",
                "NCCL_PROTO": "Simple",
                # NCCL >= 2.31 zero-fills the algorithm table of every collective
                # when NCCL_ALGO is set and re-enables only the named ones; together
                # with the NCCL_PROTO above, collectives not named here end up with
                # no algorithm and fail with ncclInvalidUsage. Re-enable Ring and
                # Tree for all collectives, then pin AllReduce to Tree.
                "NCCL_ALGO": "ring,tree;allreduce:tree",
                "NCCL_NTHREADS": "1",
                "NCCL_SOCKET_NTHREADS": "1",
            }
        )

    # torch.compile settings
    os.environ["VLLM_USE_AOT_COMPILE"] = "0"
    import torch._inductor.config as inductor_config

    if hasattr(inductor_config, "batch_invariant"):
        inductor_config.batch_invariant = True


def init_batch_invariance():
    # this will hit all the csrc overrides as well
    if envs.VLLM_BATCH_INVARIANT:
        resolve_tuned_matmul_configs()
        override_envs_for_invariance()
        enable_batch_invariant_mode()

        # Disable TF32 for batch invariance - it causes non-deterministic rounding
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cudnn.rnn.fp32_precision = "ieee"
