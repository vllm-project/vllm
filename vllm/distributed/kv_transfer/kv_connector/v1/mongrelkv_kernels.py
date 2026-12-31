# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Python / Triton GPU staging, dequantization, and batched KV scatter
kernels for MongrelKVConnector (zero C++/HIP compilation; overlay-compatible).

All kernels enforce ``spec/SECURITY.md §3.3-3.4`` finiteness and canonical
``Int8Group32`` invariants fail-closed before any live KV cache mutation, and
provide exact PyTorch CPU fallbacks so unit tests verify identical semantics on
CPU-only environments.
"""

from __future__ import annotations

import threading
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mongrelkv_page import (
    HYBRID_RECURRENT_GROUP_SIZE,
    MongrelKVCodecError,
)
from vllm.triton_utils import HAS_TRITON, tl, triton

_SLAB_ALIGN_BYTES: int = 16
# Conservative FP16 scale thresholds below which |q * scale| < 65504 (max FP16).
_FP16_SAFE_SCALE_INT8: float = 511.0
_FP16_SAFE_SCALE_INT4: float = 8187.0


def _align_up(n: int, align: int = _SLAB_ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


class StagingSlabPool:
    """Bounded ring of reusable pinned host + device ``uint8`` staging slabs.

    Eliminates per-layer ``torch.empty(..., pin_memory=True)`` allocation storms
    and synchronous unpinned H2D bounce copies. Each slot is guarded by a CUDA /
    HIP event recorded immediately after its async H2D transfer so host bytes
    are never overwritten while DMA is still in flight, without blocking on
    unrelated compute unless the ring wraps around before DMA finishes.
    """

    def __init__(
        self,
        *,
        max_slab_bytes: int = 64 * 1024 * 1024,
        num_slabs: int = 2,
    ) -> None:
        if max_slab_bytes < 0:
            raise ValueError(f"max_slab_bytes must be >= 0, got {max_slab_bytes}")
        if num_slabs < 1:
            raise ValueError(f"num_slabs must be >= 1, got {num_slabs}")
        self._max_slab_bytes = max_slab_bytes
        self._num_slabs = num_slabs
        self._lock = threading.Lock()
        self._cursor = 0
        self._host_slabs: list[torch.Tensor | None] = [None] * num_slabs
        self._dev_slabs: list[torch.Tensor | None] = [None] * num_slabs
        self._dev_slab_devices: list[torch.device | None] = [None] * num_slabs
        self._events: list[Any] = [None] * num_slabs
        self.reuse_hits: int = 0
        self.alloc_count: int = 0

    def clear(self) -> None:
        with self._lock:
            for i in range(self._num_slabs):
                self._host_slabs[i] = None
                self._dev_slabs[i] = None
                self._dev_slab_devices[i] = None
                self._events[i] = None
            self._cursor = 0

    def copy_chunks_to_device(
        self,
        chunks: Sequence[bytes | bytearray | memoryview | np.ndarray],
        device: torch.device,
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Pack raw byte buffers into one aligned contiguous host slab, issue a
        single non-blocking H2D transfer, and return ``(dev_u8, spans)`` where
        ``spans[i] = (offset, length)`` indexes ``dev_u8``."""
        views: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        offset = 0
        for chunk in chunks:
            if isinstance(chunk, np.ndarray):
                arr = np.ascontiguousarray(chunk).view(np.uint8).reshape(-1)
            else:
                arr = np.frombuffer(chunk, dtype=np.uint8)
            nbytes = int(arr.size)
            spans.append((offset, nbytes))
            views.append(arr)
            offset = _align_up(offset + nbytes)

        total_bytes = offset
        if total_bytes == 0:
            return torch.empty(0, dtype=torch.uint8, device=device), spans

        use_cuda = device.type == "cuda"
        with self._lock:
            if total_bytes <= self._max_slab_bytes and self._max_slab_bytes > 0:
                slot = self._cursor
                self._cursor = (self._cursor + 1) % self._num_slabs
                ev = self._events[slot]
                if ev is not None and use_cuda and not ev.query():
                    ev.synchronize()

                host_slab = self._host_slabs[slot]
                dev_slab = self._dev_slabs[slot]
                same_dev = self._dev_slab_devices[slot] == device
                if (
                    host_slab is None
                    or host_slab.numel() < total_bytes
                    or (use_cuda and not host_slab.is_pinned())
                    or dev_slab is None
                    or dev_slab.numel() < total_bytes
                    or not same_dev
                ):
                    alloc_size = min(
                        self._max_slab_bytes,
                        max(total_bytes, _align_up(total_bytes, 4096)),
                    )
                    host_slab = torch.empty(
                        alloc_size,
                        dtype=torch.uint8,
                        pin_memory=use_cuda,
                    )
                    dev_slab = torch.empty(
                        alloc_size,
                        dtype=torch.uint8,
                        device=device,
                    )
                    self._host_slabs[slot] = host_slab
                    self._dev_slabs[slot] = dev_slab
                    self._dev_slab_devices[slot] = device
                    self.alloc_count += 1
                else:
                    self.reuse_hits += 1

                host_np = host_slab[:total_bytes].numpy()
                for arr, (off, nbytes) in zip(views, spans, strict=True):
                    if nbytes > 0:
                        host_np[off : off + nbytes] = arr
                dev_view = dev_slab[:total_bytes]
                dev_view.copy_(host_slab[:total_bytes], non_blocking=use_cuda)
                if use_cuda:
                    ev = self._events[slot]
                    if ev is None:
                        ev = torch.cuda.Event()
                        self._events[slot] = ev
                    ev.record()
                return dev_view, spans

        # Oversized single transfer fallback: bounded pool does not retain it.
        host_tmp = torch.empty(total_bytes, dtype=torch.uint8, pin_memory=use_cuda)
        host_np = host_tmp.numpy()
        for arr, (off, nbytes) in zip(views, spans, strict=True):
            if nbytes > 0:
                host_np[off : off + nbytes] = arr
        dev_tmp = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        dev_tmp.copy_(host_tmp, non_blocking=use_cuda)
        self.alloc_count += 1
        return dev_tmp, spans


# ---------------------------------------------------------------------------
# Pure-Python Triton GPU Dequantization Kernels
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _dequant_int8_g32_kv_kernel(
    k_q_ptr,  # [N_GROUPS, 32] int8
    k_s_ptr,  # [N_GROUPS] float16
    v_q_ptr,  # [N_GROUPS, 32] int8
    v_s_ptr,  # [N_GROUPS] float16
    out_ptr,  # [N_ROWS, 2 * HEAD_DIM] target dtype
    n_rows,
    HEAD_DIM: tl.constexpr,
    GROUPS_PER_HEAD: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total_groups = n_rows * GROUPS_PER_HEAD
    g_offs = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
    g_mask = g_offs < total_groups

    row_idx = g_offs // GROUPS_PER_HEAD
    g_in_head = g_offs % GROUPS_PER_HEAD

    elem = tl.arange(0, 32)
    q_idx = g_offs[:, None] * 32 + elem[None, :]
    q_mask = g_mask[:, None]

    ks = tl.load(k_s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
    kq = tl.load(k_q_ptr + q_idx, mask=q_mask, other=0).to(tl.float32)
    k_val = kq * ks[:, None]

    vs = tl.load(v_s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
    vq = tl.load(v_q_ptr + q_idx, mask=q_mask, other=0).to(tl.float32)
    v_val = vq * vs[:, None]

    out_k_idx = (
        row_idx[:, None] * (2 * HEAD_DIM) + g_in_head[:, None] * 32 + elem[None, :]
    )
    out_v_idx = out_k_idx + HEAD_DIM
    tl.store(out_ptr + out_k_idx, k_val, mask=q_mask)
    tl.store(out_ptr + out_v_idx, v_val, mask=q_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dequant_int4_g32_kv_kernel(
    k_p_ptr,  # [N_GROUPS, 16] int8 (packed two signed int4 nibbles per byte)
    k_s_ptr,  # [N_GROUPS] float16
    v_p_ptr,  # [N_GROUPS, 16] int8
    v_s_ptr,  # [N_GROUPS] float16
    out_ptr,  # [N_ROWS, 2 * HEAD_DIM] target dtype
    n_rows,
    HEAD_DIM: tl.constexpr,
    GROUPS_PER_HEAD: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total_groups = n_rows * GROUPS_PER_HEAD
    g_offs = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
    g_mask = g_offs < total_groups

    row_idx = g_offs // GROUPS_PER_HEAD
    g_in_head = g_offs % GROUPS_PER_HEAD

    b_offs = tl.arange(0, 16)
    p_idx = g_offs[:, None] * 16 + b_offs[None, :]
    p_mask = g_mask[:, None]

    ks = tl.load(k_s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
    kp = tl.load(k_p_ptr + p_idx, mask=p_mask, other=0).to(tl.int32)
    # Sign-extend low and high 4-bit nibbles via 32-bit shifts.
    k_lo = ((kp << 28) >> 28).to(tl.float32) * ks[:, None]
    k_hi = ((kp << 24) >> 28).to(tl.float32) * ks[:, None]

    vs = tl.load(v_s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
    vp = tl.load(v_p_ptr + p_idx, mask=p_mask, other=0).to(tl.int32)
    v_lo = ((vp << 28) >> 28).to(tl.float32) * vs[:, None]
    v_hi = ((vp << 24) >> 28).to(tl.float32) * vs[:, None]

    base_k = (
        row_idx[:, None] * (2 * HEAD_DIM)
        + g_in_head[:, None] * 32
        + b_offs[None, :] * 2
    )
    tl.store(out_ptr + base_k, k_lo, mask=p_mask)
    tl.store(out_ptr + base_k + 1, k_hi, mask=p_mask)
    tl.store(out_ptr + base_k + HEAD_DIM, v_lo, mask=p_mask)
    tl.store(out_ptr + base_k + HEAD_DIM + 1, v_hi, mask=p_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dequant_q8_0_kv_kernel(
    k_u8_ptr,  # [N_GROUPS, 34] uint8 (2B f16 scale + 32B int8)
    v_u8_ptr,  # [N_GROUPS, 34] uint8
    out_ptr,  # [N_ROWS, 2 * HEAD_DIM] target dtype
    n_rows,
    HEAD_DIM: tl.constexpr,
    GROUPS_PER_HEAD: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total_groups = n_rows * GROUPS_PER_HEAD
    g_offs = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
    g_mask = g_offs < total_groups

    row_idx = g_offs // GROUPS_PER_HEAD
    g_in_head = g_offs % GROUPS_PER_HEAD
    base_byte = g_offs * 34

    # Read 2-byte little-endian IEEE-754 binary16 scale via bitcast.
    k_b0 = tl.load(k_u8_ptr + base_byte, mask=g_mask, other=0).to(tl.uint16)
    k_b1 = tl.load(k_u8_ptr + base_byte + 1, mask=g_mask, other=0).to(tl.uint16)
    ks = tl.cast(k_b0 | (k_b1 << 8), tl.float16, bitcast=True).to(tl.float32)

    v_b0 = tl.load(v_u8_ptr + base_byte, mask=g_mask, other=0).to(tl.uint16)
    v_b1 = tl.load(v_u8_ptr + base_byte + 1, mask=g_mask, other=0).to(tl.uint16)
    vs = tl.cast(v_b0 | (v_b1 << 8), tl.float16, bitcast=True).to(tl.float32)

    elem = tl.arange(0, 32)
    q_byte_idx = base_byte[:, None] + 2 + elem[None, :]
    q_mask = g_mask[:, None]

    kq = tl.cast(
        tl.load(k_u8_ptr + q_byte_idx, mask=q_mask, other=0), tl.int8, bitcast=True
    )
    vq = tl.cast(
        tl.load(v_u8_ptr + q_byte_idx, mask=q_mask, other=0), tl.int8, bitcast=True
    )

    k_val = kq.to(tl.float32) * ks[:, None]
    v_val = vq.to(tl.float32) * vs[:, None]

    out_k_idx = (
        row_idx[:, None] * (2 * HEAD_DIM) + g_in_head[:, None] * 32 + elem[None, :]
    )
    tl.store(out_ptr + out_k_idx, k_val, mask=q_mask)
    tl.store(out_ptr + out_k_idx + HEAD_DIM, v_val, mask=q_mask)


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_kv_layers_batched_kernel(
    dst_ptrs_ptr,  # [num_layers] uint64 data_ptr of [B, H, N, C]
    src_ptrs_ptr,  # [num_layers] uint64 data_ptr of [T, H, C]
    kblk_ids_ptr,  # [T] int64
    slot_offs_ptr,  # [T] int64
    dst_stride_b,
    dst_stride_h,
    dst_stride_n,
    dst_stride_c,
    src_stride_t,
    src_stride_h,
    src_stride_c,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    CONTENT_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Map tokens onto grid X (up to 2^31-1 blocks) and layers onto grid Y
    # (<= MAX_MONGREL_KV_LAYERS << 65,535) so long pages (>65,535 tokens) never
    # exceed CUDA/HIP grid-Y launch limits.
    tok_idx = tl.program_id(0)
    layer_idx = tl.program_id(1)
    if tok_idx >= num_tokens:
        return

    blk_id = tl.load(kblk_ids_ptr + tok_idx).to(tl.int64)
    slot_off = tl.load(slot_offs_ptr + tok_idx).to(tl.int64)

    dst_raw = tl.load(dst_ptrs_ptr + layer_idx)
    src_raw = tl.load(src_ptrs_ptr + layer_idx)
    dst_ptr = tl.cast(dst_raw, tl.pointer_type(tl.uint16))
    src_ptr = tl.cast(src_raw, tl.pointer_type(tl.uint16))

    dst_tok_base = blk_id * dst_stride_b + slot_off * dst_stride_n
    src_tok_base = tok_idx.to(tl.int64) * src_stride_t

    for h in range(0, NUM_HEADS):
        d_h = dst_tok_base + h * dst_stride_h
        s_h = src_tok_base + h * src_stride_h
        for c0 in range(0, CONTENT_DIM, BLOCK_C):
            c = c0 + tl.arange(0, BLOCK_C)
            mask = c < CONTENT_DIM
            vals = tl.load(src_ptr + s_h + c * src_stride_c, mask=mask)
            tl.store(dst_ptr + d_h + c * dst_stride_c, vals, mask=mask)


# ---------------------------------------------------------------------------
# Batched Device Dequantization + Security Validation Entry Points
# ---------------------------------------------------------------------------


def _check_canonical_int8_g32_device(
    q_i8: torch.Tensor,
    s_i16: torch.Tensor,
    what: str,
    *,
    out_checks: list[tuple[str, torch.Tensor]] | None = None,
) -> None:
    """Validate ``spec/SECURITY.md §3.3-3.4`` canonical Int8Group32 invariants
    across a whole batch on device in a single combined reduction (or append
    device-resident flags to ``out_checks`` for zero host syncs)."""
    neg_flag = (s_i16 < 0).any()
    nonfin_flag = ((s_i16 & 0x7C00) == 0x7C00).any()
    bad_q_flag = (q_i8 == -128).any()
    zero_nz_flag = ((s_i16 == 0).unsqueeze(-1) & (q_i8 != 0)).any()
    checks = (
        (f"{what} Int8Group32 contains negative scale", neg_flag),
        (f"{what} Int8Group32 contains non-finite FP16 scale", nonfin_flag),
        (
            f"{what} Int8Group32 contains non-canonical quantized value -128",
            bad_q_flag,
        ),
        (
            f"{what} Int8Group32 has zero scale with non-zero quantized element",
            zero_nz_flag,
        ),
    )
    if out_checks is not None:
        out_checks.extend(checks)
        return
    any_bad = neg_flag | nonfin_flag | bad_q_flag | zero_nz_flag
    if bool(any_bad):
        for err_msg, flag in checks:
            if bool(flag):
                raise MongrelKVCodecError(err_msg)


def dequant_mkkv_bf16_kv_batched(
    k_i16: torch.Tensor,
    v_i16: torch.Tensor,
    target_dtype: torch.dtype,
    what: str = "MKKV BF16",
) -> torch.Tensor:
    """Validate and assemble batched BF16 ``(L, T, H, D)`` K+V into
    ``(L, T, H, 2*D)`` in ``target_dtype`` on device."""
    nonfin = ((k_i16 & 0x7F80) == 0x7F80).any() | ((v_i16 & 0x7F80) == 0x7F80).any()
    if bool(nonfin):
        raise MongrelKVCodecError(f"{what} contains non-finite BF16 value")
    if target_dtype == torch.float16:
        ovf = ((k_i16 & 0x7FFF) >= 0x4780).any() | ((v_i16 & 0x7FFF) >= 0x4780).any()
        if bool(ovf):
            raise MongrelKVCodecError(
                f"{what} BF16 cast to {target_dtype} produced non-finite value"
            )
    k_bf16 = k_i16.view(torch.bfloat16)
    v_bf16 = v_i16.view(torch.bfloat16)
    if target_dtype != torch.bfloat16:
        k_out = k_bf16.to(dtype=target_dtype)
        v_out = v_bf16.to(dtype=target_dtype)
    else:
        k_out = k_bf16
        v_out = v_bf16
    return torch.cat((k_out, v_out), dim=-1)


def dequant_mkkv_int8_g32_kv_batched(
    k_q_i8: torch.Tensor,
    k_s_i16: torch.Tensor,
    v_q_i8: torch.Tensor,
    v_s_i16: torch.Tensor,
    target_dtype: torch.dtype,
    *,
    validate_canonical: bool = True,
    what: str = "MKKV INT8_G32",
) -> torch.Tensor:
    """Validate and dequantize batched INT8-G32 K+V directly into
    ``(L, T, H, 2*D)`` in ``target_dtype`` on device."""
    if validate_canonical:
        _check_canonical_int8_g32_device(k_q_i8, k_s_i16, f"{what} K")
        _check_canonical_int8_g32_device(v_q_i8, v_s_i16, f"{what} V")

    n_layers, n_tokens, n_heads, n_groups, _ = k_q_i8.shape
    head_dim = n_groups * 32
    out = torch.empty(
        (n_layers, n_tokens, n_heads, 2 * head_dim),
        dtype=target_dtype,
        device=k_q_i8.device,
    )
    if out.numel() == 0:
        return out

    k_s_f16 = k_s_i16.view(torch.float16)
    v_s_f16 = v_s_i16.view(torch.float16)

    if HAS_TRITON and k_q_i8.is_cuda:
        n_rows = n_layers * n_tokens * n_heads
        total_groups = n_rows * n_groups
        groups_per_block = 32
        grid = (triton.cdiv(total_groups, groups_per_block),)
        _dequant_int8_g32_kv_kernel[grid](
            k_q_i8.contiguous(),
            k_s_f16.contiguous(),
            v_q_i8.contiguous(),
            v_s_f16.contiguous(),
            out,
            n_rows,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
    else:
        k_res = (
            (k_q_i8.to(torch.float32) * k_s_f16.to(torch.float32).unsqueeze(-1))
            .reshape(n_layers, n_tokens, n_heads, head_dim)
            .to(dtype=target_dtype)
        )
        v_res = (
            (v_q_i8.to(torch.float32) * v_s_f16.to(torch.float32).unsqueeze(-1))
            .reshape(n_layers, n_tokens, n_heads, head_dim)
            .to(dtype=target_dtype)
        )
        out[..., :head_dim].copy_(k_res)
        out[..., head_dim:].copy_(v_res)

    if target_dtype == torch.float16:
        max_s = max(
            float(k_s_f16.abs().max().item()),
            float(v_s_f16.abs().max().item()),
        )
        if max_s > _FP16_SAFE_SCALE_INT8 and not bool(torch.all(torch.isfinite(out))):
            raise MongrelKVCodecError(
                f"{what} cast to {target_dtype} produced non-finite value"
            )
    return out


def dequant_mkkv_int4_g32_kv_batched(
    k_p_i8: torch.Tensor,
    k_s_i16: torch.Tensor,
    v_p_i8: torch.Tensor,
    v_s_i16: torch.Tensor,
    target_dtype: torch.dtype,
    what: str = "MKKV INT4_G32",
) -> torch.Tensor:
    """Validate and dequantize batched INT4-G32 K+V directly into
    ``(L, T, H, 2*D)`` in ``target_dtype`` on device."""
    nonfin = ((k_s_i16 & 0x7C00) == 0x7C00).any() | ((v_s_i16 & 0x7C00) == 0x7C00).any()
    if bool(nonfin):
        raise MongrelKVCodecError(f"{what} contains non-finite FP16 scale")

    n_layers, n_tokens, n_heads, n_groups = k_s_i16.shape
    head_dim = n_groups * 32
    out = torch.empty(
        (n_layers, n_tokens, n_heads, 2 * head_dim),
        dtype=target_dtype,
        device=k_p_i8.device,
    )
    if out.numel() == 0:
        return out

    k_s_f16 = k_s_i16.view(torch.float16)
    v_s_f16 = v_s_i16.view(torch.float16)

    if HAS_TRITON and k_p_i8.is_cuda:
        n_rows = n_layers * n_tokens * n_heads
        total_groups = n_rows * n_groups
        groups_per_block = 32
        grid = (triton.cdiv(total_groups, groups_per_block),)
        _dequant_int4_g32_kv_kernel[grid](
            k_p_i8.contiguous(),
            k_s_f16.contiguous(),
            v_p_i8.contiguous(),
            v_s_f16.contiguous(),
            out,
            n_rows,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
    else:
        for p_i8, s_f16, dst_slice in (
            (k_p_i8, k_s_f16, out[..., :head_dim]),
            (v_p_i8, v_s_f16, out[..., head_dim:]),
        ):
            p32 = p_i8.to(torch.int32)
            lo = (p32 << 28) >> 28
            hi = (p32 << 24) >> 28
            q_f32 = (
                torch.stack((lo, hi), dim=-1)
                .reshape(n_layers, n_tokens, n_heads, n_groups, 32)
                .to(torch.float32)
            )
            res = (
                (q_f32 * s_f16.to(torch.float32).unsqueeze(-1))
                .reshape(n_layers, n_tokens, n_heads, head_dim)
                .to(dtype=target_dtype)
            )
            dst_slice.copy_(res)

    if target_dtype == torch.float16:
        max_s = max(
            float(k_s_f16.abs().max().item()),
            float(v_s_f16.abs().max().item()),
        )
        if max_s > _FP16_SAFE_SCALE_INT4 and not bool(torch.all(torch.isfinite(out))):
            raise MongrelKVCodecError(
                f"{what} cast to {target_dtype} produced non-finite value"
            )
    return out


def dequant_hybrid_f16_kv_batched(
    k_i16: torch.Tensor,
    v_i16: torch.Tensor,
    target_dtype: torch.dtype,
    what: str = "Hybrid F16 KV",
) -> torch.Tensor:
    """Validate and assemble batched F16 ``(L, T, H, D)`` K+V into
    ``(L, T, H, 2*D)`` in ``target_dtype`` on device."""
    nonfin = ((k_i16 & 0x7C00) == 0x7C00).any() | ((v_i16 & 0x7C00) == 0x7C00).any()
    if bool(nonfin):
        raise MongrelKVCodecError(f"{what} contains non-finite FP16 value")
    k_f16 = k_i16.view(torch.float16)
    v_f16 = v_i16.view(torch.float16)
    if target_dtype != torch.float16:
        k_out = k_f16.to(dtype=target_dtype)
        v_out = v_f16.to(dtype=target_dtype)
    else:
        k_out = k_f16
        v_out = v_f16
    return torch.cat((k_out, v_out), dim=-1)


def dequant_hybrid_q8_0_kv_batched(
    k_u8: torch.Tensor,
    v_u8: torch.Tensor,
    target_dtype: torch.dtype,
    what: str = "Hybrid Q8_0 KV",
) -> torch.Tensor:
    """Validate and dequantize batched GGML ``Q8_0`` K+V blocks
    ``(L, T, H, G, 34)`` uint8 directly into ``(L, T, H, 2*D)`` on device."""
    nonfin = ((k_u8[..., 1] & 0x7C) == 0x7C).any() | (
        (v_u8[..., 1] & 0x7C) == 0x7C
    ).any()
    if bool(nonfin):
        raise MongrelKVCodecError(f"{what} Q8_0 contains non-finite FP16 scale")

    n_layers, n_tokens, n_heads, n_groups, _ = k_u8.shape
    head_dim = n_groups * 32
    out = torch.empty(
        (n_layers, n_tokens, n_heads, 2 * head_dim),
        dtype=target_dtype,
        device=k_u8.device,
    )
    if out.numel() == 0:
        return out

    if HAS_TRITON and k_u8.is_cuda:
        n_rows = n_layers * n_tokens * n_heads
        total_groups = n_rows * n_groups
        groups_per_block = 32
        grid = (triton.cdiv(total_groups, groups_per_block),)
        _dequant_q8_0_kv_kernel[grid](
            k_u8.contiguous(),
            v_u8.contiguous(),
            out,
            n_rows,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
    else:
        for blk_u8, dst_slice in (
            (k_u8, out[..., :head_dim]),
            (v_u8, out[..., head_dim:]),
        ):
            s_f16 = (
                blk_u8[..., :2]
                .clone(memory_format=torch.contiguous_format)
                .view(torch.float16)
                .squeeze(-1)
            )
            q_i8 = blk_u8[..., 2:].view(torch.int8)
            res = (
                (q_i8.to(torch.float32) * s_f16.to(torch.float32).unsqueeze(-1))
                .reshape(n_layers, n_tokens, n_heads, head_dim)
                .to(dtype=target_dtype)
            )
            dst_slice.copy_(res)

    if target_dtype == torch.float16 and not bool(torch.all(torch.isfinite(out))):
        raise MongrelKVCodecError(
            f"{what} Q8_0 cast to {target_dtype} produced non-finite value"
        )
    return out


def dequant_hybrid_int8_g32_recurrent_batched(
    raw_u8: torch.Tensor,
    n_elements: int,
    target_dtype: torch.dtype,
    what: str = "Hybrid Int8Group32 recurrent state",
    *,
    out_checks: list[tuple[str, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Validate canonical ``Int8Group32`` and dequantize ``(L, encoded_len)``
    uint8 recurrent state bytes (e.g. 30 Qwen4 GDN layers) on device in one
    batched pass -> ``(L, n_elements)`` in ``target_dtype``.

    When ``out_checks`` is supplied, device-resident boolean failure flags are
    appended to ``out_checks`` with zero host synchronizations so the caller
    can combine all recurrent validation checks into a single reduction.
    """
    n_layers = int(raw_u8.shape[0])
    if n_elements == 0:
        return torch.empty((n_layers, 0), dtype=target_dtype, device=raw_u8.device)

    gs = HYBRID_RECURRENT_GROUP_SIZE
    full_groups = n_elements // gs
    rem = n_elements - full_groups * gs
    full_bytes = full_groups * (2 + gs)
    exp_len = full_bytes + ((2 + rem) if rem > 0 else 0)
    if int(raw_u8.shape[1]) != exp_len:
        raise MongrelKVCodecError(
            f"{what} Int8Group32 length {raw_u8.shape[1]} != expected {exp_len}"
        )

    local_checks: list[tuple[str, torch.Tensor]] = (
        out_checks if out_checks is not None else []
    )
    out = torch.empty((n_layers, n_elements), dtype=target_dtype, device=raw_u8.device)
    if full_groups > 0:
        full_view = raw_u8[:, :full_bytes].reshape(n_layers, full_groups, 2 + gs)
        s_i16 = (
            full_view[:, :, :2]
            .clone(memory_format=torch.contiguous_format)
            .view(torch.int16)
            .squeeze(-1)
        )
        q_i8 = full_view[:, :, 2:].view(torch.int8)
        _check_canonical_int8_g32_device(q_i8, s_i16, what, out_checks=local_checks)
        s_f32 = s_i16.view(torch.float16).to(torch.float32)
        vals = (q_i8.to(torch.float32) * s_f32.unsqueeze(-1)).reshape(
            n_layers, full_groups * gs
        )
        out[:, : full_groups * gs].copy_(vals.to(dtype=target_dtype))

    if rem > 0:
        tail_view = raw_u8[:, full_bytes:]
        s_i16_t = (
            tail_view[:, :2]
            .clone(memory_format=torch.contiguous_format)
            .view(torch.int16)
        )
        q_i8_t = tail_view[:, 2 : 2 + rem].view(torch.int8).unsqueeze(1)
        _check_canonical_int8_g32_device(
            q_i8_t, s_i16_t, f"{what} tail", out_checks=local_checks
        )
        s_f32_t = s_i16_t.view(torch.float16).to(torch.float32)
        vals_t = q_i8_t.squeeze(1).to(torch.float32) * s_f32_t
        out[:, full_groups * gs :].copy_(vals_t.to(dtype=target_dtype))

    if target_dtype != torch.float32:
        local_checks.append(
            (
                f"{what} cast to {target_dtype} produced non-finite value",
                ~torch.all(torch.isfinite(out)),
            )
        )

    if out_checks is None and local_checks:
        any_bad = torch.stack(
            [
                flag.to(device=raw_u8.device, dtype=torch.bool)
                for _, flag in local_checks
            ]
        ).any()
        if bool(any_bad):
            for err_msg, flag in local_checks:
                if bool(flag):
                    raise MongrelKVCodecError(err_msg)
    return out


def scatter_kv_layers_batched(
    kv_caches: Sequence[torch.Tensor],
    src_tensors: Sequence[torch.Tensor],
    kb_dev: torch.Tensor,
    so_dev: torch.Tensor,
    *,
    rollback_journal: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Scatter ``src_tensors[i]`` ``[T, H, C]`` into ``kv_caches[i]``
    ``[B, H, N, C]`` at ``(kb_dev, so_dev)``.

    Uses a single batched Triton kernel launch on CUDA/ROCm when layers share
    compatible 2-byte floating dtype (BF16/FP16) and identical tensor strides;
    falls back cleanly to per-layer ``index_put_`` otherwise.
    Appends touched ``(dst_bn_hc, kb_dev, so_dev)`` entries to
    ``rollback_journal`` immediately before mutating each target so partial
    failures still scrub every already-written layer cleanly.
    Returns ``[(dst_bn_hc, kb_dev, so_dev), ...]`` for Phase-2 rollback tracking.
    """
    n_layers = len(kv_caches)
    if n_layers == 0:
        return []
    written = [(kv_cache.transpose(1, 2), kb_dev, so_dev) for kv_cache in kv_caches]
    first_dst = kv_caches[0]
    first_src = src_tensors[0]
    num_tokens = int(kb_dev.numel())
    if num_tokens == 0:
        return written

    can_triton = (
        HAS_TRITON
        and first_dst.is_cuda
        and first_dst.element_size() == 2
        and n_layers > 1
        and all(
            c.device == first_dst.device
            and c.dtype == first_dst.dtype
            and c.shape[1:] == first_dst.shape[1:]
            and c.stride() == first_dst.stride()
            and s.device == first_dst.device
            and s.dtype == first_dst.dtype
            and s.shape == first_src.shape
            and s.stride() == first_src.stride()
            for c, s in zip(kv_caches, src_tensors, strict=True)
        )
    )
    if can_triton:
        dst_ptrs = torch.tensor(
            [c.data_ptr() for c in kv_caches],
            dtype=torch.uint64,
            device=first_dst.device,
        )
        src_ptrs = torch.tensor(
            [s.data_ptr() for s in src_tensors],
            dtype=torch.uint64,
            device=first_dst.device,
        )
        num_heads = int(first_dst.shape[1])
        content_dim = int(first_dst.shape[3])
        block_c = min(1024, triton.next_power_of_2(content_dim))
        if rollback_journal is not None:
            rollback_journal.extend(written)
        _scatter_kv_layers_batched_kernel[(num_tokens, n_layers)](
            dst_ptrs,
            src_ptrs,
            kb_dev,
            so_dev,
            first_dst.stride(0),
            first_dst.stride(1),
            first_dst.stride(2),
            first_dst.stride(3),
            first_src.stride(0),
            first_src.stride(1),
            first_src.stride(2),
            num_tokens,
            NUM_HEADS=num_heads,
            CONTENT_DIM=content_dim,
            BLOCK_C=block_c,
        )
        return written

    for entry, src_t in zip(written, src_tensors, strict=True):
        dst_bn_hc, _, _ = entry
        src_dev = (
            src_t
            if src_t.device == dst_bn_hc.device
            else src_t.to(dst_bn_hc.device, non_blocking=True)
        )
        if rollback_journal is not None:
            rollback_journal.append(entry)
        dst_bn_hc[kb_dev, so_dev] = src_dev
    return written


def warmup_mongrelkv_kernels(
    kv_caches: Mapping[str, torch.Tensor] | Sequence[torch.Tensor] | None,
    *,
    attn_layer_names: Collection[str] | None = None,
    include_group_seq_lens: bool = True,
) -> int:
    """Pre-compile MongrelKV Triton kernels on tiny 1-block dummy GPU tensors
    for every unique attention KV cache geometry in ``kv_caches`` so the first
    injected request incurs zero cold-start Triton JIT compilation stall.

    Compiles ``_dequant_int8_g32_kv_kernel``, ``_dequant_int4_g32_kv_kernel``,
    ``_dequant_q8_0_kv_kernel``, ``_scatter_kv_layers_batched_kernel`` (matching
    each unique ``(kv_dtype, num_heads, block_size, content_dim, layout)``
    constexpr & stride specialization), and ``_prepare_group_seq_lens_kernel``
    (for both ``HAS_KV_POS_SKIP=False`` and ``HAS_KV_POS_SKIP=True``).

    Safely skips with ``0`` launches on CPU tensors, empty caches, or
    non-Triton / non-CUDA environments. Never mutates ``kv_caches``.
    """
    if kv_caches is None or not HAS_TRITON or not torch.cuda.is_available():
        return 0

    if isinstance(kv_caches, Mapping):
        if attn_layer_names is not None:
            tensors = [
                kv_caches[name]
                for name in attn_layer_names
                if name in kv_caches and isinstance(kv_caches[name], torch.Tensor)
            ]
        else:
            tensors = [t for t in kv_caches.values() if isinstance(t, torch.Tensor)]
    else:
        tensors = [t for t in kv_caches if isinstance(t, torch.Tensor)]

    dequant_specs: list[tuple[torch.dtype, torch.device, int]] = []
    seen_dequant: set[tuple[torch.dtype, torch.device, int]] = set()
    scatter_specs: list[tuple[torch.dtype, torch.device, int, int, int, bool]] = []
    seen_scatter: set[tuple[torch.dtype, torch.device, int, int, int, bool]] = set()
    devices: list[torch.device] = []
    seen_devices: set[torch.device] = set()

    for t in tensors:
        if not t.is_cuda:
            continue
        if t.device not in seen_devices:
            seen_devices.add(t.device)
            devices.append(t.device)
        if t.ndim != 4 or t.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            continue
        _, num_heads, block_size, content_dim = (int(d) for d in t.shape)
        if (
            num_heads <= 0
            or block_size <= 0
            or content_dim < 64
            or content_dim % 64 != 0
            or int(t.stride(3)) != 1
        ):
            continue
        head_dim = content_dim // 2
        dq_key = (t.dtype, t.device, head_dim)
        if dq_key not in seen_dequant:
            seen_dequant.add(dq_key)
            dequant_specs.append(dq_key)
        is_nhd = (
            int(t.stride(1)) == content_dim
            and int(t.stride(2)) == num_heads * content_dim
        )
        sc_key = (t.dtype, t.device, num_heads, block_size, content_dim, is_nhd)
        if sc_key not in seen_scatter:
            seen_scatter.add(sc_key)
            scatter_specs.append(sc_key)

    if not devices:
        return 0

    launched = 0
    groups_per_block = 32
    for dtype, device, head_dim in dequant_specs:
        n_groups = head_dim // 32
        grid = (triton.cdiv(n_groups, groups_per_block),)
        out = torch.empty((1, 2 * head_dim), dtype=dtype, device=device)
        k_s = torch.zeros((n_groups,), dtype=torch.float16, device=device)
        v_s = torch.zeros((n_groups,), dtype=torch.float16, device=device)

        k_q = torch.zeros((n_groups, 32), dtype=torch.int8, device=device)
        v_q = torch.zeros((n_groups, 32), dtype=torch.int8, device=device)
        _dequant_int8_g32_kv_kernel[grid](
            k_q,
            k_s,
            v_q,
            v_s,
            out,
            1,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
        launched += 1

        k_p = torch.zeros((n_groups, 16), dtype=torch.int8, device=device)
        v_p = torch.zeros((n_groups, 16), dtype=torch.int8, device=device)
        _dequant_int4_g32_kv_kernel[grid](
            k_p,
            k_s,
            v_p,
            v_s,
            out,
            1,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
        launched += 1

        k_u8 = torch.zeros((n_groups, 34), dtype=torch.uint8, device=device)
        v_u8 = torch.zeros((n_groups, 34), dtype=torch.uint8, device=device)
        _dequant_q8_0_kv_kernel[grid](
            k_u8,
            v_u8,
            out,
            1,
            HEAD_DIM=head_dim,
            GROUPS_PER_HEAD=n_groups,
            GROUPS_PER_BLOCK=groups_per_block,
        )
        launched += 1

    for dtype, device, num_heads, block_size, content_dim, is_nhd in scatter_specs:
        if is_nhd:
            d0 = torch.empty(
                (1, block_size, num_heads, content_dim), dtype=dtype, device=device
            ).transpose(1, 2)
            d1 = torch.empty(
                (1, block_size, num_heads, content_dim), dtype=dtype, device=device
            ).transpose(1, 2)
        else:
            d0 = torch.empty(
                (1, num_heads, block_size, content_dim), dtype=dtype, device=device
            )
            d1 = torch.empty(
                (1, num_heads, block_size, content_dim), dtype=dtype, device=device
            )
        s0 = torch.zeros((1, num_heads, content_dim), dtype=dtype, device=device)
        s1 = torch.zeros((1, num_heads, content_dim), dtype=dtype, device=device)
        kb = torch.zeros((1,), dtype=torch.int64, device=device)
        so = torch.zeros((1,), dtype=torch.int64, device=device)
        scatter_kv_layers_batched([d0, d1], [s0, s1], kb, so)
        launched += 1

    if include_group_seq_lens:
        try:
            from vllm.v1.worker.gpu.block_table import _prepare_group_seq_lens_kernel
        except ImportError:
            _prepare_group_seq_lens_kernel = None
        if _prepare_group_seq_lens_kernel is not None:
            for device in devices:
                gids = torch.zeros((1,), dtype=torch.int32, device=device)
                idx = torch.zeros((1,), dtype=torch.int64, device=device)
                seq = torch.ones((1,), dtype=torch.int32, device=device)
                skips = torch.zeros((1, 16), dtype=torch.int32, device=device)
                out_g = torch.zeros((1, 16), dtype=torch.int32, device=device)
                for has_skip in (False, True):
                    _prepare_group_seq_lens_kernel[(1,)](
                        gids,
                        idx,
                        seq,
                        skips,
                        skips.stride(0),
                        out_g,
                        out_g.stride(0),
                        1,
                        1,
                        HAS_KV_POS_SKIP=has_skip,
                        BLOCK_SIZE=1024,
                    )
                    launched += 1

    return launched
