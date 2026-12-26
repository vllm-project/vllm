# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor-core kernels for chunked gated delta rule (GDN).

Triton lowers `tl.dot` to scalar FMA on low-shared-memory devices, so the
vendored FLA chunk ops fall back to scalar math during prefill. The CUDA
kernels behind this module use WMMA for float16 and bfloat16 (the latter on
compute capability 8.0+, with scalar FP32 accumulation kernels below 8.0) on
supported CUDA devices for the Qwen4 GDN prefill shape (K=V=128, BT=64,
packed varlen with int32 cu_seqlens/chunk_indices and int32 or int64
chunk_offsets). Anything outside that shape, dtype, layout or device keeps
the Triton path.
"""

from __future__ import annotations

import functools

import torch

from vllm.platforms import current_platform

_GDN_CHUNK_MIN_CAPABILITY = (7, 5)
_GDN_CHUNK_OPS = (
    "gdn_kkt_fwd",
    "gdn_recompute_wu",
    "gdn_chunk_o",
    "gdn_delta_h",
)
_GDN_CHUNK_DTYPES = (torch.float16, torch.bfloat16)


def _gdn_chunk_ops_available() -> bool:
    return all(hasattr(torch.ops._C, op) for op in _GDN_CHUNK_OPS)


@functools.cache
def _gdn_chunk_kernels_loaded(device_id: int) -> bool:
    probe = getattr(torch.ops._C, "gdn_chunk_kernel_supported", None)
    if probe is None:
        return True
    return bool(probe(device_id))


def gdn_chunk_available(device_id: int = 0) -> bool:
    """Whether the native GDN chunk kernels can run on `device_id`."""
    if not current_platform.is_cuda():
        return False
    if not current_platform.has_device_capability(_GDN_CHUNK_MIN_CAPABILITY, device_id):
        return False
    if not _gdn_chunk_ops_available():
        return False
    return _gdn_chunk_kernels_loaded(device_id)


def _is_aligned(tensor: torch.Tensor) -> bool:
    return tensor.data_ptr() % 16 == 0


def _same_cuda_device(*tensors: torch.Tensor | None) -> int | None:
    device = None
    for tensor in tensors:
        if tensor is None or not tensor.is_cuda:
            return None
        if device is None:
            device = tensor.get_device()
        elif tensor.get_device() != device:
            return None
    return device


def _all_contiguous(*tensors: torch.Tensor | None) -> bool:
    return all(t is not None and t.is_contiguous() for t in tensors)


def chunk_fwd_o_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    o: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_size: int = 64,
) -> bool:
    """Whether the native chunk-output kernel can consume this call."""
    if chunk_size != 64:
        return False
    if q is None or not q.is_cuda:
        return False
    if not gdn_chunk_available(q.get_device()):
        return False
    tensors = (q, k, v, h, g, o, cu_seqlens, chunk_indices)
    dev = _same_cuda_device(*tensors)
    if dev is None:
        return False
    if any(t.requires_grad for t in (q, k, v, h, g, o)):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or o.ndim != 4:
        return False
    if h.ndim != 5 or g.ndim != 3:
        return False
    if cu_seqlens.ndim != 1 or chunk_indices.ndim != 2:
        return False
    if chunk_indices.shape[1] != 2:
        return False
    batch, tokens, key_heads, head_dim = q.shape
    value_heads, value_dim = v.shape[2], v.shape[3]
    chunks = chunk_indices.shape[0]
    if batch != 1 or tokens <= 0 or chunks <= 0:
        return False
    if cu_seqlens.shape[0] < 2:
        return False
    if head_dim != 128 or value_dim != 128:
        return False
    if value_heads <= 0 or key_heads <= 0 or value_heads % key_heads:
        return False
    if k.shape != q.shape or v.shape[:2] != (batch, tokens):
        return False
    if o.shape != v.shape or g.shape != (batch, tokens, value_heads):
        return False
    if h.shape != (batch, chunks, value_heads, value_dim, head_dim):
        return False
    if (
        q.dtype not in _GDN_CHUNK_DTYPES
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or h.dtype != q.dtype
        or o.dtype != q.dtype
        or g.dtype != torch.float32
        or cu_seqlens.dtype != torch.int32
        or chunk_indices.dtype != torch.int32
    ):
        return False
    if not _all_contiguous(*tensors):
        return False
    return all(_is_aligned(t) for t in (q, k, v, h, o))


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    o: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    scale: float,
    *,
    chunk_size: int = 64,
) -> None:
    """Launch the native chunk-output kernel; `o` is written in place."""
    if not chunk_fwd_o_supported(
        q, k, v, h, g, o, cu_seqlens, chunk_indices, chunk_size=chunk_size
    ):
        raise ValueError("chunk_fwd_o: unsupported tensors or shapes")
    torch.ops._C.gdn_chunk_o(o, q, k, v, h, g, cu_seqlens, chunk_indices, float(scale))


def kkt_supported(
    k: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> bool:
    """Whether the native KKT Gram kernel can consume this call."""
    if k is None or not k.is_cuda:
        return False
    if not gdn_chunk_available(k.get_device()):
        return False
    tensors = (k, beta, g, A, cu_seqlens, chunk_indices)
    if _same_cuda_device(*tensors) is None:
        return False
    if any(t.requires_grad for t in tensors):
        return False
    if k.ndim != 4 or beta.ndim != 3 or g.ndim != 3 or A.ndim != 4:
        return False
    if cu_seqlens.ndim != 1 or chunk_indices.ndim != 2:
        return False
    if chunk_indices.shape[1] != 2:
        return False
    batch, tokens, key_heads, head_dim = k.shape
    value_heads = beta.shape[-1]
    chunk_size = A.shape[-1]
    chunks = chunk_indices.shape[0]
    if batch != 1 or tokens <= 0 or chunks <= 0:
        return False
    if cu_seqlens.shape[0] < 2:
        return False
    if head_dim != 128 or chunk_size != 64:
        return False
    if value_heads <= 0 or key_heads <= 0 or value_heads % key_heads:
        return False
    if beta.shape != (batch, tokens, value_heads):
        return False
    if g.shape != beta.shape or A.shape != (batch, tokens, value_heads, 64):
        return False
    if (
        k.dtype not in _GDN_CHUNK_DTYPES
        or beta.dtype != torch.float32
        or g.dtype != torch.float32
        or A.dtype != torch.float32
        or cu_seqlens.dtype != torch.int32
        or chunk_indices.dtype != torch.int32
    ):
        return False
    if not _all_contiguous(*tensors):
        return False
    return _is_aligned(k)


def kkt(
    k: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> None:
    """Launch the native KKT Gram kernel; `A` is written in place."""
    if not kkt_supported(k, beta, g, A, cu_seqlens, chunk_indices):
        raise ValueError("kkt: unsupported tensors or shapes")
    torch.ops._C.gdn_kkt_fwd(A, k, beta, g, cu_seqlens, chunk_indices)


def recompute_wu_supported(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> bool:
    """Whether the native WY recompute kernel can consume this call."""
    if k is None or not k.is_cuda:
        return False
    if not gdn_chunk_available(k.get_device()):
        return False
    tensors = (k, v, beta, g, A, w, u, cu_seqlens, chunk_indices)
    if _same_cuda_device(*tensors) is None:
        return False
    if any(t.requires_grad for t in tensors):
        return False
    if k.ndim != 4 or v.ndim != 4 or A.ndim != 4 or w.ndim != 4 or u.ndim != 4:
        return False
    if beta.ndim != 3 or g.ndim != 3:
        return False
    if cu_seqlens.ndim != 1 or chunk_indices.ndim != 2:
        return False
    if chunk_indices.shape[1] != 2:
        return False
    batch, tokens, key_heads, head_k = k.shape
    value_heads, head_v = v.shape[2], v.shape[3]
    chunk_size = A.shape[-1]
    chunks = chunk_indices.shape[0]
    if batch != 1 or tokens <= 0 or chunks <= 0:
        return False
    if cu_seqlens.shape[0] < 2:
        return False
    if head_k != 128 or head_v != 128 or chunk_size != 64:
        return False
    if value_heads <= 0 or key_heads <= 0 or value_heads % key_heads:
        return False
    if v.shape[:2] != (batch, tokens):
        return False
    if beta.shape != (batch, tokens, value_heads):
        return False
    if g.shape != beta.shape:
        return False
    if A.shape != (batch, tokens, value_heads, 64):
        return False
    if w.shape != (batch, tokens, value_heads, head_k):
        return False
    if u.shape != (batch, tokens, value_heads, head_v):
        return False
    if (
        k.dtype not in _GDN_CHUNK_DTYPES
        or v.dtype != k.dtype
        or beta.dtype != torch.float32
        or g.dtype != torch.float32
        or A.dtype != k.dtype
        or w.dtype != k.dtype
        or u.dtype != k.dtype
        or cu_seqlens.dtype != torch.int32
        or chunk_indices.dtype != torch.int32
    ):
        return False
    if not _all_contiguous(*tensors):
        return False
    return all(_is_aligned(t) for t in (k, v, A, w, u))


def recompute_wu(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> None:
    """Launch the native WY recompute kernel; `w` and `u` are written."""
    if not recompute_wu_supported(k, v, beta, g, A, w, u, cu_seqlens, chunk_indices):
        raise ValueError("recompute_wu: unsupported tensors or shapes")
    torch.ops._C.gdn_recompute_wu(w, u, k, v, beta, g, A, cu_seqlens, chunk_indices)


def delta_h_supported(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    v_new: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    final_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    chunk_indices: torch.Tensor,
    *,
    save_new_value: bool = True,
    gk: torch.Tensor | None = None,
    use_exp2: bool = False,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> bool:
    """Whether the native chunk-state recurrence kernel can run this call."""
    if (
        chunk_size != 64
        or not save_new_value
        or v_new is None
        or g is None
        or gk is not None
        or use_exp2
        or (checkpoint_state is None) != (checkpoint_offsets is None)
    ):
        return False
    if k is None or not k.is_cuda:
        return False
    if not gdn_chunk_available(k.get_device()):
        return False
    tensors = (
        k,
        w,
        u,
        g,
        h,
        v_new,
        cu_seqlens,
        chunk_offsets,
        chunk_indices,
    )
    dev = _same_cuda_device(*tensors)
    if dev is None:
        return False
    if any(t.requires_grad for t in (k, w, u, g, h, v_new)):
        return False
    if any(
        t is not None and t.requires_grad
        for t in (initial_state, final_state, checkpoint_state)
    ):
        return False
    if k.ndim != 4 or w.ndim != 4 or u.ndim != 4 or v_new.ndim != 4:
        return False
    if g.ndim != 3 or h.ndim != 5:
        return False
    if cu_seqlens.ndim != 1 or chunk_offsets.ndim != 1:
        return False
    if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2:
        return False
    batch, tokens, key_heads, head_k = k.shape
    value_heads, head_v = u.shape[2], u.shape[3]
    num_seqs = cu_seqlens.shape[0] - 1
    chunks = chunk_indices.shape[0]
    if batch != 1 or tokens <= 0 or num_seqs <= 0 or chunks <= 0:
        return False
    if cu_seqlens.shape[0] < 2:
        return False
    if chunk_offsets.shape[0] != num_seqs + 1:
        return False
    if head_k != 128 or head_v != 128:
        return False
    if value_heads <= 0 or key_heads <= 0 or value_heads % key_heads:
        return False
    if u.shape[:2] != (batch, tokens):
        return False
    if w.shape != (batch, tokens, value_heads, head_k):
        return False
    if g.shape != (batch, tokens, value_heads):
        return False
    if v_new.shape != u.shape:
        return False
    if h.shape[0] != batch or h.shape[1] != chunks:
        return False
    if h.shape[2:] != (value_heads, head_v, head_k):
        return False
    if (
        k.dtype not in _GDN_CHUNK_DTYPES
        or w.dtype != k.dtype
        or u.dtype != k.dtype
        or h.dtype != k.dtype
        or v_new.dtype != k.dtype
        or g.dtype != torch.float32
        or cu_seqlens.dtype != torch.int32
        or chunk_offsets.dtype not in (torch.int32, torch.int64)
        or chunk_indices.dtype != torch.int32
    ):
        return False
    if not _all_contiguous(*tensors):
        return False
    if initial_state is not None and (
        not initial_state.is_cuda
        or initial_state.get_device() != dev
        or initial_state.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or initial_state.shape != (num_seqs, value_heads, head_v, head_k)
        or not initial_state.is_contiguous()
    ):
        return False
    if final_state is not None and (
        not final_state.is_cuda
        or final_state.get_device() != dev
        or final_state.dtype != torch.float32
        or final_state.shape != (num_seqs, value_heads, head_v, head_k)
        or not final_state.is_contiguous()
    ):
        return False
    if checkpoint_state is not None and (
        not checkpoint_state.is_cuda
        or checkpoint_state.get_device() != dev
        or checkpoint_state.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or checkpoint_state.shape != (num_seqs, value_heads, head_v, head_k)
        or not checkpoint_state.is_contiguous()
        or checkpoint_offsets is None
        or not checkpoint_offsets.is_cuda
        or checkpoint_offsets.get_device() != dev
        or checkpoint_offsets.dtype not in (torch.int32, torch.int64)
        or checkpoint_offsets.shape != (num_seqs,)
        or not checkpoint_offsets.is_contiguous()
    ):
        return False
    return all(_is_aligned(t) for t in (k, w, u, h, v_new))


def delta_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    v_new: torch.Tensor,
    initial_state: torch.Tensor | None,
    final_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    chunk_indices: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> None:
    """Launch the native chunk-state recurrence kernel."""
    if not delta_h_supported(
        k,
        w,
        u,
        g,
        h,
        v_new,
        initial_state,
        final_state,
        cu_seqlens,
        chunk_offsets,
        chunk_indices,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
        chunk_size=chunk_size,
    ):
        raise ValueError("delta_h: unsupported tensors or shapes")
    torch.ops._C.gdn_delta_h(
        h,
        v_new,
        initial_state,
        final_state,
        k,
        w,
        u,
        g,
        cu_seqlens,
        chunk_offsets,
        chunk_indices,
        checkpoint_state,
        checkpoint_offsets,
    )


def warmup_gdn_chunk(
    *,
    num_v_heads: int = 16,
    num_k_heads: int = 8,
    num_tokens: int = 64,
    device_index: int | None = None,
) -> None:
    """Touch every native GDN kernel specialisation before CUDA-graph capture.

    The kernels have no shape-specific JIT variants, but this configures the
    dynamic shared-memory attributes outside graph capture.
    """
    if not current_platform.is_cuda():
        return
    if device_index is None:
        try:
            device_index = torch.accelerator.current_device_index()
        except Exception:
            return
    if not gdn_chunk_available(device_index):
        return
    device = torch.device("cuda", device_index)
    H, Hg = num_v_heads, num_k_heads
    T = max(num_tokens, 64)
    T = ((T + 63) // 64) * 64
    chunks = T // 64
    fp32 = dict(dtype=torch.float32, device=device)

    cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)
    chunk_indices = torch.arange(chunks, dtype=torch.int32, device=device).view(
        chunks, 1
    )
    chunk_indices = torch.cat(
        (torch.zeros((chunks, 1), dtype=torch.int32, device=device), chunk_indices),
        dim=1,
    )
    chunk_offsets = torch.tensor([0, chunks], dtype=torch.int32, device=device)

    for dtype in _GDN_CHUNK_DTYPES:
        lowp = dict(dtype=dtype, device=device)
        q = torch.zeros((1, T, Hg, 128), **lowp)
        k = torch.zeros((1, T, Hg, 128), **lowp)
        v = torch.zeros((1, T, H, 128), **lowp)
        g = torch.zeros((1, T, H), **fp32)
        beta = torch.zeros((1, T, H), **fp32)

        A = torch.empty((1, T, H, 64), **fp32)
        kkt(k, beta, g, A, cu_seqlens, chunk_indices)
        A_inv = A.to(dtype)
        w = torch.empty((1, T, H, 128), **lowp)
        u = torch.empty((1, T, H, 128), **lowp)
        recompute_wu(k, v, beta, g, A_inv, w, u, cu_seqlens, chunk_indices)
        h = torch.empty((1, chunks, H, 128, 128), **lowp)
        v_new = torch.empty_like(u)
        h0 = torch.zeros((1, H, 128, 128), **fp32)
        ht = torch.empty_like(h0)
        delta_h(k, w, u, g, h, v_new, h0, ht, cu_seqlens, chunk_offsets, chunk_indices)
        o = torch.empty_like(v)
        chunk_fwd_o(q, k, v_new, h, g, o, cu_seqlens, chunk_indices, 128**-0.5)
    torch.accelerator.synchronize(device)


__all__ = [
    "chunk_fwd_o",
    "chunk_fwd_o_supported",
    "delta_h",
    "delta_h_supported",
    "gdn_chunk_available",
    "kkt",
    "kkt_supported",
    "recompute_wu",
    "recompute_wu_supported",
    "warmup_gdn_chunk",
]
