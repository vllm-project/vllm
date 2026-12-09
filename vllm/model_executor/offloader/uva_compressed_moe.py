# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-sync, FULL CUDA Graph-safe INT2/INT4 UVA cold-tail MoE Triton kernels.

Supports asymmetric group-quantized (`bits in (2, 4)`, `group_size in (64, 128)`)
offloaded cold MoE experts accessed directly from pinned host memory over Unified
Virtual Addressing (UVA) while resident hot experts execute in HBM:

- `bits=4`: 8 weights packed per `int32` (~3.56x less PCIe traffic vs BF16).
- `bits=2`: 16 weights packed per `int32` (~7.11x less PCIe traffic vs BF16).
- 128-byte PCIe TLP cache-line coalescing (`GSTEP` multi-group loads per row) to
  prevent 64B/128B root-complex read amplification on narrow `INT2`/`INT4` groups.
- Zero host synchronizations: each CTA reads `cold_map[expert_id]` on device and
  exits immediately when `cold_map[expert_id] < 0` (resident hot expert).
- Optional `deterministic=True` mode: disables `tl.atomic_add` in favor of a
  per-slot `[M, top_k, hidden_dim]` write followed by a fixed-order `sum(dim=1)`
  reduction for batch-invariant / deterministic execution.
- Optional 2-stream CUDA-Graph-capturable fork/join helper
  (`HotColdStreamOverlapRunner`) overlapping HBM hot-expert compute with PCIe UVA
  cold-expert streaming.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

_CUDART_LIB: ctypes.CDLL | None = None

_TORCH_TO_CAI_TYPESTR: dict[torch.dtype, str] = {
    torch.uint8: "|u1",
    torch.int8: "|i1",
    torch.int16: "<i2",
    torch.int32: "<i4",
    torch.int64: "<i8",
    torch.float16: "<f2",
    torch.float32: "<f4",
}


def _get_cudart_lib() -> ctypes.CDLL:
    global _CUDART_LIB
    if _CUDART_LIB is not None:
        return _CUDART_LIB
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            lib = ctypes.CDLL(name)
            lib.cudaHostGetDevicePointer.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_uint,
            ]
            lib.cudaHostGetDevicePointer.restype = ctypes.c_int
            _CUDART_LIB = lib
            return lib
        except OSError:
            continue
    raise RuntimeError("Could not load libcudart.so for cudaHostGetDevicePointer")


class _PinnedUVAArrayWrapper:
    """Zero-copy `__cuda_array_interface__` view retaining pinned host storage."""

    def __init__(self, cpu_pinned: torch.Tensor, dev_ptr: int) -> None:
        self._cpu_pinned = cpu_pinned
        elem_size = cpu_pinned.element_size()
        self.__cuda_array_interface__ = {
            "shape": tuple(cpu_pinned.shape),
            "strides": tuple(s * elem_size for s in cpu_pinned.stride()),
            "typestr": _TORCH_TO_CAI_TYPESTR[cpu_pinned.dtype],
            "data": (int(dev_ptr), False),
            "version": 3,
        }


def get_uva_view(
    cpu_pinned_tensor: torch.Tensor,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Create a zero-copy CUDA UVA device tensor view backed by pinned host memory.

    Uses `vllm.utils.torch_utils.get_accelerator_view_from_cpu_tensor` when `_C`
    ops are registered, with a pure-Python `cudaHostGetDevicePointer` fallback for
    lightweight standalone unit tests.
    """
    if cpu_pinned_tensor.is_cuda:
        return cpu_pinned_tensor
    if not cpu_pinned_tensor.is_pinned():
        cpu_pinned_tensor = cpu_pinned_tensor.pin_memory()

    try:
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        return get_accelerator_view_from_cpu_tensor(cpu_pinned_tensor)
    except (ImportError, AttributeError, RuntimeError):
        pass

    lib = _get_cudart_lib()
    dev_ptr = ctypes.c_void_p()
    rc = lib.cudaHostGetDevicePointer(
        ctypes.byref(dev_ptr),
        ctypes.c_void_p(cpu_pinned_tensor.data_ptr()),
        ctypes.c_uint(0),
    )
    if rc != 0 or not dev_ptr.value:
        raise RuntimeError(f"cudaHostGetDevicePointer failed with error code {rc}")
    wrapper = _PinnedUVAArrayWrapper(cpu_pinned_tensor, int(dev_ptr.value))
    return torch.as_tensor(wrapper, device=torch.device(device))


@dataclass
class PackedUVAColdExperts:
    """Packed `INT2` or `INT4` cold-expert weight bank (`int32` word-packed)."""

    w13_q: torch.Tensor  # int32 [E_cold, 2*N, K // (32 // bits)]
    w13_scale: torch.Tensor  # float16 [E_cold, 2*N, K // group_size]
    w13_zero: torch.Tensor  # float16 [E_cold, 2*N, K // group_size]
    w2_q: torch.Tensor  # int32 [E_cold, K, N // (32 // bits)]
    w2_scale: torch.Tensor  # float16 [E_cold, K, N // group_size]
    w2_zero: torch.Tensor  # float16 [E_cold, K, N // group_size]
    bits: int = 4
    group_size: int = 128
    _pinned_refs: tuple[torch.Tensor, ...] = field(default=(), repr=False)

    def pin_memory(self) -> PackedUVAColdExperts:
        """Pin backing tensors in page-locked host memory for PCIe UVA reads."""
        if self.w13_q.is_cuda:
            return self
        w13_q = self.w13_q if self.w13_q.is_pinned() else self.w13_q.pin_memory()
        w13_s = (
            self.w13_scale
            if self.w13_scale.is_pinned()
            else self.w13_scale.pin_memory()
        )
        w13_z = (
            self.w13_zero if self.w13_zero.is_pinned() else self.w13_zero.pin_memory()
        )
        w2_q = self.w2_q if self.w2_q.is_pinned() else self.w2_q.pin_memory()
        w2_s = (
            self.w2_scale if self.w2_scale.is_pinned() else self.w2_scale.pin_memory()
        )
        w2_z = self.w2_zero if self.w2_zero.is_pinned() else self.w2_zero.pin_memory()
        return PackedUVAColdExperts(
            w13_q=w13_q,
            w13_scale=w13_s,
            w13_zero=w13_z,
            w2_q=w2_q,
            w2_scale=w2_s,
            w2_zero=w2_z,
            bits=self.bits,
            group_size=self.group_size,
            _pinned_refs=(w13_q, w13_s, w13_z, w2_q, w2_s, w2_z),
        )

    def as_uva_views(self, device: torch.device | str = "cuda") -> PackedUVAColdExperts:
        """Expose pinned host tensors as zero-copy CUDA UVA device views."""
        pinned = self.pin_memory()
        if pinned.w13_q.is_cuda:
            return pinned
        refs = (
            pinned.w13_q,
            pinned.w13_scale,
            pinned.w13_zero,
            pinned.w2_q,
            pinned.w2_scale,
            pinned.w2_zero,
        )
        return PackedUVAColdExperts(
            w13_q=get_uva_view(pinned.w13_q, device),
            w13_scale=get_uva_view(pinned.w13_scale, device),
            w13_zero=get_uva_view(pinned.w13_zero, device),
            w2_q=get_uva_view(pinned.w2_q, device),
            w2_scale=get_uva_view(pinned.w2_scale, device),
            w2_zero=get_uva_view(pinned.w2_zero, device),
            bits=self.bits,
            group_size=self.group_size,
            _pinned_refs=refs,
        )

    def to_device(self, device: torch.device | str) -> PackedUVAColdExperts:
        """Materialize a genuine copy on `device` (e.g. HBM copy from UVA view)."""
        dev = torch.device(device)
        if self._pinned_refs and dev.type == "cuda":
            q13, s13, z13, q2, s2, z2 = self._pinned_refs
            return PackedUVAColdExperts(
                w13_q=q13.to(dev),
                w13_scale=s13.to(dev),
                w13_zero=z13.to(dev),
                w2_q=q2.to(dev),
                w2_scale=s2.to(dev),
                w2_zero=z2.to(dev),
                bits=self.bits,
                group_size=self.group_size,
            )
        return PackedUVAColdExperts(
            w13_q=self.w13_q.to(dev),
            w13_scale=self.w13_scale.to(dev),
            w13_zero=self.w13_zero.to(dev),
            w2_q=self.w2_q.to(dev),
            w2_scale=self.w2_scale.to(dev),
            w2_zero=self.w2_zero.to(dev),
            bits=self.bits,
            group_size=self.group_size,
        )

    def nbytes(self) -> int:
        tensors = (
            self.w13_q,
            self.w13_scale,
            self.w13_zero,
            self.w2_q,
            self.w2_scale,
            self.w2_zero,
        )
        return sum(int(t.numel() * t.element_size()) for t in tensors)


def quantize_pack_uva_int(
    weight_fp: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[E, Out, In]` float weights into asymmetric `INT2`/`INT4` `int32` words.

    Args:
        weight_fp: `[E, Out, In]` tensor with `In % group_size == 0`.
        bits: Quantization bit-width (`2` -> 16 vals/int32, `4` -> 8 vals/int32).
        group_size: Group size along `In` (multiple of `32 // bits`, e.g. 64 or 128).

    Returns:
        `(qweight_int32, scale_fp16, zero_fp16)`.

    """
    if bits not in (2, 4):
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 4.")
    vals_per_word = 32 // bits
    e_cnt, out_dim, in_dim = weight_fp.shape
    if in_dim % group_size != 0 or group_size % vals_per_word != 0:
        raise ValueError(
            f"in_dim ({in_dim}) must be divisible by group_size ({group_size}), "
            f"and group_size divisible by {vals_per_word}."
        )

    num_groups = in_dim // group_size
    w = weight_fp.to(torch.float32).reshape(e_cnt, out_dim, num_groups, group_size)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = ((w_max - w_min) / qmax).clamp(min=1e-6)
    q = torch.round((w - w_min) / scale).clamp(0.0, qmax).to(torch.int32)
    q_words = q.reshape(e_cnt, out_dim, in_dim // vals_per_word, vals_per_word)
    shifts = (
        torch.arange(vals_per_word, device=weight_fp.device, dtype=torch.int32) * bits
    )
    packed = torch.sum(q_words << shifts, dim=-1, dtype=torch.int32)
    return (
        packed.contiguous(),
        scale.squeeze(-1).to(torch.float16).contiguous(),
        w_min.squeeze(-1).to(torch.float16).contiguous(),
    )


def dequantize_unpack_uva_int(
    q_packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
) -> torch.Tensor:
    """Exact PyTorch unpacker matching `quantize_pack_uva_int` for unit tests."""
    if bits not in (2, 4):
        raise ValueError(f"Unsupported bits={bits}; expected 2 or 4.")
    vals_per_word = 32 // bits
    mask = (1 << bits) - 1
    e_cnt, out_dim, k_words = q_packed.shape
    in_dim = k_words * vals_per_word
    shifts = (
        torch.arange(vals_per_word, device=q_packed.device, dtype=torch.int32) * bits
    )
    unpacked = ((q_packed.unsqueeze(-1) >> shifts) & mask).to(torch.float32)
    unpacked = unpacked.reshape(e_cnt, out_dim, in_dim // group_size, group_size)
    w = unpacked * scale.to(torch.float32).unsqueeze(-1) + zero.to(
        torch.float32
    ).unsqueeze(-1)
    return w.reshape(e_cnt, out_dim, in_dim)


def pack_cold_experts(
    w13_fp: torch.Tensor,
    w2_fp: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
    pin_memory: bool = False,
) -> PackedUVAColdExperts:
    """Quantize and pack `w13` (`[E_cold, 2*N, K]`) and `w2` (`[E_cold, K, N]`)."""
    q13, s13, z13 = quantize_pack_uva_int(w13_fp, bits=bits, group_size=group_size)
    q2, s2, z2 = quantize_pack_uva_int(w2_fp, bits=bits, group_size=group_size)
    bank = PackedUVAColdExperts(
        w13_q=q13,
        w13_scale=s13,
        w13_zero=z13,
        w2_q=q2,
        w2_scale=s2,
        w2_zero=z2,
        bits=bits,
        group_size=group_size,
    )
    return bank.pin_memory() if pin_memory else bank


def update_cold_map_inplace_(
    cold_map: torch.Tensor,
    new_cold_map: torch.Tensor,
    stream: torch.cuda.Stream | None = None,
) -> None:
    """Update `cold_map` (`[E]` int32, `-1` = hot, `>=0` = cold slot) in-place.

    Executing `.copy_()` on the capture/replay stream between CUDA Graph replays
    preserves fixed device addresses (zero recaptures) and guarantees strict
    stream-ordered serialization (zero data races).
    """
    if cold_map.shape != new_cold_map.shape:
        raise ValueError(f"Shape mismatch: {cold_map.shape} vs {new_cold_map.shape}")
    if stream is not None and cold_map.is_cuda:
        with torch.cuda.stream(stream):
            cold_map.copy_(new_cold_map, non_blocking=True)
    else:
        cold_map.copy_(new_cold_map)


def reference_cold_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    cold_map: torch.Tensor,
    packed: PackedUVAColdExperts,
) -> torch.Tensor:
    """PyTorch FP32 reference implementation for unit testing."""
    w13 = dequantize_unpack_uva_int(
        packed.w13_q,
        packed.w13_scale,
        packed.w13_zero,
        bits=packed.bits,
        group_size=packed.group_size,
    ).to(device=x.device, dtype=torch.float32)
    w2 = dequantize_unpack_uva_int(
        packed.w2_q,
        packed.w2_scale,
        packed.w2_zero,
        bits=packed.bits,
        group_size=packed.group_size,
    ).to(device=x.device, dtype=torch.float32)

    m_tok, k_dim = x.shape
    top_k = topk_ids.shape[1]
    n_dim = w13.shape[1] // 2
    num_e = cold_map.shape[0]
    out = torch.zeros((m_tok, k_dim), device=x.device, dtype=torch.float32)

    for m in range(m_tok):
        xm = x[m].to(torch.float32)
        for k_idx in range(top_k):
            eid = int(topk_ids[m, k_idx].item())
            if eid < 0 or eid >= num_e:
                continue
            c_slot = int(cold_map[eid].item())
            if c_slot < 0:
                continue
            w_route = float(topk_weights[m, k_idx].item())
            if w_route == 0.0:
                continue
            gu = torch.matmul(w13[c_slot], xm)
            act = torch.nn.functional.silu(gu[:n_dim]) * gu[n_dim:]
            out[m] += torch.matmul(w2[c_slot], act) * w_route
    return out.to(x.dtype)


def _select_pcie_tlp_gstep(num_groups: int, words_per_group: int) -> int:
    """Choose groups/step so each row load spans 128 bytes (32 `int32` words)."""
    target_groups = max(1, 32 // words_per_group)
    for cand in (target_groups, 4, 2):
        if 1 < cand <= target_groups and num_groups % cand == 0:
            return cand
    return 1


if HAS_TRITON:

    @triton.jit
    def _uva_cold_w13_swiglu_kernel(
        x_ptr,
        topk_ids_ptr,
        topk_w_ptr,
        cold_map_ptr,
        w13_q_ptr,
        w13_s_ptr,
        w13_z_ptr,
        inter_ptr,
        stride_xm,
        stride_id_m,
        stride_tw_m,
        stride_w_e,
        stride_w_n,
        stride_s_e,
        stride_s_n,
        stride_inter_m,
        stride_inter_k,
        E: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        TOP_K: tl.constexpr,
        COLD_BITS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GSTEP: tl.constexpr,
    ) -> None:
        """Stream `INT2`/`INT4` cold `w13` in 128B PCIe TLP bursts and run SwiGLU."""
        pid_mk = tl.program_id(0)
        pid_nb = tl.program_id(1)
        m = pid_mk // TOP_K
        k_idx = pid_mk % TOP_K

        eid = tl.load(topk_ids_ptr + m * stride_id_m + k_idx)
        if (eid < 0) | (eid >= E):
            return
        c_slot = tl.load(cold_map_ptr + eid)
        if c_slot < 0:
            return
        w_route = tl.load(topk_w_ptr + m * stride_tw_m + k_idx).to(tl.float32)
        if w_route == 0.0:
            return

        n_offs = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        acc_gate = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)

        vals_per_word: tl.constexpr = 32 // COLD_BITS
        q_mask: tl.constexpr = (1 << COLD_BITS) - 1
        words_per_group: tl.constexpr = GROUP_SIZE // vals_per_word
        words_per_step: tl.constexpr = GSTEP * words_per_group
        num_steps: tl.constexpr = (K // GROUP_SIZE) // GSTEP

        base_gate_w = c_slot * stride_w_e + n_offs * stride_w_n
        base_up_w = c_slot * stride_w_e + (n_offs + N) * stride_w_n
        base_gate_s = c_slot * stride_s_e + n_offs * stride_s_n
        base_up_s = c_slot * stride_s_e + (n_offs + N) * stride_s_n

        offs_w = tl.arange(0, words_per_step)
        shifts = tl.arange(0, vals_per_word) * COLD_BITS
        offs_x = tl.arange(0, GSTEP * GROUP_SIZE)
        offs_gs = tl.arange(0, GSTEP)

        for st in range(0, num_steps):
            g0 = st * GSTEP
            x_vec = tl.load(x_ptr + m * stride_xm + g0 * GROUP_SIZE + offs_x).to(
                tl.float32
            )
            x_grp = tl.reshape(x_vec, (GSTEP, GROUP_SIZE))
            x_sums = tl.sum(x_grp, axis=1)
            x_mat = tl.reshape(x_vec, (GSTEP, words_per_group, vals_per_word))

            col_w = g0 * words_per_group + offs_w
            pg = tl.load(
                w13_q_ptr + base_gate_w[:, None] + col_w[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            pu = tl.load(
                w13_q_ptr + base_up_w[:, None] + col_w[None, :],
                mask=n_mask[:, None],
                other=0,
            )

            qg = tl.reshape(
                ((pg[:, :, None] >> shifts[None, None, :]) & q_mask).to(tl.float32),
                (BLOCK_N, GSTEP, words_per_group, vals_per_word),
            )
            qu = tl.reshape(
                ((pu[:, :, None] >> shifts[None, None, :]) & q_mask).to(tl.float32),
                (BLOCK_N, GSTEP, words_per_group, vals_per_word),
            )

            dg = tl.sum(tl.sum(qg * x_mat[None, :, :, :], axis=3), axis=2)
            du = tl.sum(tl.sum(qu * x_mat[None, :, :, :], axis=3), axis=2)

            sg = tl.load(
                w13_s_ptr + base_gate_s[:, None] + (g0 + offs_gs)[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            zg = tl.load(
                w13_z_ptr + base_gate_s[:, None] + (g0 + offs_gs)[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            su = tl.load(
                w13_s_ptr + base_up_s[:, None] + (g0 + offs_gs)[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            zu = tl.load(
                w13_z_ptr + base_up_s[:, None] + (g0 + offs_gs)[None, :],
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)

            acc_gate += tl.sum(dg * sg + x_sums[None, :] * zg, axis=1)
            acc_up += tl.sum(du * su + x_sums[None, :] * zu, axis=1)

        silu_gate = acc_gate * tl.sigmoid(acc_gate)
        tl.store(
            inter_ptr + m * stride_inter_m + k_idx * stride_inter_k + n_offs,
            silu_gate * acc_up,
            mask=n_mask,
        )

    @triton.jit
    def _uva_cold_w2_reduce_kernel(
        inter_ptr,
        topk_ids_ptr,
        topk_w_ptr,
        cold_map_ptr,
        w2_q_ptr,
        w2_s_ptr,
        w2_z_ptr,
        out_ptr,
        stride_inter_m,
        stride_inter_k,
        stride_id_m,
        stride_tw_m,
        stride_w_e,
        stride_w_k,
        stride_s_e,
        stride_s_k,
        stride_out_m,
        stride_out_k,
        E: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        TOP_K: tl.constexpr,
        COLD_BITS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GSTEP: tl.constexpr,
        DETERMINISTIC: tl.constexpr,
    ) -> None:
        """Stream `INT2`/`INT4` cold `w2` in 128B PCIe TLP bursts and reduce."""
        pid_mk = tl.program_id(0)
        pid_kb = tl.program_id(1)
        m = pid_mk // TOP_K
        k_idx = pid_mk % TOP_K

        k_offs = pid_kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        eid = tl.load(topk_ids_ptr + m * stride_id_m + k_idx)
        valid_e = (eid >= 0) & (eid < E)
        safe_eid = tl.where(valid_e, eid, 0)
        c_slot = tl.where(valid_e, tl.load(cold_map_ptr + safe_eid), -1)
        w_route = tl.where(
            c_slot >= 0,
            tl.load(topk_w_ptr + m * stride_tw_m + k_idx).to(tl.float32),
            0.0,
        )

        if (c_slot < 0) | (w_route == 0.0):
            if DETERMINISTIC:
                tl.store(
                    out_ptr + m * stride_out_m + k_idx * stride_out_k + k_offs,
                    tl.zeros((BLOCK_K,), dtype=tl.float32),
                    mask=k_mask,
                )
            return

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

        vals_per_word: tl.constexpr = 32 // COLD_BITS
        q_mask: tl.constexpr = (1 << COLD_BITS) - 1
        words_per_group: tl.constexpr = GROUP_SIZE // vals_per_word
        words_per_step: tl.constexpr = GSTEP * words_per_group
        num_steps: tl.constexpr = (N // GROUP_SIZE) // GSTEP

        base_w = c_slot * stride_w_e + k_offs * stride_w_k
        base_s = c_slot * stride_s_e + k_offs * stride_s_k

        offs_w = tl.arange(0, words_per_step)
        shifts = tl.arange(0, vals_per_word) * COLD_BITS
        offs_h = tl.arange(0, GSTEP * GROUP_SIZE)
        offs_gs = tl.arange(0, GSTEP)

        for st in range(0, num_steps):
            g0 = st * GSTEP
            h_vec = tl.load(
                inter_ptr
                + m * stride_inter_m
                + k_idx * stride_inter_k
                + g0 * GROUP_SIZE
                + offs_h
            ).to(tl.float32)
            h_grp = tl.reshape(h_vec, (GSTEP, GROUP_SIZE))
            h_sums = tl.sum(h_grp, axis=1)
            h_mat = tl.reshape(h_vec, (GSTEP, words_per_group, vals_per_word))

            col_w = g0 * words_per_group + offs_w
            p = tl.load(
                w2_q_ptr + base_w[:, None] + col_w[None, :],
                mask=k_mask[:, None],
                other=0,
            )
            qw = tl.reshape(
                ((p[:, :, None] >> shifts[None, None, :]) & q_mask).to(tl.float32),
                (BLOCK_K, GSTEP, words_per_group, vals_per_word),
            )
            dot_q = tl.sum(tl.sum(qw * h_mat[None, :, :, :], axis=3), axis=2)

            sc = tl.load(
                w2_s_ptr + base_s[:, None] + (g0 + offs_gs)[None, :],
                mask=k_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            zp = tl.load(
                w2_z_ptr + base_s[:, None] + (g0 + offs_gs)[None, :],
                mask=k_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(dot_q * sc + h_sums[None, :] * zp, axis=1)

        weighted = acc * w_route
        if DETERMINISTIC:
            tl.store(
                out_ptr + m * stride_out_m + k_idx * stride_out_k + k_offs,
                weighted,
                mask=k_mask,
            )
        else:
            tl.atomic_add(out_ptr + m * stride_out_m + k_offs, weighted, mask=k_mask)


def triton_uva_cold_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    cold_map: torch.Tensor,
    packed: PackedUVAColdExperts,
    *,
    deterministic: bool = False,
    block_n: int = 16,
    block_k: int = 16,
) -> torch.Tensor:
    """Execute `INT2` or `INT4` cold-tail MoE forward (`FULL CUDA Graph` safe).

    Args:
        x: Input activations `[M, K]` on CUDA (`float16` or `bfloat16`).
        topk_ids: Routed expert indices `[M, top_k]` (`int32` or `int64`).
        topk_weights: Normalized routing weights `[M, top_k]`.
        cold_map: `[E]` `int32` lookup on CUDA (`-1` for resident hot experts,
            `0..E_cold-1` for cold experts stored in `packed`).
        packed: `PackedUVAColdExperts` (`bits in (2, 4)`), either CUDA tensors or
            CUDA UVA views of pinned host memory.
        deterministic: When `True`, replaces `tl.atomic_add` with a deterministic
            slot-ordered reduction (`[M, top_k, K].sum(dim=1)`), guaranteeing
            batch-invariant bit-determinism.
        block_n: Intermediate output tile rows per CTA in `w13` SwiGLU kernel.
        block_k: Hidden output tile rows per CTA in `w2` reduction kernel.

    """
    if not (HAS_TRITON and x.is_cuda):
        return reference_cold_moe_forward(x, topk_ids, topk_weights, cold_map, packed)
    if not packed.w13_q.is_cuda:
        packed = packed.as_uva_views(x.device)

    m_tok, k_dim = x.shape
    top_k = topk_ids.shape[1]
    num_e = cold_map.shape[0]
    n_dim = packed.w13_q.shape[1] // 2
    g_size = packed.group_size
    c_bits = packed.bits
    words_per_group = g_size // (32 // c_bits)
    gstep_w13 = _select_pcie_tlp_gstep(k_dim // g_size, words_per_group)
    gstep_w2 = _select_pcie_tlp_gstep(n_dim // g_size, words_per_group)

    inter = torch.empty((m_tok, top_k, n_dim), dtype=torch.float32, device=x.device)
    _uva_cold_w13_swiglu_kernel[(m_tok * top_k, triton.cdiv(n_dim, block_n))](
        x,
        topk_ids,
        topk_weights,
        cold_map,
        packed.w13_q,
        packed.w13_scale,
        packed.w13_zero,
        inter,
        x.stride(0),
        topk_ids.stride(0),
        topk_weights.stride(0),
        packed.w13_q.stride(0),
        packed.w13_q.stride(1),
        packed.w13_scale.stride(0),
        packed.w13_scale.stride(1),
        inter.stride(0),
        inter.stride(1),
        E=num_e,
        K=k_dim,
        N=n_dim,
        TOP_K=top_k,
        COLD_BITS=c_bits,
        GROUP_SIZE=g_size,
        BLOCK_N=block_n,
        GSTEP=gstep_w13,
    )

    if deterministic:
        slot_out = torch.empty(
            (m_tok, top_k, k_dim), dtype=torch.float32, device=x.device
        )
        _uva_cold_w2_reduce_kernel[(m_tok * top_k, triton.cdiv(k_dim, block_k))](
            inter,
            topk_ids,
            topk_weights,
            cold_map,
            packed.w2_q,
            packed.w2_scale,
            packed.w2_zero,
            slot_out,
            inter.stride(0),
            inter.stride(1),
            topk_ids.stride(0),
            topk_weights.stride(0),
            packed.w2_q.stride(0),
            packed.w2_q.stride(1),
            packed.w2_scale.stride(0),
            packed.w2_scale.stride(1),
            slot_out.stride(0),
            slot_out.stride(1),
            E=num_e,
            K=k_dim,
            N=n_dim,
            TOP_K=top_k,
            COLD_BITS=c_bits,
            GROUP_SIZE=g_size,
            BLOCK_K=block_k,
            GSTEP=gstep_w2,
            DETERMINISTIC=True,
        )
        return slot_out.sum(dim=1).to(x.dtype)

    out_fp32 = torch.zeros((m_tok, k_dim), dtype=torch.float32, device=x.device)
    _uva_cold_w2_reduce_kernel[(m_tok * top_k, triton.cdiv(k_dim, block_k))](
        inter,
        topk_ids,
        topk_weights,
        cold_map,
        packed.w2_q,
        packed.w2_scale,
        packed.w2_zero,
        out_fp32,
        inter.stride(0),
        inter.stride(1),
        topk_ids.stride(0),
        topk_weights.stride(0),
        packed.w2_q.stride(0),
        packed.w2_q.stride(1),
        packed.w2_scale.stride(0),
        packed.w2_scale.stride(1),
        out_fp32.stride(0),
        0,
        E=num_e,
        K=k_dim,
        N=n_dim,
        TOP_K=top_k,
        COLD_BITS=c_bits,
        GROUP_SIZE=g_size,
        BLOCK_K=block_k,
        GSTEP=gstep_w2,
        DETERMINISTIC=False,
    )
    return out_fp32.to(x.dtype)


class HotColdStreamOverlapRunner:
    """CUDA-Graph-capturable 2-stream fork/join overlap of HBM hot + UVA cold MoE."""

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        self.cold_stream = torch.cuda.Stream(device=self.device)
        self.fork_event = torch.cuda.Event(enable_timing=False)
        self.join_event = torch.cuda.Event(enable_timing=False)

    def forward(
        self,
        hot_fn: Callable[[], torch.Tensor],
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        cold_map: torch.Tensor,
        packed: PackedUVAColdExperts,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        main_stream = torch.cuda.current_stream(self.device)
        self.fork_event.record(main_stream)
        with torch.cuda.stream(self.cold_stream):
            self.cold_stream.wait_event(self.fork_event)
            cold_out = triton_uva_cold_moe_forward(
                x,
                topk_ids,
                topk_weights,
                cold_map,
                packed,
                deterministic=deterministic,
            )
            self.join_event.record(self.cold_stream)
        hot_out = hot_fn()
        main_stream.wait_event(self.join_event)
        return hot_out + cold_out
