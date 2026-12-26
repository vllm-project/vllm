# SPDX-License-Identifier: Apache-2.0
"""PF-TAIL opt-in (K31_PF_KVS=1): MLA KV-cache insert (kv_c_normed | k_pe -> FP8 E4M3 cache entry) for prefill-sized
batches, the same bytes as `ops.concat_and_cache_mla(..., kv_cache_dtype="fp8", skip_scale=True)`:
per element cvt.rn.satfinite E4M3 of float(bf16) (the CUDA path's __nv_cvt_float_to_fp8(x / 1.0, SATFINITE, E4M3)),
entry = [kv_lora_rank | pe_dim] at block * block_stride + offset * entry_stride, slots < 0 skipped. The stock kernel
moves one element per thread per iteration with one CTA per token (~30 us at 8192 tokens vs a ~2 us byte floor);
this one moves BT tokens x 16-B vectors per program."""
import os

import torch

from vllm.triton_utils import tl, triton

ENABLED = os.environ.get("K31_PF_KVS", "0") == "1"
MIN_TOKENS = int(os.environ.get("K31_PF_KVS_MIN", "256"))
BT = int(os.environ.get("K31_PF_KVS_BT", "16"))
WARPS = int(os.environ.get("K31_PF_KVS_WARPS", "4"))


@triton.jit
def _k31_mla_kv_store_kernel(
    kv_c_ptr,
    k_pe_ptr,
    cache_ptr,
    slot_ptr,
    num_tokens,
    kv_c_stride,
    k_pe_stride,
    block_stride,
    entry_stride,
    block_size,
    LORA: tl.constexpr,
    PE: tl.constexpr,
    BT: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    m = t < num_tokens
    slot = tl.load(slot_ptr + t, mask=m, other=-1).to(tl.int64)
    ok = m & (slot >= 0)
    dst = (slot // block_size) * block_stride + (slot % block_size) * entry_stride
    c = tl.arange(0, LORA)
    x = tl.load(kv_c_ptr + (t * kv_c_stride)[:, None] + c[None, :], mask=ok[:, None], other=0.0)
    tl.store(cache_ptr + dst[:, None] + c[None, :], x.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
             mask=ok[:, None])
    p = tl.arange(0, PE)
    y = tl.load(k_pe_ptr + (t * k_pe_stride)[:, None] + p[None, :], mask=ok[:, None], other=0.0)
    tl.store(cache_ptr + dst[:, None] + LORA + p[None, :],
             y.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True), mask=ok[:, None])


def supported(kv_c: torch.Tensor, k_pe: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor,
              kv_cache_dtype: str, skip_scale: bool) -> bool:
    if not ENABLED or not skip_scale or kv_cache_dtype not in ("fp8", "fp8_e4m3"):
        return False
    if kv_c.dtype != torch.bfloat16 or k_pe.dtype != torch.bfloat16 or kv_cache.element_size() != 1:
        return False
    if kv_c.dim() != 2 or k_pe.dim() != 2 or kv_cache.dim() != 3 or slot_mapping.dim() != 1:
        return False
    L, P = kv_c.shape[1], k_pe.shape[1]
    if triton.next_power_of_2(L) != L or triton.next_power_of_2(P) != P or kv_cache.shape[2] != L + P:
        return False
    if kv_c.stride(1) != 1 or k_pe.stride(1) != 1 or kv_cache.stride(2) != 1:
        return False
    return slot_mapping.shape[0] >= MIN_TOKENS and kv_c.shape[0] >= slot_mapping.shape[0]


def store(kv_c: torch.Tensor, k_pe: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    n = slot_mapping.shape[0]
    _k31_mla_kv_store_kernel[(triton.cdiv(n, BT),)](
        kv_c,
        k_pe,
        kv_cache.view(torch.uint8),
        slot_mapping,
        n,
        kv_c.stride(0),
        k_pe.stride(0),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.shape[1],
        LORA=kv_c.shape[1],
        PE=k_pe.shape[1],
        BT=BT,
        num_warps=WARPS,
    )
