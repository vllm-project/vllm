# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% BF16-Query Hopper FA3 Prefill for Ergo Global Attention (FP8 KV cache).

Why this works on H200 TP8 for Amazon-FMR/Ergo:
- Global attention has nq=8, nkv=1, head_dim=128, page_size=64, FP8 E4M3 KV cache.
- With BF16 Q (required; FP8 Q is prohibited) and FP8 KV, FlashInfer falls back
  from Hopper FA3 to Ampere FA2 (~220 TFLOPS vs H200 989 TFLOPS BF16 WGMMA).
- Because nkv=1 and D=128, the entire prefill context FP8 KV is tiny:
    ctx=65,536 -> 16.8 MB FP8 read + 33.6 MB BF16 write = 50.3 MB total (~15 us/layer).
- We gather + upcast active prefill KV pages (FP8 * scale -> BF16) into a small
  reusable contiguous BF16 workspace, then run stock Hopper FlashAttention-3 BF16
  (`vllm_flash_attn.flash_attn_varlen_func(..., fa_version=3)`) with 100% BF16 Q.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import numpy as np
import torch

from vllm.triton_utils import tl, triton

MAX_KV_TOKENS = int(os.getenv("ERGO_FA3_BF16_MAX_KV_TOKENS", "1048576"))
MIN_Q_LEN = int(os.getenv("ERGO_FA3_BF16_MIN_Q", "10"))

_FA3_FUNC = None
_WORKSPACE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_META_BUFS: dict[int, dict[str, torch.Tensor]] = {}
_PLAN_HOOKED = False


def _get_fa3_func():
    global _FA3_FUNC
    if _FA3_FUNC is None:
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

        _FA3_FUNC = flash_attn_varlen_func
    return _FA3_FUNC


@triton.jit
def _gather_dequant_fp8_kv_kernel(
    kv_cache_ptr,  # [num_pages, 1, 64, 256] float8_e4m3fn
    page_ids_ptr,  # [src_pages] int32
    keep_idx_ptr,  # [total_pages] int32 (used when HAS_KEEP_IDX)
    dst_starts_ptr,  # [total_pages] int32
    valid_lens_ptr,  # [total_pages] int32
    k_out_ptr,  # [total_kv_tokens, 128] bfloat16
    v_out_ptr,  # [total_kv_tokens, 128] bfloat16
    k_scale,  # float32
    v_scale,  # float32
    stride_page,  # int64
    stride_tok,  # int64
    BLOCK_T: tl.constexpr,  # 64
    D: tl.constexpr,  # 128
    HAS_KEEP_IDX: tl.constexpr,
):
    pid = tl.program_id(0)
    src_slot = tl.load(keep_idx_ptr + pid) if HAS_KEEP_IDX else pid
    phys = tl.load(page_ids_ptr + src_slot).to(tl.int64)
    dst0 = tl.load(dst_starts_ptr + pid).to(tl.int64)
    vlen = tl.load(valid_lens_ptr + pid)

    offs_t = tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, D)
    mask = offs_t[:, None] < vlen

    base = phys * stride_page + offs_t[:, None] * stride_tok
    k_fp8 = tl.load(kv_cache_ptr + base + offs_d[None, :], mask=mask, other=0.0)
    v_fp8 = tl.load(kv_cache_ptr + base + D + offs_d[None, :], mask=mask, other=0.0)

    k_bf16 = (k_fp8.to(tl.float32) * k_scale).to(tl.bfloat16)
    v_bf16 = (v_fp8.to(tl.float32) * v_scale).to(tl.bfloat16)

    out_offs = (dst0 + offs_t[:, None]) * D + offs_d[None, :]
    tl.store(k_out_ptr + out_offs, k_bf16, mask=mask)
    tl.store(v_out_ptr + out_offs, v_bf16, mask=mask)


def _get_kv_workspace(
    device: torch.device, needed_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index or 0
    bufs = _WORKSPACE.get(idx)
    if bufs is not None and bufs[0].shape[0] >= needed_tokens:
        return bufs
    cap = max(131072, 1 << (needed_tokens - 1).bit_length())
    cap = min(cap, MAX_KV_TOKENS)
    if cap < needed_tokens:
        cap = needed_tokens
    k_buf = torch.empty((cap, 1, 128), dtype=torch.bfloat16, device=device)
    v_buf = torch.empty((cap, 1, 128), dtype=torch.bfloat16, device=device)
    _WORKSPACE[idx] = (k_buf, v_buf)
    return k_buf, v_buf


def _stage_int32(device: torch.device, key: str, arr_np: np.ndarray) -> torch.Tensor:
    idx = device.index or 0
    store = _META_BUFS.setdefault(idx, {})
    n = arr_np.shape[0]
    cpu_key = f"{key}_cpu"
    gpu_key = f"{key}_gpu"
    cpu_buf = store.get(cpu_key)
    gpu_buf = store.get(gpu_key)
    if cpu_buf is None or gpu_buf is None or cpu_buf.shape[0] < n:
        cap = max(256, 1 << (n - 1).bit_length())
        cpu_buf = torch.empty(cap, dtype=torch.int32, pin_memory=True)
        gpu_buf = torch.empty(cap, dtype=torch.int32, device=device)
        store[cpu_key] = cpu_buf
        store[gpu_key] = gpu_buf
    cpu_view = cpu_buf[:n]
    cpu_view.numpy()[:] = arr_np
    gpu_view = gpu_buf[:n]
    gpu_view.copy_(cpu_view, non_blocking=True)
    return gpu_view


@dataclass(slots=True)
class FA3BF16PrefillPlan:
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    total_q_tokens: int
    total_kv_tokens: int
    total_pages: int
    page_ids: torch.Tensor
    dst_starts: torch.Tensor
    valid_lens: torch.Tensor
    window_left: int = -1
    keep_idx: torch.Tensor | None = None


def build_fa3_bf16_plan(
    qo_indptr_cpu: torch.Tensor,
    paged_kv_indptr_cpu: torch.Tensor,
    paged_kv_indices_gpu: torch.Tensor,
    paged_kv_last_page_len_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor | None,
    page_size: int = 64,
    window_left: int = -1,
) -> FA3BF16PrefillPlan | None:
    if page_size != 64:
        return None
    qo_np = qo_indptr_cpu.detach().cpu().numpy().astype(np.int32, copy=False)
    indptr_np = paged_kv_indptr_cpu.detach().cpu().numpy().astype(np.int32, copy=False)
    last_np = (
        paged_kv_last_page_len_cpu.detach().cpu().numpy().astype(np.int32, copy=False)
    )

    num_reqs = qo_np.shape[0] - 1
    if num_reqs <= 0:
        return None
    q_lens = qo_np[1:] - qo_np[:-1]
    max_q = int(q_lens.max())
    total_q = int(qo_np[-1] - qo_np[0])
    if max_q < MIN_Q_LEN or total_q <= 0:
        return None

    page_counts = indptr_np[1:] - indptr_np[:-1]
    if (page_counts <= 0).any():
        return None
    kv_lens_pages = (page_counts - 1) * page_size + last_np
    if seq_lens_cpu is not None:
        kv_lens = seq_lens_cpu.detach().cpu().numpy().astype(np.int32, copy=False)
        if window_left >= 0 and not np.array_equal(kv_lens, kv_lens_pages):
            return None
    else:
        kv_lens = kv_lens_pages
    # Guard causal chunked-prefill invariant: kv_len >= q_len for every req
    if (kv_lens < q_lens).any():
        return None

    p0 = int(indptr_np[0])
    p1 = int(indptr_np[-1])
    src_pages = p1 - p0
    if src_pages <= 0:
        return None

    cum_src_pages = np.empty(num_reqs + 1, dtype=np.int32)
    cum_src_pages[0] = 0
    np.cumsum(page_counts, out=cum_src_pages[1:])

    device = paged_kv_indices_gpu.device
    prefix = f"w{window_left}_"

    if window_left >= 0:
        # SWA: only gather pages overlapping [kv_len - q_len - window_left, kv_len - 1].
        # Causal bottom-right alignment in FA3 remains exact to the single token.
        earliest = np.maximum(0, kv_lens - q_lens - window_left)
        skip_pages = earliest // page_size
        eff_pages = page_counts - skip_pages
        if (eff_pages <= 0).any():
            return None
        eff_kv_lens = kv_lens - skip_pages * page_size
        if (eff_kv_lens < q_lens).any():
            return None
        if (skip_pages == 0).all():
            keep_idx_gpu = None
        else:
            if num_reqs == 1:
                keep_idx_np = np.arange(
                    int(skip_pages[0]), int(page_counts[0]), dtype=np.int32
                )
            else:
                keep_idx_np = np.concatenate(
                    [
                        np.arange(
                            int(cum_src_pages[r] + skip_pages[r]),
                            int(cum_src_pages[r + 1]),
                            dtype=np.int32,
                        )
                        for r in range(num_reqs)
                    ]
                )
            keep_idx_gpu = _stage_int32(device, f"{prefix}keep_idx", keep_idx_np)
    else:
        eff_pages = page_counts
        eff_kv_lens = kv_lens
        keep_idx_gpu = None

    total_kv = int(eff_kv_lens.sum())
    max_k = int(eff_kv_lens.max())
    if total_kv <= 0 or total_kv > MAX_KV_TOKENS:
        return None
    total_pages = int(eff_pages.sum())
    if total_pages <= 0:
        return None

    cu_q_np = (qo_np - qo_np[0]).astype(np.int32, copy=False)
    cu_k_np = np.empty(num_reqs + 1, dtype=np.int32)
    cu_k_np[0] = 0
    np.cumsum(eff_kv_lens, out=cu_k_np[1:])

    cum_pages = np.empty(num_reqs + 1, dtype=np.int32)
    cum_pages[0] = 0
    np.cumsum(eff_pages, out=cum_pages[1:])

    page_req_starts = np.repeat(cu_k_np[:-1], eff_pages)
    local_page_idx = np.arange(total_pages, dtype=np.int32) - np.repeat(
        cum_pages[:-1], eff_pages
    )
    dst_starts_np = (page_req_starts + local_page_idx * page_size).astype(
        np.int32, copy=False
    )

    valid_lens_np = np.full(total_pages, page_size, dtype=np.int32)
    valid_lens_np[cum_pages[1:] - 1] = last_np

    cu_q_gpu = _stage_int32(device, f"{prefix}cu_q", cu_q_np)
    cu_k_gpu = _stage_int32(device, f"{prefix}cu_k", cu_k_np)
    dst_starts_gpu = _stage_int32(device, f"{prefix}dst_starts", dst_starts_np)
    valid_lens_gpu = _stage_int32(device, f"{prefix}valid_lens", valid_lens_np)

    return FA3BF16PrefillPlan(
        cu_seqlens_q=cu_q_gpu,
        cu_seqlens_k=cu_k_gpu,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        total_q_tokens=total_q,
        total_kv_tokens=total_kv,
        total_pages=total_pages,
        page_ids=paged_kv_indices_gpu[p0:p1],
        dst_starts=dst_starts_gpu,
        valid_lens=valid_lens_gpu,
        window_left=int(window_left),
        keep_idx=keep_idx_gpu,
    )


def run_fa3_bf16_prefill(
    q_bf16: torch.Tensor,
    kv_cache: torch.Tensor,
    plan: FA3BF16PrefillPlan,
    sm_scale: float,
    k_scale: float,
    v_scale: float,
    out: torch.Tensor,
) -> torch.Tensor:
    assert q_bf16.dtype == torch.bfloat16, "Query must remain 100% BF16"
    kv_fp8 = (
        kv_cache.view(torch.float8_e4m3fn)
        if kv_cache.dtype == torch.uint8
        else kv_cache
    )
    k_buf, v_buf = _get_kv_workspace(q_bf16.device, plan.total_kv_tokens)
    k_view = k_buf[: plan.total_kv_tokens]
    v_view = v_buf[: plan.total_kv_tokens]

    has_keep = plan.keep_idx is not None
    keep_ptr = plan.keep_idx if has_keep else plan.page_ids

    _gather_dequant_fp8_kv_kernel[(plan.total_pages,)](
        kv_fp8,
        plan.page_ids,
        keep_ptr,
        plan.dst_starts,
        plan.valid_lens,
        k_view,
        v_view,
        float(k_scale),
        float(v_scale),
        kv_fp8.stride(0),
        kv_fp8.stride(2),
        BLOCK_T=64,
        D=128,
        HAS_KEEP_IDX=has_keep,
        num_warps=8,
    )

    fa3 = _get_fa3_func()
    q_in = q_bf16 if q_bf16.is_contiguous() else q_bf16.contiguous()
    fa3_kwargs = dict(
        q=q_in,
        k=k_view,
        v=v_view,
        out=out,
        cu_seqlens_q=plan.cu_seqlens_q,
        max_seqlen_q=plan.max_seqlen_q,
        cu_seqlens_k=plan.cu_seqlens_k,
        max_seqlen_k=plan.max_seqlen_k,
        softmax_scale=float(sm_scale),
        causal=True,
        fa_version=3,
    )
    if plan.window_left >= 0:
        fa3_kwargs["window_size"] = (plan.window_left, 0)
    fa3(**fa3_kwargs)
    return out


def install_plan_hook() -> None:
    global _PLAN_HOOKED
    if _PLAN_HOOKED:
        return
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper

    orig_plan = BatchPrefillWithPagedKVCacheWrapper.plan
    allow_global = os.getenv("ERGO_SM90_FA3_BF16_PREFILL", "0") == "1"
    allow_swa = os.getenv("ERGO_SM90_FA3_BF16_SWA_PREFILL", "0") == "1"

    @functools.wraps(orig_plan)
    def wrapped_plan(self, *args, **kwargs):
        self._ergo_fa3_plan = None
        try:
            q_dt = kwargs.get("q_data_type")
            kv_dt = kwargs.get("kv_data_type")
            causal = kwargs.get("causal", False)
            w_left = kwargs.get("window_left", -1)
            nq = kwargs.get("num_qo_heads")
            nkv = kwargs.get("num_kv_heads")
            hd = kwargs.get("head_dim_qk")
            ps = kwargs.get("page_size")
            softcap = kwargs.get("logits_soft_cap", 0.0)
            w_ok = (w_left == -1 and allow_global) or (
                isinstance(w_left, int) and w_left >= 0 and allow_swa
            )
            if (
                q_dt == torch.bfloat16
                and kv_dt == torch.float8_e4m3fn
                and causal is True
                and w_ok
                and nq == 8
                and nkv == 1
                and hd == 128
                and ps == 64
                and (softcap is None or softcap == 0.0)
            ):
                qo_indptr = kwargs.get("qo_indptr", args[0] if len(args) > 0 else None)
                paged_indptr = kwargs.get(
                    "paged_kv_indptr", args[1] if len(args) > 1 else None
                )
                paged_indices = kwargs.get(
                    "paged_kv_indices", args[2] if len(args) > 2 else None
                )
                last_len = kwargs.get(
                    "paged_kv_last_page_len", args[3] if len(args) > 3 else None
                )
                seq_lens = kwargs.get("seq_lens")
                if (
                    qo_indptr is not None
                    and paged_indptr is not None
                    and paged_indices is not None
                    and last_len is not None
                ):
                    self._ergo_fa3_plan = build_fa3_bf16_plan(
                        qo_indptr,
                        paged_indptr,
                        paged_indices,
                        last_len,
                        seq_lens,
                        page_size=ps,
                        window_left=w_left,
                    )
        except Exception:
            self._ergo_fa3_plan = None
        return orig_plan(self, *args, **kwargs)

    BatchPrefillWithPagedKVCacheWrapper.plan = wrapped_plan
    _PLAN_HOOKED = True
