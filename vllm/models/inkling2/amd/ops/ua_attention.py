# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launcher of the unified-attention Gluon kernel (`ua_gluon`, gfx950) for
Inkling 2 prefill: paged K/V read in place, the relative-position bias
computed in the kernel from `r` and the projection, and the gate + sink
epilogue."""

import torch

from .ua_gluon import _unified_attention_gluon_kernel

_TILE = 64  # keys per tile
_BLOCK_M = 128
_NUM_WARPS = 4
_MFMA_DIM = 32
_NUM_BUFFERS = 2
_MAX_INT32 = 2**31 - 1


def _span_bytes(t: torch.Tensor) -> int:
    """Bytes from a view's first to its last element: K and V are strided
    views of one packed cache, so their span is about twice their size."""
    span = 1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride()) if n > 1)
    return span * t.element_size()


def ua_rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    window: int,
    r: torch.Tensor,
    proj_t: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write `o * sigmoid(gate) * sigmoid(lse - sink)` of the causal
    relative-bias attention of `q` (T, H, D) to `out` (T, H * D), over keys
    within `window` of each query (`window < 0`: all). `key_cache` /
    `value_cache` (blocks, block_size, kv_heads, D) may be strided views;
    `block_table` (requests, blocks), `seq_lens` absolute, `cu_seqlens_q`
    (requests + 1). The bias is `r` (T, H, d_rel) times the transposed
    projection `proj_t` (extent, d_rel) at each query-key distance."""
    num_tokens, num_heads, head_dim = q.shape
    num_kv_heads = key_cache.shape[2]
    num_seqs = cu_seqlens_q.shape[0] - 1
    assert r.shape[:2] == (num_tokens, num_heads) and r.stride(-1) == 1
    assert out.shape == (num_tokens, num_heads * head_dim) and out.stride(1) == 1
    assert gate.stride(-1) == 1 and sinks.stride(-1) == 1
    # The kernel reads block ids up to two key tiles past a request's last
    # one: two zero (valid) columns keep those reads inside the table.
    block_table = torch.nn.functional.pad(block_table, (0, 2))
    block_q = _BLOCK_M // (num_heads // num_kv_heads)
    _unified_attention_gluon_kernel[(num_kv_heads, num_tokens // block_q + num_seqs)](
        query_ptr=q,
        key_cache_ptr=key_cache,
        value_cache_ptr=value_cache,
        output_ptr=out,
        block_tables_ptr=block_table,
        seq_lens_ptr=seq_lens,
        query_start_len_ptr=cu_seqlens_q,
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=out.stride(0),
        output_stride_1=head_dim,
        SLIDING_WINDOW=window + 1 if window >= 0 else 0,
        num_blocks=key_cache.shape[0],
        stride_k_cache_0=key_cache.stride(0),
        stride_k_cache_1=key_cache.stride(1),
        stride_k_cache_2=key_cache.stride(2),
        stride_k_cache_3=key_cache.stride(3),
        stride_v_cache_0=value_cache.stride(0),
        stride_v_cache_1=value_cache.stride(1),
        stride_v_cache_2=value_cache.stride(2),
        stride_v_cache_3=value_cache.stride(3),
        block_table_stride=block_table.stride(0),
        num_seqs=num_seqs,
        SCALE=scale,
        NUM_QUERY_HEADS=num_heads,
        NUM_KV_HEADS=num_kv_heads,
        BLOCK_SIZE=key_cache.shape[1],
        TILE_SIZE=_TILE,
        HEAD_SIZE=head_dim,
        BLOCK_Q=block_q,
        BLOCK_M=_BLOCK_M,
        MFMA_DIM=_MFMA_DIM,
        ARCH_NAME="gfx950",
        waves_per_eu=0,
        # Buffer ops take 32-bit offsets.
        USE_LOAD_BUFFER_OP=max(_span_bytes(key_cache), _span_bytes(value_cache))
        <= _MAX_INT32,
        USE_STORE_BUFFER_OP=_span_bytes(out) <= _MAX_INT32,
        num_warps=_NUM_WARPS,
        NUM_BUFFERS=_NUM_BUFFERS,
        gate_ptr=gate,
        stride_gate=gate.stride(0),
        tsink_ptr=sinks,
        stride_tsink=sinks.stride(0),
        r_ptr=r,
        stride_r_t=r.stride(0),
        stride_r_h=r.stride(1),
        wt_ptr=proj_t,
        D_REL=r.shape[2],
        REL_E=proj_t.shape[0],
        enable_fp_fusion=True,
    )
    return out
