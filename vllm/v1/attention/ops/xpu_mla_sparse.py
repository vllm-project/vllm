# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import LOG2E, LOGE2, tl, triton


@triton.jit
def _bf16_mla_sparse_kernel(
    q_buffer,
    kv_buffer,
    indices_ptr,
    out_ptr,
    softmax_lse_ptr,
    max_logits_ptr,
    attn_sink_ptr,
    seq_q,
    seq_kv,
    h_q,
    dim_qk,
    dim_v,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_kv_head,
    stride_out_token,
    stride_out_head,
    stride_lse,
    stride_indices_token,
    stride_indices_head,
    sm_scale,
    kv_group_num: tl.constexpr,
    index_topk: tl.constexpr,
    BLOCK_H: tl.constexpr,  # block size for num heads
    BLOCK_N: tl.constexpr,  # block size for indices
    BLOCK_DV: tl.constexpr,  # block size for dim_v
    BLOCK_DMODEL: tl.constexpr,  # block size for dim_nope
    BLOCK_DPE: tl.constexpr,  # block size for positional embedding
    LOGE2: tl.constexpr,
    HAS_ATTN_SINK: tl.constexpr,
):
    cur_q = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_kv_head_id = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    VALID_BLOCK_H: tl.constexpr = BLOCK_H if kv_group_num > BLOCK_H else kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    mask_h = mask_h & (cur_head < h_q)

    offs_dv = tl.arange(0, BLOCK_DV)
    off_q = (
        cur_q.to(tl.int64) * stride_q_token
        + cur_head[:, None].to(tl.int64) * stride_q_head
        + offs_dv[None, :]
    )
    q = tl.load(q_buffer + off_q, mask=mask_h[:, None], other=0.0)

    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        off_qpe = (
            cur_q.to(tl.int64) * stride_q_token
            + cur_head[:, None].to(tl.int64) * stride_q_head
            + offs_dpe[None, :]
        )
        # assume dim_qk == BLOCK_DMODEL + BLOCK_DPE
        mask_dpe = offs_dpe < dim_qk
        qpe = tl.load(
            q_buffer + off_qpe, mask=(mask_h[:, None]) & (mask_dpe[None, :]), other=0.0
        )

    # Use a finite sentinel rather than -inf: if every key in a chunk is
    # masked (e.g. leading -1 padding in `indices`) an -inf running max gives
    # re_scale = exp2(-inf - -inf) = NaN, permanently poisoning acc / e_sum.
    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - 1.0e30
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    indices_base = (
        cur_q.to(tl.int64) * stride_indices_token
        + cur_kv_head_id.to(tl.int64) * stride_indices_head
    )
    kv_head_off = cur_kv_head_id.to(tl.int64) * stride_kv_head

    for start_indice in range(0, index_topk, BLOCK_N):
        offs_indice = start_indice + tl.arange(0, BLOCK_N)
        mask_indice = offs_indice < index_topk
        indices = tl.load(
            indices_ptr + indices_base + offs_indice,
            mask=mask_indice,
            other=-1,
        )

        mask_kv = (indices >= 0) & (indices < seq_kv)
        if tl.max(mask_kv.to(tl.int32), axis=0) > 0:
            kv_off = indices.to(tl.int64) * stride_kv_token + kv_head_off
            if BLOCK_DPE > 0:
                # Load v after the softmax to keep it out of the qk live range.
                k = tl.load(
                    kv_buffer + kv_off[None, :] + offs_dv[:, None],
                    mask=mask_kv[None, :],
                    other=0.0,
                )
                qk = tl.dot(q, k.to(q.dtype))
                kpe = tl.load(
                    kv_buffer + kv_off[None, :] + offs_dpe[:, None],
                    mask=mask_kv[None, :],
                    other=0.0,
                )
                qk += tl.dot(qpe, kpe.to(q.dtype))
            else:
                # k_nope and v share the latent: load it once, reuse tl.trans(v).
                v = tl.load(
                    kv_buffer + kv_off[:, None] + offs_dv[None, :],
                    mask=mask_kv[:, None],
                    other=0.0,
                )
                qk = tl.dot(q, tl.trans(v).to(q.dtype))

            # apply scaling
            qk *= sm_scale
            qk = tl.where((mask_h[:, None]) & (mask_kv[None, :]), qk, -1.0e30)

            # online softmax
            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp2(e_max - n_e_max)
            p = tl.exp2(qk - n_e_max[:, None])
            acc *= re_scale[:, None]

            # score @ v
            if BLOCK_DPE > 0:
                v = tl.load(
                    kv_buffer + kv_off[:, None] + offs_dv[None, :],
                    mask=mask_kv[:, None],
                    other=0.0,
                )
            acc += tl.dot(p.to(v.dtype), v)

            # update global sum and max
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

    # A row with no valid key has e_sum == 0 (empty chunks are skipped); use 1
    # so lse stays finite and acc / e_sum is 0 instead of 0/0.
    e_sum = tl.where(e_sum == 0.0, 1.0, e_sum)
    max_logits = e_max * LOGE2
    # calculate lse (over the selected keys only, sink excluded)
    lse = max_logits + tl.log2(e_sum) * LOGE2

    if HAS_ATTN_SINK:
        # Extra logit in the softmax denominator with no value; e_max/e_sum are
        # in the log2 domain and LOGE2 = ln 2, so sink / LOGE2 = sink * log2(e).
        sink = tl.load(attn_sink_ptr + cur_head, mask=mask_h, other=float("-inf"))
        sink2 = sink / LOGE2
        m_final = tl.maximum(e_max, sink2)
        sink_scale = tl.exp2(e_max - m_final)
        acc *= sink_scale[:, None]
        e_sum = e_sum * sink_scale + tl.exp2(sink2 - m_final)

    # rescaling
    acc /= e_sum[:, None]

    # write output
    offs_o = (
        cur_q.to(tl.int64) * stride_out_token
        + cur_head[:, None].to(tl.int64) * stride_out_head
        + offs_dv[None, :]
    )
    tl.store(
        out_ptr + offs_o,
        acc.to(q.dtype),
        mask=mask_h[:, None],
    )

    offs_lse = cur_q.to(tl.int64) * stride_lse + cur_head
    tl.store(softmax_lse_ptr + offs_lse, lse, mask=mask_h)
    tl.store(max_logits_ptr + offs_lse, max_logits, mask=mask_h)


# reference implementation of bf16 sparse prefill kernel
def triton_bf16_mla_sparse_interface(
    q: torch.Tensor,  # [num_tokens, num_heads_q, dim_qk]
    kv: torch.Tensor,  # [num_tokens, num_heads_kv, dim_qk]
    indices: torch.Tensor,  # [num_tokens, num_heads_kv, topk]
    sm_scale: float,
    d_v: int = 512,
    block_dpe: int = 64,
    attn_sink: torch.Tensor | None = None,  # [num_heads_q] fp32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse MLA attention over a BF16 latent KV cache, using Triton.

    Args:
        q: Query tensor, [num_tokens, num_heads_q, dim_qk].
        kv: Latent KV cache tensor.
        indices: Sparse KV indices selected for each query token.
        sm_scale: Softmax scale applied to the QK product.
        d_v: Size of the value dimension.
        block_dpe: Size of positional embedding portion of dim_qk.
            Set to 0 when q/kv contain only the nope latent (e.g. DSv4
            prefill where RoPE is not split out).
        attn_sink: Optional per-head fp32 sink logit added to the softmax
            denominator (DSv4). It must be on `q`'s device, contiguous and
            at least `num_heads_q` long (extra padded entries are ignored).
            `-inf` entries are a no-op. The returned `softmax_lse` and
            `max_logits` are over the selected keys only and exclude the
            sink, so do not merge them with other partial results as if they
            included it.

    Returns:
        `out` `[num_tokens, num_heads_q, d_v]`, `max_logits`
        `[num_tokens, num_heads_q]` and the logsumexp `lse`
        `[num_tokens, num_heads_q]`.

    """
    num_tokens, num_heads_q, dim_qk = q.shape
    _, num_heads_kv, _ = kv.shape
    assert dim_qk == kv.shape[2], "q and kv have different head dimensions"

    # for deepseek v3.2, index topk should be 2048
    _, _, index_topk = indices.shape

    BLOCK_H = 16
    BLOCK_DPE = block_dpe
    BLOCK_DMODEL = dim_qk - BLOCK_DPE
    BLOCK_N = 16
    BLOCK_DV = 512
    assert d_v == BLOCK_DV, "only support d_v = 512"
    assert BLOCK_DMODEL == BLOCK_DV, "only support dim_qk - block_dpe == d_v"

    assert dim_qk == BLOCK_DMODEL + BLOCK_DPE, (
        "dim_qk does not match BLOCK_DMODEL + BLOCK_DPE"
    )
    assert num_heads_kv == 1, "only support kv head = 1 for now"
    assert index_topk % BLOCK_N == 0, "index_topk must be multiple of BLOCK_N"

    sm_scale *= LOG2E

    kv_group_num = num_heads_q // num_heads_kv
    grid = (
        num_tokens,
        triton.cdiv(num_heads_q, min(BLOCK_H, kv_group_num)),
    )

    out = torch.empty((num_tokens, num_heads_q, d_v), dtype=q.dtype, device=q.device)
    softmax_lse = torch.empty(
        (num_tokens, num_heads_q), dtype=torch.float32, device=q.device
    )
    max_logits = torch.empty(
        (num_tokens, num_heads_q), dtype=torch.float32, device=q.device
    )

    if attn_sink is not None:
        if attn_sink.dtype != torch.float32:
            raise TypeError(f"attn_sink must be float32, got {attn_sink.dtype}")
        if attn_sink.dim() != 1 or attn_sink.shape[0] < num_heads_q:
            raise ValueError(
                f"attn_sink must be 1-D with at least {num_heads_q} entries, "
                f"got shape {tuple(attn_sink.shape)}"
            )
        if attn_sink.device != q.device or not attn_sink.is_contiguous():
            raise ValueError("attn_sink must be contiguous and on q's device")

    _bf16_mla_sparse_kernel[grid](
        q_buffer=q,
        kv_buffer=kv,
        indices_ptr=indices,
        out_ptr=out,
        softmax_lse_ptr=softmax_lse,
        max_logits_ptr=max_logits,
        attn_sink_ptr=attn_sink,
        seq_q=num_tokens,
        seq_kv=kv.shape[0],
        h_q=num_heads_q,
        dim_qk=dim_qk,
        dim_v=d_v,
        stride_q_token=q.stride(0),
        stride_q_head=q.stride(1),
        stride_kv_token=kv.stride(0),
        stride_kv_head=kv.stride(1),
        stride_out_token=out.stride(0),
        stride_out_head=out.stride(1),
        stride_lse=softmax_lse.stride(0),
        stride_indices_token=indices.stride(0),
        stride_indices_head=indices.stride(1),
        sm_scale=sm_scale,
        kv_group_num=kv_group_num,
        index_topk=index_topk,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        BLOCK_DV=BLOCK_DV,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        LOGE2=LOGE2,
        HAS_ATTN_SINK=attn_sink is not None,
        num_warps=8,
    )

    return out, max_logits, softmax_lse
