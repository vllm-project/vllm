# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drafting attention: canvas self-attention and the joint verify+canvas pass
(FA4 on Blackwell, FA3 on Hopper)."""

import functools
import importlib.util
import math
import os
import weakref
from typing import TYPE_CHECKING

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
    unified_kv_cache_update,
)
from vllm.model_executor.warmup.cutedsl_warmup import (
    CuTeDSLCompileUnit,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .attention_ops import (
    _HAS_SM100_FA4_COMBINE,
    _SPLIT_KV_TOKENS,
    _SPLIT_MIN_REQS,
    _cache_views,
    _direct_fa4,
    _flash_attn,
    _joint_splits,
    _paged_cache,
    _quantize_query,
    _scheduled_attention,
    _warm_scheduled_fa4,
)
from .canvas import ZayaCanvas
from .common import _LAUNCH_PDL, _PDL

# The ROCm paths (vllm/models/zaya/amd); checked once, not per layer per step
_IS_ROCM = current_platform.is_rocm()
if _IS_ROCM:
    from vllm.platforms.rocm import on_gfx950

    _ON_GFX950 = on_gfx950()
else:
    _ON_GFX950 = False

_HAS_CUTEDSL_SHORT_JOINT = (
    not _IS_ROCM
    and current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)

if TYPE_CHECKING:
    from .attention import ZayaAttention
    from .model import ZayaForCausalLM

logger = init_logger(__name__)


@triton.jit
def _canvas_self_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    context_ptr,
    context_lse_ptr,
    context_start_ptr,
    out_ptr,
    key_cache_ptr,
    value_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    q_scale_ptr,
    block_table_ptr,
    anchor_ptr,
    scheduled_out_ptr,
    scheduled_start_ptr,
    stride_q,
    stride_qh,
    stride_k,
    stride_kh,
    stride_v,
    stride_vh,
    stride_c,
    stride_ch,
    stride_lse,
    stride_lse_row,
    stride_o,
    stride_oh,
    stride_cache_block,
    stride_cache_pos,
    stride_cache_head,
    stride_block_table,
    scale,
    lse_scale,
    base_ptr,
    ROWS: tl.constexpr,
    ROWS_P: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    CAUSAL_LEAD: tl.constexpr,
    CACHE_TAIL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COPY_SCHEDULED: tl.constexpr,
    Q_AT_CONTEXT: tl.constexpr,
    USE_PDL: tl.constexpr,
    DEV_BASE: tl.constexpr = False,
    TAIL_STRICT: tl.constexpr = False,
    HAS_KV_SCALES: tl.constexpr = True,
):
    """One canvas segment and query head: bidirectional attention within the
    segment (its first row attends only itself if CAUSAL_LEAD), merged by LSE
    with the segment's attention to the cache, whose rows start at
    `context_start[segment]`.

    With CACHE_TAIL, that attention to the cache covered, for canvas row `i`,
    the keys up to `anchor - ROWS + i` only; this adds the rest up to the anchor.
    With COPY_SCHEDULED, the request's scheduled rows follow its canvas in the
    context; they are copied to `scheduled_out` from `scheduled_start[segment]` by
    the programs with `program_id(2) == 1`.

    The context LSE is `context_lse[head * stride_lse + row * stride_lse_row]`,
    times `lse_scale` (trtllm-gen's is log2). With DEV_BASE, `base = [first
    canvas row, canvas count]` on the device (a FULL-graph mixed step): canvas
    rows of k/v/out start at `base[0]` and programs past `base[1]` return.
    """
    seg = tl.program_id(0)
    head = tl.program_id(1)
    row_base = 0
    if DEV_BASE:
        if seg >= tl.load(base_ptr + 1):
            return
        row_base = tl.load(base_ptr)
    kv_head = head // GROUP
    d = tl.arange(0, D)
    local = tl.arange(0, ROWS_P)
    valid = local < ROWS
    clamped = tl.minimum(local, ROWS - 1)
    context_start = tl.load(context_start_ptr + seg)
    if CACHE_TAIL:
        anchor = tl.load(anchor_ptr + seg)
    if USE_PDL:
        # Let the next kernel launch now: it loads its static weights, then
        # waits (gdc_wait) for this whole grid before reading our outputs
        tl.extra.cuda.gdc_launch_dependents()
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if tl.program_id(2) == 1:
        if COPY_SCHEDULED:
            start = tl.load(scheduled_start_ptr + seg)
            count = tl.load(scheduled_start_ptr + seg + 1) - start
            for j0 in range(0, count, ROWS_P):
                j = j0 + local
                m = (j < count)[:, None]
                x = tl.load(
                    context_ptr
                    + (context_start + ROWS + j)[:, None] * stride_c
                    + head * stride_ch
                    + d,
                    mask=m,
                )
                tl.store(
                    scheduled_out_ptr
                    + (start + j)[:, None] * stride_o
                    + head * stride_oh
                    + d,
                    x.to(out_ptr.dtype.element_ty),
                    mask=m,
                )
        return
    row = row_base + seg * ROWS + clamped
    context_row = context_start + clamped
    q_row = context_row if Q_AT_CONTEXT else row
    q = tl.load(q_ptr + q_row[:, None] * stride_q + head * stride_qh + d)
    if q_ptr.dtype.element_ty == tl.float8e4nv:
        # FP8 queries packed for an FP8 KV cache
        q = (q.to(tl.float32) * tl.load(q_scale_ptr)).to(v_ptr.dtype.element_ty)
    k = tl.load(k_ptr + row[:, None] * stride_k + kv_head * stride_kh + d)
    v = tl.load(v_ptr + row[:, None] * stride_v + kv_head * stride_vh + d)
    context_lse = (
        tl.load(context_lse_ptr + head * stride_lse + context_row * stride_lse_row)
        * lse_scale
    )
    context = tl.load(
        context_ptr + context_row[:, None] * stride_c + head * stride_ch + d
    ).to(tl.float32)
    if CACHE_TAIL:
        # With TAIL_STRICT (TF draft), anchor_ptr holds context_lens (L) and
        # row i already saw keys 0 .. L - ROWS + i, so missing keys are strictly
        # tail_j > i at pos = L - ROWS + tail_j. Otherwise (SF), anchor_ptr
        # holds anchor (L - 1) and row i saw 0 .. anchor - ROWS + i, so missing
        # keys are tail_j >= i at pos = anchor - ROWS + 1 + tail_j.
        pos = anchor - ROWS + local if TAIL_STRICT else anchor - ROWS + 1 + local
        in_cache = valid & (pos >= 0)
        pos = tl.maximum(pos, 0)
        block = tl.load(
            block_table_ptr + seg * stride_block_table + pos // BLOCK_SIZE,
            mask=in_cache,
            other=0,
        )
        slot = (
            block.to(tl.int64) * stride_cache_block
            + (pos % BLOCK_SIZE) * stride_cache_pos
            + kv_head * stride_cache_head
        )[:, None] + d
        tail_k = tl.load(key_cache_ptr + slot, mask=in_cache[:, None], other=0.0)
        tail_v = tl.load(value_cache_ptr + slot, mask=in_cache[:, None], other=0.0)
        if HAS_KV_SCALES:
            tail_k = (tail_k.to(tl.float32) * tl.load(k_scale_ptr)).to(q.dtype)
            tail_v = (tail_v.to(tl.float32) * tl.load(v_scale_ptr)).to(v.dtype)
    s = tl.dot(q, tl.trans(k)) * scale
    visible = valid[None, :]
    if CAUSAL_LEAD:
        visible = visible & ((local[:, None] > 0) | (local[None, :] == 0))
    s = tl.where(visible, s, float("-inf"))
    m = tl.max(s, 1)
    if CACHE_TAIL:
        tail_s = tl.dot(q, tl.trans(tail_k)) * scale
        if TAIL_STRICT:
            tail_visible = in_cache[None, :] & (local[None, :] > local[:, None])
        else:
            tail_visible = in_cache[None, :] & (local[None, :] >= local[:, None])
        tail_s = tl.where(tail_visible, tail_s, float("-inf"))
        m = tl.maximum(m, tl.max(tail_s, 1))
    p = tl.exp(s - m[:, None])
    norm = tl.sum(p, 1)
    own = tl.dot(p.to(v.dtype), v)
    if CACHE_TAIL:
        tail_p = tl.exp(tail_s - m[:, None])
        norm += tl.sum(tail_p, 1)
        own = tl.dot(tail_p.to(v.dtype), tail_v, own)
    own = own / norm[:, None]
    own_lse = m + tl.log(norm)
    lse = tl.maximum(own_lse, context_lse)
    lse = lse + tl.log(tl.exp(own_lse - lse) + tl.exp(context_lse - lse))
    # A row may have no cached keys of its own before the tail
    context = tl.where((context_lse > float("-inf"))[:, None], context, 0.0)
    out = (
        context * tl.exp(context_lse - lse)[:, None]
        + own * tl.exp(own_lse - lse)[:, None]
    )
    tl.store(
        out_ptr + row[:, None] * stride_o + head * stride_oh + d,
        out.to(out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )


def _canvas_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Canvas rows attend to their request's cached tokens through its anchor
    and, bidirectionally, to their own canvas; the two parts merge by LSE."""
    canvas: ZayaCanvas = attention.canvas  # type: ignore[assignment]
    if _IS_ROCM:
        from ..amd.rocm import canvas_context, tf_draft_attention

        if _ON_GFX950 and tf_draft_attention(attention, query, key, value, output):
            return
        # No FlashAttention varlen on ROCm: Triton split-K paged attention

        context, context_lse = canvas_context(attention, query)
        _merge_canvas_self_attention(
            attention,
            query,
            key,
            value,
            context,
            context_lse,
            canvas.query_start_loc,
            output,
        )
        return
    _, layer, key_cache, value_cache, descales = _paged_cache(attention)
    if (
        _tf_trtllm_draft_enabled()
        and canvas.leading_token
        and canvas.trtllm_bf16
        and not descales
        and key_cache.dtype == torch.bfloat16
        and query.dtype == torch.bfloat16
        and output.dtype == torch.bfloat16
        and 0 < canvas.num_reqs <= min(32, canvas.trtllm_bf16_max_reqs)
        and canvas.block_table is not None
    ):
        _canvas_attention_trtllm(
            attention,
            canvas,
            layer,
            query,
            key,
            value,
            key_cache,
            value_cache,
            output,
        )
        return
    if (
        _HAS_SM100_FA4_COMBINE
        and getattr(layer.impl, "vllm_flash_attn_version", None) == 4
        and not descales
        and 33 <= canvas.num_reqs <= 512
        and canvas.segment_rows == 17
        and canvas.leading_token
        and canvas.block_table is not None
        and attention.head_dim == 128
        and attention.num_q_heads == 8
        and attention.num_kv_heads == 2
        and key_cache.shape[1] in (32, 64)
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and key_cache.dtype == torch.bfloat16
        and output.dtype == torch.bfloat16
    ):
        from .cutedsl_highb_decode_attn import launch_highb_tf_draft_tensors

        if launch_highb_tf_draft_tensors(
            query,
            key,
            value,
            key_cache,
            value_cache,
            canvas.block_table,
            canvas.context_lens,
            canvas.query_start_loc,
            output,
            scale=layer.impl.scale,
            num_reqs=canvas.num_reqs,
            enable_pdl=_PDL,
        ):
            return
    splits = _joint_splits(
        canvas.num_reqs, canvas.max_model_len, "draft canvas attention"
    )
    context, context_lse = _flash_attn(
        q=_quantize_query(layer, query),
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=canvas.query_start_loc,
        max_seqlen_q=canvas.segment_rows,
        seqused_k=canvas.context_lens,
        # A bound that stays valid when the call is replayed in a CUDA graph
        max_seqlen_k=canvas.max_model_len,
        softmax_scale=layer.impl.scale,
        causal=False,
        block_table=canvas.block_table,
        return_softmax_lse=True,
        fa_version=layer.impl.vllm_flash_attn_version,
        **splits,
        **descales,
    )
    _merge_canvas_self_attention(
        attention,
        query,
        key,
        value,
        context,
        context_lse,
        canvas.query_start_loc,
        output,
    )


# Below _SPLIT_MIN_REQS requests (BF16 caches) the joint pass lets each request
# take up to this many KV splits. FA4's plan sizes every request's count from
# the step's contexts under that cap, on the device; FA4's default cap,
# SMs // (requests x KV heads), leaves a long request among short ones with few
# splits.
_JOINT_MAX_SPLITS = 32


def _joint_fa4_path(
    num_reqs: int, fp8: bool, plan_once: bool, split_policy: bool
) -> str:
    """How the joint pass calls FA4.

    - "plan": BF16 below _SPLIT_MIN_REQS requests with both switches on. Up to
      _JOINT_MAX_SPLITS splits per request; the first layer builds FA4's plan
      with its public `get_scheduler_metadata` and every layer passes it on.
    - "cap": the same split cap with `zaya_fa4_plan_once` off; FA4 plans per call.
    - "per_split": from _SPLIT_MIN_REQS requests, `_joint_splits`.
    - "fa4": FA4's own split choice (FP8 caches, or `zaya_fa4_split_policy` off).
    The last two are the calls from before the plan."""
    if num_reqs >= _SPLIT_MIN_REQS:
        return "per_split"
    if fp8 or not split_policy:
        return "fa4"
    return "plan" if plan_once else "cap"


def _joint_pass(layer) -> bool:
    """Whether this attention layer runs the joint pass: its backend runs FA3 or
    FA4, whose packed causal call takes paged keys and returns the LSE."""
    return getattr(layer.impl, "vllm_flash_attn_version", None) in (3, 4)


def _joint_fa4_args(
    canvas: ZayaCanvas,
    *,
    num_reqs: int,
    max_seqlen_q: int,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    fp8: bool,
) -> dict:
    """FA4 split arguments of this forward's joint pass, the same in every layer
    (built by the first layer, reused by the others; see `_joint_fa4_path`).

    The plan is FA4's own (`get_scheduler_metadata`, the same arguments as the
    call) and is not modified. FA4 re-arms its tile semaphore after each call
    that reuses it, so one plan serves every layer."""
    if canvas.fa4_args is not None:
        return canvas.fa4_args
    path = _joint_fa4_path(num_reqs, fp8, canvas.fa4_plan_once, canvas.fa4_split_policy)
    if path in ("plan", "cap"):
        args: dict = {"num_splits": _JOINT_MAX_SPLITS}
        if path == "plan":
            from vllm.vllm_flash_attn.cute.interface import get_scheduler_metadata

            args["scheduler_metadata"] = get_scheduler_metadata(
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=canvas.max_model_len,
                nheads=num_q_heads,
                nheads_kv=num_kv_heads,
                headdim=head_dim,
                num_splits=_JOINT_MAX_SPLITS,
                causal=True,
                cu_seqlens_q=cu_seqlens_q,
                seqused_k=seq_lens,
            )
    else:
        args = _joint_splits(num_reqs, canvas.max_model_len, "joint decode pass")
    canvas.fa4_args = args
    return args


def _joint_fa4(
    canvas: ZayaCanvas,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    num_reqs: int,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    softmax_scale: float,
    descales: dict,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    fa_version: int = 4,
    max_num_splits: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The joint pass's FlashAttention call, packed output and LSE. FA3 takes
    the backend's split cap (`max_num_splits`; 0: FA3's own choice), as the
    scheduled rows do. The forward (`_joint_attention`) and the start-up warm-up
    (`_warm_joint_fa4`) both call it, so the warm-up compiles the FA4 kernels
    serving uses."""
    if fa_version == 3:
        args: dict = {"num_splits": max_num_splits}
    else:
        args = _joint_fa4_args(
            canvas,
            num_reqs=num_reqs,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_q=cu_seqlens_q,
            seq_lens=seq_lens,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            fp8=bool(descales),
        )
    return _flash_attn(
        q=q,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        seqused_k=seq_lens,
        max_seqlen_k=canvas.max_model_len,
        softmax_scale=softmax_scale,
        causal=True,
        block_table=block_table,
        return_softmax_lse=True,
        fa_version=fa_version,
        **args,
        **descales,
    )


def _warm_joint_fa4(
    model: "ZayaForCausalLM", num_reqs: int, max_query_len: int
) -> None:
    """Run the joint pass's FA4 call once for each decode batch of `num_reqs`
    requests with 1..`max_query_len` scheduled rows, on the first layer's cache
    (keys read, nothing written) and a canvas of its own."""
    attention = model.model.layers[0].self_attn
    layer = attention.attn
    kv_cache = layer.kv_cache
    key_cache, value_cache, descales = _cache_views(
        attention, layer, kv_cache, num_reqs
    )
    source = model.canvas
    canvas = ZayaCanvas(
        source.rows, source.mask_token_id, source.max_model_len, source.max_reqs
    )
    canvas.fa4_plan_once = source.fa4_plan_once
    canvas.fa4_split_policy = source.fa4_split_policy
    device = kv_cache.device
    max_overlap = max(_canvas_overlap_max_reqs(), _tf_draft_overlap_max_reqs())
    if num_reqs == 1 and max_overlap > 0:
        _ensure_canvas_overlap_state(
            device,
            min(source.max_reqs, max_overlap) * (source.rows + 1),
            attention.num_q_heads,
            attention.head_dim,
            attention.o_proj.weight.dtype,
        )
    if (
        _HAS_CUTEDSL_SHORT_JOINT
        and num_reqs == 1
        and not descales
        and key_cache.dtype == torch.bfloat16
    ):
        from .cutedsl_short_joint_attn import (
            cutedsl_short_joint_max_reqs,
            ensure_cutedsl_short_joint_buffers,
        )

        fused_short_max = cutedsl_short_joint_max_reqs()
        if fused_short_max > 0:
            ensure_cutedsl_short_joint_buffers(
                device,
                max_reqs=min(source.max_reqs, fused_short_max),
                num_q_heads=attention.num_q_heads,
                max_packed_rows=source.rows + max_query_len,
                head_dim=attention.head_dim,
            )
    pages = triton.cdiv(canvas.max_model_len, key_cache.shape[1])
    block_table = torch.zeros(num_reqs, pages, dtype=torch.int32, device=device)
    if (
        num_reqs == 1
        and source.trtllm_bf16
        and not descales
        and key_cache.dtype == torch.bfloat16
    ):
        _warm_joint_trtllm(
            source,
            attention,
            layer,
            key_cache,
            value_cache,
            block_table,
            max_query_len,
            device,
        )
    if (
        _HAS_SM100_FA4_COMBINE
        and num_reqs == 1
        and source.max_reqs > 32
        and not descales
        and key_cache.dtype == torch.bfloat16
        and attention.head_dim == 128
        and attention.num_q_heads == 8
        and attention.num_kv_heads == 2
        and key_cache.shape[1] in (32, 64)
    ):
        from .cutedsl_highb_decode_attn import (
            warm_cutedsl_highb_decode_kernels,
            warm_cutedsl_highb_tma_maps,
        )

        warm_cutedsl_highb_decode_kernels(
            device, page_size=key_cache.shape[1], enable_pdl=_PDL
        )
        for decoder_layer in model.model.layers:
            l_attn = decoder_layer.self_attn
            l_layer = l_attn.attn
            if l_layer.kv_cache.numel() > 0:
                lk, lv, _ = _cache_views(l_attn, l_layer, l_layer.kv_cache, 1)
                warm_cutedsl_highb_tma_maps(lk, lv)
    for query_len in range(1, max_query_len + 1):
        rows = query_len + canvas.rows
        canvas.fa4_args = None  # a new step
        _joint_fa4(
            canvas,
            torch.zeros(
                num_reqs * rows,
                attention.num_q_heads,
                attention.head_dim,
                dtype=key_cache.dtype,
                device=device,
            ),
            key_cache,
            value_cache,
            num_reqs=num_reqs,
            cu_seqlens_q=torch.arange(
                0, (num_reqs + 1) * rows, rows, dtype=torch.int32, device=device
            ),
            max_seqlen_q=rows,
            seq_lens=torch.full((num_reqs,), rows, dtype=torch.int32, device=device),
            block_table=block_table,
            softmax_scale=layer.impl.scale,
            descales=descales,
            num_q_heads=attention.num_q_heads,
            num_kv_heads=attention.num_kv_heads,
            head_dim=attention.head_dim,
        )


class _JointFA4Warmup:
    """CuTeDSL warm-up provider (`cutedsl_warmup`) for the joint pass. It calls
    the joint pass's FA4 path as the forward does, for every decode batch the
    pass can see (1..max_num_seqs requests x 1..K+1 scheduled rows), so every
    FA4 kernel serving reaches is compiled before serving. Which of those calls
    share a kernel is FA4's business: calls whose kernels are already compiled
    only run them. It also warms the scheduled rows' split call
    (`_warm_scheduled_fa4`)."""

    def __init__(self, model: "ZayaForCausalLM"):
        self.model = weakref.ref(model)

    def get_cutedsl_warmup_compile_units(self) -> tuple[CuTeDSLCompileUnit, ...]:
        model = self.model()
        if model is None:
            return ()
        layer = model.model.layers[0].self_attn.attn
        if getattr(layer.impl, "vllm_flash_attn_version", None) != 4:
            return ()  # no FA4 joint pass
        if layer.kv_cache.numel() == 0:
            logger.warning(
                "ZAYA: no KV cache bound at the CuTeDSL warm-up; the joint "
                "pass's FA4 kernels compile on first use"
            )
            return ()
        config = model.vllm_config
        max_query_len = config.num_speculative_tokens + 1
        units = tuple(
            CuTeDSLCompileUnit(
                name="zaya_single_forward_joint_fa4",
                key=("zaya_single_forward_joint_fa4", id(model), num_reqs),
                compile=functools.partial(
                    _warm_joint_fa4, model, num_reqs, max_query_len
                ),
            )
            for num_reqs in range(1, config.scheduler_config.max_num_seqs + 1)
        )
        attention = model.model.layers[0].self_attn
        if not _direct_fa4(attention):
            return units
        scheduled = CuTeDSLCompileUnit(
            name="zaya_scheduled_fa4",
            key=("zaya_scheduled_fa4", id(model)),
            compile=functools.partial(
                _warm_scheduled_fa4,
                attention,
                config.model_config.max_model_len,
                config.model_config.dtype,
            ),
        )
        return (*units, scheduled)


# Joint decode pass on FlashInfer's trtllm-gen decode kernel (same causal
# packing, bottom-right aligned per request; its LSE is [row, head] in log2,
# which the merge rescales):
# - FP8 KV caches: below _FA4_DECODE_MIN_REQS requests, FA4 with fixed
#   per-request KV splits from there on.
# - BF16 KV caches (SM100): enabled by default up to `trtllm_bf16_max_reqs`
#   requests via `additional_config` (`zaya_sf_trtllm_bf16`,
#   `zaya_sf_trtllm_bf16_max_reqs`) or env (`ZAYA_SF_TRTLLM_BF16`,
#   `ZAYA_SF_TRTLLM_BF16_MAX_REQS`).
# ZAYA_SF_TRTLLM_ATTN=0 keeps FA4 throughout for both FP8 and BF16.
_SF_TRTLLM = os.environ.get("ZAYA_SF_TRTLLM_ATTN", "1") == "1"
_FA4_DECODE_MIN_REQS = int(os.environ.get("ZAYA_SF_FA4_DECODE_MIN_REQS", "32"))
# Above 32 reqs on SM100 (B * Hkv > num_sms / 2), trtllm-gen disables
# MultiCtasKv and falls back to PersistentGrouped (1 CTA per req x kv_head),
# stalling all SMs behind any long ragged straggler. Above 32 reqs, FA4 with
# per-request dynamic KV splits (_joint_splits) avoids that tail stall.
_DEFAULT_TRTLLM_BF16_MAX_REQS = 32
_FP8 = current_platform.fp8_dtype()
_LN2 = math.log(2.0)
_LOG2E = math.log2(math.e)
_TRTLLM_WS: dict[torch.device, torch.Tensor] = {}
_TRTLLM_COUNTER: dict[torch.device, torch.Tensor] = {}
_TRTLLM_WS_BYTES = 256 << 20

# Overlap the canvas self-attention + KV cache-tail compute on a secondary CUDA
# stream in parallel with the joint KV-cache attention pass (CUDA-graph safe
# fork-join DAG), then merge with a lightweight elementwise kernel on the main
# stream. ZAYA_SF_CANVAS_OVERLAP=0 keeps the single-stream path.
_CANVAS_OVERLAP_STATE: dict[torch.device, dict] = {}


def _canvas_overlap_max_reqs() -> int:
    if _IS_ROCM or not current_platform.is_cuda():
        return 0
    if os.environ.get("ZAYA_SF_CANVAS_OVERLAP", "1") in ("0", "false", "False", "no"):
        return 0
    return int(os.environ.get("ZAYA_SF_CANVAS_OVERLAP_MAX_REQS", "8"))


_TF_DRAFT_OVERLAP_MAX_REQS = 16


def _tf_draft_overlap_max_reqs() -> int:
    if (
        _IS_ROCM
        or not current_platform.is_cuda()
        or not current_platform.has_device_capability(100)
    ):
        return 0
    if os.environ.get("ZAYA_SF_CANVAS_OVERLAP", "1") in ("0", "false", "False", "no"):
        return 0
    return _TF_DRAFT_OVERLAP_MAX_REQS


def _ensure_canvas_overlap_state(
    device: torch.device,
    rows: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> dict | None:
    """Return persistent `(stream, fork_event, join_event, own, own_lse)` for
    2-stream canvas overlap on `device`, or None if allocation would happen
    during CUDA graph capture."""
    st = _CANVAS_OVERLAP_STATE.get(device)
    need_init = st is None
    need_grow = st is not None and (
        st["own"].shape[0] < rows
        or st["own"].shape[1] != num_heads
        or st["own"].shape[2] != head_dim
        or st["own"].dtype != dtype
    )
    if (need_init or need_grow) and torch.cuda.is_current_stream_capturing():
        return None
    if need_init:
        st = _CANVAS_OVERLAP_STATE[device] = {
            "stream": torch.cuda.Stream(device=device),
            "e_fork": torch.cuda.Event(),
            "e_join": torch.cuda.Event(),
            "own": torch.empty((rows, num_heads, head_dim), dtype=dtype, device=device),
            "own_lse": torch.empty(
                (rows, num_heads), dtype=torch.float32, device=device
            ),
        }
    elif need_grow:
        assert st is not None
        new_rows = max(rows, st["own"].shape[0])
        st["own"] = torch.empty(
            (new_rows, num_heads, head_dim), dtype=dtype, device=device
        )
        st["own_lse"] = torch.empty(
            (new_rows, num_heads), dtype=torch.float32, device=device
        )
    return st


@triton.jit
def _canvas_own_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    context_start_ptr,
    key_cache_ptr,
    value_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    q_scale_ptr,
    block_table_ptr,
    anchor_ptr,
    own_out_ptr,
    own_lse_ptr,
    stride_q,
    stride_qh,
    stride_k,
    stride_kh,
    stride_v,
    stride_vh,
    stride_cache_block,
    stride_cache_pos,
    stride_cache_head,
    stride_block_table,
    scale_log2,
    ROWS: tl.constexpr,
    ROWS_P: tl.constexpr,
    GROUP: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    CAUSAL_LEAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    Q_AT_CONTEXT: tl.constexpr,
    HAS_KV_SCALES: tl.constexpr,
    TAIL_STRICT: tl.constexpr = False,
):
    """Canvas self-attention + KV cache-tail compute (independent of the joint
    KV-cache pass) executed on an auxiliary stream in parallel with FMHA/FA4."""
    seg = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // GROUP
    d = tl.arange(0, D)
    local = tl.arange(0, ROWS_P)
    valid = local < ROWS
    clamped = tl.minimum(local, ROWS - 1)
    context_start = tl.load(context_start_ptr + seg)
    anchor = tl.load(anchor_ptr + seg)

    row = seg * ROWS + clamped
    q_row = context_start + clamped if Q_AT_CONTEXT else row
    q = tl.load(q_ptr + q_row[:, None] * stride_q + head * stride_qh + d)
    if q_ptr.dtype.element_ty == tl.float8e4nv:
        q = (q.to(tl.float32) * tl.load(q_scale_ptr)).to(v_ptr.dtype.element_ty)
    k = tl.load(k_ptr + row[:, None] * stride_k + kv_head * stride_kh + d)
    v = tl.load(v_ptr + row[:, None] * stride_v + kv_head * stride_vh + d)

    pos = anchor - ROWS + local if TAIL_STRICT else anchor - ROWS + 1 + local
    in_cache = valid & (pos >= 0)
    pos = tl.maximum(pos, 0)
    block = tl.load(
        block_table_ptr + seg * stride_block_table + pos // BLOCK_SIZE,
        mask=in_cache,
        other=0,
    )
    slot = (
        block.to(tl.int64) * stride_cache_block
        + (pos % BLOCK_SIZE) * stride_cache_pos
        + kv_head * stride_cache_head
    )[:, None] + d
    tail_k = tl.load(key_cache_ptr + slot, mask=in_cache[:, None], other=0.0)
    tail_v = tl.load(value_cache_ptr + slot, mask=in_cache[:, None], other=0.0)
    if HAS_KV_SCALES:
        tail_k = (tail_k.to(tl.float32) * tl.load(k_scale_ptr)).to(q.dtype)
        tail_v = (tail_v.to(tl.float32) * tl.load(v_scale_ptr)).to(v.dtype)

    s = tl.dot(q, tl.trans(k)) * scale_log2
    visible = valid[None, :]
    if CAUSAL_LEAD:
        visible = visible & ((local[:, None] > 0) | (local[None, :] == 0))
    s = tl.where(visible, s, float("-inf"))
    tail_s = tl.dot(q, tl.trans(tail_k)) * scale_log2
    if TAIL_STRICT:
        tail_visible = in_cache[None, :] & (local[None, :] > local[:, None])
    else:
        tail_visible = in_cache[None, :] & (local[None, :] >= local[:, None])
    tail_s = tl.where(tail_visible, tail_s, float("-inf"))
    m = tl.maximum(tl.max(s, 1), tl.max(tail_s, 1))
    p = tl.exp2(s - m[:, None])
    tail_p = tl.exp2(tail_s - m[:, None])
    norm = tl.sum(p, 1) + tl.sum(tail_p, 1)
    own = tl.dot(p.to(v.dtype), v)
    own = tl.dot(tail_p.to(v.dtype), tail_v, own) / norm[:, None]
    own_lse = m + tl.log2(norm)

    tl.store(
        own_out_ptr + (row[:, None] * HQ + head) * D + d,
        own.to(own_out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )
    tl.store(own_lse_ptr + row * HQ + head, own_lse, mask=valid)


@triton.jit
def _canvas_merge_only_kernel(
    own_ptr,
    own_lse_ptr,
    context_ptr,
    context_lse_ptr,
    context_start_ptr,
    out_ptr,
    scheduled_out_ptr,
    scheduled_start_ptr,
    stride_c,
    stride_ch,
    stride_lse,
    stride_lse_row,
    stride_o,
    stride_oh,
    lse_scale_log2,
    ROWS: tl.constexpr,
    ROWS_P: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    USE_PDL: tl.constexpr,
    COPY_SCHEDULED: tl.constexpr = True,
):
    """Lightweight elementwise LSE merge of precomputed `(own, own_lse)` with
    the joint pass's `(context, context_lse)` plus optional scheduled-row copy."""
    seg = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, D)
    local = tl.arange(0, ROWS_P)
    valid = local < ROWS
    clamped = tl.minimum(local, ROWS - 1)
    context_start = tl.load(context_start_ptr + seg)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    if COPY_SCHEDULED:  # noqa: SIM102
        if tl.program_id(2) == 1:
            start = tl.load(scheduled_start_ptr + seg)
            count = tl.load(scheduled_start_ptr + seg + 1) - start
            for j0 in range(0, count, ROWS_P):
                j = j0 + local
                m = (j < count)[:, None]
                x = tl.load(
                    context_ptr
                    + (context_start + ROWS + j)[:, None] * stride_c
                    + head * stride_ch
                    + d,
                    mask=m,
                )
                tl.store(
                    scheduled_out_ptr
                    + (start + j)[:, None] * stride_o
                    + head * stride_oh
                    + d,
                    x.to(out_ptr.dtype.element_ty),
                    mask=m,
                )
            return
    row = seg * ROWS + clamped
    context_row = context_start + clamped
    own = tl.load(own_ptr + (row[:, None] * HQ + head) * D + d).to(tl.float32)
    own_lse = tl.load(own_lse_ptr + row * HQ + head)
    context = tl.load(
        context_ptr + context_row[:, None] * stride_c + head * stride_ch + d
    ).to(tl.float32)
    context_lse = (
        tl.load(context_lse_ptr + head * stride_lse + context_row * stride_lse_row)
        * lse_scale_log2
    )
    ctx_ok = context_lse > float("-inf")
    ml = tl.where(ctx_ok, tl.maximum(own_lse, context_lse), own_lse)
    w_own = tl.exp2(own_lse - ml)
    w_ctx = tl.where(ctx_ok, tl.exp2(context_lse - ml), 0.0)
    inv_den = 1.0 / (w_own + w_ctx)
    context = tl.where(ctx_ok[:, None], context, 0.0)
    out = (own * w_own[:, None] + context * w_ctx[:, None]) * inv_den[:, None]
    tl.store(
        out_ptr + row[:, None] * stride_o + head * stride_oh + d,
        out.to(out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )


@functools.cache
def _trtllm_bf16_available() -> bool:
    return (
        not _IS_ROCM
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and importlib.util.find_spec("flashinfer") is not None
    )


def _resolve_trtllm_bf16_config(extra: dict) -> tuple[bool, int]:
    """Resolve `(enabled, max_reqs)` for the BF16 trtllm-gen joint decode pass."""
    if not _SF_TRTLLM or not _trtllm_bf16_available():
        return False, 0
    if "zaya_sf_trtllm_bf16" in extra:
        enabled = bool(extra["zaya_sf_trtllm_bf16"])
    elif "ZAYA_SF_TRTLLM_BF16" in os.environ:
        enabled = os.environ["ZAYA_SF_TRTLLM_BF16"] == "1"
    else:
        enabled = True
    if "zaya_sf_trtllm_bf16_max_reqs" in extra:
        max_reqs = int(extra["zaya_sf_trtllm_bf16_max_reqs"])
    else:
        max_reqs = int(
            os.environ.get(
                "ZAYA_SF_TRTLLM_BF16_MAX_REQS", str(_DEFAULT_TRTLLM_BF16_MAX_REQS)
            )
        )
    if not enabled or max_reqs <= 0:
        return False, 0
    return True, max_reqs


def _ensure_trtllm_buffers(
    device: torch.device, max_tokens: int, num_heads: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Allocate or reuse the trtllm-gen workspace and multi-CTA-KV counter
    buffer on `device`. Called eagerly during model init so the buffers are
    accounted for before KV-cache profiling and stay out of CUDA graph pools.
    """
    ws = _TRTLLM_WS.get(device)
    if ws is None:
        ws = _TRTLLM_WS[device] = torch.zeros(
            _TRTLLM_WS_BYTES, dtype=torch.uint8, device=device
        )
    counter = _TRTLLM_COUNTER.get(device)
    try:
        from flashinfer.utils import (
            get_device_sm_count,
            get_trtllm_gen_multi_ctas_kv_counter_bytes,
        )

        min_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
            max(max_tokens, 1), num_heads, get_device_sm_count(device)
        )
        if counter is None or counter.numel() < min_bytes:
            counter = _TRTLLM_COUNTER[device] = torch.zeros(
                min_bytes, dtype=torch.uint8, device=device
            )
    except (ImportError, AttributeError):
        counter = None
    return ws, counter


def _use_joint_trtllm(
    canvas: ZayaCanvas, q_dtype: torch.dtype, has_descales: bool
) -> bool:
    if not _SF_TRTLLM:
        return False
    if has_descales:
        return (
            q_dtype == _FP8
            and canvas.num_reqs < _FA4_DECODE_MIN_REQS
            and _trtllm_bf16_available()
        )
    return (
        canvas.trtllm_bf16
        and q_dtype == torch.bfloat16
        and canvas.num_reqs <= canvas.trtllm_bf16_max_reqs
    )


def _tf_trtllm_draft_enabled() -> bool:
    return _SF_TRTLLM and _trtllm_bf16_available()


def _canvas_attention_trtllm(
    attention: "ZayaAttention",
    canvas: ZayaCanvas,
    layer: Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """TF draft canvas attention via FlashInfer's BF16 trtllm-gen decode kernel
    plus strict KV cache-tail recovery and optional 2-stream overlap."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    assert canvas.block_table is not None
    num_reqs = canvas.num_reqs
    rows = canvas.segment_rows
    overlap_st = None
    if num_reqs <= _tf_draft_overlap_max_reqs():
        overlap_st = _ensure_canvas_overlap_state(
            value.device,
            num_reqs * rows,
            attention.num_q_heads,
            attention.head_dim,
            output.dtype,
        )
    if overlap_st is not None:
        main_stream = torch.cuda.current_stream(value.device)
        aux_stream = overlap_st["stream"]
        overlap_st["e_fork"].record(main_stream)
        with torch.cuda.stream(aux_stream):
            aux_stream.wait_event(overlap_st["e_fork"])
            _canvas_own_attention_kernel[(num_reqs, attention.num_q_heads)](
                query,
                key,
                value,
                canvas.query_start_loc,
                key_cache,
                value_cache,
                layer._k_scale,
                layer._v_scale,
                layer._q_scale,
                canvas.block_table,
                canvas.context_lens,
                overlap_st["own"],
                overlap_st["own_lse"],
                query.stride(0),
                query.stride(1),
                key.stride(0),
                key.stride(1),
                value.stride(0),
                value.stride(1),
                key_cache.stride(0),
                key_cache.stride(1),
                key_cache.stride(2),
                canvas.block_table.stride(0),
                layer.impl.scale * _LOG2E,
                ROWS=rows,
                ROWS_P=triton.next_power_of_2(rows),
                GROUP=attention.num_q_heads // attention.num_kv_heads,
                HQ=attention.num_q_heads,
                D=attention.head_dim,
                CAUSAL_LEAD=canvas.leading_token,
                BLOCK_SIZE=key_cache.shape[1],
                Q_AT_CONTEXT=False,
                HAS_KV_SCALES=False,
                TAIL_STRICT=True,
                num_warps=4,
            )
            overlap_st["e_join"].record(aux_stream)
    ws, counter = _ensure_trtllm_buffers(query.device, query.shape[0], query.shape[1])
    context = torch.empty(query.shape, dtype=output.dtype, device=query.device)
    lse = torch.empty(query.shape[:2], dtype=torch.float32, device=query.device)
    max_kv_cap = canvas.block_table.shape[1] * key_cache.shape[1]
    trtllm_batch_decode_with_kv_cache(
        query=query,
        kv_cache=(key_cache, value_cache),
        workspace_buffer=ws,
        block_tables=canvas.block_table,
        seq_lens=canvas.context_lens,
        max_seq_len=min(canvas.max_model_len, max_kv_cap),
        bmm1_scale=layer._q_scale_float * layer._k_scale_float * layer.impl.scale,
        bmm2_scale=layer._v_scale_float,
        out=context,
        kv_layout="NHD",
        enable_pdl=_PDL,
        q_len_per_req=None,
        max_q_len=rows,
        cum_seq_lens_q=canvas.query_start_loc,
        lse=lse,
        return_lse=True,
        multi_ctas_kv_counter_buffer=counter,
    )
    context_lse = lse.t()
    if overlap_st is not None:
        torch.cuda.current_stream(value.device).wait_event(overlap_st["e_join"])
        _canvas_merge_only_kernel[(num_reqs, attention.num_q_heads, 1)](
            overlap_st["own"],
            overlap_st["own_lse"],
            context,
            context_lse,
            canvas.query_start_loc,
            output,
            output,
            canvas.query_start_loc,
            context.stride(0),
            context.stride(1),
            context_lse.stride(0),
            context_lse.stride(1),
            output.stride(0),
            output.stride(1),
            1.0,
            ROWS=rows,
            ROWS_P=triton.next_power_of_2(rows),
            HQ=attention.num_q_heads,
            D=attention.head_dim,
            USE_PDL=_PDL,
            COPY_SCHEDULED=False,
            num_warps=4 if num_reqs <= 16 else 2,
            **_LAUNCH_PDL,
        )
        return
    if (
        _HAS_SM100_FA4_COMBINE
        and rows == 17
        and canvas.leading_token
        and canvas.block_table is not None
        and attention.head_dim == 128
        and attention.num_q_heads == attention.num_kv_heads * 4
        and key_cache.shape[1] > 0
        and (key_cache.shape[1] & (key_cache.shape[1] - 1)) == 0
        and key_cache.stride() == value_cache.stride()
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and key_cache.dtype == torch.bfloat16
        and output.dtype == torch.bfloat16
    ):
        from .cutedsl_fa4_combine import launch_trtllm_canvas_tf

        launch_trtllm_canvas_tf(
            query,
            key,
            value,
            key_cache,
            value_cache,
            canvas.block_table,
            canvas.context_lens,
            canvas.query_start_loc,
            context,
            context_lse,
            output,
            scale=layer.impl.scale,
            num_reqs=num_reqs,
        )
        return
    _merge_canvas_self_attention(
        attention,
        query,
        key,
        value,
        context,
        context_lse,
        canvas.query_start_loc,
        output,
        cache=(layer, key_cache, value_cache),
        lse_scale=_LN2,
        anchor_positions=canvas.context_lens,
        tail_strict=True,
        has_kv_scales=False,
    )


def _warm_joint_trtllm(
    source: ZayaCanvas,
    attention: "ZayaAttention",
    layer: Attention,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    max_query_len: int,
    device: torch.device,
) -> None:
    """Warm FlashInfer's BF16 trtllm-gen decode kernels before graph capture."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    rows = max_query_len + source.rows
    warm_canvas = ZayaCanvas(
        source.rows, source.mask_token_id, source.max_model_len, source.max_reqs
    )
    warm_canvas.block_table = block_table
    warm_canvas.max_packed_rows = rows
    warm_canvas.packed_query_start_loc = torch.tensor(
        [0, rows], dtype=torch.int32, device=device
    )
    q = torch.zeros(
        rows,
        attention.num_q_heads,
        attention.head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    seq_lens = torch.tensor([rows], dtype=torch.int32, device=device)
    _joint_trtllm(
        warm_canvas,
        layer,
        q,
        key_cache,
        value_cache,
        seq_lens,
        torch.bfloat16,
    )
    # Also warm TF verify (return_lse=False) and TF draft (rows = source.rows + 1)
    ws, counter = _ensure_trtllm_buffers(device, rows, attention.num_q_heads)
    q_v = q[:max_query_len]
    out_v = torch.empty_like(q_v)
    trtllm_batch_decode_with_kv_cache(
        query=q_v,
        kv_cache=(key_cache, value_cache),
        workspace_buffer=ws,
        block_tables=block_table,
        seq_lens=torch.tensor([max_query_len], dtype=torch.int32, device=device),
        max_seq_len=source.max_model_len,
        bmm1_scale=layer._q_scale_float * layer._k_scale_float * layer.impl.scale,
        bmm2_scale=layer._v_scale_float,
        out=out_v,
        kv_layout="NHD",
        enable_pdl=_PDL,
        q_len_per_req=None,
        max_q_len=max_query_len,
        cum_seq_lens_q=torch.tensor(
            [0, max_query_len], dtype=torch.int32, device=device
        ),
        return_lse=False,
        multi_ctas_kv_counter_buffer=counter,
    )
    draft_rows = source.rows + 1
    if draft_rows <= rows:
        warm_canvas.max_packed_rows = draft_rows
        warm_canvas.packed_query_start_loc = torch.tensor(
            [0, draft_rows], dtype=torch.int32, device=device
        )
        _joint_trtllm(
            warm_canvas,
            layer,
            q[:draft_rows],
            key_cache,
            value_cache,
            torch.tensor([draft_rows], dtype=torch.int32, device=device),
            torch.bfloat16,
        )
    if (
        _HAS_SM100_FA4_COMBINE
        and attention.head_dim == 128
        and attention.num_q_heads == attention.num_kv_heads * 4
    ):
        from .cutedsl_fa4_combine import warm_trtllm_canvas_kernels

        warm_trtllm_canvas_kernels(block_size=key_cache.shape[1])


def _joint_trtllm(canvas, layer, q, key_cache, value_cache, seq_lens, out_dtype):
    """The joint pass on trtllm-gen: packed output and its LSE as `[head, row]`
    (log2, see `_merge_canvas_self_attention`'s `lse_scale`)."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    ws, counter = _ensure_trtllm_buffers(q.device, q.shape[0], q.shape[1])
    out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
    trtllm_batch_decode_with_kv_cache(
        query=q,
        kv_cache=(key_cache, value_cache),
        workspace_buffer=ws,
        block_tables=canvas.block_table,
        seq_lens=seq_lens,
        max_seq_len=canvas.max_model_len,
        bmm1_scale=layer._q_scale_float * layer._k_scale_float * layer.impl.scale,
        bmm2_scale=layer._v_scale_float,
        out=out,
        kv_layout="NHD",
        enable_pdl=_PDL,
        q_len_per_req=None,
        max_q_len=canvas.max_packed_rows,
        cum_seq_lens_q=canvas.packed_query_start_loc,
        lse=lse,
        return_lse=True,
        multi_ctas_kv_counter_buffer=counter,
    )
    return out, lse.t()


def _joint_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Decode requests' scheduled and canvas rows in one causal FA4 pass, each
    request's rows packed as `[canvas, scheduled rows]`. Causally, canvas row
    `i` then sees the keys up to `anchor - rows + i`; the merge adds the rest."""
    canvas: ZayaCanvas = attention.canvas  # type: ignore[assignment]
    n = canvas.num_tokens
    query, key, value, output = (
        x.unflatten(1, (-1, attention.head_dim)) for x in (query, key, value, output)
    )
    metadata, layer, key_cache, value_cache, descales = _paged_cache(attention)
    if get_attention_context(attention.attn.layer_name)[3] is None:
        unified_kv_cache_update(key[:n], value[:n], attention.attn.layer_name)
    if canvas.pack_queries:
        packed_queries = canvas.packed_queries.unflatten(  # ty: ignore[missing-union-attribute]
            1, (-1, attention.head_dim)
        )
    else:
        packed_queries = _quantize_query(layer, query)[canvas.packed_sources]
    if canvas.mixed_plan is not None:
        _unified_attention(
            attention,
            canvas,
            layer,
            packed_queries,
            key,
            value,
            key_cache,
            value_cache,
            output,
        )
        return
    if _HAS_CUTEDSL_SHORT_JOINT:
        from .cutedsl_short_joint_attn import cutedsl_short_joint_attention

        if cutedsl_short_joint_attention(
            attention,
            packed_queries,
            key,
            value,
            output,
            key_cache,
            value_cache,
            metadata.seq_lens[: canvas.num_reqs],
            layer.impl.scale,
            has_descales=bool(descales),
            layer=layer,
        ):
            return
    # Fork canvas self-attention + KV cache-tail compute onto an auxiliary
    # stream in parallel with the joint KV-cache pass (CUDA-graph safe).
    num_reqs = canvas.num_reqs
    overlap_st = None
    if num_reqs <= _canvas_overlap_max_reqs() and canvas.block_table is not None:
        overlap_st = _ensure_canvas_overlap_state(
            value.device,
            num_reqs * canvas.segment_rows,
            attention.num_q_heads,
            attention.head_dim,
            output.dtype,
        )
    if overlap_st is not None:
        assert canvas.block_table is not None
        canvas_q = packed_queries if canvas.pack_queries else query[n:]
        canvas_k, canvas_v = key[n:], value[n:]
        main_stream = torch.cuda.current_stream(value.device)
        aux_stream = overlap_st["stream"]
        overlap_st["e_fork"].record(main_stream)
        with torch.cuda.stream(aux_stream):
            aux_stream.wait_event(overlap_st["e_fork"])
            _canvas_own_attention_kernel[(num_reqs, attention.num_q_heads)](
                canvas_q,
                canvas_k,
                canvas_v,
                canvas.packed_canvas_start,
                key_cache,
                value_cache,
                layer._k_scale,
                layer._v_scale,
                layer._q_scale,
                canvas.block_table,
                canvas.anchor_positions,
                overlap_st["own"],
                overlap_st["own_lse"],
                canvas_q.stride(0),
                canvas_q.stride(1),
                canvas_k.stride(0),
                canvas_k.stride(1),
                canvas_v.stride(0),
                canvas_v.stride(1),
                key_cache.stride(0),
                key_cache.stride(1),
                key_cache.stride(2),
                canvas.block_table.stride(0),
                layer.impl.scale * _LOG2E,
                ROWS=canvas.segment_rows,
                ROWS_P=triton.next_power_of_2(canvas.segment_rows),
                GROUP=attention.num_q_heads // attention.num_kv_heads,
                HQ=attention.num_q_heads,
                D=attention.head_dim,
                CAUSAL_LEAD=canvas.leading_token,
                BLOCK_SIZE=key_cache.shape[1],
                Q_AT_CONTEXT=canvas.pack_queries,
                HAS_KV_SCALES=bool(descales),
                num_warps=4,
            )
            overlap_st["e_join"].record(aux_stream)
    lse_scale = 1.0
    use_trtllm = _use_joint_trtllm(canvas, packed_queries.dtype, bool(descales))
    if use_trtllm:
        packed, lse = _joint_trtllm(
            canvas,
            layer,
            packed_queries,
            key_cache,
            value_cache,
            metadata.seq_lens[: canvas.num_reqs],
            value.dtype,
        )
        lse_scale = _LN2
    else:
        if (
            _HAS_SM100_FA4_COMBINE
            and overlap_st is None
            and not descales
            and 33 <= canvas.num_reqs <= 512
            and canvas.segment_rows == 16
            and not canvas.leading_token
            and canvas.max_packed_rows <= 24
            and canvas.block_table is not None
            and attention.head_dim == 128
            and attention.num_q_heads == 8
            and attention.num_kv_heads == 2
            and key_cache.shape[1] in (32, 64)
            and packed_queries.dtype == torch.bfloat16
            and key.dtype == torch.bfloat16
            and value.dtype == torch.bfloat16
            and key_cache.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
        ):
            from .cutedsl_highb_decode_attn import launch_highb_sf_tensors

            if launch_highb_sf_tensors(
                packed_queries,
                key[n:],
                value[n:],
                key_cache,
                value_cache,
                canvas.block_table,
                metadata.seq_lens[: canvas.num_reqs],
                canvas.anchor_positions,
                canvas.packed_canvas_start,
                canvas.scheduled_query_start_loc,
                output[:n],
                output[n:],
                scale=layer.impl.scale,
                num_reqs=canvas.num_reqs,
                enable_pdl=_PDL,
            ):
                return
        packed, lse = _joint_fa4(
            canvas,
            packed_queries,
            key_cache,
            value_cache,
            num_reqs=canvas.num_reqs,
            cu_seqlens_q=canvas.packed_query_start_loc,
            max_seqlen_q=canvas.max_packed_rows,
            seq_lens=metadata.seq_lens[: canvas.num_reqs],
            block_table=canvas.block_table,
            softmax_scale=layer.impl.scale,
            descales=descales,
            num_q_heads=attention.num_q_heads,
            num_kv_heads=attention.num_kv_heads,
            head_dim=attention.head_dim,
            fa_version=layer.impl.vllm_flash_attn_version,
            max_num_splits=metadata.max_num_splits,
        )
    if overlap_st is not None:
        torch.cuda.current_stream(value.device).wait_event(overlap_st["e_join"])
        out_c = output[n:]
        _canvas_merge_only_kernel[(num_reqs, attention.num_q_heads, 2)](
            overlap_st["own"],
            overlap_st["own_lse"],
            packed,
            lse,
            canvas.packed_canvas_start,
            out_c,
            output,
            canvas.scheduled_query_start_loc,
            packed.stride(0),
            packed.stride(1),
            lse.stride(0),
            lse.stride(1),
            out_c.stride(0),
            out_c.stride(1),
            lse_scale * _LOG2E,
            ROWS=canvas.segment_rows,
            ROWS_P=triton.next_power_of_2(canvas.segment_rows),
            HQ=attention.num_q_heads,
            D=attention.head_dim,
            USE_PDL=_PDL,
            num_warps=4 if num_reqs <= 16 else 2,
            **_LAUNCH_PDL,
        )
        return
    if (
        use_trtllm
        and _HAS_SM100_FA4_COMBINE
        and not descales
        and num_reqs <= 32
        and canvas.segment_rows == 16
        and not canvas.leading_token
        and canvas.block_table is not None
        and attention.head_dim == 128
        and attention.num_q_heads == attention.num_kv_heads * 4
        and key_cache.shape[1] > 0
        and (key_cache.shape[1] & (key_cache.shape[1] - 1)) == 0
        and key_cache.stride() == value_cache.stride()
        and packed_queries.dtype == torch.bfloat16
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and key_cache.dtype == torch.bfloat16
        and output.dtype == torch.bfloat16
    ):
        from .cutedsl_fa4_combine import launch_trtllm_canvas_sf

        launch_trtllm_canvas_sf(
            packed_queries if canvas.pack_queries else query[n:],
            key[n:],
            value[n:],
            key_cache,
            value_cache,
            canvas.block_table,
            canvas.anchor_positions,
            canvas.packed_canvas_start,
            canvas.scheduled_query_start_loc,
            packed,
            lse,
            output[n:],
            output,
            scale=layer.impl.scale,
            queries_packed=canvas.pack_queries,
            num_reqs=num_reqs,
        )
        return
    _merge_canvas_self_attention(
        attention,
        packed_queries if canvas.pack_queries else query[n:],
        key[n:],
        value[n:],
        packed,
        lse,
        canvas.packed_canvas_start,
        output[n:],
        cache=(layer, key_cache, value_cache),
        scheduled=(output, canvas.scheduled_query_start_loc),
        queries_packed=canvas.pack_queries,
        lse_scale=lse_scale,
    )


def _unified_attention(
    attention,
    canvas,
    layer,
    packed_queries,
    key,
    value,
    key_cache,
    value_cache,
    output,
):
    """A FULL-graph mixed prefill+decode step (`ZayaMixedGraphs`): every
    request's segments, from the step plan and padded with empty segments, in
    one FA4 varlen call, keys split at fixed positions (`_SPLIT_KV_TOKENS`, the
    same in every mixed step, so a prompt's rows round alike in any step), the
    scheduled rows gathered back to step order, every canvas merged in one
    launch, its row base on the device.

    FA4's split partials take `num_splits` x rows x heads x head_dim floats,
    sized by the model's length for a graph of at most 8192 rows. At least
    two, so every step runs FA4's split kernel."""
    plan = canvas.mixed_plan
    impl = layer.impl
    keys = canvas.max_model_len
    shape = (plan.max_segments, impl.num_kv_heads)
    context, context_lse = _flash_attn(
        q=packed_queries,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=plan.seg_cu,
        max_seqlen_q=packed_queries.shape[0],
        seqused_k=plan.seg_used,
        max_seqlen_k=keys,
        softmax_scale=impl.scale,
        causal=True,
        block_table=plan.seg_bt,
        return_softmax_lse=True,
        fa_version=4,
        num_splits=max(2, triton.cdiv(keys, _SPLIT_KV_TOKENS)),
        seqlen_k_per_split=_SPLIT_KV_TOKENS,
        q_descale=impl._descale(layer._q_scale, layer._q_scale_float, shape),
        k_descale=impl._descale(layer._k_scale, layer._k_scale_float, shape),
        v_descale=impl._descale(layer._v_scale, layer._v_scale_float, shape),
    )
    rows = packed_queries.shape[0]
    output.copy_(context.index_select(0, plan.packed[:rows]))
    _merge_canvas_self_attention(
        attention,
        packed_queries,
        key,
        value,
        context,
        context_lse,
        plan.canvas_start,
        output,
        cache=(layer, key_cache, value_cache),
        queries_packed=True,
        dev_base=plan.merge_base,
        num_programs=plan.max_reqs,
    )


def _merge_canvas_self_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    context: torch.Tensor,
    context_lse: torch.Tensor,
    context_start: torch.Tensor,
    output: torch.Tensor,
    cache: tuple[Attention, torch.Tensor, torch.Tensor] | None = None,
    scheduled: tuple[torch.Tensor, torch.Tensor] | None = None,
    queries_packed: bool = False,
    lse_scale: float = 1.0,
    dev_base: torch.Tensor | None = None,
    num_programs: int | None = None,
    anchor_positions: torch.Tensor | None = None,
    tail_strict: bool = False,
    has_kv_scales: bool = True,
) -> None:
    """Add each canvas's attention to itself (and, given `cache`, to the cache
    keys just before its anchor) to its attention to the cache. Given
    `scheduled = (output, query_start_loc)`, also copy each request's scheduled
    rows, which follow its canvas in `context`, into `output`. With
    `queries_packed`, canvas queries are at their context rows. With `dev_base`
    (the kernel's DEV_BASE), key/value/output hold the whole step's rows and
    `num_programs` canvases are launched."""
    canvas: ZayaCanvas = attention.canvas  # type: ignore[assignment]
    num_heads, num_kv_heads = query.shape[1], key.shape[1]
    layer, key_cache, value_cache = cache or (attention.attn, key, value)
    scheduled_out, scheduled_start = scheduled or (output, context_start)
    block_table: torch.Tensor = canvas.block_table  # type: ignore[assignment]
    anchors = canvas.anchor_positions if anchor_positions is None else anchor_positions
    num_programs = num_programs or canvas.num_reqs
    grid = (num_programs, num_heads, 2 if scheduled is not None else 1)
    _canvas_self_attention_kernel[grid](
        query,
        key,
        value,
        context,
        context_lse,
        context_start,
        output,
        key_cache,
        value_cache,
        layer._k_scale,
        layer._v_scale,
        layer._q_scale,
        block_table,
        anchors,
        scheduled_out,
        scheduled_start,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        context.stride(0),
        context.stride(1),
        context_lse.stride(0),
        context_lse.stride(1),
        output.stride(0),
        output.stride(1),
        key_cache.stride(0),
        key_cache.stride(1) if cache else 0,
        key_cache.stride(2) if cache else 0,
        block_table.stride(0),  # ty: ignore[missing-union-attribute]
        layer.impl.scale,
        lse_scale,
        context_start if dev_base is None else dev_base,
        ROWS=canvas.segment_rows,
        ROWS_P=triton.next_power_of_2(canvas.segment_rows),
        GROUP=num_heads // num_kv_heads,
        D=query.shape[2],
        CAUSAL_LEAD=canvas.leading_token,
        CACHE_TAIL=cache is not None,
        BLOCK_SIZE=key_cache.shape[1] if cache else 1,
        COPY_SCHEDULED=scheduled is not None,
        Q_AT_CONTEXT=queries_packed,
        USE_PDL=_PDL,
        DEV_BASE=dev_base is not None,
        TAIL_STRICT=tail_strict,
        HAS_KV_SCALES=has_kv_scales,
        num_warps=8 if num_programs <= 16 else 2,
        **_LAUNCH_PDL,
    )


def _zaya_single_forward_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    """Attention of a drafting forward: the scheduled rows as usual, then the canvas.

    An opaque op, so that whether a canvas runs is decided at run time.
    """
    attention = get_forward_context().no_compile_layers[layer_name]
    _single_forward_attention(attention, query, key, value, output)


@eager_break_during_capture
def _zaya_single_forward_attend(
    proj: torch.Tensor,
    positions: torch.Tensor,
    qkv: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    """CCA (`qkv` from `proj`) and then attention of a drafting layer, as one opaque
    op: a piecewise forward then runs one eager op and one graph piece fewer per
    layer than with `zaya_cca` and `zaya_single_forward_attention` back to back."""
    attention = get_forward_context().no_compile_layers[layer_name]
    attention.qkv_proj.mix(proj, positions, qkv)
    q, k, v = qkv.split([attention.q_size, attention.kv_size, attention.kv_size], -1)
    _single_forward_attention(attention, q, k, v, output)


def _single_forward_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    canvas: ZayaCanvas = attention.canvas  # type: ignore[assignment]
    if canvas.active and canvas.joint:
        _joint_attention(attention, query, key, value, output)
        return
    if canvas.active and _IS_ROCM:
        from ..amd.rocm import joint_attention

        if joint_attention(attention, query, key, value, output):
            return
    n = canvas.num_tokens if canvas.active else query.shape[0]
    if n and not canvas.active and _ON_GFX950:
        from ..amd.rocm import tf_verify_attention

        if tf_verify_attention(attention, query, key, value, output):
            return
    if n:
        _scheduled_attention(attention, query[:n], key[:n], value[:n], output[:n])
    if n < query.shape[0]:
        heads = (query.shape[0] - n, -1, attention.head_dim)
        _canvas_attention(
            attention,
            query[n:].view(heads),
            key[n:].view(heads),
            value[n:].view(heads),
            output[n:].view(heads),
        )
