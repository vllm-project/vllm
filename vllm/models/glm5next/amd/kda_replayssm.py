# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA ReplaySSM verify and materialize kernels (ROCm Triton)."""

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from vllm.config import VllmConfig
from vllm.config.mamba import MambaBackendEnum
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

RING_LEN = 32
WINDOW = 16
MATERIALIZE_LAYERS = 8


def ring_dtypes(
    state_dtype: torch.dtype,
) -> tuple[torch.dtype, torch.dtype, torch.dtype]:
    """Ring dtypes `(u, k, g)` that fit within one Mamba state page.

    With an fp32 recurrent state (`64 KiB * H` at D=128), all three rings in
    fp32 occupy `48 KiB * H` and preserve full IEEE fp32 replay precision.
    With a bf16 recurrent state (`32 KiB * H`), bf16 `u`/`k` + fp32 `g` occupy
    `32 KiB * H` and fit inside one state page.
    """
    if state_dtype == torch.float32:
        return (torch.float32, torch.float32, torch.float32)
    if state_dtype == torch.bfloat16:
        return (torch.bfloat16, torch.bfloat16, torch.float32)
    raise ValueError(f"Unsupported KDA ReplaySSM recurrent state dtype: {state_dtype}")


def ring_views(
    pages: torch.Tensor,
    num_heads: int,
    head_dim: int,
    state_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, ...]:
    """The u, k and g rings `[H, R, D]` from the start of each `[S, C]` int8 page."""
    shape = (num_heads, RING_LEN, head_dim)
    views, offset = [], 0
    for dtype in ring_dtypes(state_dtype):
        nbytes = math.prod(shape) * dtype.itemsize
        views.append(pages[:, offset : offset + nbytes].view(dtype).view(-1, *shape))
        offset += nbytes
    assert offset <= pages.size(1), "the rings must fit in one Mamba page"
    return tuple(views)


class _VerifyMetadataBuilder(GDNAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # A verify row's block table holds its state block and its ring block.
        self.num_speculative_blocks = 1
        self.spec_state_indices_tensor = self.spec_state_indices_tensor[:, :2]


class KDAReplaySSMVerifyBackend(GDNAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[GDNAttentionMetadataBuilder]:
        return _VerifyMetadataBuilder


def check_supported(
    vllm_config: VllmConfig,
    num_heads: int,
    head_dim: int,
    state_dtypes: tuple[torch.dtype, torch.dtype],
    lower_bound: float | None,
) -> None:
    cache_config = vllm_config.cache_config
    num_spec = vllm_config.num_speculative_tokens
    query_len = 1 + num_spec
    window = cache_config.replayssm_buffer_len
    min_lower_bound = math.log(torch.finfo(torch.float32).tiny) / max(query_len, 1)
    unsupported = {
        "non-ROCm platforms": not current_platform.is_rocm(),
        f"{num_spec} speculative tokens (needs 1..{WINDOW - 1})": not (
            1 <= num_spec <= WINDOW - 1
        ),
        f"--replayssm-buffer-len {window} (needs {query_len}..{WINDOW})": not (
            query_len <= window <= WINDOW
        ),
        "--mamba-backend other than triton": vllm_config.mamba_config.backend
        != MambaBackendEnum.TRITON,
        f"head_dim {head_dim} (needs power of 2 >= 64)": (
            head_dim < 64 or (head_dim & (head_dim - 1)) != 0
        ),
        f"num_heads {num_heads} <= 0": num_heads <= 0,
        "a model or conv dtype other than bf16": (
            vllm_config.model_config.dtype,
            state_dtypes[0],
        )
        != (torch.bfloat16, torch.bfloat16),
        f"recurrent state dtype {state_dtypes[1]} (needs float32 or bfloat16)": (
            state_dtypes[1] not in (torch.float32, torch.bfloat16)
        ),
        f"a gate lower bound outside ({min_lower_bound:.2f}, 0)": (
            lower_bound is None or not (min_lower_bound < lower_bound < 0)
        ),
    }
    reasons = [reason for reason, bad in unsupported.items() if bad]
    if reasons:
        raise ValueError(
            "GLM-5.3 ROCm KDA ReplaySSM does not support " + ", ".join(reasons)
        )


class StepCursors(NamedTuple):
    query_start_loc: torch.Tensor
    slot: torch.Tensor
    ring_slot: torch.Tensor
    ring_start: torch.Tensor
    num_committed: torch.Tensor


def step_cursors(layer, metadata: GDNAttentionMetadata) -> StepCursors:
    """The step's verify cursors, cached per metadata in the forward context."""
    held = get_forward_context().additional_kwargs.setdefault(
        "kda_replayssm_cursors", {}
    )
    if (cached := held.get(id(metadata))) is not None:
        return cached
    assert metadata.num_spec_decodes and not metadata.num_decodes
    assert metadata.spec_query_start_loc is not None
    assert metadata.spec_state_indices_tensor is not None
    n = metadata.num_spec_decodes
    slot = metadata.spec_state_indices_tensor[:n, 0].contiguous()
    cursors = StepCursors(
        query_start_loc=metadata.spec_query_start_loc[: n + 1],
        slot=slot,
        ring_slot=metadata.spec_state_indices_tensor[:n, 1].contiguous(),
        ring_start=layer._replayssm_ring_start.index_select(0, slot),
        num_committed=layer._replayssm_prev_num_accepted.index_select(0, slot),
    )
    held[id(metadata)] = cursors
    return cursors


@triton.jit
def _kda_replayssm_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    beta_ptr,
    g_ptr,
    a_log_ptr,
    dt_bias_ptr,
    qsl_ptr,
    slot_ptr,
    ring_slot_ptr,
    ring_start_ptr,
    num_comm_ptr,
    ckpt_ptr,
    u_ring_ptr,
    k_ring_ptr,
    g_ring_ptr,
    out_ptr,
    lower_bound,
    scale,
    window,
    stride_q_t: tl.int64,
    stride_k_t: tl.int64,
    stride_v_t: tl.int64,
    stride_beta_t: tl.int64,
    stride_g_t: tl.int64,
    stride_ckpt_slot: tl.int64,
    stride_u_slot: tl.int64,
    stride_k_slot: tl.int64,
    stride_g_slot: tl.int64,
    stride_out_t: tl.int64,
    H: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    R_LEN: tl.constexpr,
    WIN_PAD: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // H
    i_h = i_nh % H

    bos = tl.load(qsl_ptr + i_n).to(tl.int64)
    eos = tl.load(qsl_ptr + i_n + 1).to(tl.int64)
    q_len = eos - bos
    if q_len <= 0:
        return

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)

    slot = tl.load(slot_ptr + i_n).to(tl.int64)
    ring_slot = tl.load(ring_slot_ptr + i_n).to(tl.int64)
    if slot <= 0 or ring_slot <= 0:
        zeros = tl.zeros([BV], dtype=out_ptr.dtype.element_ty)
        for i_t in range(q_len):
            tl.store(out_ptr + (bos + i_t) * stride_out_t + i_h * K + o_v, zeros)
        return

    r0 = tl.load(ring_start_ptr + i_n).to(tl.int32)
    c = tl.load(num_comm_ptr + i_n).to(tl.int32)

    p_ckpt = (
        ckpt_ptr
        + slot * stride_ckpt_slot
        + i_h * K * K
        + o_v[:, None] * K
        + o_k[None, :]
    )
    b_h = tl.load(p_ckpt).to(tl.float32)

    if c > 0:
        o_r = tl.arange(0, WIN_PAD)
        m_r = o_r < c
        rows = (r0 + o_r) % R_LEN
        g_base = g_ring_ptr + ring_slot * stride_g_slot + i_h * R_LEN * K
        k_base = k_ring_ptr + ring_slot * stride_k_slot + i_h * R_LEN * K
        u_base = u_ring_ptr + ring_slot * stride_u_slot + i_h * R_LEN * K
        rec_g = tl.load(
            g_base + rows[:, None] * K + o_k[None, :],
            mask=m_r[:, None],
            other=0.0,
        ).to(tl.float32)
        after = tl.cumsum(rec_g, axis=0, reverse=True) - rec_g
        g_tot = tl.sum(rec_g, axis=0)
        rec_k = tl.load(
            k_base + rows[:, None] * K + o_k[None, :],
            mask=m_r[:, None],
            other=0.0,
        ).to(tl.float32)
        rec_u = tl.load(
            u_base + rows[:, None] * K + o_v[None, :],
            mask=m_r[:, None],
            other=0.0,
        ).to(tl.float32)
        b_h = b_h * tl.exp(g_tot)[None, :]
        b_h = tl.dot(
            tl.trans(rec_u),
            rec_k * tl.exp(after),
            b_h,
            input_precision=DOT_PRECISION,
        )

    if c + q_len > window:
        tl.store(p_ckpt, b_h.to(ckpt_ptr.dtype.element_ty))

    b_a_log = tl.exp(tl.load(a_log_ptr + i_h).to(tl.float32))
    b_dt = tl.load(dt_bias_ptr + i_h * K + o_k).to(tl.float32)
    u_ring_h = u_ring_ptr + ring_slot * stride_u_slot + i_h * R_LEN * K
    k_ring_h = k_ring_ptr + ring_slot * stride_k_slot + i_h * R_LEN * K
    g_ring_h = g_ring_ptr + ring_slot * stride_g_slot + i_h * R_LEN * K
    write_base = r0 + c

    for i_t in range(q_len):
        tok = bos + i_t
        bq = tl.load(q_ptr + tok * stride_q_t + i_h * K + o_k).to(tl.float32)
        bk = tl.load(k_ptr + tok * stride_k_t + i_h * K + o_k).to(tl.float32)
        bv = tl.load(v_ptr + tok * stride_v_t + i_h * K + o_v).to(tl.float32)

        bq = bq / tl.sqrt(tl.sum(bq * bq) + 1e-6) * scale
        bk = bk / tl.sqrt(tl.sum(bk * bk) + 1e-6)

        bg_raw = tl.load(g_ptr + tok * stride_g_t + i_h * K + o_k).to(tl.float32)
        bg = lower_bound / (1.0 + tl.exp(-(b_a_log * (bg_raw + b_dt))))
        bbeta = tl.sigmoid(tl.load(beta_ptr + tok * stride_beta_t + i_h).to(tl.float32))

        b_h = b_h * tl.exp(bg[None, :])
        bu = (bv - tl.sum(b_h * bk[None, :], 1)) * bbeta
        b_h = b_h + bu[:, None] * bk[None, :]
        bo = tl.sum(b_h * bq[None, :], 1)

        row = (write_base + i_t) % R_LEN
        tl.store(u_ring_h + row * K + o_v, bu.to(u_ring_ptr.dtype.element_ty))
        if i_v == 0:
            tl.store(k_ring_h + row * K + o_k, bk.to(k_ring_ptr.dtype.element_ty))
            tl.store(g_ring_h + row * K + o_k, bg.to(g_ring_ptr.dtype.element_ty))
        tl.store(
            out_ptr + tok * stride_out_t + i_h * K + o_v,
            bo.to(out_ptr.dtype.element_ty),
        )


def kda_replayssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    query_start_loc: torch.Tensor,
    slot: torch.Tensor,
    ring_slot: torch.Tensor,
    ring_start: torch.Tensor,
    num_committed: torch.Tensor,
    checkpoint: torch.Tensor,
    u_ring: torch.Tensor,
    k_ring: torch.Tensor,
    g_ring: torch.Tensor,
    lower_bound: float,
    scale: float,
    window: int = WINDOW,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Verify KDA speculative-decode rows via ReplaySSM rings on ROCm Triton.

    `q`, `k`, `v` may be `[M, H * D]` (possibly column-sliced from a merged
    q|k|v buffer) or `[1, M, H, D]` / `[M, H, D]`. `g` is `[1, M, H, D]` or
    `[M, H, D]` raw gate logits, and `beta` is `[1, M, H]` or `[M, H]` raw
    beta logits. Returns `[1, M, H, D]` (writing in place when `out` is given).
    """
    if q.dim() == 4:
        assert q.shape[0] == 1
        m, num_heads, head_dim = q.shape[1], q.shape[2], q.shape[3]
        stride_q_t, stride_k_t, stride_v_t = q.stride(1), k.stride(1), v.stride(1)
    elif q.dim() == 3:
        m, num_heads, head_dim = q.shape
        stride_q_t, stride_k_t, stride_v_t = q.stride(0), k.stride(0), v.stride(0)
    else:
        assert q.dim() == 2
        m = q.shape[0]
        num_heads, head_dim = checkpoint.shape[1], checkpoint.shape[2]
        stride_q_t, stride_k_t, stride_v_t = q.stride(0), k.stride(0), v.stride(0)

    g_2d = g[0] if g.dim() == 4 else g
    beta_2d = beta[0] if beta.dim() == 3 else beta

    if out is None:
        out = torch.empty((1, m, num_heads, head_dim), dtype=q.dtype, device=q.device)
    out_3d = out[0] if out.dim() == 4 else out

    num_seqs = slot.numel()
    # Smaller V tile increases parallelism on CDNA3/CDNA4 at low concurrency;
    # larger V tile reduces redundant ring/q/k reads at higher concurrency.
    bv = 32 if num_seqs * num_heads <= 128 else 64
    nv = head_dim // bv
    dot_precision = "ieee" if current_platform.is_rocm() else "tf32x3"

    _kda_replayssm_verify_kernel[(nv, num_seqs * num_heads)](
        q,
        k,
        v,
        beta_2d,
        g_2d,
        a_log.view(-1),
        dt_bias.view(num_heads, head_dim),
        query_start_loc,
        slot,
        ring_slot,
        ring_start,
        num_committed,
        checkpoint,
        u_ring,
        k_ring,
        g_ring,
        out_3d,
        lower_bound,
        scale,
        window,
        stride_q_t,
        stride_k_t,
        stride_v_t,
        beta_2d.stride(0),
        g_2d.stride(0),
        checkpoint.stride(0),
        u_ring.stride(0),
        k_ring.stride(0),
        g_ring.stride(0),
        out_3d.stride(0),
        H=num_heads,
        K=head_dim,
        BV=bv,
        R_LEN=RING_LEN,
        WIN_PAD=triton.next_power_of_2(max(window, 16)),
        DOT_PRECISION=dot_precision,
        num_warps=2,
    )
    return out


def _torch_to_triton_dtype(dtype: torch.dtype):
    if dtype == torch.float32:
        return tl.float32
    if dtype == torch.bfloat16:
        return tl.bfloat16
    raise ValueError(f"Unsupported Triton dtype: {dtype}")


@triton.jit
def _slot_base(ptrs, strides, i, slot, DTYPE: tl.constexpr):
    return tl.load(ptrs + i).to(tl.pointer_type(DTYPE)) + slot * tl.load(strides + i)


@triton.jit
def _materialize_kernel(
    ptrs,
    strides,
    src_slots,
    ring_slots,
    dst_slots,
    ring_start,
    flush_count,
    active_request_indices,
    num_layers,
    PAD_SLOT_ID: tl.constexpr,
    MAX_NUM_REQS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    LAYERS: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    U_DTYPE: tl.constexpr,
    K_DTYPE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    req = tl.load(active_request_indices + tl.program_id(0))
    if req < 0:
        return
    head = tl.program_id(1) % NUM_HEADS
    first_layer = tl.program_id(1) // NUM_HEADS * LAYERS
    rows = tl.arange(0, R)
    offs = tl.arange(0, D)
    records = rows[:, None] < tl.load(flush_count + req)
    ring_rows = (tl.load(ring_start + req) + rows) % R
    ring = head * R * D + ring_rows[:, None] * D + offs[None, :]
    state = head * D * D + offs[:, None] * D + offs[None, :]
    for layer in range(first_layer, min(first_layer + LAYERS, num_layers)):
        slot_offset = layer * MAX_NUM_REQS + req
        src = tl.load(src_slots + slot_offset).to(tl.int64)
        dst = tl.load(dst_slots + slot_offset).to(tl.int64)
        if (src != PAD_SLOT_ID) & (dst != PAD_SLOT_ID):
            # `[layers, 4]` tables: checkpoint, u, k, g.
            i = 4 * layer
            ring_slot = tl.load(ring_slots + slot_offset).to(tl.int64)
            u_ptr = _slot_base(ptrs, strides, i + 1, ring_slot, U_DTYPE)
            k_ptr = _slot_base(ptrs, strides, i + 2, ring_slot, K_DTYPE)
            g_ptr = _slot_base(ptrs, strides, i + 3, ring_slot, tl.float32)
            u = tl.load(u_ptr + ring, mask=records, other=0.0).to(tl.float32)
            k = tl.load(k_ptr + ring, mask=records, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + ring, mask=records, other=0.0)
            # S_n = S_0 e^{G} + sum_j u_j (k_j e^{gates after j})^T, G the gate sum.
            after = tl.cumsum(g, axis=0, reverse=True) - g
            S = tl.load(_slot_base(ptrs, strides, i, src, STATE_DTYPE) + state).to(
                tl.float32
            )
            S = S * tl.exp(tl.sum(g, axis=0))[None, :]
            S = tl.dot(
                tl.trans(u),
                k * tl.exp(after),
                S,
                input_precision=DOT_PRECISION,
            )
            tl.store(
                _slot_base(ptrs, strides, i, dst, STATE_DTYPE) + state,
                S.to(STATE_DTYPE),
            )


def replayssm_materializer(mixers: Sequence) -> Callable[..., None]:
    """Stores each `src` checkpoint, advanced by the first `flush_count` ring
    records, at `dst` for the requests in `active_request_indices`."""
    caches = [mixer.kv_cache[1:] for mixer in mixers]
    device = caches[0][0].device
    state_dtype = _torch_to_triton_dtype(caches[0][0].dtype)
    u_dtype = _torch_to_triton_dtype(caches[0][1].dtype)
    k_dtype = _torch_to_triton_dtype(caches[0][2].dtype)
    dot_precision = "ieee" if current_platform.is_rocm() else "tf32x3"
    ptrs, strides = (
        torch.tensor(
            [[f(state) for state in cache] for cache in caches],
            dtype=torch.int64,
            device=device,
        )
        for f in (torch.Tensor.data_ptr, lambda t: t.stride(0))
    )
    num_heads, head_dim = caches[0][0].shape[1:3]
    num_layers = len(caches)

    def materialize(
        src_slots: torch.Tensor,
        ring_slots: torch.Tensor,
        dst_slots: torch.Tensor,
        ring_start: torch.Tensor,
        flush_count: torch.Tensor,
        active_request_indices: torch.Tensor,
        num_reqs: int,
    ) -> None:
        _materialize_kernel[
            (num_reqs, num_heads * triton.cdiv(num_layers, MATERIALIZE_LAYERS))
        ](
            ptrs,
            strides,
            src_slots,
            ring_slots,
            dst_slots,
            ring_start,
            flush_count,
            active_request_indices,
            num_layers,
            PAD_SLOT_ID=NULL_BLOCK_ID,
            MAX_NUM_REQS=src_slots.size(1),
            NUM_HEADS=num_heads,
            D=head_dim,
            R=RING_LEN,
            LAYERS=MATERIALIZE_LAYERS,
            STATE_DTYPE=state_dtype,
            U_DTYPE=u_dtype,
            K_DTYPE=k_dtype,
            DOT_PRECISION=dot_precision,
            num_warps=4,
        )

    return materialize
