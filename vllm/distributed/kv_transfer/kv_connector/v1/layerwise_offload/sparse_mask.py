# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed `int32[P, H, W]` state bitmap builder via `tl.atomic_or` (`PR-2`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d

from .sparse_topology import TopKIndexSemantics

if TYPE_CHECKING:
    from .ddr_arena import LayerLayoutSpec
    from .metadata import RequestLoadSpan
    from .mover import EventHandle, StreamHandle


def async_upload_1d_ints(
    values: Sequence[int], *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Upload a 1D int metadata sequence asynchronously via pinned host staging."""
    if device.type == "cpu" or not values:
        return torch.tensor(list(values), dtype=dtype, device=device)
    return async_tensor_h2d(list(values), device=device, dtype=dtype)


def u32_to_i32(u32: int) -> int:
    masked = int(u32) & 0xFFFFFFFF
    return masked - 0x100000000 if (masked & 0x80000000) else masked


def word_bit_range_mask_i32(bit_lo: int, bit_hi: int) -> int:
    """Signed `int32` bitmask with bits `[bit_lo, bit_hi)` set (`0..32`)."""
    lo = max(0, min(32, int(bit_lo)))
    hi = max(lo, min(32, int(bit_hi)))
    width = hi - lo
    if width <= 0:
        return 0
    if width >= 32:
        return -1
    return u32_to_i32(((1 << width) - 1) << lo)


def full_page_word_mask_i32(word_idx: int, num_states: int) -> int:
    st_lo = word_idx * 32
    if st_lo >= num_states:
        return 0
    return word_bit_range_mask_i32(0, min(num_states, st_lo + 32) - st_lo)


def fill_state_interval_on_page_i32(
    page_mask_hw: torch.Tensor,
    start_state: int,
    end_state: int,
    num_states: int,
    head_idx: int | None = None,
) -> None:
    st0, st1 = max(0, int(start_state)), min(int(num_states), int(end_state))
    if st1 <= st0:
        return
    w0, w1 = st0 // 32, (st1 - 1) // 32
    target = page_mask_hw if head_idx is None else page_mask_hw[head_idx : head_idx + 1]
    for w_i in range(w0, w1 + 1):
        b_lo = (st0 - w_i * 32) if w_i == w0 else 0
        b_hi = (st1 - w_i * 32) if w_i == w1 else 32
        m_i32 = word_bit_range_mask_i32(b_lo, b_hi)
        if m_i32 == -1:
            target[:, w_i] = -1
        elif m_i32 != 0:
            target[:, w_i].bitwise_or_(m_i32)


def fill_mandatory_spans_i32(
    state_mask: torch.Tensor,
    sparse_spans: Sequence[tuple[RequestLoadSpan, int]],
    *,
    num_states: int,
    block_size: int,
    init_blocks: int | None = None,
    local_blocks: int | None = None,
) -> None:
    """Set mandatory sink (`init_blocks`) and recency (`local_blocks`) page masks."""
    n_init, n_local = int(init_blocks or 0), int(local_blocks or 0)
    if n_init <= 0 and n_local <= 0:
        return
    num_words = cdiv(num_states, 32)
    tail_mask = full_page_word_mask_i32(num_words - 1, num_states)

    def _fill_rel(out_start: int, rel_lo: int, rel_hi: int, n_pages: int) -> None:
        lo, hi = max(0, rel_lo), min(n_pages, rel_hi)
        if hi <= lo:
            return
        p0, p1 = out_start + lo, out_start + hi
        if num_words > 1:
            state_mask[p0:p1, :, : num_words - 1] = -1
        if tail_mask == -1:
            state_mask[p0:p1, :, num_words - 1] = -1
        elif tail_mask != 0:
            state_mask[p0:p1, :, num_words - 1].bitwise_or_(tail_mask)

    for span, out_base in sparse_spans:
        n_pages = span.end_page - span.start_page
        if n_pages <= 0:
            continue
        fb = span.first_logical_block
        if n_init > 0:
            _fill_rel(out_base, -fb, n_init - fb, n_pages)
        if n_local > 0:
            h_blks = span.history_tokens // block_size
            _fill_rel(out_base, max(0, h_blks - n_local) - fb, h_blks - fb, n_pages)


def popcount_state_mask_tensor_i32(state_mask: torch.Tensor) -> torch.Tensor:
    """Device-resident bit popcount scalar (`torch.int64` 0D tensor, 0 host syncs)."""
    if state_mask.numel() == 0:
        return torch.zeros((), dtype=torch.int64, device=state_mask.device)
    x = state_mask.to(dtype=torch.int64) & 0xFFFFFFFF
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    x = ((x * 0x01010101) & 0xFFFFFFFF) >> 24
    return x.sum()


def popcount_state_mask_i32(state_mask: torch.Tensor) -> int:
    return (
        0
        if state_mask.numel() == 0
        else int(popcount_state_mask_tensor_i32(state_mask).item())
    )


if HAS_TRITON:

    @triton.jit
    def _scatter_topk_atomic_or_kernel(
        topk_ptr,
        topk_stride_row,
        row_to_span_ptr,
        span_first_blk_ptr,
        span_num_pages_ptr,
        span_out_base_ptr,
        mask_ptr,
        num_rows,
        num_spans,
        topk_width,
        num_heads,
        num_states,
        num_words,
        index_div,
        tail_word_mask,
        sub_per_page,
        states_per_sub,
        num_kvh_enc,
        IS_BLOCK_KV_HEAD: tl.constexpr,
        KV_HEAD_MAJOR: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        k_blk = tl.program_id(1)
        if row_idx >= num_rows:
            return
        span_idx = tl.load(row_to_span_ptr + row_idx)
        if span_idx < 0 or span_idx >= num_spans:
            return
        first_blk = tl.load(span_first_blk_ptr + span_idx)
        num_pages = tl.load(span_num_pages_ptr + span_idx)
        out_base = tl.load(span_out_base_ptr + span_idx)

        k_offs = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        in_k = k_offs < topk_width
        raw_idx = tl.load(
            topk_ptr + row_idx * topk_stride_row + k_offs, mask=in_k, other=-1
        ).to(tl.int64)
        valid = in_k & (raw_idx >= 0)

        if not IS_BLOCK_KV_HEAD:
            st_global = raw_idx // index_div
            rel_page = (st_global // num_states) - first_blk
            valid = valid & (rel_page >= 0) & (rel_page < num_pages)
            st_in_p = (st_global % num_states).to(tl.int32)
            w_idx = (st_in_p >> 5).to(tl.int64)
            bit_mask = tl.full([BLOCK_K], 1, dtype=tl.int32) << (st_in_p & 31)
            out_page = (out_base + rel_page).to(tl.int64)
            for h_i in range(num_heads):
                tl.atomic_or(
                    mask_ptr + (out_page * num_heads + h_i) * num_words + w_idx,
                    bit_mask,
                    mask=valid,
                )
        else:
            sub_blk = raw_idx // num_kvh_enc
            kv_head = (raw_idx % num_kvh_enc).to(tl.int64)
            valid = valid & (kv_head < num_kvh_enc)
            slots_per_kvh = num_heads // num_kvh_enc
            rel_page = (sub_blk // sub_per_page) - first_blk
            sub_in_p = (sub_blk % sub_per_page).to(tl.int32)
            valid = valid & (rel_page >= 0) & (rel_page < num_pages)
            out_page = (out_base + rel_page).to(tl.int64)
            for slot_off in range(slots_per_kvh):
                slot_h = (
                    kv_head * slots_per_kvh + slot_off
                    if KV_HEAD_MAJOR
                    else slot_off * num_kvh_enc + kv_head
                )
                if sub_per_page == 1:
                    for w_i in range(num_words):
                        wm = (
                            tl.full([BLOCK_K], tail_word_mask, dtype=tl.int32)
                            if w_i == num_words - 1
                            else tl.full([BLOCK_K], -1, dtype=tl.int32)
                        )
                        tl.atomic_or(
                            mask_ptr
                            + (out_page * num_heads + slot_h) * num_words
                            + w_i,
                            wm,
                            mask=valid,
                        )
                else:
                    st0 = sub_in_p * states_per_sub
                    for ds in range(states_per_sub):
                        st = st0 + ds
                        w_idx = (st >> 5).to(tl.int64)
                        bm = tl.full([BLOCK_K], 1, dtype=tl.int32) << (st & 31)
                        tl.atomic_or(
                            mask_ptr
                            + (out_page * num_heads + slot_h) * num_words
                            + w_idx,
                            bm,
                            mask=valid,
                        )


def scatter_topk_to_bitmap_i32(
    topk_indices: torch.Tensor,
    state_mask: torch.Tensor,
    *,
    row_to_span: torch.Tensor,
    sparse_spans: Sequence[tuple[RequestLoadSpan, int]],
    spec: LayerLayoutSpec,
    semantics: TopKIndexSemantics,
    sparse_block_size: int | None = None,
    num_kv_heads_encoded: int = 1,
) -> None:
    """Scatter `topk_indices` (`[N_rows, K]`) into `state_mask` (`int32[P, H, W]`)."""
    assert state_mask.dtype == torch.int32 and state_mask.is_contiguous()
    if topk_indices.numel() == 0 or not sparse_spans:
        return
    num_rows = min(int(topk_indices.shape[0]), int(row_to_span.shape[0]))
    topk_width = int(topk_indices.shape[1])
    if num_rows <= 0 or topk_width <= 0:
        return

    num_heads, num_states = spec.num_heads, spec.num_states
    num_words = cdiv(num_states, 32)
    assert state_mask.shape[1:] == (num_heads, num_words)

    is_bkh = semantics == TopKIndexSemantics.BLOCK_KV_HEAD
    s_bs = int(sparse_block_size or spec.block_size)
    kvh_enc = max(1, int(num_kv_heads_encoded))
    if is_bkh:
        if s_bs <= 0 or s_bs > spec.block_size or spec.block_size % s_bs != 0:
            raise ValueError(f"Invalid sparse_block_size={s_bs} for {spec.block_size}.")
        if num_states % (spec.block_size // s_bs) != 0:
            raise ValueError(f"num_states={num_states} not divisible by sub_blocks.")
        if num_heads < kvh_enc or num_heads % kvh_enc != 0:
            raise ValueError(
                f"num_heads={num_heads} not divisible by num_kv_heads={kvh_enc}."
            )

    sub_per_page = max(1, spec.block_size // s_bs) if is_bkh else 1
    states_per_sub = max(1, num_states // sub_per_page)
    index_div = (
        spec.tokens_per_state if semantics == TopKIndexSemantics.TOKEN_ROW else 1
    )
    head_major = bool(getattr(spec, "kv_head_major_slots", False))

    if (
        HAS_TRITON
        and state_mask.is_cuda
        and topk_indices.is_cuda
        and row_to_span.is_cuda
    ):
        if topk_indices.stride(-1) != 1:
            topk_indices = topk_indices.contiguous()
        if row_to_span.stride(-1) != 1:
            row_to_span = row_to_span.contiguous()
        dev = state_mask.device
        first_blks = async_upload_1d_ints(
            [sp.first_logical_block for sp, _ in sparse_spans],
            dtype=torch.int64,
            device=dev,
        )
        num_pages_t = async_upload_1d_ints(
            [sp.end_page - sp.start_page for sp, _ in sparse_spans],
            dtype=torch.int64,
            device=dev,
        )
        out_bases = async_upload_1d_ints(
            [base for _, base in sparse_spans], dtype=torch.int64, device=dev
        )
        block_k = 128 if topk_width >= 128 else 32
        _scatter_topk_atomic_or_kernel[(num_rows, cdiv(topk_width, block_k))](
            topk_indices,
            topk_indices.stride(0),
            row_to_span,
            first_blks,
            num_pages_t,
            out_bases,
            state_mask,
            num_rows,
            len(sparse_spans),
            topk_width,
            num_heads,
            num_states,
            num_words,
            index_div,
            full_page_word_mask_i32(num_words - 1, num_states),
            sub_per_page,
            states_per_sub,
            kvh_enc,
            IS_BLOCK_KV_HEAD=is_bkh,
            KV_HEAD_MAJOR=head_major,
            BLOCK_K=block_k,
        )
        return

    topk_cpu = topk_indices[:num_rows].detach().to(device="cpu", dtype=torch.int64)
    r2s_cpu = row_to_span[:num_rows].detach().to(device="cpu", dtype=torch.int64)
    mask_cpu = state_mask if state_mask.device.type == "cpu" else state_mask.cpu()
    slots_per_kvh = max(1, num_heads // kvh_enc)

    for r_i, sp_idx in enumerate(r2s_cpu.tolist()):
        if not (0 <= sp_idx < len(sparse_spans)):
            continue
        span, out_base = sparse_spans[sp_idx]
        first_blk, n_pages = span.first_logical_block, span.end_page - span.start_page
        for raw in topk_cpu[r_i].tolist():
            if raw < 0:
                continue
            if not is_bkh:
                st_g = raw // index_div
                rel_p = (st_g // num_states) - first_blk
                if 0 <= rel_p < n_pages:
                    st_in_p = int(st_g % num_states)
                    mask_cpu[out_base + rel_p, :, st_in_p >> 5].bitwise_or_(
                        u32_to_i32(1 << (st_in_p & 31))
                    )
            else:
                sub_blk, kv_h = raw // kvh_enc, int(raw % kvh_enc)
                rel_p = (sub_blk // sub_per_page) - first_blk
                if 0 <= rel_p < n_pages and kv_h < kvh_enc:
                    st0 = int(sub_blk % sub_per_page) * states_per_sub
                    for slot_off in range(slots_per_kvh):
                        sh = (
                            kv_h * slots_per_kvh + slot_off
                            if head_major
                            else slot_off * kvh_enc + kv_h
                        )
                        fill_state_interval_on_page_i32(
                            mask_cpu[out_base + rel_p],
                            st0,
                            st0 + states_per_sub,
                            num_states,
                            head_idx=sh,
                        )
    if mask_cpu is not state_mask:
        state_mask.copy_(mask_cpu)


@dataclass(slots=True)
class MaskBufferSlot:
    """Reusable `int32` bitmap slot fenced across multiple async H2D streams."""

    slot_id: int
    storage_1d: torch.Tensor
    pending_consumers: int = 0
    consumer_done_events: list[EventHandle] = field(default_factory=list)


class SparseMaskBufferPool:
    """Multi-buffer ring preventing `zero_()` from racing in-flight H2D consumers."""

    def __init__(self, device: torch.device, ring_size: int = 8) -> None:
        self.device = device
        self.ring_size = max(2, int(ring_size))
        self._slots = [
            MaskBufferSlot(i, torch.empty(0, dtype=torch.int32, device=device))
            for i in range(self.ring_size)
        ]
        self._cursor = 0

    def acquire(
        self,
        shape: tuple[int, int, int],
        compute_stream: StreamHandle,
        *,
        num_consumers: int,
    ) -> tuple[MaskBufferSlot, torch.Tensor]:
        needed = int(shape[0] * shape[1] * shape[2])
        chosen: MaskBufferSlot | None = None
        for off in range(len(self._slots)):
            idx = (self._cursor + off) % len(self._slots)
            if self._slots[idx].pending_consumers == 0:
                chosen = self._slots[idx]
                self._cursor = (idx + 1) % len(self._slots)
                break
        if chosen is None:
            chosen = MaskBufferSlot(
                len(self._slots),
                torch.empty(needed, dtype=torch.int32, device=self.device),
            )
            self._slots.append(chosen)
        if chosen.consumer_done_events:
            compute_stream.wait_events(chosen.consumer_done_events)
            chosen.consumer_done_events.clear()
        with compute_stream.activate():
            if chosen.storage_1d.numel() < needed:
                chosen.storage_1d = torch.empty(
                    needed, dtype=torch.int32, device=self.device
                )
            view = chosen.storage_1d[:needed].view(shape)
            view.zero_()
        chosen.pending_consumers = max(0, int(num_consumers))
        return chosen, view

    @staticmethod
    def release_consumer(
        slot: MaskBufferSlot, done_event: EventHandle | None = None
    ) -> None:
        if done_event is not None:
            slot.consumer_done_events.append(done_event)
        if slot.pending_consumers > 0:
            slot.pending_consumers -= 1
