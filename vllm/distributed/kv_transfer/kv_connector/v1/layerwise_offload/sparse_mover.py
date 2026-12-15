# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Word-scanning Triton UVA sparse state mover (`PR-2`)."""

from __future__ import annotations

import ctypes
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import PIN_MEMORY

from .sparse_mask import async_upload_1d_ints, popcount_state_mask_tensor_i32

if TYPE_CHECKING:
    from .mover import EventHandle, GPULayerTransferView, LayerBatchMover


if HAS_TRITON:

    @triton.jit
    def _sparse_word_uva_h2d_kernel(
        ddr_addr_ptr,
        gpu_ptr,
        src_blocks_ptr,
        dst_blocks_ptr,
        mask_ptr,
        num_heads,
        plane_state_offset,
        plane_sub_states,
        num_words,
        n_elems_per_state,
        ddr_stride_b,
        ddr_stride_h,
        ddr_stride_s,
        gpu_stride_b,
        gpu_stride_h,
        gpu_stride_s,
        USE_U64: tl.constexpr,
        BLOCK_ELEMS: tl.constexpr,
    ):
        task_id = tl.program_id(0)
        word = tl.load(mask_ptr + task_id)
        if word == 0:
            return
        elem_ty: tl.constexpr = tl.int64 if USE_U64 else tl.uint8
        ddr_ptr = tl.load(ddr_addr_ptr).to(tl.pointer_type(elem_ty))
        w_idx = task_id % num_words
        tmp = task_id // num_words
        h_idx = tmp % num_heads
        p_idx = tmp // num_heads

        src_blk = tl.load(src_blocks_ptr + p_idx).to(tl.int64)
        dst_blk = tl.load(dst_blocks_ptr + p_idx).to(tl.int64)
        src_bh = src_blk * ddr_stride_b + h_idx.to(tl.int64) * ddr_stride_h
        dst_bh = dst_blk * gpu_stride_b + h_idx.to(tl.int64) * gpu_stride_h

        base_state = w_idx * 32
        for bit in range(32):
            local_st = base_state + bit - plane_state_offset
            if (
                local_st >= 0
                and local_st < plane_sub_states
                and ((word >> bit) & 1) != 0
            ):
                s_off = src_bh + local_st.to(tl.int64) * ddr_stride_s
                d_off = dst_bh + local_st.to(tl.int64) * gpu_stride_s
                for c0 in range(0, n_elems_per_state, BLOCK_ELEMS):
                    offs = c0 + tl.arange(0, BLOCK_ELEMS)
                    m = offs < n_elems_per_state
                    tl.store(
                        gpu_ptr + d_off + offs,
                        tl.load(ddr_ptr + s_off + offs, mask=m),
                        mask=m,
                    )


class SparseLayerMover:
    """Dispatches word-scanning UVA sparse H2D transfers on `urgent` or `bg` streams."""

    def __init__(self, batch_mover: LayerBatchMover) -> None:
        self.batch_mover = batch_mover
        self.total_sparse_states_copied: int = 0
        self.total_sparse_states_possible: int = 0
        self.total_sparse_launches: int = 0
        self._pending_stats: deque[tuple[torch.Tensor, EventHandle]] = deque()
        self._free_stat_slots: deque[torch.Tensor] = deque()
        self._resolved_uva_ptrs: dict[tuple[int, int], int | None] = {}
        self._uva_addr_cache: dict[
            tuple[torch.device, int], tuple[torch.Tensor, Any]
        ] = {}

    def clear_cache(self) -> None:
        self._resolved_uva_ptrs.clear()
        self._uva_addr_cache.clear()

    def _resolve_host_to_device_ptr(
        self, raw_host_ptr: int, device: torch.device
    ) -> int | None:
        if raw_host_ptr <= 0:
            return None
        if device.type == "cpu":
            return raw_host_ptr
        if not (current_platform.is_cuda() or current_platform.is_rocm()):
            return None
        dev_idx = (
            int(device.index)
            if device.index is not None
            else (
                int(torch.accelerator.current_device_index())
                if torch.cuda.is_available()
                else 0
            )
        )
        key = (dev_idx, raw_host_ptr)
        if key in self._resolved_uva_ptrs:
            return self._resolved_uva_ptrs[key]
        if not torch.cuda.is_available():
            return None
        resolved: int | None = None
        try:
            from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

            cudart = CudaRTLibrary()
            fn_name = (
                "hipHostGetDevicePointer"
                if current_platform.is_rocm()
                else "cudaHostGetDevicePointer"
            )
            fn = getattr(cudart.lib, fn_name, None)
            if fn is not None:
                fn.restype = ctypes.c_int
                fn.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_void_p,
                    ctypes.c_uint,
                ]
                with torch.accelerator.device_index(dev_idx):
                    dev_ptr = ctypes.c_void_p()
                    if (
                        int(fn(ctypes.byref(dev_ptr), ctypes.c_void_p(raw_host_ptr), 0))
                        != 0
                    ):
                        cudart.cudaGetLastError()
                    elif dev_ptr.value:
                        resolved = int(dev_ptr.value)
        except Exception:
            resolved = None
        self._resolved_uva_ptrs[key] = resolved
        return resolved

    def can_run_device_sparse_h2d(self, view: GPULayerTransferView) -> bool:
        if self.batch_mover.device.type == "cpu":
            return True
        if not (
            HAS_TRITON
            and (current_platform.is_cuda() or current_platform.is_rocm())
            and is_uva_available()
            and (
                view.ddr_is_host_pinned
                or all(
                    pp.ddr_view_4d.device.type != "cpu" or pp.ddr_view_4d.is_pinned()
                    for pp in view.planes
                )
            )
        ):
            return False
        dev = self.batch_mover.device
        if len(view.ddr_pinned_host_ptrs) > 1:
            deltas: set[int] = set()
            for p_ptr in view.ddr_pinned_host_ptrs:
                p_dev = self._resolve_host_to_device_ptr(int(p_ptr), dev)
                if p_dev is None:
                    return False
                deltas.add(int(p_dev) - int(p_ptr))
            if len(deltas) > 1:
                return False
        return all(
            pp.ddr_view_4d.device.type != "cpu"
            or self._resolve_host_to_device_ptr(int(pp.ddr_view_4d.data_ptr()), dev)
            is not None
            for pp in view.planes
        )

    def _get_uva_ddr_addr_tensor(
        self, d_4d: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        raw_ptr = int(d_4d.data_ptr())
        dev_ptr = (
            raw_ptr
            if d_4d.device.type != "cpu"
            else self._resolve_host_to_device_ptr(raw_ptr, device)
        )
        if dev_ptr is None:
            raise RuntimeError("Host DDR buffer is not mapped into device UVA space.")
        key = (device, dev_ptr)
        if (cached := self._uva_addr_cache.get(key)) is not None:
            addr_t, ready_ev = cached
            if ready_ev is not None:
                if ready_ev.query():
                    self._uva_addr_cache[key] = (addr_t, None)
                elif device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.current_stream(device).wait_event(ready_ev)
            return addr_t
        addr_t = async_upload_1d_ints([dev_ptr], dtype=torch.int64, device=device)
        upload_ev: Any = None
        if device.type == "cuda" and torch.cuda.is_available():
            cs = torch.cuda.current_stream(device)
            dev_idx = (
                int(cs.device.index)
                if cs.device.index is not None
                else int(torch.accelerator.current_device_index())
            )
            with torch.accelerator.device_index(dev_idx):
                upload_ev = torch.cuda.Event()
                upload_ev.record(cs)
        self._uva_addr_cache[key] = (addr_t, upload_ev)
        return addr_t

    def _drain_stats(self, *, drain_all: bool) -> None:
        rem: deque[tuple[torch.Tensor, EventHandle]] = deque()
        while self._pending_stats:
            slot, ev = self._pending_stats.popleft()
            if drain_all or ev.query():
                self.total_sparse_states_copied += int(slot[0])
                self.batch_mover.total_h2d_bytes += int(slot[1])
                if len(self._free_stat_slots) < 16:
                    self._free_stat_slots.append(slot)
            else:
                rem.append((slot, ev))
        self._pending_stats = rem

    def poll_ready_stats(self) -> None:
        self._drain_stats(drain_all=False)

    def flush_stats(self) -> None:
        self.poll_ready_stats()
        if self._pending_stats:
            self.batch_mover.urgent_h2d_stream.synchronize()
            self.batch_mover.bg_h2d_stream.synchronize()
            self._drain_stats(drain_all=True)

    def launch_sparse_h2d(
        self,
        view: GPULayerTransferView,
        src_ddr_blocks: Sequence[int],
        dst_gpu_blocks: Sequence[int],
        state_mask: torch.Tensor,
        *,
        urgent: bool,
        wait_events: Sequence[EventHandle] = (),
        collect_popcount_stats: bool = False,
        preuploaded_blocks: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> EventHandle | None:
        assert len(src_ddr_blocks) == len(dst_gpu_blocks)
        num_pages = len(src_ddr_blocks)
        if num_pages == 0:
            return None
        num_heads, num_states = view.spec.num_heads, view.spec.num_states
        num_words = cdiv(num_states, 32)
        if (
            state_mask.dtype != torch.int32
            or not state_mask.is_contiguous()
            or tuple(state_mask.shape) != (num_pages, num_heads, num_words)
        ):
            raise ValueError(f"Invalid state_mask shape {tuple(state_mask.shape)}.")

        stream = (
            self.batch_mover.urgent_h2d_stream
            if urgent
            else self.batch_mover.bg_h2d_stream
        )
        use_uva = state_mask.is_cuda and self.can_run_device_sparse_h2d(view)

        src_t: torch.Tensor | None = None
        dst_t: torch.Tensor | None = None
        plane_addrs: list[torch.Tensor] = []
        if use_uva:
            with stream.activate():
                plane_addrs = [
                    self._get_uva_ddr_addr_tensor(pp.ddr_view_4d, state_mask.device)
                    for pp in view.planes
                ]
                if (
                    preuploaded_blocks is not None
                    and preuploaded_blocks[0].device == state_mask.device
                    and int(preuploaded_blocks[0].numel()) == num_pages
                    and int(preuploaded_blocks[1].numel()) == num_pages
                ):
                    src_t, dst_t = preuploaded_blocks
                else:
                    src_t = async_upload_1d_ints(
                        src_ddr_blocks, dtype=torch.int64, device=state_mask.device
                    )
                    dst_t = async_upload_1d_ints(
                        dst_gpu_blocks, dtype=torch.int64, device=state_mask.device
                    )

        stream.wait_events(wait_events)
        if stream.cuda_stream is not None and state_mask.is_cuda:
            for t in (state_mask, src_t, dst_t, *plane_addrs):
                if t is not None and t.is_cuda:
                    t.record_stream(stream.cuda_stream)

        with stream.activate():
            if use_uva:
                assert src_t is not None and dst_t is not None
                grid = (num_pages * num_heads * num_words,)
                for pp, d_addr_t in zip(view.planes, plane_addrs):
                    d_4d, g_4d = pp.ddr_view_4d, pp.gpu_view_4d
                    if stream.cuda_stream is not None and d_4d.is_cuda:
                        d_4d.record_stream(stream.cuda_stream)
                    p_bytes = int(d_4d.shape[3])
                    d_sb, d_sh, d_ss = (
                        int(d_4d.stride(0)),
                        int(d_4d.stride(1)),
                        int(d_4d.stride(2)),
                    )
                    g_sb, g_sh, g_ss = (
                        int(g_4d.stride(0)),
                        int(g_4d.stride(1)),
                        int(g_4d.stride(2)),
                    )
                    use_u64 = all(
                        v % 8 == 0
                        for v in (
                            p_bytes,
                            int(d_4d.data_ptr()),
                            int(g_4d.data_ptr()),
                            int(g_4d.storage_offset()),
                            d_sb,
                            d_sh,
                            d_ss,
                            g_sb,
                            g_sh,
                            g_ss,
                        )
                    )
                    div = 8 if use_u64 else 1
                    g_arg = (
                        torch.empty(0, dtype=torch.int64, device=g_4d.device).set_(
                            g_4d.untyped_storage(),
                            g_4d.storage_offset() // 8,
                            (
                                g_4d.untyped_storage().nbytes() // 8
                                - g_4d.storage_offset() // 8,
                            ),
                            (1,),
                        )
                        if use_u64
                        else g_4d
                    )
                    n_elems = p_bytes // div
                    blk = (
                        (128 if n_elems >= 64 else 32)
                        if use_u64
                        else (256 if n_elems >= 128 else 64)
                    )
                    _sparse_word_uva_h2d_kernel[grid](
                        d_addr_t,
                        g_arg,
                        src_t,
                        dst_t,
                        state_mask,
                        num_heads,
                        int(pp.state_offset),
                        int(d_4d.shape[2]),
                        num_words,
                        n_elems,
                        d_sb // div,
                        d_sh // div,
                        d_ss // div,
                        g_sb // div,
                        g_sh // div,
                        g_ss // div,
                        USE_U64=use_u64,
                        BLOCK_ELEMS=blk,
                    )
            else:
                copied = self._cpu_word_scan_copy(
                    view, src_ddr_blocks, dst_gpu_blocks, state_mask
                )
                self.total_sparse_states_copied += copied
                self.total_sparse_states_possible += num_pages * num_heads * num_states
                self.batch_mover.total_h2d_bytes += copied * view.spec.state_bytes

        stat_slot: torch.Tensor | None = None
        if use_uva and collect_popcount_stats:
            stat_slot = (
                self._free_stat_slots.popleft()
                if self._free_stat_slots
                else torch.empty(
                    2,
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=bool(
                        PIN_MEMORY and self.batch_mover.device.type == "cuda"
                    ),
                )
            )
            with stream.activate():
                sel = popcount_state_mask_tensor_i32(state_mask).to(torch.int64)
                stat_slot.copy_(
                    torch.stack(
                        (sel.reshape(()), (sel * view.spec.state_bytes).reshape(()))
                    ),
                    non_blocking=True,
                )
            self.total_sparse_states_possible += num_pages * num_heads * num_states

        self.total_sparse_launches += 1
        ev = stream.record_event(
            f"{'sparse_late' if urgent else 'sparse_early'}:{view.spec.layer_name}"
        )
        if stat_slot is not None:
            self._pending_stats.append((stat_slot, ev))
        return ev

    @staticmethod
    def _cpu_word_scan_copy(
        view: GPULayerTransferView,
        src_ddr_blocks: Sequence[int],
        dst_gpu_blocks: Sequence[int],
        state_mask: torch.Tensor,
    ) -> int:
        mask_cpu = state_mask if state_mask.device.type == "cpu" else state_mask.cpu()
        num_pages, num_heads, num_words = mask_cpu.shape
        num_states = view.spec.num_states
        flat = mask_cpu.tolist()
        copied = 0
        for p_idx in range(num_pages):
            src_b, dst_b = int(src_ddr_blocks[p_idx]), int(dst_gpu_blocks[p_idx])
            for h_idx in range(num_heads):
                for w_idx in range(num_words):
                    u32 = int(flat[p_idx][h_idx][w_idx]) & 0xFFFFFFFF
                    if u32 == 0:
                        continue
                    base_st, bit = w_idx * 32, 0
                    while bit < 32:
                        if ((u32 >> bit) & 1) == 0:
                            bit += 1
                            continue
                        st0 = base_st + bit
                        if st0 >= num_states:
                            break
                        end_b = bit + 1
                        while (
                            end_b < 32
                            and (base_st + end_b) < num_states
                            and ((u32 >> end_b) & 1) != 0
                        ):
                            end_b += 1
                        run_len = end_b - bit
                        copied += run_len
                        for pp in view.planes:
                            s_4d, d_4d = pp.ddr_view_4d, pp.gpu_view_4d
                            loc0 = max(0, st0 - pp.state_offset)
                            loc1 = min(
                                int(s_4d.shape[2]), st0 + run_len - pp.state_offset
                            )
                            if loc1 > loc0:
                                d_4d[dst_b, h_idx, loc0:loc1].copy_(
                                    s_4d[src_b, h_idx, loc0:loc1],
                                    non_blocking=(
                                        s_4d.device.type == "cpu"
                                        and (
                                            view.ddr_is_host_pinned or s_4d.is_pinned()
                                        )
                                    ),
                                )
                        bit = end_b
        return copied
