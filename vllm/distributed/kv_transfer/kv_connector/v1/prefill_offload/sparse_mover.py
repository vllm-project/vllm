# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Module 2 (`PR-2`): Masked sparse H2D Triton UVA & PyTorch scatter mover."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from .mover import (
    EventHandle,
    GPULayerTransferView,
    RawByteLayerMover,
    TransferDiagnosticRecord,
)

logger = init_logger(__name__)


class SparseTransferDiagnosticRecord(TransferDiagnosticRecord):
    """Sparse H2D diagnostic record exposing `.is_sparse` without mutating Layer 0."""

    __slots__ = ()

    @property
    def is_sparse(self) -> bool:
        return self.is_masked


if HAS_TRITON:

    @triton.jit
    def _uva_sparse_masked_copy_4d_kernel(
        src_ptr,
        dst_ptr,
        src_blocks_ptr,
        dst_blocks_ptr,
        state_mask_ptr,  # [num_tasks, num_heads, max_states] uint8
        num_tasks: int,
        num_heads: int,
        max_states: int,
        state_bytes: int,
        src_stride_b: tl.int64,
        src_stride_h: tl.int64,
        src_stride_s: tl.int64,
        dst_stride_b: tl.int64,
        dst_stride_h: tl.int64,
        dst_stride_s: tl.int64,
        BLOCK_BYTES: tl.constexpr,
    ):
        """Persistent 1D CTA-bounded sparse UVA scatter copy (`PR-2`).

        Reads `state_mask_ptr[task_idx, h_idx, s_idx]` in GPU memory and issues
        PCIe UVA reads + HBM writes ONLY for selected `(page, head, state)` cells,
        scattering directly into the original uncompacted `dst_blocks_ptr` slots.
        """
        c_tiles = tl.full((), tl.cdiv(state_bytes, BLOCK_BYTES), tl.int64)
        cells_per_task = tl.full((), num_heads, tl.int64) * tl.full(
            (), max_states, tl.int64
        )
        total_cells = tl.full((), num_tasks, tl.int64) * cells_per_task

        pid = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        byte_offs = tl.arange(0, BLOCK_BYTES)

        for cell_idx in range(pid, total_cells, step):
            active = tl.load(state_mask_ptr + cell_idx)
            if active != 0:
                task_idx = cell_idx // cells_per_task
                rem = cell_idx % cells_per_task
                h_idx = rem // max_states
                s_idx = rem % max_states

                src_blk = tl.load(src_blocks_ptr + task_idx).to(tl.int64)
                dst_blk = tl.load(dst_blocks_ptr + task_idx).to(tl.int64)
                src_base = (
                    src_ptr
                    + src_blk * src_stride_b
                    + h_idx * src_stride_h
                    + s_idx * src_stride_s
                )
                dst_base = (
                    dst_ptr
                    + dst_blk * dst_stride_b
                    + h_idx * dst_stride_h
                    + s_idx * dst_stride_s
                )
                for c_tile in range(c_tiles):
                    cols = c_tile * BLOCK_BYTES + byte_offs
                    mask = cols < state_bytes
                    vals = tl.load(
                        src_base + cols, mask=mask, eviction_policy="evict_first"
                    )
                    tl.store(
                        dst_base + cols, vals, mask=mask, eviction_policy="evict_first"
                    )


class SparseByteLayerMover(RawByteLayerMover):
    """Extends `RawByteLayerMover` with zero-CPU-sync masked sparse H2D scatter."""

    def launch_sparse_h2d(
        self,
        view: GPULayerTransferView,
        *,
        src_ddr_blocks: list[int],
        dst_gpu_blocks: list[int],
        state_mask: torch.Tensor,
        foreground: bool = True,
        wait_event: EventHandle | None = None,
        wait_events: Sequence[EventHandle] = (),
    ) -> EventHandle:
        """Enqueue masked sparse H2D scatter into original `dst_gpu_blocks` on
        `h2d_stream`.
        """
        assert len(src_ddr_blocks) == len(dst_gpu_blocks)
        spec = view.spec
        expected_shape = (len(src_ddr_blocks), spec.num_heads, spec.num_states)
        if tuple(state_mask.shape) != expected_shape:
            raise ValueError(
                f"state_mask shape {tuple(state_mask.shape)} != expected "
                f"{expected_shape} "
                f"for layer {spec.layer_name!r}."
            )

        if wait_event is not None:
            self.h2d_stream.wait_event(wait_event)
        for ev in wait_events:
            self.h2d_stream.wait_event(ev)

        max_ctas = self.fg_copy_num_blocks if foreground else self.bg_copy_num_blocks
        if src_ddr_blocks:
            self._execute_sparse_h2d(
                view=view,
                src_blocks=src_ddr_blocks,
                dst_blocks=dst_gpu_blocks,
                state_mask=state_mask,
                max_ctas=max_ctas,
            )
        return self.h2d_stream.record_event(f"sparse_h2d_done:{spec.layer_name}")

    def _execute_sparse_h2d(
        self,
        *,
        view: GPULayerTransferView,
        src_blocks: list[int],
        dst_blocks: list[int],
        state_mask: torch.Tensor,
        max_ctas: int,
    ) -> None:
        spec = view.spec
        cand_states = len(src_blocks) * spec.num_heads * spec.num_states
        if self.record_diagnostics:
            is_cuda = self.device.type == "cuda"
            self.diagnostics.append(
                SparseTransferDiagnosticRecord(
                    direction="h2d",
                    layer_name=spec.layer_name,
                    full_blocks=len(src_blocks),
                    partial_blocks=0,
                    max_ctas=max_ctas,
                    stream_name=self.h2d_stream.name,
                    is_masked=True,
                    state_bytes=spec.state_content_size_bytes,
                    candidate_states=cand_states,
                    _selected_states_cached=(
                        None if is_cuda else int((state_mask != 0).sum().item())
                    ),
                    _deferred_mask_ref=state_mask if is_cuda else None,
                )
            )

        use_triton_uva = (
            self.device.type == "cuda"
            and HAS_TRITON
            and self.h2d_stream.cuda_stream is not None
            and all(p.ddr_view_4d.is_pinned() for p in view.planes)
        )
        with self.h2d_stream.activate():
            if use_triton_uva:
                src_idx_gpu = self._stage_index_tensor_async(
                    src_blocks, self.h2d_stream
                )
                dst_idx_gpu = self._stage_index_tensor_async(
                    dst_blocks, self.h2d_stream
                )
                contig_mask = state_mask.contiguous()
                total_cells = len(src_blocks) * spec.num_heads * spec.num_states
                grid = (min(max_ctas, max(1, total_cells)),)
                for plane in view.planes:
                    s_view = plane.ddr_view_4d
                    d_view = plane.gpu_view_4d
                    plane_bytes = s_view.shape[3]
                    block_bytes = 256 if plane_bytes <= 256 else 512
                    _uva_sparse_masked_copy_4d_kernel[grid](
                        s_view,
                        d_view,
                        src_idx_gpu,
                        dst_idx_gpu,
                        contig_mask,
                        len(src_blocks),
                        spec.num_heads,
                        spec.num_states,
                        plane_bytes,
                        s_view.stride(0),
                        s_view.stride(1),
                        s_view.stride(2),
                        d_view.stride(0),
                        d_view.stride(1),
                        d_view.stride(2),
                        BLOCK_BYTES=block_bytes,
                        num_warps=4,
                    )
                return

            self._run_pytorch_sparse_h2d_fallback(
                view=view,
                src_blocks=src_blocks,
                dst_blocks=dst_blocks,
                state_mask=state_mask,
            )

    @staticmethod
    def _run_pytorch_sparse_h2d_fallback(
        *,
        view: GPULayerTransferView,
        src_blocks: list[int],
        dst_blocks: list[int],
        state_mask: torch.Tensor,
    ) -> None:
        if view.planes[0].gpu_view_4d.device.type == "cuda":
            logger.warning_once(
                "PrefillOffloadConnector sparse H2D fell back to PyTorch gather "
                "on layer %r because host DDR buffer is unpinned (check container "
                "RLIMIT_MEMLOCK for zero-CPU-sync Triton UVA transfers).",
                view.spec.layer_name,
            )
        nz = torch.nonzero(state_mask != 0, as_tuple=False)
        if nz.numel() == 0:
            return
        nz_cpu = nz.to(device="cpu")
        t_idx = nz_cpu[:, 0].tolist()
        h_cpu = nz_cpu[:, 1]
        s_cpu = nz_cpu[:, 2]
        src_page_cpu = torch.tensor(
            [src_blocks[t] for t in t_idx], dtype=torch.long, device="cpu"
        )
        dst_page_t = torch.tensor(
            [dst_blocks[t] for t in t_idx],
            dtype=torch.long,
            device=view.planes[0].gpu_view_4d.device,
        )
        h_dst = h_cpu.to(device=dst_page_t.device, dtype=torch.long)
        s_dst = s_cpu.to(device=dst_page_t.device, dtype=torch.long)

        for plane in view.planes:
            gathered = plane.ddr_view_4d[src_page_cpu, h_cpu, s_cpu, :]
            if gathered.device != plane.gpu_view_4d.device:
                gathered = gathered.to(
                    device=plane.gpu_view_4d.device, non_blocking=True
                )
            plane.gpu_view_4d[dst_page_t, h_dst, s_dst, :] = gathered


__all__ = ["SparseByteLayerMover", "SparseTransferDiagnosticRecord"]
