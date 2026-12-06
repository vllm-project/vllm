# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual-stream raw-byte GPU/CPU layer mover (Triton UVA + PyTorch fallback)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.prefill_offload.ddr_pool import (
        DDRLayerBuffer,
        LayerLayoutSpec,
    )

logger = init_logger(__name__)


if HAS_TRITON:

    @triton.jit
    def _uva_strided_copy_4d_kernel(
        src_ptr,
        dst_ptr,
        src_blocks_ptr,
        dst_blocks_ptr,
        valid_states_ptr,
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
        UNIFORM_STATES: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        """Persistent 1D grid-stride copy between UVA host DDR and GPU HBM.

        Bounded to `grid = (num_ctas,)` so background transfers (`bg_copy_num_blocks`)
        do not steal SMs from concurrent GEMM/Attention kernels, and uses
        `eviction_policy="evict_first"` to avoid polluting GPU L2 cache.
        """
        c_tiles = tl.full((), tl.cdiv(state_bytes, BLOCK_BYTES), tl.int64)
        tiles_per_head = tl.full((), max_states, tl.int64) * c_tiles
        tiles_per_task = tl.full((), num_heads, tl.int64) * tiles_per_head
        total_tiles = tl.full((), num_tasks, tl.int64) * tiles_per_task

        pid = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        byte_offs = tl.arange(0, BLOCK_BYTES)

        for tile_idx in range(pid, total_tiles, step):
            task_idx = tile_idx // tiles_per_task
            rem_task = tile_idx % tiles_per_task
            h_idx = rem_task // tiles_per_head
            rem_head = rem_task % tiles_per_head
            s_idx = rem_head // c_tiles
            c_tile = rem_head % c_tiles

            valid_s = (
                max_states if UNIFORM_STATES else tl.load(valid_states_ptr + task_idx)
            )
            if s_idx < valid_s:
                src_blk = tl.load(src_blocks_ptr + task_idx).to(tl.int64)
                dst_blk = tl.load(dst_blocks_ptr + task_idx).to(tl.int64)
                c_start = c_tile * BLOCK_BYTES
                cols = c_start + byte_offs
                mask = cols < state_bytes

                src_base = (
                    src_ptr
                    + src_blk * src_stride_b
                    + h_idx.to(tl.int64) * src_stride_h
                    + s_idx.to(tl.int64) * src_stride_s
                )
                dst_base = (
                    dst_ptr
                    + dst_blk * dst_stride_b
                    + h_idx.to(tl.int64) * dst_stride_h
                    + s_idx.to(tl.int64) * dst_stride_s
                )
                vals = tl.load(
                    src_base + cols, mask=mask, eviction_policy="evict_first"
                )
                tl.store(
                    dst_base + cols, vals, mask=mask, eviction_policy="evict_first"
                )


@dataclass(slots=True)
class EventHandle:
    """Device-agnostic stream event wrapper (CUDA Event on GPU, sequence token on
    CPU).
    """

    name: str
    cuda_event: torch.cuda.Event | None = None
    recorded_seq: int = -1


class StreamHandle:
    """Device-agnostic stream wrapper with deterministic CPU event tracking."""

    def __init__(
        self,
        name: str,
        device: torch.device,
        cuda_stream: torch.cuda.Stream | None = None,
        *,
        track_events: bool = True,
    ) -> None:
        self.name = name
        self.device = device
        self.cuda_stream = cuda_stream
        self.track_events = track_events
        self.op_seq: int = 0
        self.waited_events: list[str] = []
        self.sync_count: int = 0

    @contextlib.contextmanager
    def activate(self) -> Iterator[None]:
        if self.cuda_stream is not None:
            with torch.cuda.stream(self.cuda_stream):
                yield
        else:
            yield

    def record_event(self, label: str) -> EventHandle:
        self.op_seq += 1
        if self.cuda_stream is not None:
            ev = torch.cuda.Event()
            ev.record(self.cuda_stream)
            return EventHandle(name=label, cuda_event=ev, recorded_seq=self.op_seq)
        return EventHandle(name=label, cuda_event=None, recorded_seq=self.op_seq)

    def wait_event(self, event: EventHandle) -> None:
        assert event.recorded_seq >= 0, f"Event {event.name!r} waited before record()"
        if self.track_events:
            self.waited_events.append(event.name)
        if self.cuda_stream is not None and event.cuda_event is not None:
            self.cuda_stream.wait_event(event.cuda_event)

    def synchronize(self) -> None:
        self.sync_count += 1
        if self.cuda_stream is not None:
            self.cuda_stream.synchronize()


@dataclass(slots=True)
class PlanePair4D:
    """Paired 4D `uint8` views `(num_blocks, num_heads, num_states, plane_bytes)`."""

    gpu_view_4d: torch.Tensor
    ddr_view_4d: torch.Tensor


@dataclass(slots=True)
class GPULayerTransferView:
    """Normalized raw-byte views for a single registered GPU KV cache layer."""

    spec: LayerLayoutSpec
    planes: tuple[PlanePair4D, ...]
    # Optional whole-page 2D views `[num_blocks, page_size_bytes]` when `H == 1`
    # and `page_size_bytes > unpadded_page_size_bytes` so alignment padding bytes
    # are preserved on whole-page transfers.
    gpu_padded_page_2d: torch.Tensor | None = None
    ddr_padded_page_2d: torch.Tensor | None = None


def _as_uint8_storage(tensor: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    elem_size = tensor.element_size()
    raw_u8 = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage()
    )
    offset_bytes = tensor.storage_offset() * elem_size
    return raw_u8, offset_bytes, elem_size


def _build_split_scale_gpu_view(
    raw_u8: torch.Tensor,
    num_blocks: int,
    stride_b_bytes: int,
    offset_bytes: int,
    ddr_buffer: DDRLayerBuffer,
) -> GPULayerTransferView:
    """Build 2-plane `(data_bytes, scale_bytes)` views for DeepSeek-V4 `fp8_ds_mla`.

    Physical page layout (`cache_utils.py:66-105`):
    - `[0, N * data_bytes)`: contiguous token data (`576B` per state)
    - `[N * data_bytes, N * (data_bytes + scale_bytes))`: contiguous UE8M0 scales (`8B`
    per state)
    - `[N * state_bytes, page_size_bytes)`: TMA alignment padding (`64B` -> `37440B`)
    """
    spec = ddr_buffer.spec
    assert spec.num_heads == 1 and len(ddr_buffer.split_planes_4d) == 2
    data_bytes = spec.state_content_size_bytes - spec.split_scale_bytes
    scale_bytes = spec.split_scale_bytes
    if stride_b_bytes < spec.unpadded_page_size_bytes:
        raise ValueError(
            f"DeepSeek-V4 fp8_ds_mla block byte stride {stride_b_bytes} < "
            f"unpadded_page_size_bytes {spec.unpadded_page_size_bytes} "
            f"for layer {spec.layer_name!r}."
        )
    gpu_data_4d = torch.as_strided(
        raw_u8,
        size=(num_blocks, 1, spec.num_states, data_bytes),
        stride=(stride_b_bytes, spec.num_states * data_bytes, data_bytes, 1),
        storage_offset=offset_bytes,
    )
    gpu_scale_4d = torch.as_strided(
        raw_u8,
        size=(num_blocks, 1, spec.num_states, scale_bytes),
        stride=(stride_b_bytes, spec.num_states * scale_bytes, scale_bytes, 1),
        storage_offset=offset_bytes + spec.num_states * data_bytes,
    )
    gpu_pad_2d = None
    ddr_pad_2d = None
    if stride_b_bytes >= spec.page_size_bytes:
        gpu_pad_2d = torch.as_strided(
            raw_u8,
            size=(num_blocks, spec.page_size_bytes),
            stride=(stride_b_bytes, 1),
            storage_offset=offset_bytes,
        )
        ddr_pad_2d = ddr_buffer.page_view_2d
    return GPULayerTransferView(
        spec=spec,
        planes=(
            PlanePair4D(
                gpu_view_4d=gpu_data_4d, ddr_view_4d=ddr_buffer.split_planes_4d[0]
            ),
            PlanePair4D(
                gpu_view_4d=gpu_scale_4d, ddr_view_4d=ddr_buffer.split_planes_4d[1]
            ),
        ),
        gpu_padded_page_2d=gpu_pad_2d,
        ddr_padded_page_2d=ddr_pad_2d,
    )


def build_gpu_layer_view(
    gpu_cache: torch.Tensor,
    ddr_buffer: DDRLayerBuffer,
) -> GPULayerTransferView:
    """Normalize a GPU KV cache tensor into canonical 4D `uint8` transfer planes.

    Supports:
    - Canonical vLLM V1 4D views `(B, H, N, C)` across `LBNHC`, `LBHNC`, `BLNHC`,
      `BLHNC`, and `LHBNC` (including kernel-block-split `B * ratio` views),
    - Squeezed 3D MLA/Indexer/SWA views `(B, N, C)` when `H == 1`,
    - Classic 5D K/V split tensors `(2, B, N, H, D)` and `(2, B, H, N, D)`,
    - Raw 2D packed byte pages `(B, page_size_bytes)` and `NHD` 4D `(B, N, H, C)`.
    """
    spec = ddr_buffer.spec
    raw_u8, base_offset, elem_size = _as_uint8_storage(gpu_cache)

    if gpu_cache.ndim == 5:
        # Classic 5D K/V split: (2, B, N, H, D) or (2, B, H, N, D)
        if gpu_cache.shape[0] != 2:
            raise ValueError(
                f"Unsupported 5D KV cache shape {tuple(gpu_cache.shape)} "
                f"for layer {spec.layer_name!r}."
            )
        num_blocks = gpu_cache.shape[1]
        d2, d3, d4 = gpu_cache.shape[2], gpu_cache.shape[3], gpu_cache.shape[4]
        half_bytes = d4 * elem_size
        if half_bytes * 2 != spec.state_content_size_bytes:
            raise ValueError(
                f"5D KV cache head bytes {2 * half_bytes} != "
                f"state_content_size_bytes {spec.state_content_size_bytes} "
                f"for layer {spec.layer_name!r}."
            )
        if gpu_cache.stride(4) != 1:
            raise ValueError(
                f"Innermost dimension of 5D KV cache must be contiguous, "
                f"got stride={gpu_cache.stride()}."
            )
        if d2 == spec.num_states and d3 == spec.num_heads:
            # (2, B, N, H, D)
            stride_h = gpu_cache.stride(3) * elem_size
            stride_s = gpu_cache.stride(2) * elem_size
        elif d2 == spec.num_heads and d3 == spec.num_states:
            # (2, B, H, N, D)
            stride_h = gpu_cache.stride(2) * elem_size
            stride_s = gpu_cache.stride(3) * elem_size
        else:
            raise ValueError(
                f"5D KV cache dims {(d2, d3)} do not match "
                f"(num_heads={spec.num_heads}, num_states={spec.num_states}) "
                f"for layer {spec.layer_name!r}."
            )
        stride_kv = gpu_cache.stride(0) * elem_size
        stride_b = gpu_cache.stride(1) * elem_size
        pairs: list[PlanePair4D] = []
        for kv_idx in range(2):
            g_plane = torch.as_strided(
                raw_u8,
                size=(num_blocks, spec.num_heads, spec.num_states, half_bytes),
                stride=(stride_b, stride_h, stride_s, 1),
                storage_offset=base_offset + kv_idx * stride_kv,
            )
            d_plane = ddr_buffer.view_4d[
                :, :, :, kv_idx * half_bytes : (kv_idx + 1) * half_bytes
            ]
            pairs.append(PlanePair4D(gpu_view_4d=g_plane, ddr_view_4d=d_plane))
        return GPULayerTransferView(spec=spec, planes=tuple(pairs))

    if gpu_cache.ndim == 2:
        # Raw 2D byte/element page: (B, page_elems)
        row_bytes = gpu_cache.shape[1] * elem_size
        if row_bytes < spec.unpadded_page_size_bytes or gpu_cache.stride(1) != 1:
            raise ValueError(
                f"Invalid 2D KV cache shape={tuple(gpu_cache.shape)} "
                f"stride={gpu_cache.stride()} for layer {spec.layer_name!r}."
            )
        num_blocks = gpu_cache.shape[0]
        stride_b = gpu_cache.stride(0) * elem_size
        if spec.split_scale_bytes > 0:
            return _build_split_scale_gpu_view(
                raw_u8, num_blocks, stride_b, base_offset, ddr_buffer
            )
        gpu_4d = torch.as_strided(
            raw_u8,
            size=(
                num_blocks,
                spec.num_heads,
                spec.num_states,
                spec.state_content_size_bytes,
            ),
            stride=(
                stride_b,
                spec.num_states * spec.state_content_size_bytes,
                spec.state_content_size_bytes,
                1,
            ),
            storage_offset=base_offset,
        )
        gpu_pad_2d = None
        ddr_pad_2d = None
        if (
            spec.page_size_bytes > spec.unpadded_page_size_bytes
            and row_bytes >= spec.page_size_bytes
        ):
            gpu_pad_2d = torch.as_strided(
                raw_u8,
                size=(num_blocks, spec.page_size_bytes),
                stride=(stride_b, 1),
                storage_offset=base_offset,
            )
            ddr_pad_2d = ddr_buffer.page_view_2d
        return GPULayerTransferView(
            spec=spec,
            planes=(PlanePair4D(gpu_view_4d=gpu_4d, ddr_view_4d=ddr_buffer.view_4d),),
            gpu_padded_page_2d=gpu_pad_2d,
            ddr_padded_page_2d=ddr_pad_2d,
        )

    view = gpu_cache
    if view.ndim == 3:
        if spec.num_heads != 1:
            raise ValueError(
                f"3D KV cache {tuple(view.shape)} requires num_heads == 1, "
                f"got {spec.num_heads} for layer {spec.layer_name!r}."
            )
        view = view.unsqueeze(1)

    if view.ndim != 4:
        raise ValueError(
            f"Unsupported KV cache ndim={view.ndim} shape={tuple(view.shape)} "
            f"for layer {spec.layer_name!r}."
        )

    # Support (B, N, H, C) test tensors when N != H.
    if (
        view.shape[1] == spec.num_states
        and view.shape[2] == spec.num_heads
        and spec.num_heads != spec.num_states
    ):
        view = view.transpose(1, 2)

    # Handle kernel-block-split views (B_phys = num_blocks * ratio, N_k = num_states //
    # ratio).
    b_dim, h_dim, n_dim, c_dim = view.shape
    if n_dim < spec.num_states and spec.num_states % n_dim == 0:
        ratio = spec.num_states // n_dim
        if b_dim % ratio != 0:
            raise ValueError(
                f"Kernel-split KV cache shape {tuple(view.shape)} incompatible "
                f"with num_states={spec.num_states} for {spec.layer_name!r}."
            )
        # Verify consecutive kernel sub-blocks are uniformly strided along state axis.
        if view.stride(0) == n_dim * view.stride(2):
            b_dim = b_dim // ratio
            n_dim = spec.num_states
            stride_0 = view.stride(0) * ratio
            stride_1 = view.stride(1)
            stride_2 = view.stride(2)
            stride_3 = view.stride(3)
        else:
            raise ValueError(
                f"Non-contiguous kernel-split multi-head view {tuple(view.shape)} "
                f"stride={view.stride()} is unsupported for {spec.layer_name!r}."
            )
    else:
        stride_0, stride_1, stride_2, stride_3 = view.stride()

    c_bytes = c_dim * elem_size
    if spec.split_scale_bytes > 0:
        if (
            h_dim != 1
            or stride_3 != 1
            or n_dim * c_bytes < spec.unpadded_page_size_bytes
        ):
            raise ValueError(
                f"DeepSeek-V4 fp8_ds_mla KV cache shape={(b_dim, h_dim, n_dim, c_dim)} "
                f"(c_bytes={c_bytes}, stride_3={stride_3}) incompatible with spec "
                f"(N={spec.num_states}, C={spec.state_content_size_bytes}) "
                f"for layer {spec.layer_name!r}."
            )
        return _build_split_scale_gpu_view(
            raw_u8,
            b_dim,
            stride_0 * elem_size,
            view.storage_offset() * elem_size,
            ddr_buffer,
        )

    # `map_kv_cache_to_manager_blocks` views padded single-head pages with
    # `rows = cdiv(page_size_bytes, state_content_size_bytes) > num_states`.
    if (
        h_dim == 1
        and n_dim > spec.num_states
        and c_bytes == spec.state_content_size_bytes
        and stride_2 * elem_size == c_bytes
        and stride_0 * elem_size >= spec.page_size_bytes
    ):
        n_dim = spec.num_states

    if (
        h_dim != spec.num_heads
        or n_dim != spec.num_states
        or c_bytes != spec.state_content_size_bytes
        or stride_3 != 1
    ):
        raise ValueError(
            f"KV cache shape={(b_dim, h_dim, n_dim, c_dim)} (c_bytes={c_bytes}, "
            f"stride_3={stride_3}) does not match spec "
            f"(H={spec.num_heads}, N={spec.num_states}, "
            f"C={spec.state_content_size_bytes}) "
            f"for layer {spec.layer_name!r}."
        )

    gpu_4d = torch.as_strided(
        raw_u8,
        size=(b_dim, h_dim, n_dim, c_bytes),
        stride=(
            stride_0 * elem_size,
            stride_1 * elem_size,
            stride_2 * elem_size,
            1,
        ),
        storage_offset=view.storage_offset() * elem_size,
    )

    gpu_pad_2d = None
    ddr_pad_2d = None
    if (
        spec.page_size_bytes > spec.unpadded_page_size_bytes
        and h_dim == 1
        and stride_2 * elem_size == c_bytes
        and stride_0 * elem_size >= spec.page_size_bytes
    ):
        gpu_pad_2d = torch.as_strided(
            raw_u8,
            size=(b_dim, spec.page_size_bytes),
            stride=(stride_0 * elem_size, 1),
            storage_offset=view.storage_offset() * elem_size,
        )
        ddr_pad_2d = ddr_buffer.page_view_2d

    return GPULayerTransferView(
        spec=spec,
        planes=(PlanePair4D(gpu_view_4d=gpu_4d, ddr_view_4d=ddr_buffer.view_4d),),
        gpu_padded_page_2d=gpu_pad_2d,
        ddr_padded_page_2d=ddr_pad_2d,
    )


@dataclass(slots=True)
class TransferDiagnosticRecord:
    """Recorded transfer operation for verification and profiling."""

    direction: str  # "h2d" | "d2h"
    layer_name: str
    full_blocks: int
    partial_blocks: int
    max_ctas: int
    stream_name: str
    is_masked: bool = False
    state_bytes: int = 0
    candidate_states: int = 0
    _selected_states_cached: int | None = None
    _deferred_mask_ref: torch.Tensor | None = None

    @property
    def selected_states(self) -> int:
        if self._selected_states_cached is not None:
            return self._selected_states_cached
        if self._deferred_mask_ref is not None:
            val = int((self._deferred_mask_ref != 0).sum().item())
            self._selected_states_cached = val
            self._deferred_mask_ref = None
            return val
        return self.candidate_states

    @property
    def transferred_bytes(self) -> int:
        return self.selected_states * self.state_bytes

    @property
    def candidate_bytes(self) -> int:
        return self.candidate_states * self.state_bytes


@dataclass
class RawByteLayerMover:
    """Executes asynchronous H2D and D2H raw-byte transfers on dedicated streams."""

    device: torch.device
    fg_copy_num_blocks: int
    bg_copy_num_blocks: int
    record_diagnostics: bool = True
    h2d_stream: StreamHandle = field(init=False)
    d2h_stream: StreamHandle = field(init=False)
    diagnostics: list[TransferDiagnosticRecord] = field(default_factory=list)
    _staged_index_cache: dict[tuple[str, tuple[int, ...]], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False
    )
    _compute_stream_cache: dict[int, StreamHandle] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        track = self.device.type != "cuda" or self.record_diagnostics
        if self.device.type == "cuda":
            low_pri, _ = torch.cuda.Stream.priority_range()
            h2d_cuda = torch.cuda.Stream(device=self.device, priority=low_pri)
            d2h_cuda = torch.cuda.Stream(device=self.device, priority=low_pri)
            self.h2d_stream = StreamHandle(
                "h2d_stream", self.device, h2d_cuda, track_events=track
            )
            self.d2h_stream = StreamHandle(
                "d2h_stream", self.device, d2h_cuda, track_events=track
            )
        else:
            self.h2d_stream = StreamHandle(
                "h2d_stream", self.device, None, track_events=True
            )
            self.d2h_stream = StreamHandle(
                "d2h_stream", self.device, None, track_events=True
            )

    def current_compute_stream(self) -> StreamHandle:
        if self.device.type == "cuda":
            raw = torch.cuda.current_stream(self.device)
            key = int(raw.cuda_stream)
            cached = self._compute_stream_cache.get(key)
            if cached is None:
                cached = StreamHandle(
                    "compute_stream",
                    self.device,
                    raw,
                    track_events=self.record_diagnostics,
                )
                self._compute_stream_cache[key] = cached
            return cached
        return self._cpu_compute_stream

    @property
    def _cpu_compute_stream(self) -> StreamHandle:
        stream = getattr(self, "_cached_cpu_compute_stream", None)
        if stream is None:
            stream = StreamHandle("compute_stream", self.device, None)
            object.__setattr__(self, "_cached_cpu_compute_stream", stream)
        return stream

    def clear_step_caches(self) -> None:
        self._staged_index_cache.clear()

    def clear_diagnostics(self) -> None:
        self.diagnostics.clear()
        self.clear_step_caches()
        self.h2d_stream.waited_events.clear()
        self.d2h_stream.waited_events.clear()
        for cs in self._compute_stream_cache.values():
            cs.waited_events.clear()
        cpu_cs = getattr(self, "_cached_cpu_compute_stream", None)
        if cpu_cs is not None:
            cpu_cs.waited_events.clear()

    def launch_h2d(
        self,
        view: GPULayerTransferView,
        *,
        src_ddr_blocks: list[int],
        dst_gpu_blocks: list[int],
        partial_src_ddr_blocks: list[int] | None = None,
        partial_dst_gpu_blocks: list[int] | None = None,
        partial_valid_tokens: list[int] | None = None,
        foreground: bool = False,
        wait_event: EventHandle | None = None,
        wait_events: Sequence[EventHandle] = (),
    ) -> EventHandle:
        """Enqueue full-page and/or partial-boundary H2D copy on `h2d_stream`."""
        if wait_event is not None:
            self.h2d_stream.wait_event(wait_event)
        for ev in wait_events:
            self.h2d_stream.wait_event(ev)

        max_ctas = self.fg_copy_num_blocks if foreground else self.bg_copy_num_blocks
        p_src = partial_src_ddr_blocks or []
        p_dst = partial_dst_gpu_blocks or []
        p_toks = partial_valid_tokens or []

        self._execute_copy(
            view=view,
            direction="h2d",
            stream=self.h2d_stream,
            full_src=src_ddr_blocks,
            full_dst=dst_gpu_blocks,
            partial_src=p_src,
            partial_dst=p_dst,
            partial_valid_tokens=p_toks,
            max_ctas=max_ctas,
        )
        return self.h2d_stream.record_event(f"h2d_done:{view.spec.layer_name}")

    def launch_d2h(
        self,
        view: GPULayerTransferView,
        *,
        src_gpu_blocks: list[int],
        dst_ddr_blocks: list[int],
        partial_src_gpu_blocks: list[int] | None = None,
        partial_dst_ddr_blocks: list[int] | None = None,
        partial_valid_tokens: list[int] | None = None,
        wait_event: EventHandle | None = None,
        wait_events: Sequence[EventHandle] = (),
    ) -> EventHandle:
        """Enqueue full-page and/or partial-tail D2H copy on `d2h_stream`."""
        if wait_event is not None:
            self.d2h_stream.wait_event(wait_event)
        for ev in wait_events:
            self.d2h_stream.wait_event(ev)

        p_src = partial_src_gpu_blocks or []
        p_dst = partial_dst_ddr_blocks or []
        p_toks = partial_valid_tokens or []

        self._execute_copy(
            view=view,
            direction="d2h",
            stream=self.d2h_stream,
            full_src=src_gpu_blocks,
            full_dst=dst_ddr_blocks,
            partial_src=p_src,
            partial_dst=p_dst,
            partial_valid_tokens=p_toks,
            max_ctas=self.bg_copy_num_blocks,
        )
        return self.d2h_stream.record_event(f"d2h_done:{view.spec.layer_name}")

    def sync_d2h_stream(self) -> None:
        self.d2h_stream.synchronize()

    def _execute_copy(
        self,
        *,
        view: GPULayerTransferView,
        direction: str,
        stream: StreamHandle,
        full_src: list[int],
        full_dst: list[int],
        partial_src: list[int],
        partial_dst: list[int],
        partial_valid_tokens: list[int],
        max_ctas: int,
    ) -> None:
        assert len(full_src) == len(full_dst)
        assert len(partial_src) == len(partial_dst) == len(partial_valid_tokens)

        spec = view.spec
        tps = spec.tokens_per_state
        # Convert partial token counts into completed state counts.
        orig_full_src = full_src
        filtered_p_src: list[int] = []
        filtered_p_dst: list[int] = []
        filtered_p_states: list[int] = []
        for s_blk, d_blk, valid_toks in zip(
            partial_src, partial_dst, partial_valid_tokens
        ):
            valid_states = valid_toks // tps
            if valid_states <= 0:
                continue
            if valid_states >= spec.num_states:
                if full_src is orig_full_src:
                    full_src = list(full_src)
                    full_dst = list(full_dst)
                full_src.append(s_blk)
                full_dst.append(d_blk)
            else:
                filtered_p_src.append(s_blk)
                filtered_p_dst.append(d_blk)
                filtered_p_states.append(valid_states)

        if not full_src and not filtered_p_src:
            return

        if self.record_diagnostics:
            cand_states = (
                len(full_src) * spec.num_heads * spec.num_states
                + sum(filtered_p_states) * spec.num_heads
            )
            self.diagnostics.append(
                TransferDiagnosticRecord(
                    direction=direction,
                    layer_name=spec.layer_name,
                    full_blocks=len(full_src),
                    partial_blocks=len(filtered_p_src),
                    max_ctas=max_ctas,
                    stream_name=stream.name,
                    is_masked=False,
                    state_bytes=spec.state_content_size_bytes,
                    candidate_states=cand_states,
                    _selected_states_cached=cand_states,
                )
            )

        use_triton_uva = (
            self.device.type == "cuda"
            and HAS_TRITON
            and stream.cuda_stream is not None
            and all(p.ddr_view_4d.is_pinned() for p in view.planes)
        )

        with stream.activate():
            if use_triton_uva:
                self._run_triton_uva(
                    view=view,
                    direction=direction,
                    stream=stream,
                    full_src=full_src,
                    full_dst=full_dst,
                    partial_src=filtered_p_src,
                    partial_dst=filtered_p_dst,
                    partial_states=filtered_p_states,
                    max_ctas=max_ctas,
                )
            else:
                self._run_pytorch_fallback(
                    view=view,
                    direction=direction,
                    full_src=full_src,
                    full_dst=full_dst,
                    partial_src=filtered_p_src,
                    partial_dst=filtered_p_dst,
                    partial_states=filtered_p_states,
                )

    def _stage_index_tensor_async(
        self, values: list[int], stream: StreamHandle | None = None
    ) -> torch.Tensor:
        cache_key = (stream.name, tuple(values)) if stream is not None else None
        if cache_key is not None:
            cached = self._staged_index_cache.get(cache_key)
            if cached is not None:
                return cached
        pin = self.device.type == "cuda"
        try:
            host = torch.tensor(values, dtype=torch.int32, device="cpu", pin_memory=pin)
        except RuntimeError:
            host = torch.tensor(
                values, dtype=torch.int32, device="cpu", pin_memory=False
            )
        if stream is not None:
            with stream.activate():
                gpu = host.to(device=self.device, non_blocking=True)
        else:
            gpu = host.to(device=self.device, non_blocking=True)
        if cache_key is not None:
            self._staged_index_cache[cache_key] = gpu
        return gpu

    def _run_triton_uva(
        self,
        *,
        view: GPULayerTransferView,
        direction: str,
        stream: StreamHandle,
        full_src: list[int],
        full_dst: list[int],
        partial_src: list[int],
        partial_dst: list[int],
        partial_states: list[int],
        max_ctas: int,
    ) -> None:
        spec = view.spec
        # Combine full + partial tasks into one launch per plane whenever possible.
        all_src = full_src + partial_src if partial_src else full_src
        all_dst = full_dst + partial_dst if partial_dst else full_dst
        num_tasks = len(all_src)

        src_idx_gpu = self._stage_index_tensor_async(all_src, stream)
        dst_idx_gpu = self._stage_index_tensor_async(all_dst, stream)
        uniform_states = len(partial_src) == 0
        if uniform_states:
            valid_states_gpu = (
                src_idx_gpu  # unused placeholder when UNIFORM_STATES=True
            )
        else:
            states_list = [spec.num_states] * len(full_src) + partial_states
            valid_states_gpu = self._stage_index_tensor_async(states_list, stream)

        # Preserve padded page tail when whole blocks exist on a padded MLA/SWA layer.
        if (
            full_src
            and view.gpu_padded_page_2d is not None
            and view.ddr_padded_page_2d is not None
        ):
            full_src_gpu = src_idx_gpu[: len(full_src)]
            full_dst_gpu = dst_idx_gpu[: len(full_src)]
            g_pad = view.gpu_padded_page_2d
            d_pad = view.ddr_padded_page_2d
            s_tensor = d_pad if direction == "h2d" else g_pad
            d_tensor = g_pad if direction == "h2d" else d_pad
            block_bytes = 512
            total_tiles = len(full_src) * triton.cdiv(spec.page_size_bytes, block_bytes)
            grid = (min(max_ctas, max(1, total_tiles)),)
            _uva_strided_copy_4d_kernel[grid](
                s_tensor,
                d_tensor,
                full_src_gpu,
                full_dst_gpu,
                full_src_gpu,
                len(full_src),
                1,
                1,
                spec.page_size_bytes,
                s_tensor.stride(0),
                0,
                0,
                d_tensor.stride(0),
                0,
                0,
                UNIFORM_STATES=True,
                BLOCK_BYTES=block_bytes,
                num_warps=4,
            )
            if not partial_src:
                return
            # Run partial blocks below via the 4D plane kernel.
            src_idx_gpu = src_idx_gpu[len(full_src) :]
            dst_idx_gpu = dst_idx_gpu[len(full_src) :]
            valid_states_gpu = valid_states_gpu[len(full_src) :]
            num_tasks = len(partial_src)
            uniform_states = False

        for plane in view.planes:
            s_view = plane.ddr_view_4d if direction == "h2d" else plane.gpu_view_4d
            d_view = plane.gpu_view_4d if direction == "h2d" else plane.ddr_view_4d
            plane_bytes = s_view.shape[3]
            block_bytes = 256 if plane_bytes <= 256 else 512
            c_tiles = triton.cdiv(plane_bytes, block_bytes)
            total_tiles = num_tasks * spec.num_heads * spec.num_states * c_tiles
            grid = (min(max_ctas, max(1, total_tiles)),)
            _uva_strided_copy_4d_kernel[grid](
                s_view,
                d_view,
                src_idx_gpu,
                dst_idx_gpu,
                valid_states_gpu,
                num_tasks,
                spec.num_heads,
                spec.num_states,
                plane_bytes,
                s_view.stride(0),
                s_view.stride(1),
                s_view.stride(2),
                d_view.stride(0),
                d_view.stride(1),
                d_view.stride(2),
                UNIFORM_STATES=uniform_states,
                BLOCK_BYTES=block_bytes,
                num_warps=4,
            )

    @staticmethod
    def _run_pytorch_fallback(
        *,
        view: GPULayerTransferView,
        direction: str,
        full_src: list[int],
        full_dst: list[int],
        partial_src: list[int],
        partial_dst: list[int],
        partial_states: list[int],
    ) -> None:
        if full_src:
            if (
                view.gpu_padded_page_2d is not None
                and view.ddr_padded_page_2d is not None
            ):
                s_pad = (
                    view.ddr_padded_page_2d
                    if direction == "h2d"
                    else view.gpu_padded_page_2d
                )
                d_pad = (
                    view.gpu_padded_page_2d
                    if direction == "h2d"
                    else view.ddr_padded_page_2d
                )
                for s_blk, d_blk in zip(full_src, full_dst):
                    d_pad[d_blk].copy_(s_pad[s_blk], non_blocking=True)
            else:
                for plane in view.planes:
                    s_4d = (
                        plane.ddr_view_4d if direction == "h2d" else plane.gpu_view_4d
                    )
                    d_4d = (
                        plane.gpu_view_4d if direction == "h2d" else plane.ddr_view_4d
                    )
                    for s_blk, d_blk in zip(full_src, full_dst):
                        d_4d[d_blk].copy_(s_4d[s_blk], non_blocking=True)

        if partial_src:
            for plane in view.planes:
                s_4d = plane.ddr_view_4d if direction == "h2d" else plane.gpu_view_4d
                d_4d = plane.gpu_view_4d if direction == "h2d" else plane.ddr_view_4d
                for s_blk, d_blk, valid_s in zip(
                    partial_src, partial_dst, partial_states
                ):
                    d_4d[d_blk, :, :valid_s, :].copy_(
                        s_4d[s_blk, :, :valid_s, :], non_blocking=True
                    )
