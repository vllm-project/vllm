# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual-H2D + D2H stream DMA mover using `swap_blocks_batch`."""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from vllm.platforms import current_platform

from .config import OffloadGroupRole
from .ddr_arena import DDRLayerBuffer, LayerLayoutSpec


@dataclass(slots=True)
class EventHandle:
    """Recorded stream event with strict record-before-wait assertion."""

    name: str
    cuda_event: torch.cuda.Event | None
    recorded_seq: int = -1

    def query(self) -> bool:
        return (
            self.recorded_seq >= 0
            if self.cuda_event is None
            else bool(self.cuda_event.query())
        )


class StreamHandle:
    """Thin CUDA/ROCm stream wrapper with deterministic CPU unit-test fallback."""

    def __init__(
        self, name: str, device: torch.device, cuda_stream: torch.cuda.Stream | None
    ) -> None:
        self.name = name
        self.device = device
        self.cuda_stream = cuda_stream
        self.op_seq: int = 0
        self.waited_events: deque[str] = deque(maxlen=256)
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
            return EventHandle(label, ev, self.op_seq)
        return EventHandle(label, None, self.op_seq)

    def wait_event(self, event: EventHandle) -> None:
        assert event.recorded_seq >= 0, f"Event {event.name!r} waited before record()"
        self.waited_events.append(event.name)
        if self.cuda_stream is not None and event.cuda_event is not None:
            self.cuda_stream.wait_event(event.cuda_event)

    def wait_events(self, events: Sequence[EventHandle]) -> None:
        for ev in events:
            self.wait_event(ev)

    def synchronize(self) -> None:
        self.sync_count += 1
        if self.cuda_stream is not None:
            self.cuda_stream.synchronize()


@dataclass(slots=True)
class PlanePair4D:
    """Paired 4D `uint8` views `(num_blocks, num_heads, sub_states, plane_bytes)`."""

    gpu_view_4d: torch.Tensor
    ddr_view_4d: torch.Tensor
    state_offset: int = 0


@dataclass(slots=True)
class GPULayerTransferView:
    """Normalized raw-byte views pairing one GPU KV tensor with its DDR layer buffer."""

    spec: LayerLayoutSpec
    planes: tuple[PlanePair4D, ...]
    gpu_whole_block_2d: torch.Tensor | None = None
    ddr_whole_block_2d: torch.Tensor | None = None
    ddr_pad_view_2d: torch.Tensor | None = None
    kernel_split_ratio: int = 1
    kernel_block_stride: int = 1
    ddr_is_host_pinned: bool = False
    ddr_pinned_host_ptrs: tuple[int, ...] = ()


def _ddr_pad_view(ddr_page_2d: torch.Tensor, sem_bytes: int) -> torch.Tensor | None:
    page_b = int(ddr_page_2d.shape[1])
    return ddr_page_2d[:, sem_bytes:page_b] if 0 <= sem_bytes < page_b else None


def _as_uint8_storage(tensor: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    elem_size = tensor.element_size()
    raw_u8 = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage()
    )
    return raw_u8, int(tensor.storage_offset()) * elem_size, elem_size


def _maybe_build_packed_indexer_view(
    gpu_cache: torch.Tensor,
    ddr_buffer: DDRLayerBuffer,
    raw_u8: torch.Tensor,
    base_off: int,
    elem_size: int,
    live_kv: torch.Tensor | None = None,
) -> GPULayerTransferView | None:
    """Decompose packed FP8 indexer blocks (`[s_sub * 128B K | s_sub * 4B scale]`)."""
    spec = ddr_buffer.spec
    if not (
        spec.role == OffloadGroupRole.INDEXER
        and spec.num_heads == 1
        and spec.dtype == torch.uint8
        and spec.state_bytes >= 132
        and spec.state_bytes % 132 == 0
    ):
        return None

    stride_sub_b = int(gpu_cache.stride(0)) * elem_size
    if gpu_cache.ndim == 2 and gpu_cache.stride(1) == 1:
        row_b = int(gpu_cache.shape[1]) * elem_size
        if row_b >= spec.unpadded_page_bytes:
            s_sub = spec.num_states
        elif (
            0 < row_b < spec.unpadded_page_bytes
            and row_b % spec.state_bytes == 0
            and spec.num_states % (row_b // spec.state_bytes) == 0
        ):
            s_sub = row_b // spec.state_bytes
        else:
            return None
    elif gpu_cache.ndim in (3, 4):
        v = gpu_cache.unsqueeze(1) if gpu_cache.ndim == 3 else gpu_cache
        if v.stride(-1) != 1:
            return None
        if v.shape[1] != 1 and v.shape[2] == 1:
            v = v.transpose(1, 2)
        s_sub = int(v.shape[2])
        if (
            v.shape[1] != 1
            or s_sub <= 0
            or spec.num_states % s_sub != 0
            or int(v.shape[3]) * elem_size < spec.state_bytes
            or int(v.stride(2)) * elem_size != spec.state_bytes
        ):
            return None
    else:
        return None

    ratio = spec.num_states // s_sub
    if int(gpu_cache.shape[0]) % ratio != 0:
        return None
    logical_b = int(gpu_cache.shape[0]) // ratio
    stride_lb = stride_sub_b * ratio
    sub_step_b = stride_sub_b
    if (
        ratio == 1
        and isinstance(live_kv, torch.Tensor)
        and live_kv.ndim >= 2
        and 0 < int(live_kv.shape[-2]) < spec.num_states
        and spec.num_states % int(live_kv.shape[-2]) == 0
    ):
        cand_sub = int(live_kv.shape[-2])
        cand_step = int(live_kv.stride(0)) * live_kv.element_size()
        cand_ratio = spec.num_states // cand_sub
        if cand_step > 0 and (
            int(live_kv.shape[0]) == logical_b * cand_ratio
            or stride_lb >= cand_step * cand_ratio
        ):
            s_sub, ratio, sub_step_b = cand_sub, cand_ratio, cand_step

    n_qblks = spec.state_bytes // 132
    val_b, scale_b = 128 * n_qblks, 4 * n_qblks
    sub_b = s_sub * spec.state_bytes
    ddr_raw, ddr_off, _ = _as_uint8_storage(ddr_buffer.page_view_2d)
    ddr_nb, ddr_sb = (
        int(ddr_buffer.page_view_2d.shape[0]),
        int(ddr_buffer.page_view_2d.stride(0)),
    )

    planes = tuple(
        PlanePair4D(
            torch.as_strided(
                raw_u8,
                size=(logical_b, 1, s_sub, p_b),
                stride=(stride_lb, s_sub * p_b, p_b, 1),
                storage_offset=base_off + k_i * sub_step_b + p_off,
            ),
            torch.as_strided(
                ddr_raw,
                size=(ddr_nb, 1, s_sub, p_b),
                stride=(ddr_sb, s_sub * p_b, p_b, 1),
                storage_offset=ddr_off + k_i * sub_b + p_off,
            ),
            state_offset=k_i * s_sub,
        )
        for k_i in range(ratio)
        for p_off, p_b in ((0, val_b), (s_sub * val_b, scale_b))
    )
    sem_b = ratio * sub_b
    can_2d = (
        stride_lb >= sem_b
        if ratio == 1
        else (sub_step_b == sub_b and stride_lb >= sem_b)
    )
    whole_g = (
        torch.as_strided(
            raw_u8,
            size=(logical_b, sem_b),
            stride=(stride_lb, 1),
            storage_offset=base_off,
        )
        if can_2d and sem_b > 0
        else None
    )
    return GPULayerTransferView(
        spec=spec,
        planes=planes,
        gpu_whole_block_2d=whole_g,
        ddr_whole_block_2d=(
            ddr_buffer.page_view_2d[:, :sem_b] if whole_g is not None else None
        ),
        ddr_pad_view_2d=_ddr_pad_view(ddr_buffer.page_view_2d, sem_b),
        kernel_split_ratio=ratio,
        kernel_block_stride=ratio,
        ddr_is_host_pinned=ddr_buffer.is_host_pinned,
        ddr_pinned_host_ptrs=ddr_buffer.pinned_host_ptrs,
    )


def build_gpu_layer_view(
    gpu_cache: torch.Tensor,
    ddr_buffer: DDRLayerBuffer,
    live_kv: torch.Tensor | None = None,
    *,
    token_major: bool = False,
) -> GPULayerTransferView:
    """Normalize 2D/3D/4D/5D GPU KV tensors into canonical 4D `uint8` planes."""
    spec = ddr_buffer.spec
    raw_u8, base_off, elem_size = _as_uint8_storage(gpu_cache)

    if (
        packed := _maybe_build_packed_indexer_view(
            gpu_cache, ddr_buffer, raw_u8, base_off, elem_size, live_kv
        )
    ) is not None:
        return packed

    def _finish(
        planes: tuple[PlanePair4D, ...],
        whole_g: torch.Tensor | None = None,
        whole_d: torch.Tensor | None = None,
        ratio: int = 1,
        pad_from: int | None = None,
    ) -> GPULayerTransferView:
        b_stride = ratio
        if (
            ratio == 1
            and isinstance(live_kv, torch.Tensor)
            and live_kv.ndim >= 3
            and 0 < int(live_kv.shape[-2]) < spec.num_states
            and spec.num_states % int(live_kv.shape[-2]) == 0
            and live_kv.stride(0) > 0
            and gpu_cache.stride(0) % live_kv.stride(0) == 0
        ):
            ratio = spec.num_states // int(live_kv.shape[-2])
            b_stride = int(gpu_cache.stride(0) // live_kv.stride(0))
        sem_end = spec.unpadded_page_bytes if pad_from is None else pad_from
        return GPULayerTransferView(
            spec=spec,
            planes=planes,
            gpu_whole_block_2d=whole_g,
            ddr_whole_block_2d=whole_d,
            ddr_pad_view_2d=_ddr_pad_view(ddr_buffer.page_view_2d, sem_end),
            kernel_split_ratio=ratio,
            kernel_block_stride=b_stride,
            ddr_is_host_pinned=ddr_buffer.is_host_pinned,
            ddr_pinned_host_ptrs=ddr_buffer.pinned_host_ptrs,
        )

    if gpu_cache.ndim == 5:
        num_blocks, d2, d3, d4 = (
            gpu_cache.shape[1:5] if gpu_cache.shape[0] == 2 else (0, 0, 0, 0)
        )
        half_b = d4 * elem_size
        if gpu_cache.stride(4) != 1 or half_b * 2 != spec.state_bytes:
            raise ValueError(f"Unsupported 5D KV shape on {spec.layer_name!r}.")
        if (
            token_major
            and gpu_cache.stride(2) >= gpu_cache.stride(3)
            and d3 == spec.num_heads
            and d2 > 0
            and spec.num_states % d2 == 0
        ):
            s_sub, st_h, st_s = (
                int(d2),
                gpu_cache.stride(3) * elem_size,
                gpu_cache.stride(2) * elem_size,
            )
        elif d2 == spec.num_heads and d3 > 0 and spec.num_states % d3 == 0:
            s_sub, st_h, st_s = (
                int(d3),
                gpu_cache.stride(2) * elem_size,
                gpu_cache.stride(3) * elem_size,
            )
        elif d3 == spec.num_heads and d2 > 0 and spec.num_states % d2 == 0:
            s_sub, st_h, st_s = (
                int(d2),
                gpu_cache.stride(3) * elem_size,
                gpu_cache.stride(2) * elem_size,
            )
        else:
            raise ValueError(f"5D KV dims {(d2, d3)} mismatch on {spec.layer_name!r}.")
        r5 = spec.num_states // s_sub
        if num_blocks % r5 != 0:
            raise ValueError(f"5D KV block split mismatch on {spec.layer_name!r}.")
        lb, st_kv, st_sb = (
            num_blocks // r5,
            gpu_cache.stride(0) * elem_size,
            gpu_cache.stride(1) * elem_size,
        )
        return _finish(
            tuple(
                PlanePair4D(
                    torch.as_strided(
                        raw_u8,
                        size=(lb, spec.num_heads, s_sub, half_b),
                        stride=(st_sb * r5, st_h, st_s, 1),
                        storage_offset=base_off + kv_i * st_kv + k_i * st_sb,
                    ),
                    ddr_buffer.view_4d[
                        :,
                        :,
                        k_i * s_sub : (k_i + 1) * s_sub,
                        kv_i * half_b : (kv_i + 1) * half_b,
                    ],
                    state_offset=k_i * s_sub,
                )
                for kv_i in range(2)
                for k_i in range(r5)
            ),
            ratio=r5,
        )

    if gpu_cache.ndim == 2:
        row_b = gpu_cache.shape[1] * elem_size
        if row_b < spec.unpadded_page_bytes or gpu_cache.stride(1) != 1:
            raise ValueError(f"Invalid 2D KV shape on {spec.layer_name!r}.")
        nb, st_b = gpu_cache.shape[0], gpu_cache.stride(0) * elem_size
        gpu_4d = torch.as_strided(
            raw_u8,
            size=(nb, spec.num_heads, spec.num_states, spec.state_bytes),
            stride=(st_b, spec.num_states * spec.state_bytes, spec.state_bytes, 1),
            storage_offset=base_off,
        )
        sem_b = spec.unpadded_page_bytes
        whole_g = (
            torch.as_strided(
                raw_u8, size=(nb, sem_b), stride=(st_b, 1), storage_offset=base_off
            )
            if sem_b > 0
            else None
        )
        return _finish(
            (PlanePair4D(gpu_4d, ddr_buffer.view_4d),),
            whole_g=whole_g,
            whole_d=ddr_buffer.page_view_2d[:, :sem_b] if whole_g is not None else None,
        )

    is_3d = gpu_cache.ndim == 3
    view = gpu_cache.unsqueeze(1) if is_3d else gpu_cache
    if view.ndim != 4 or view.stride(-1) != 1:
        raise ValueError(f"Unsupported KV shape on {spec.layer_name!r}.")

    if (
        not is_3d
        and view.shape[2] == spec.num_heads
        and 0 < view.shape[1] <= spec.num_states
        and spec.num_states % view.shape[1] == 0
        and (
            view.shape[1] != spec.num_heads
            or (token_major and view.stride(1) >= view.stride(2))
        )
    ):
        view = view.transpose(1, 2)

    ratio = 1
    if (
        view.shape[1] == spec.num_heads
        and 0 < view.shape[2] < spec.num_states
        and spec.num_states % view.shape[2] == 0
        and view.shape[0] % (spec.num_states // view.shape[2]) == 0
    ):
        s_sub = int(view.shape[2])
        ratio = spec.num_states // s_sub
        lb = int(view.shape[0]) // ratio
        if view.stride(0) == s_sub * view.stride(2):
            view = torch.as_strided(
                view,
                size=(lb, spec.num_heads, spec.num_states, view.shape[3]),
                stride=(view.stride(0) * ratio, view.stride(1), view.stride(2), 1),
                storage_offset=view.storage_offset(),
            )
        else:
            if int(view.shape[3]) * elem_size < spec.state_bytes:
                raise ValueError(
                    f"4D split KV state bytes small on {spec.layer_name!r}"
                )
            st_sb = view.stride(0) * elem_size
            st_h, st_s = view.stride(1) * elem_size, view.stride(2) * elem_size
            return _finish(
                tuple(
                    PlanePair4D(
                        torch.as_strided(
                            raw_u8,
                            size=(lb, spec.num_heads, s_sub, spec.state_bytes),
                            stride=(st_sb * ratio, st_h, st_s, 1),
                            storage_offset=base_off + k_i * st_sb,
                        ),
                        ddr_buffer.view_4d[:, :, k_i * s_sub : (k_i + 1) * s_sub, :],
                        state_offset=k_i * s_sub,
                    )
                    for k_i in range(ratio)
                ),
                ratio=ratio,
            )

    b_dim, h_dim, s_dim, c_dim = view.shape
    if (
        h_dim != spec.num_heads
        or s_dim != spec.num_states
        or c_dim * elem_size < spec.state_bytes
    ):
        raise ValueError(f"4D KV shape mismatch on {spec.layer_name!r}.")
    st_b = view.stride(0) * elem_size
    st_h, st_s = view.stride(1) * elem_size, view.stride(2) * elem_size
    gpu_4d = torch.as_strided(
        raw_u8,
        size=(b_dim, h_dim, s_dim, spec.state_bytes),
        stride=(st_b, st_h, st_s, 1),
        storage_offset=base_off,
    )
    ddr_raw, ddr_off, _ = _as_uint8_storage(ddr_buffer.page_view_2d)
    span_b = (
        (h_dim - 1) * st_h + (s_dim - 1) * st_s + spec.state_bytes
        if (h_dim > 0 and s_dim > 0)
        else 0
    )
    injective = (
        (h_dim <= 1 or st_h >= spec.state_bytes)
        and (s_dim <= 1 or st_s >= spec.state_bytes)
        and (h_dim <= 1 or s_dim <= 1 or st_h >= s_dim * st_s or st_s >= h_dim * st_h)
    )
    if injective and 0 < span_b <= spec.page_size_bytes and st_b >= span_b:
        ddr_4d = torch.as_strided(
            ddr_raw,
            size=(ddr_buffer.page_view_2d.shape[0], h_dim, s_dim, spec.state_bytes),
            stride=(ddr_buffer.page_view_2d.stride(0), st_h, st_s, 1),
            storage_offset=ddr_off,
        )
        whole_g = torch.as_strided(
            raw_u8, size=(b_dim, span_b), stride=(st_b, 1), storage_offset=base_off
        )
        return _finish(
            (PlanePair4D(gpu_4d, ddr_4d),),
            whole_g=whole_g,
            whole_d=ddr_buffer.page_view_2d[:, :span_b],
            ratio=ratio,
            pad_from=span_b,
        )
    return _finish((PlanePair4D(gpu_4d, ddr_buffer.view_4d),), ratio=ratio)


def _has_cuda_swap_blocks_batch(device: torch.device) -> bool:
    return (
        device.type != "cpu"
        and current_platform.is_cuda_alike()
        and hasattr(torch.ops, "_C_cache_ops")
        and hasattr(torch.ops._C_cache_ops, "swap_blocks_batch")
    )


class LayerBatchMover:
    """Executes async H2D & D2H block/slice transfers across 3 dedicated streams."""

    def __init__(self, device: torch.device) -> None:
        if device.type not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported LayerBatchMover device {device!r}.")
        self.device = device
        self._use_hw_dma = _has_cuda_swap_blocks_batch(device)
        if device.type == "cuda" and torch.cuda.is_available():
            low_pri, high_pri = torch.cuda.current_stream(device).priority_range()
            self.urgent_h2d_stream = StreamHandle(
                "urgent_h2d",
                device,
                torch.cuda.Stream(device=device, priority=high_pri),
            )
            self.bg_h2d_stream = StreamHandle(
                "bg_h2d", device, torch.cuda.Stream(device=device, priority=low_pri)
            )
            self.d2h_stream = StreamHandle(
                "d2h", device, torch.cuda.Stream(device=device, priority=low_pri)
            )
        else:
            self.urgent_h2d_stream = StreamHandle("urgent_h2d", device, None)
            self.bg_h2d_stream = StreamHandle("bg_h2d", device, None)
            self.d2h_stream = StreamHandle("d2h", device, None)
        self.total_h2d_bytes: int = 0
        self.total_d2h_bytes: int = 0
        self._zero_src_buf: torch.Tensor | None = None

    def _ensure_zero_buf(self, num_bytes: int, device: torch.device) -> torch.Tensor:
        buf = self._zero_src_buf
        if buf is None or buf.device != device or int(buf.numel()) < num_bytes:
            buf = torch.zeros(max(1, num_bytes), dtype=torch.uint8, device=device)
            self._zero_src_buf = buf
        return buf

    def current_compute_stream(self) -> StreamHandle:
        cs = (
            torch.cuda.current_stream(self.device)
            if self.device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        return StreamHandle("compute", self.device, cs)

    def _select_stream(self, *, is_h2d: bool, urgent: bool) -> StreamHandle:
        return (
            (self.urgent_h2d_stream if urgent else self.bg_h2d_stream)
            if is_h2d
            else self.d2h_stream
        )

    def _record_bytes(self, copied: int, *, is_h2d: bool) -> None:
        if is_h2d:
            self.total_h2d_bytes += copied
        else:
            self.total_d2h_bytes += copied

    def _dispatch_hw_dma(
        self,
        s_ptrs: np.ndarray,
        d_ptrs: np.ndarray,
        sizes: np.ndarray,
        stream: StreamHandle,
        *,
        is_h2d: bool,
        recorded_bytes: int | None = None,
    ) -> None:
        if len(sizes) == 0:
            return
        from vllm import _custom_ops as ops

        with stream.activate():
            ops.swap_blocks_batch(
                torch.from_numpy(s_ptrs.view(np.int64)),
                torch.from_numpy(d_ptrs.view(np.int64)),
                torch.from_numpy(sizes.view(np.int64)),
                is_src_access_order_any=False,
            )
        self._record_bytes(
            int(sizes.sum()) if recorded_bytes is None else recorded_bytes,
            is_h2d=is_h2d,
        )

    @staticmethod
    def _nb(view: GPULayerTransferView, host_t: torch.Tensor) -> bool:
        return host_t.device.type == "cpu" and (
            view.ddr_is_host_pinned or host_t.is_pinned()
        )

    def launch_blocks_transfer(
        self,
        view: GPULayerTransferView,
        src_blocks: Sequence[int],
        dst_blocks: Sequence[int],
        *,
        is_h2d: bool,
        urgent: bool = False,
        wait_events: Sequence[EventHandle] = (),
        zero_unwritten_ddr_suffix: bool = False,
    ) -> EventHandle | None:
        assert len(src_blocks) == len(dst_blocks)
        if not src_blocks:
            return None
        if view.gpu_whole_block_2d is None or view.ddr_whole_block_2d is None:
            return self.launch_state_range_transfer(
                view,
                [
                    (int(s), int(d), 0, view.spec.num_states)
                    for s, d in zip(src_blocks, dst_blocks)
                ],
                is_h2d=is_h2d,
                urgent=urgent,
                wait_events=wait_events,
                zero_unwritten_ddr_suffix=zero_unwritten_ddr_suffix,
                _label_prefix="h2d" if is_h2d else "d2h",
            )

        stream = self._select_stream(is_h2d=is_h2d, urgent=urgent)
        stream.wait_events(wait_events)
        s_2d = view.ddr_whole_block_2d if is_h2d else view.gpu_whole_block_2d
        d_2d = view.gpu_whole_block_2d if is_h2d else view.ddr_whole_block_2d
        pad_2d = (
            view.ddr_pad_view_2d
            if (
                not is_h2d
                and zero_unwritten_ddr_suffix
                and view.ddr_pad_view_2d is not None
                and int(view.ddr_pad_view_2d.shape[1]) > 0
            )
            else None
        )
        sem_total = len(src_blocks) * int(s_2d.shape[1])
        if not self._use_hw_dma:
            nb = self._nb(view, s_2d if is_h2d else d_2d)
            with stream.activate():
                for s_b, d_b in zip(src_blocks, dst_blocks):
                    d_2d[int(d_b)].copy_(s_2d[int(s_b)], non_blocking=nb)
                if pad_2d is not None:
                    p_b = int(pad_2d.shape[1])
                    z_pad = self._ensure_zero_buf(p_b, s_2d.device)[:p_b]
                    nb_p = self._nb(view, pad_2d)
                    for d_b in dst_blocks:
                        pad_2d[int(d_b)].copy_(z_pad, non_blocking=nb_p)
            self._record_bytes(sem_total, is_h2d=is_h2d)
        else:
            s_ids = np.asarray(src_blocks, dtype=np.uint64)
            d_ids = np.asarray(dst_blocks, dtype=np.uint64)
            s_ptrs = np.uint64(s_2d.data_ptr()) + s_ids * np.uint64(s_2d.stride(0))
            d_ptrs = np.uint64(d_2d.data_ptr()) + d_ids * np.uint64(d_2d.stride(0))
            sizes = np.full(len(s_ids), s_2d.shape[1], dtype=np.uint64)
            if pad_2d is not None:
                p_b = int(pad_2d.shape[1])
                with stream.activate():
                    z_buf = self._ensure_zero_buf(p_b, self.device)
                s_ptrs = np.concatenate(
                    [s_ptrs, np.full(len(d_ids), int(z_buf.data_ptr()), np.uint64)]
                )
                d_ptrs = np.concatenate(
                    [
                        d_ptrs,
                        np.uint64(pad_2d.data_ptr())
                        + d_ids * np.uint64(pad_2d.stride(0)),
                    ]
                )
                sizes = np.concatenate([sizes, np.full(len(d_ids), p_b, np.uint64)])
            self._dispatch_hw_dma(
                s_ptrs,
                d_ptrs,
                sizes,
                stream,
                is_h2d=is_h2d,
                recorded_bytes=sem_total,
            )
        return stream.record_event(
            f"{'h2d' if is_h2d else 'd2h'}:{view.spec.layer_name}"
        )

    def launch_state_range_transfer(
        self,
        view: GPULayerTransferView,
        ranges: Sequence[tuple[int, int, int, int]],
        *,
        is_h2d: bool,
        urgent: bool = True,
        wait_events: Sequence[EventHandle] = (),
        zero_unwritten_ddr_suffix: bool = False,
        _label_prefix: str | None = None,
    ) -> EventHandle | None:
        if not ranges:
            return None
        stream = self._select_stream(is_h2d=is_h2d, urgent=urgent)
        stream.wait_events(wait_events)
        tag = _label_prefix or ("partial_h2d" if is_h2d else "partial_d2h")
        zero_sfx = not is_h2d and zero_unwritten_ddr_suffix
        pad_2d = (
            view.ddr_pad_view_2d
            if (
                zero_sfx
                and view.ddr_pad_view_2d is not None
                and int(view.ddr_pad_view_2d.shape[1]) > 0
            )
            else None
        )

        if not self._use_hw_dma:
            copied = 0
            did_zero = False
            with stream.activate():
                for src_b, dst_b, st0, st1 in ranges:
                    st0_c, st1_c = max(0, st0), min(view.spec.num_states, st1)
                    if st1_c <= st0_c:
                        continue
                    for pp in view.planes:
                        s_4d = pp.ddr_view_4d if is_h2d else pp.gpu_view_4d
                        d_4d = pp.gpu_view_4d if is_h2d else pp.ddr_view_4d
                        sub_s = int(s_4d.shape[2])
                        loc0 = max(0, st0_c - pp.state_offset)
                        loc1 = min(sub_s, st1_c - pp.state_offset)
                        nb = self._nb(view, s_4d if is_h2d else d_4d)
                        if loc1 > loc0:
                            d_4d[dst_b, :, loc0:loc1].copy_(
                                s_4d[src_b, :, loc0:loc1], non_blocking=nb
                            )
                            copied += (
                                int(s_4d.shape[1]) * (loc1 - loc0) * int(s_4d.shape[3])
                            )
                        if (
                            zero_sfx
                            and (sfx0 := max(0, st1_c - pp.state_offset)) < sub_s
                        ):
                            sfx_c = sub_s - sfx0
                            sfx_b = int(d_4d.shape[1]) * sfx_c * int(d_4d.shape[3])
                            z_v = self._ensure_zero_buf(sfx_b, s_4d.device)[
                                :sfx_b
                            ].view(int(d_4d.shape[1]), sfx_c, int(d_4d.shape[3]))
                            d_4d[dst_b, :, sfx0:sub_s].copy_(z_v, non_blocking=nb)
                            did_zero = True
                    if pad_2d is not None:
                        p_b = int(pad_2d.shape[1])
                        z_p = self._ensure_zero_buf(
                            p_b, view.planes[0].gpu_view_4d.device
                        )[:p_b]
                        pad_2d[dst_b].copy_(z_p, non_blocking=self._nb(view, pad_2d))
                        did_zero = True
            if copied == 0 and not did_zero:
                return None
            self._record_bytes(copied, is_h2d=is_h2d)
            return stream.record_event(f"{tag}:{view.spec.layer_name}")

        s_list, d_list, sz_list = [], [], []
        zero_d: list[int] = []
        zero_sz: list[int] = []
        for src_b, dst_b, st0, st1 in ranges:
            st0_c, st1_c = max(0, st0), min(view.spec.num_states, st1)
            if st1_c <= st0_c:
                continue
            for pp in view.planes:
                s_4d = pp.ddr_view_4d if is_h2d else pp.gpu_view_4d
                d_4d = pp.gpu_view_4d if is_h2d else pp.ddr_view_4d
                sub_s = int(s_4d.shape[2])
                loc0 = max(0, st0_c - pp.state_offset)
                loc1 = min(sub_s, st1_c - pp.state_offset)
                p_b = int(s_4d.shape[3])
                s_base = s_4d.data_ptr() + src_b * s_4d.stride(0)
                d_base = d_4d.data_ptr() + dst_b * d_4d.stride(0)
                if loc1 > loc0:
                    if s_4d.stride(2) == p_b and d_4d.stride(2) == p_b:
                        span = (loc1 - loc0) * p_b
                        for h_i in range(s_4d.shape[1]):
                            s_list.append(s_base + h_i * s_4d.stride(1) + loc0 * p_b)
                            d_list.append(d_base + h_i * d_4d.stride(1) + loc0 * p_b)
                            sz_list.append(span)
                    else:
                        for h_i in range(s_4d.shape[1]):
                            for st_i in range(loc0, loc1):
                                s_list.append(
                                    s_base
                                    + h_i * s_4d.stride(1)
                                    + st_i * s_4d.stride(2)
                                )
                                d_list.append(
                                    d_base
                                    + h_i * d_4d.stride(1)
                                    + st_i * d_4d.stride(2)
                                )
                                sz_list.append(p_b)
                if zero_sfx and (sfx0 := max(0, st1_c - pp.state_offset)) < sub_s:
                    sfx_c = sub_s - sfx0
                    if d_4d.stride(2) == p_b:
                        for h_i in range(d_4d.shape[1]):
                            zero_d.append(d_base + h_i * d_4d.stride(1) + sfx0 * p_b)
                            zero_sz.append(sfx_c * p_b)
                    else:
                        for h_i in range(d_4d.shape[1]):
                            for st_i in range(sfx0, sub_s):
                                zero_d.append(
                                    d_base
                                    + h_i * d_4d.stride(1)
                                    + st_i * d_4d.stride(2)
                                )
                                zero_sz.append(p_b)
            if pad_2d is not None:
                zero_d.append(pad_2d.data_ptr() + dst_b * pad_2d.stride(0))
                zero_sz.append(int(pad_2d.shape[1]))
        sem_bytes = int(sum(sz_list))
        if zero_sz:
            with stream.activate():
                z_buf = self._ensure_zero_buf(max(zero_sz), self.device)
            s_list.extend([int(z_buf.data_ptr())] * len(zero_d))
            d_list.extend(zero_d)
            sz_list.extend(zero_sz)
        if not sz_list:
            return None
        self._dispatch_hw_dma(
            np.asarray(s_list, dtype=np.uint64),
            np.asarray(d_list, dtype=np.uint64),
            np.asarray(sz_list, dtype=np.uint64),
            stream,
            is_h2d=is_h2d,
            recorded_bytes=sem_bytes,
        )
        return stream.record_event(f"{tag}:{view.spec.layer_name}")
