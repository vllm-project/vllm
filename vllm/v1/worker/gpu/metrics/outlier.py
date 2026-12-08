# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-device zero-D2H NaN / Inf / outlier detection for MRV2.

Inspired by DeepInfer's asynchronous on-device outlier guard, adapted for vLLM
without poisoning the CUDA context via `device_assert(False)`:
  * A 4-byte lock lives in GPU HBM so `tl.atomic_cas` uses native device
    atomics on every GPU topology (no PCIe atomics required).
  * The single winning program writes a 32-byte diagnostic record
    `[detected, tensor_id, flat_offset, fp32_bits]` directly into a UVA-mapped
    pinned host buffer (plain posted write, zero D2H copy stream traffic,
    zero host sync, and CUDA-graph capturable).
  * After the step's existing event synchronization, the host reads the
    32-byte record directly from RAM and raises a normal Python `RuntimeError`
    identifying the first offending value and flattened / `(logit_row, token_id)`
    offset.

Intended primarily for pre-deployment bring-up, quantization validation
(FP8 / MXFP4 / NVFP4), and canary runs where silent numerical corruption must
fail fast without disturbing CUDA graphs or async scheduling.
"""

import math
import struct

import numpy as np
import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.triton_utils import tldevice as libdevice
from vllm.utils.platform_utils import is_pin_memory_available, is_uva_available
from vllm.v1.worker.gpu.buffer_utils import UvaBuffer

_BLOCK_SIZE = 8192
_RECORD_LEN = 4


@triton.jit(
    do_not_specialize=[
        "num_cols",
        "row_stride",
        "tensor_id",
        "max_abs",
    ]
)
def _detect_outlier_2d_kernel(
    data_ptr,
    lock_ptr,  # [1] int32 in GPU HBM
    record_ptr,  # [4] int64 in UVA (or GPU fallback)
    num_cols,
    row_stride,
    tensor_id,
    max_abs,
    BLOCK_SIZE: tl.constexpr,
):
    # Fast-path exit if an earlier block/step already tripped the sticky flag.
    if tl.load(lock_ptr) != 0:
        return

    col_block = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    cols_i64 = tl.cast(num_cols, tl.int64)
    cols = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < cols_i64

    row_ptr = data_ptr + row * tl.cast(row_stride, tl.int64)
    vals = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    max_abs_f32 = tl.cast(max_abs, tl.float32)
    is_bad = mask & (
        libdevice.isnan(vals) | (vals <= -max_abs_f32) | (vals >= max_abs_f32)
    )
    if tl.sum(is_bad.to(tl.int32), axis=0) > 0:
        bad_cols = tl.where(is_bad, cols, cols_i64)
        first_col = tl.min(bad_cols, axis=0)
        first_val = tl.load(row_ptr + first_col).to(tl.float32)
        if tl.atomic_cas(lock_ptr, 0, 1) == 0:
            first_off = row * cols_i64 + first_col
            bits = first_val.to(tl.int32, bitcast=True).to(tl.int64)
            tl.store(record_ptr + 1, tl.cast(tensor_id, tl.int64))
            tl.store(record_ptr + 2, first_off)
            tl.store(record_ptr + 3, bits)
            tl.store(record_ptr + 0, tl.cast(1, tl.int64))


def _decode_fp32_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<i", int(np.int32(bits))))[0]


def _encode_fp32_bits(val: float) -> int:
    return int(struct.unpack("<i", struct.pack("<f", val))[0])


class OutlierDetector:
    """Sticky zero-D2H detector for NaN, Inf, and `|x| >= max_abs`."""

    def __init__(
        self,
        device: torch.device | str,
        max_abs: float = 1e11,
    ) -> None:
        if math.isnan(max_abs) or max_abs <= 0.0:
            raise ValueError(f"max_abs must be a positive number or inf, got {max_abs}")
        self.max_abs = float(max_abs)
        # Allocate first so shorthand devices (e.g. torch.device("cuda"))
        # resolve to their concrete device index (e.g. cuda:0).
        self._lock_gpu = torch.zeros(1, dtype=torch.int32, device=device)
        self.device = self._lock_gpu.device
        self._use_uva = (
            self.device.type != "cpu"
            and is_uva_available()
            and current_platform.is_cuda_alike()
        )
        self._record_uva: UvaBuffer | None = None
        self._record_gpu: torch.Tensor | None = None
        if self._use_uva:
            self._record_uva = UvaBuffer(_RECORD_LEN, dtype=torch.int64)
            self._record_device = self._record_uva.uva()
        else:
            self._record_gpu = torch.zeros(
                _RECORD_LEN, dtype=torch.int64, device=self.device
            )
            self._record_device = self._record_gpu

    @property
    def uses_uva(self) -> bool:
        return self._use_uva

    def can_use_triton(self, data: torch.Tensor) -> bool:
        return (
            HAS_TRITON
            and data.device.type != "cpu"
            and current_platform.is_cuda_alike()
            and data.device == self.device
        )

    def reset(self) -> None:
        """Clear any previously recorded outlier (caller must sync device first)."""
        self._lock_gpu.zero_()
        if self._record_uva is not None:
            self._record_uva.np.fill(0)
        elif self._record_gpu is not None:
            self._record_gpu.zero_()

    def check(self, data: torch.Tensor, tensor_id: int = 0) -> None:
        """Queue an asynchronous outlier scan on `data` (CUDA-graph safe)."""
        if data.numel() == 0:
            return
        if self.can_use_triton(data):
            if data.ndim == 2 and data.stride(-1) == 1 and data.shape[0] <= 65535:
                num_rows, num_cols = data.shape
                row_stride = data.stride(0)
                buf = data
            else:
                buf = data.contiguous().view(-1)
                num_rows = 1
                num_cols = buf.numel()
                row_stride = num_cols
            grid = (triton.cdiv(num_cols, _BLOCK_SIZE), num_rows)
            _detect_outlier_2d_kernel[grid](
                buf,
                self._lock_gpu,
                self._record_device,
                num_cols,
                row_stride,
                tensor_id,
                self.max_abs,
                BLOCK_SIZE=_BLOCK_SIZE,
                num_warps=8,
            )
            return

        # CPU / non-Triton fallback.
        if int(self._lock_gpu.item()) != 0:
            return
        flat = data.detach().contiguous().view(-1).to(torch.float32)
        bad = torch.isnan(flat) | (flat <= -self.max_abs) | (flat >= self.max_abs)
        bad_indices = torch.nonzero(bad, as_tuple=False)
        if bad_indices.numel() == 0:
            return
        first_off = int(bad_indices[0].item())
        first_val = float(flat[first_off].item())
        self._lock_gpu.fill_(1)
        payload = [1, int(tensor_id), first_off, _encode_fp32_bits(first_val)]
        if self._record_uva is not None:
            self._record_uva.np[:] = payload
        elif self._record_gpu is not None:
            self._record_gpu.copy_(
                torch.tensor(payload, dtype=torch.int64, device=self.device)
            )

    def snapshot_for_host(self) -> np.ndarray | None:
        """Queue a non-blocking pinned D2H copy on non-UVA devices, or None on UVA."""
        if self._record_uva is not None:
            return None
        assert self._record_gpu is not None
        if self._record_gpu.device.type == "cpu":
            return self._record_gpu.numpy()
        cpu_buf = torch.empty(
            self._record_gpu.shape,
            dtype=self._record_gpu.dtype,
            device="cpu",
            pin_memory=is_pin_memory_available(),
        )
        cpu_buf.copy_(self._record_gpu, non_blocking=True)
        return cpu_buf.numpy()

    def raise_if_detected(
        self,
        host_snapshot: np.ndarray | None = None,
        *,
        vocab_size: int | None = None,
    ) -> None:
        """Check the host-visible record after event sync and raise on outlier."""
        if self._record_uva is not None:
            record = self._record_uva.np
        elif host_snapshot is not None:
            record = host_snapshot
        else:
            assert self._record_gpu is not None
            record = self._record_gpu.cpu().numpy()

        if int(record[0]) == 0:
            return

        tensor_id = int(record[1])
        offset = int(record[2])
        value = _decode_fp32_bits(int(record[3]))
        loc = f"offset={offset}"
        if vocab_size is not None and vocab_size > 0:
            row, col = divmod(offset, vocab_size)
            loc = f"logit_row={row}, token_id={col} (offset={offset})"
        raise RuntimeError(
            f"Numerical outlier detected (id={tensor_id}, {loc}, "
            f"value={value:.9g}, max_abs={self.max_abs:.3g})."
        )


def maybe_create_outlier_detector(
    device: torch.device | str,
) -> OutlierDetector | None:
    max_abs = envs.VLLM_DETECT_LOGIT_OUTLIER_MAX_ABS
    if math.isnan(max_abs) or max_abs < 0.0:
        raise ValueError(
            "VLLM_DETECT_LOGIT_OUTLIER_MAX_ABS must be 0 (disabled), a "
            f"positive number, or inf, got {max_abs}"
        )
    if max_abs == 0.0:
        return None
    return OutlierDetector(device=device, max_abs=max_abs)
