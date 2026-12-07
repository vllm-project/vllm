# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parameter-free layer for cached 2-D positional embedding interpolation."""

import math
from collections.abc import Callable
from typing import Literal, Self

import torch
import torch.nn.functional as F

from vllm.kernels.triton.bicubic_pos_embed import interpolate_bicubic_aa_2d
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

_MAX_POS_EMBED_CACHE_BYTES = 16 * 1024 * 1024  # 16 MiB per module instance
_POS_EMBED_CACHE_ALIGN_BYTES = 256
_AA_MODES = ("bicubic", "bilinear")
_VALID_MODES = ("bicubic", "bilinear", "nearest", "area")


@PluggableLayer.register("interpolated_pos_embed")
class InterpolatedPosEmbed(PluggableLayer):
    """Parameter-free layer for cached 2-D positional embedding interpolation.

    Allocates a fixed non-persistent byte buffer at module initialization so
    its memory footprint is accounted for during model loading and profiling
    with zero growth during inference. Safe across weight loading/reloads
    (`process_weights_after_loading`), encoder graph capture (refreshes slots
    in place and never evicts live slots), and `torch.compile` (bypasses cache).
    """

    _buffer: torch.Tensor

    def __init__(
        self,
        mode: Literal["bicubic", "bilinear", "nearest", "area"] = "bicubic",
        antialias: bool | None = None,
        align_corners: bool | None = None,
        num_prefix_tokens: int = 0,
        max_bytes: int = _MAX_POS_EMBED_CACHE_BYTES,
    ) -> None:
        super().__init__()
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected {_VALID_MODES}")
        if antialias is None:
            antialias = mode == "bicubic"
        if align_corners is None and mode in _AA_MODES:
            align_corners = False
        if mode not in _AA_MODES:
            if antialias:
                raise ValueError(f"antialias=True is not supported for mode={mode!r}")
            if align_corners is not None:
                raise ValueError(f"align_corners is not supported for mode={mode!r}")

        self.mode = mode
        self.antialias = antialias
        self.align_corners = align_corners
        self.num_prefix_tokens = num_prefix_tokens
        self._use_triton_bicubic = (
            HAS_TRITON and mode == "bicubic" and antialias and not align_corners
        )
        self._offset = 0
        self.register_buffer(
            "_buffer",
            torch.empty(max_bytes, dtype=torch.uint8),
            persistent=False,
        )
        # (weight_data_ptr, weight_version, weight_dtype) of cached slots
        self._weight_id: tuple[int, int, torch.dtype] | None = None
        # (tgt_h, tgt_w) -> slice view into self._buffer
        self._entries: dict[tuple[int, int], torch.Tensor] = {}

    def _reset_cache(self) -> None:
        self._entries.clear()
        self._offset = 0
        self._weight_id = None

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        old_ptr = self._buffer.data_ptr()
        res = super()._apply(fn, recurse=recurse)
        if self._buffer.data_ptr() != old_ptr:
            self._reset_cache()
        return res

    def _out_shape(
        self, weight: torch.Tensor, tgt_h: int, tgt_w: int
    ) -> tuple[int, ...]:
        if weight.ndim == 4:
            return (weight.shape[0], tgt_h, tgt_w, weight.shape[3])
        return (1, tgt_h * tgt_w + self.num_prefix_tokens, weight.size(-1))

    def _reserve_slot(
        self, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor | None:
        aligned_offset = round_up(self._offset, _POS_EMBED_CACHE_ALIGN_BYTES)
        nbytes = math.prod(shape) * dtype.itemsize
        if aligned_offset + nbytes > self._buffer.numel():
            return None
        slot = (
            self._buffer[aligned_offset : aligned_offset + nbytes]
            .view(dtype)
            .view(shape)
        )
        self._offset = aligned_offset + nbytes
        return slot

    def _resolve_src_size(
        self,
        weight: torch.Tensor,
        src_size: tuple[int, int] | None,
    ) -> tuple[int, int]:
        if weight.ndim == 4:
            return weight.shape[1], weight.shape[2]
        if src_size is not None:
            return src_size
        side = int(math.sqrt(weight.squeeze(0).shape[0] - self.num_prefix_tokens))
        return side, side

    def _interpolate_native(
        self,
        weight: torch.Tensor,
        tgt_h: int,
        tgt_w: int,
        src_h: int,
        src_w: int,
    ) -> torch.Tensor:
        if weight.ndim == 4:
            grid = weight
            prefix = None
        else:
            weight_2d = weight.squeeze(0)
            prefix = (
                weight_2d[: self.num_prefix_tokens]
                if self.num_prefix_tokens > 0
                else None
            )
            grid = weight_2d[self.num_prefix_tokens :].view(
                1, src_h, src_w, weight_2d.size(-1)
            )

        new_pos = (
            F.interpolate(
                grid.permute(0, 3, 1, 2).contiguous().to(torch.float32),
                size=(tgt_h, tgt_w),
                mode=self.mode,
                align_corners=self.align_corners,
                antialias=self.antialias,
            )
            .to(weight.dtype)
            .permute(0, 2, 3, 1)
        )
        if weight.ndim == 4:
            return new_pos

        dim = weight.size(-1)
        new_pos = new_pos.reshape(tgt_h * tgt_w, dim)
        if prefix is not None:
            new_pos = torch.cat([prefix, new_pos], dim=0)
        return new_pos.view(1, tgt_h * tgt_w + self.num_prefix_tokens, dim)

    @torch.no_grad()
    def _compute(
        self,
        out: torch.Tensor,
        weight: torch.Tensor,
        tgt_h: int,
        tgt_w: int,
        src_h: int,
        src_w: int,
    ) -> None:
        if (
            self._use_triton_bicubic
            and weight.is_cuda
            and tgt_h == tgt_w
            and src_h == src_w
        ):
            if weight.ndim == 4 and weight.shape[0] == 1:
                src_2d = weight.reshape(src_h * src_h, weight.shape[3])
                interpolate_bicubic_aa_2d(out, src_2d, src_h, tgt_h, False)
                return
            if weight.ndim != 4 and self.num_prefix_tokens == 1:
                weight_2d = weight.squeeze(0)
                if weight_2d.ndim == 2 and weight_2d.shape[0] == src_h * src_h + 1:
                    interpolate_bicubic_aa_2d(out, weight_2d, src_h, tgt_h, True)
                    return
        res = self._interpolate_native(weight, tgt_h, tgt_w, src_h, src_w)
        out.data.copy_(res)

    def _compute_new(
        self,
        weight: torch.Tensor,
        tgt_h: int,
        tgt_w: int,
        src_h: int,
        src_w: int,
    ) -> torch.Tensor:
        out = weight.new_empty(self._out_shape(weight, tgt_h, tgt_w))
        self._compute(out, weight, tgt_h, tgt_w, src_h, src_w)
        return out

    def forward(
        self,
        weight: torch.Tensor,
        tgt_size: int | tuple[int, int],
        src_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        tgt_h, tgt_w = (tgt_size, tgt_size) if isinstance(tgt_size, int) else tgt_size
        src_h, src_w = self._resolve_src_size(weight, src_size)
        if (src_h, src_w) == (tgt_h, tgt_w):
            return weight.unsqueeze(0) if weight.ndim == 2 else weight

        if (
            torch.compiler.is_compiling()
            or weight.is_inference()
            or self._buffer.device != weight.device
        ):
            return self._compute_new(weight, tgt_h, tgt_w, src_h, src_w)

        key = (tgt_h, tgt_w)
        weight_id = (weight.data_ptr(), weight._version, weight.dtype)
        if (
            self._weight_id == weight_id
            and (cached := self._entries.get(key)) is not None
        ):
            return cached

        if current_platform.is_current_stream_capturing():
            return self._compute_new(weight, tgt_h, tgt_w, src_h, src_w)

        if self._entries and self._weight_id != weight_id:
            self.refresh(weight, src_size)
            if (cached := self._entries.get(key)) is not None:
                return cached

        out_shape = self._out_shape(weight, tgt_h, tgt_w)
        slot = self._reserve_slot(out_shape, weight.dtype)
        if slot is not None:
            self._compute(slot, weight, tgt_h, tgt_w, src_h, src_w)
            self._entries[key] = slot
            self._weight_id = weight_id
            return slot

        out = weight.new_empty(out_shape)
        self._compute(out, weight, tgt_h, tgt_w, src_h, src_w)
        if out.nbytes > self._buffer.numel():
            logger.warning_once(
                "Interpolated positional embedding for size %s (%d bytes) "
                "exceeds cache buffer size (%d bytes); skipping cache.",
                key,
                out.nbytes,
                self._buffer.numel(),
            )
        return out

    def refresh(
        self,
        weight: torch.Tensor,
        src_size: tuple[int, int] | None = None,
    ) -> None:
        """Refresh cached entries in place after weights are loaded or updated."""
        if not self._entries or weight.device.type == "meta":
            return
        if self._buffer.device != weight.device or weight.is_inference():
            self._reset_cache()
            return
        src_h, src_w = self._resolve_src_size(weight, src_size)
        for key, cached in list(self._entries.items()):
            tgt_h, tgt_w = key
            if cached.dtype != weight.dtype or cached.shape != self._out_shape(
                weight, tgt_h, tgt_w
            ):
                del self._entries[key]
                continue
            self._compute(cached, weight, tgt_h, tgt_w, src_h, src_w)
        if self._entries:
            self._weight_id = (weight.data_ptr(), weight._version, weight.dtype)
        else:
            self._reset_cache()
