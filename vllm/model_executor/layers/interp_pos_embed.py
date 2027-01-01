# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parameter-free layer for cached 2-D positional embedding interpolation."""

import math
from collections.abc import Callable
from typing import Self

import torch
import torch.nn.functional as F

from vllm.kernels.triton.bicubic_pos_embed import interpolate_bicubic_aa_2d
from vllm.model_executor.custom_op import PluggableLayer
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import round_up

_MAX_POS_EMBED_CACHE_BYTES = 16 * 1024 * 1024  # 16 MiB per module instance
_POS_EMBED_CACHE_ALIGN_BYTES = 256


def _weight_id(weight: torch.Tensor) -> tuple[int, int, torch.dtype]:
    """Cache key of a weight. Inference tensors have no version counter; an
    in-place update of one is only seen after `refresh`, which every load and
    reload path calls."""
    version = -1 if weight.is_inference() else weight._version
    return (weight.data_ptr(), version, weight.dtype)


@PluggableLayer.register("interpolated_pos_embed")
class InterpolatedPosEmbed(PluggableLayer):
    """Parameter-free layer for cached 2-D positional embedding interpolation."""

    _buffer: torch.Tensor

    def __init__(
        self,
        mode: str = "bicubic",
        antialias: bool = True,
        align_corners: bool | None = False,
        num_prefix_tokens: int = 0,
        max_bytes: int = _MAX_POS_EMBED_CACHE_BYTES,
        preserve_input_dtype: bool = False,
    ) -> None:
        """Initialize cached 2-D positional embedding interpolation.

        When ``preserve_input_dtype`` is ``False`` (default), native
        interpolation casts to contiguous FP32 and copies uncached fallback
        outputs into a contiguous buffer, matching existing callers. When
        ``True``, native interpolation preserves the input dtype and memory
        layout and returns uncached non-Triton fallback outputs directly under
        ``torch.no_grad()``, avoiding redundant layout/dtype conversions and
        copies for models using native bilinear interpolation.
        """
        super().__init__()
        self.mode = mode
        self.antialias = antialias
        self.align_corners = align_corners
        self.num_prefix_tokens = num_prefix_tokens
        self.preserve_input_dtype = preserve_input_dtype
        self._use_triton_bicubic = (
            HAS_TRITON and mode == "bicubic" and antialias and not align_corners
        )
        self._offset = 0
        self.register_buffer(
            "_buffer", torch.empty(max_bytes, dtype=torch.uint8), persistent=False
        )
        self._weight_id: tuple[int, int, torch.dtype] | None = None
        self._entries: dict[tuple[int, int], torch.Tensor] = {}

    def _apply(  # unref: ignore[unused-method]
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        old_ptr = self._buffer.data_ptr()
        res = super()._apply(fn, recurse=recurse)
        if self._buffer.data_ptr() != old_ptr:
            self._entries.clear()
            self._offset = 0
            self._weight_id = None
        return res

    def _interpolate_native(
        self, weight: torch.Tensor, tgt_h: int, tgt_w: int, src_h: int, src_w: int
    ) -> torch.Tensor:
        dim = weight.size(-1)
        grid = (
            weight
            if weight.ndim == 4
            else weight.squeeze(0)[self.num_prefix_tokens :].view(1, src_h, src_w, dim)
        )
        x = grid.permute(0, 3, 1, 2)
        if not self.preserve_input_dtype:
            x = x.contiguous().to(torch.float32)
        new_pos = F.interpolate(
            x,
            size=(tgt_h, tgt_w),
            mode=self.mode,
            align_corners=self.align_corners,
            antialias=self.antialias,
        )
        if not self.preserve_input_dtype:
            new_pos = new_pos.to(weight.dtype)
        new_pos = new_pos.permute(0, 2, 3, 1)
        if weight.ndim == 4:
            return new_pos
        new_pos = new_pos.reshape(tgt_h * tgt_w, dim)
        if self.num_prefix_tokens > 0:
            prefix = weight.squeeze(0)[: self.num_prefix_tokens]
            new_pos = torch.cat([prefix, new_pos], dim=0)
        return new_pos.unsqueeze(0)

    @torch.no_grad()
    def _compute(
        self,
        out: torch.Tensor,
        weight: torch.Tensor,
        tgt: tuple[int, int],
        src: tuple[int, int],
    ) -> None:
        if self._use_triton_bicubic and weight.is_cuda:
            is_4d = weight.ndim == 4
            src_2d = (
                weight.reshape(src[0] * src[1], weight.shape[3])
                if is_4d
                else weight.squeeze(0)
            )
            prefix = 0 if is_4d else self.num_prefix_tokens
            interpolate_bicubic_aa_2d(out, src_2d, *src, *tgt, prefix)
            return
        out.data.copy_(self._interpolate_native(weight, *tgt, *src))

    def forward(
        self,
        weight: torch.Tensor,
        tgt_size: int | tuple[int, int],
        *,
        use_cache: bool = True,
    ) -> torch.Tensor:
        tgt = (tgt_size, tgt_size) if isinstance(tgt_size, int) else tgt_size
        src = (
            (weight.shape[1], weight.shape[2])
            if weight.ndim == 4
            else (s := int(math.sqrt(weight.size(-2) - self.num_prefix_tokens)), s)
        )
        if src == tgt:
            return weight.unsqueeze(0) if weight.ndim == 2 else weight

        out_shape = (
            (weight.shape[0], *tgt, weight.shape[3])
            if weight.ndim == 4
            else (1, tgt[0] * tgt[1] + self.num_prefix_tokens, weight.size(-1))
        )
        if use_cache and self._buffer.device == weight.device:
            weight_id = _weight_id(weight)
            if (
                self._weight_id == weight_id
                and (cached := self._entries.get(tgt)) is not None
            ):
                return cached
            if not current_platform.is_current_stream_capturing():
                if self._entries and self._weight_id != weight_id:
                    self.refresh(weight)
                    if (cached := self._entries.get(tgt)) is not None:
                        return cached
                offset = round_up(self._offset, _POS_EMBED_CACHE_ALIGN_BYTES)
                nbytes = math.prod(out_shape) * weight.dtype.itemsize
                if offset + nbytes <= self._buffer.numel():
                    slot = (
                        self._buffer[offset : offset + nbytes]
                        .view(weight.dtype)
                        .view(out_shape)
                    )
                    self._compute(slot, weight, tgt, src)
                    self._offset = offset + nbytes
                    self._entries[tgt] = slot
                    self._weight_id = weight_id
                    return slot

        if self.preserve_input_dtype and not (
            self._use_triton_bicubic and weight.is_cuda
        ):
            with torch.no_grad():
                return self._interpolate_native(weight, *tgt, *src)
        out = weight.new_empty(out_shape)
        self._compute(out, weight, tgt, src)
        return out

    def refresh(self, weight: torch.Tensor) -> None:
        """Refresh cached entries in place after weights are loaded or updated."""
        if not self._entries or weight.device.type == "meta":
            return
        if self._buffer.device != weight.device:
            self._entries.clear()
            self._offset = 0
            self._weight_id = None
            return
        src = (
            (weight.shape[1], weight.shape[2])
            if weight.ndim == 4
            else (s := int(math.sqrt(weight.size(-2) - self.num_prefix_tokens)), s)
        )
        for tgt, cached in list(self._entries.items()):
            out_shape = (
                (weight.shape[0], *tgt, weight.shape[3])
                if weight.ndim == 4
                else (1, tgt[0] * tgt[1] + self.num_prefix_tokens, weight.size(-1))
            )
            if cached.dtype != weight.dtype or cached.shape != out_shape:
                del self._entries[tgt]
                continue
            self._compute(cached, weight, tgt, src)
        if self._entries:
            self._weight_id = _weight_id(weight)
        else:
            self._offset = 0
            self._weight_id = None
