# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parameter-free layer for cached 2-D positional embedding interpolation."""

import math

import torch
import torch.nn.functional as F

from vllm.kernels.triton.bicubic_pos_embed import triton_interpolate_abs_pos
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

_MAX_POS_EMBED_CACHE_BYTES = 16 * 1024 * 1024  # 16 MiB per module instance
_POS_EMBED_CACHE_ALIGN_BYTES = 256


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
        mode: str = "bicubic",
        antialias: bool = True,
        align_corners: bool | None = False,
        num_prefix_tokens: int = 0,
        max_bytes: int = _MAX_POS_EMBED_CACHE_BYTES,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.antialias = antialias
        self.align_corners = align_corners
        self.num_prefix_tokens = num_prefix_tokens
        self._offset = 0
        self._buffer_ptr = 0
        self.register_buffer(
            "_buffer",
            torch.empty(max_bytes, dtype=torch.uint8),
            persistent=False,
        )
        # (weight_data_ptr, weight_version, weight_dtype) of cached slots
        self._weight_id: tuple[int, int, torch.dtype] | None = None
        # (tgt_h, tgt_w) -> slice view into self._buffer
        self._entries: dict[tuple[int, int], torch.Tensor] = {}

    def _sync_buffer(self) -> torch.Tensor:
        buf = self._buffer
        buf_ptr = buf.data_ptr()
        if buf_ptr != self._buffer_ptr:
            self._entries.clear()
            self._offset = 0
            self._weight_id = None
            self._buffer_ptr = buf_ptr
        return buf

    def _alloc_slot(
        self, buf: torch.Tensor, tensor: torch.Tensor
    ) -> torch.Tensor | None:
        aligned_offset = round_up(self._offset, _POS_EMBED_CACHE_ALIGN_BYTES)
        nbytes = tensor.nbytes
        if aligned_offset + nbytes > buf.numel():
            return None
        slot = (
            buf[aligned_offset : aligned_offset + nbytes]
            .view(tensor.dtype)
            .view(tensor.shape)
        )
        slot.copy_(tensor)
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
            old_pos = weight.permute(0, 3, 1, 2).to(torch.float32)
            new_pos = F.interpolate(
                old_pos,
                size=(tgt_h, tgt_w),
                mode=self.mode,
                align_corners=self.align_corners,
                antialias=self.antialias,
            ).to(weight.dtype)
            return new_pos.permute(0, 2, 3, 1)

        dim = weight.size(-1)
        weight_2d = weight.squeeze(0)
        prefix = weight_2d[: self.num_prefix_tokens]
        old_pos = (
            weight_2d[self.num_prefix_tokens :]
            .view(1, src_h, src_w, dim)
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(torch.float32)
        )
        new_pos = (
            F.interpolate(
                old_pos,
                size=(tgt_h, tgt_w),
                mode=self.mode,
                align_corners=self.align_corners,
                antialias=self.antialias,
            )
            .to(weight.dtype)
            .permute(0, 2, 3, 1)
            .reshape(tgt_h * tgt_w, dim)
        )
        if self.num_prefix_tokens > 0:
            new_pos = torch.cat([prefix, new_pos], dim=0)
        return new_pos.view(1, tgt_h * tgt_w + self.num_prefix_tokens, dim)

    def _compute(
        self,
        weight: torch.Tensor,
        tgt_h: int,
        tgt_w: int,
        src_h: int,
        src_w: int,
    ) -> torch.Tensor:
        if (
            self.mode == "bicubic"
            and self.antialias
            and not self.align_corners
            and tgt_h == tgt_w
            and src_h == src_w
            and (weight.ndim == 4 or self.num_prefix_tokens == 1)
        ):
            out = triton_interpolate_abs_pos(weight, tgt_h)
            if out is not None:
                return out
        return self._interpolate_native(weight, tgt_h, tgt_w, src_h, src_w)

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

        if torch.compiler.is_compiling() or weight.is_inference():
            return self._compute(weight, tgt_h, tgt_w, src_h, src_w)

        buf = self._sync_buffer()
        if buf.device != weight.device:
            return self._compute(weight, tgt_h, tgt_w, src_h, src_w)

        key = (tgt_h, tgt_w)
        weight_id = (weight.data_ptr(), weight._version, weight.dtype)
        if (
            self._weight_id == weight_id
            and (cached := self._entries.get(key)) is not None
        ):
            return cached

        if current_platform.is_current_stream_capturing():
            return self._compute(weight, tgt_h, tgt_w, src_h, src_w)

        if self._entries and self._weight_id != weight_id:
            self.refresh(weight, src_size)
            if (cached := self._entries.get(key)) is not None:
                return cached

        # Materialize slot views outside `inference_mode` so `refresh` can
        # update them in place after weight reloads, keeping graph addresses valid.
        with torch.inference_mode(False), torch.no_grad():
            new_pos_embed = self._compute(
                weight, tgt_h, tgt_w, src_h, src_w
            ).contiguous()
            slot = self._alloc_slot(buf, new_pos_embed)
            if slot is not None:
                self._entries[key] = slot
                self._weight_id = weight_id
                return slot

        if new_pos_embed.nbytes > buf.numel():
            logger.warning_once(
                "Interpolated positional embedding for size %s (%d bytes) "
                "exceeds cache buffer size (%d bytes); skipping cache.",
                key,
                new_pos_embed.nbytes,
                buf.numel(),
            )
        return new_pos_embed

    def refresh(
        self,
        weight: torch.Tensor,
        src_size: tuple[int, int] | None = None,
    ) -> None:
        """Refresh cached entries in place after weights are loaded or updated."""
        if not self._entries or weight.device.type == "meta":
            return
        buf = self._sync_buffer()
        if buf.device != weight.device or weight.is_inference():
            self._entries.clear()
            self._offset = 0
            self._weight_id = None
            return
        src_h, src_w = self._resolve_src_size(weight, src_size)
        with torch.inference_mode(False), torch.no_grad():
            for key, cached in list(self._entries.items()):
                if cached.dtype != weight.dtype:
                    del self._entries[key]
                    continue
                tgt_h, tgt_w = key
                new_pos_embed = self._compute(
                    weight, tgt_h, tgt_w, src_h, src_w
                ).contiguous()
                if cached.shape == new_pos_embed.shape:
                    cached.copy_(new_pos_embed)
                else:
                    del self._entries[key]
        if self._entries:
            self._weight_id = (weight.data_ptr(), weight._version, weight.dtype)
        else:
            self._offset = 0
            self._weight_id = None
