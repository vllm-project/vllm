# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Any

import torch

from vllm.lora.ops.torch_ops import (
    bgmv_expand,
    bgmv_expand_slice,
    bgmv_shrink,
    lora_grouped_linear,
    sgmv_expand,
    sgmv_expand_slice,
    sgmv_shrink,
)

from .punica_base import PunicaWrapperBase


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperCPU(PunicaWrapperBase):
    """PunicaWrapperCPU is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    _supports_multi_slot_and_scales = True

    def __init__(
        self,
        max_num_batched_tokens: int,
        max_batches: int,
        device: torch.device | str,
        **kwargs,
    ):
        PunicaWrapperBase.__init__(
            self, max_num_batched_tokens, max_batches, device, **kwargs
        )

    def _shrink_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
        slot_idx: int = 0,
    ):
        # No LoRA request, so return directly
        if self.is_slot_no_lora(slot_idx):
            return
        sgmv_shrink(
            x,
            w_t_all,
            y,
            *self.get_prefill_metadata(slot_idx),
            scale,
        )

    def _shrink_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
        slot_idx: int = 0,
    ):
        bgmv_shrink(x, w_t_all, y, self.get_token_lora_indices(slot_idx), scale)

    def _expand_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
        slot_idx: int = 0,
    ):
        # No LoRA request, so return directly
        if self.is_slot_no_lora(slot_idx):
            return
        sgmv_expand(
            x,
            w_t_all,
            y,
            *self.get_prefill_metadata(slot_idx),
            add_inputs,
        )

    def _expand_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
        slot_idx: int = 0,
    ):
        bgmv_expand(x, w_t_all, y, self.get_token_lora_indices(slot_idx), add_inputs)

    def _expand_slice_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
        slot_idx: int = 0,
    ):
        # No LoRA request, so return directly
        if self.is_slot_no_lora(slot_idx):
            return
        sgmv_expand_slice(
            x,
            w_t_all,
            y,
            *self.get_prefill_metadata(slot_idx),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _expand_slice_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
        slot_idx: int = 0,
    ):
        bgmv_expand_slice(
            x,
            w_t_all,
            y,
            self.get_token_lora_indices(slot_idx),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _apply_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool = True,
        slot_idx: int = 0,
    ):
        """Perform the `y[:,y_offset:y_offset+y_slice_size]+=x@w_t_all`
        computation, which is suitable for the
        GEMM of lora'b.
        """
        expand_slice_fun: Callable = (
            self._expand_slice_prefill if self.is_prefill else self._expand_slice_decode
        )
        expand_slice_fun(
            y, x, w_t_all, y_offset, y_slice_size, add_inputs, slot_idx=slot_idx
        )

    def _apply_shrink(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
        slot_idx: int = 0,
    ):
        """Perform the `y+=x@w_t_all` computation, which is suitable for the
        GEMM of lora'a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        shrink_fun: Callable = (
            self._shrink_prefill if self.is_prefill else self._shrink_decode
        )
        shrink_fun(y, x, w_t_all, scale, slot_idx=slot_idx)
        y = y.view_as(y_org)

    def add_shrink(
        self,
        y: tuple[torch.Tensor, ...] | torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs: Any,
    ):
        """Performs GEMM  for multiple slices of lora_a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.

        Semantics:
        for i in range(len(lora_a_stacked)):
            y[i] += (x @ lora_a_stacked[i]) * scale

        Args:
            y (Union[tuple[torch.Tensor, ...], torch.Tensor]): Output tensors
            x (torch.Tensor): Input tensor
            lora_a_stacked (tuple[torch.Tensor, ...]): lora_a's weights
            scale (float): Scaling factor for the operation
            **kwargs: Accepts optional `slot_idx` (defaults to 0).

        """
        slot_idx: int = kwargs.pop("slot_idx", 0)
        if self.is_prefill and self.is_slot_no_lora(slot_idx):
            return
        x = x.view(-1, x.shape[-1])
        scales = (
            self.get_token_lora_scales(slot_idx, x.size(0))
            if self.has_custom_scales
            else None
        )
        # TODO fuse these kernels
        for slice_idx in range(len(lora_a_stacked)):
            self._apply_shrink(
                y[slice_idx], x, lora_a_stacked[slice_idx], scale, slot_idx=slot_idx
            )
            if scales is not None:
                y_slice = y[slice_idx].view(-1, y[slice_idx].shape[-1])
                y_slice.mul_(scales.to(y_slice.dtype).unsqueeze(-1))

    def add_expand(
        self,
        y: torch.Tensor,
        x: tuple[torch.Tensor, ...] | torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs=True,
        **kwargs: Any,
    ) -> None:
        """Performs GEMM for multiple slices of lora_b.

        Semantics:
            for i in range(len(lora_b_stacked)):
                slice = output_slices[i]
                y[:, offset:offset+slice] += x[i] @ lora_b_stacked[i]
                offset += slice

        Args:
            y (torch.Tensor): Output tensor.
            x (Union[tuple[torch.Tensor, ...], torch.Tensor]): Input tensors
            lora_b_stacked (tuple[torch.Tensor, ...]): lora_b's weight
            output_slices (tuple[int, ...]): Every slice's size
            offset_start (int): The starting position of y, defaults to 0.
            add_inputs (bool):  Defaults to True.
            **kwargs: Accepts optional `slot_idx` (defaults to 0).

        """
        slot_idx: int = kwargs.pop("slot_idx", 0)
        y_org = y
        y = y.view(-1, y.shape[-1])
        offset_left = offset_start
        for slice_idx in range(len(lora_b_stacked)):
            self._apply_expand(
                y,
                x[slice_idx],
                lora_b_stacked[slice_idx],
                offset_left,
                output_slices[slice_idx],
                add_inputs=add_inputs,
                slot_idx=slot_idx,
            )
            offset_left += output_slices[slice_idx]
        y = y.view_as(y_org)

    def add_lora_embedding(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        add_inputs: bool = True,
        **kwargs: Any,
    ) -> None:
        """Applies lora  specifically for VocabParallelEmbeddingWithLoRA.

        Semantics:
            y += x @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_b_stacked (torch.Tensor): lora_b's weights.
            add_inputs (bool): Default to True.
            **kwargs: Accepts optional `slot_idx` (defaults to 0).

        """
        slot_idx: int = kwargs.pop("slot_idx", 0)
        if self.has_custom_scales:
            scales = self.get_token_lora_scales(slot_idx, x.size(0))
            x = (x.float() * scales.unsqueeze(-1)).to(x.dtype)
        # Embedding layer only need expand op
        expand_fun: Callable = (
            self._expand_prefill if self.is_prefill else self._expand_decode
        )
        expand_fun(y, x, lora_b_stacked, add_inputs, slot_idx=slot_idx)

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: tuple[torch.Tensor, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        """Applicable to linear-related lora.

        Semantics:
            for i in range(len(lora_a_stacked)):
                y[i] += (
                    x[i].unsqueeze(0)
                    @ lora_a_stacked[indices[i], layer_idx, :, :]
                    @ lora_b_stacked[indices[i], layer_idx, :, :]
                    * scale
                    ).squeeze(0)

        Args:
            y (torch.Tensor): Output tensor. Will be changed in-place.
            x (torch.Tensor): Input tensor
            lora_a_stacked (tuple[torch.Tensor, ...]): lora_a's weight.
            lora_b_stacked (tuple[torch.Tensor, ...]): lora_b's weight.
            scale (float): Scaling factor.
            output_slices (tuple[int, ...]): Every slice's size.
            buffer (Optional[tuple[torch.Tensor, ...]]): Defaults to None.
            **kwargs: Accepts optional `add_inputs` (defaults to True).

        """
        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)

        if buffer is None:
            r = lora_b_stacked[0].size(-1)
            # We set the buffer to be float32 by default, consistent with the
            # triton op
            buffer = tuple(
                torch.zeros((x.size(0), r), dtype=torch.float32, device=x.device)
                for _ in range(len(output_slices))
            )
        add_inputs = kwargs.pop("add_inputs", True)
        for slot_idx in range(self.num_active_slots):
            if slot_idx > 0:
                if self.is_prefill and self.is_slot_no_lora(slot_idx):
                    continue
                for buf in buffer:
                    buf.zero_()
            self.add_shrink(
                buffer, x, lora_a_stacked, scale, slot_idx=slot_idx, **kwargs
            )
            self.add_expand(
                y,
                buffer,
                lora_b_stacked,
                output_slices,
                add_inputs=add_inputs if slot_idx == 0 else True,
                slot_idx=slot_idx,
                **kwargs,
            )

    def add_lora_grouped_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
    ) -> None:
        lora_grouped_linear(
            y, x, lora_a_stacked, lora_b_stacked, self.token_lora_indices
        )

    def add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale,
        *,
        buffer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        """Applies lora  specifically for LogitsProcessorWithLoRA.

        Semantics:
            buffer = (x @ lora_a_stacked) * scale
            y += buffer @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_a_stacked (torch.Tensor): lora_a's weights.
            lora_b_stacked (torch.Tensor):lora_b's weights.
            scale (float): Scaling factor.
            buffer (Optional[torch.Tensor]):Default to None.
            **kwargs: Forwarded to `add_shrink` and `add_expand`.

        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.size(-1)
        if buffer is None:
            # We set the buffer to be float32 by default, consistent with the
            # triton op
            buffer = torch.zeros((x.size(0), r), dtype=torch.float32, device=x.device)
        # LogitsProcessorWithLoRA always using bgmv.
        for slot_idx in range(self.num_active_slots):
            sampler_indices = self.get_sampler_indices(slot_idx)
            if slot_idx > 0:
                buffer.zero_()
            bgmv_shrink(x, lora_a_stacked, buffer, sampler_indices, scale)
            if self.has_custom_scales:
                scales = self.get_sampler_lora_scales(slot_idx, x.size(0)).to(
                    buffer.dtype
                )
                buffer.mul_(scales.unsqueeze(-1))
            bgmv_expand(buffer, lora_b_stacked, y, sampler_indices, add_inputs=True)
        y = y.view_as(y_org)

    def apply_lora_full_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        weight_stacked: torch.Tensor,
        bias_stacked: torch.Tensor,
        module_enabled: torch.Tensor,
    ) -> None:
        indices = self.sampler_indices
        adapter_y = torch.zeros(
            (x.size(0), weight_stacked.size(-2)),
            dtype=torch.float32,
            device=x.device,
        )
        bgmv_shrink(x, weight_stacked, adapter_y, indices, 1.0)
        result = self._select_full_linear_output(
            y, adapter_y, bias_stacked, module_enabled
        )
        y.copy_(result)
