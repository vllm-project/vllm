# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A QuantizedActivation is a pre-quantized activation produced by a fused kernel
and consumed directly by a linear layer, letting the layer skip its own input
quantization. A linear advertises the key (and block-scale layout) its kernel
can consume via expose_input_quant_key; the kernel validates and reads the
activation via as_quantized_activation. Producers query the effective
capability through get_input_quant_key, which hides the key when another
consumer branch needs the original activation, or when the producer does not
write the scale layout the kernel reads.
"""

import math
from dataclasses import dataclass, replace

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    ScaleLayout,
)


@dataclass(slots=True)
class QuantizedActivation:
    """A quantized activation paired with its scale and original metadata.

    The quant_key describes how data and scale are to be interpreted (dtype,
    scale granularity, value packing); scale_layout how block scales are laid
    out in memory, None meaning the consumer kernel's convention. Details
    neither captures, such as activation padding, must follow the consumer
    kernel's convention.

    TODO(mgoin): Name every block-scale layout (e.g. 128x4 swizzled) so None
    only means "no block scales", and encode padding requirements.
    """

    data: torch.Tensor
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: torch.Size
    quant_key: QuantKey
    scale_layout: ScaleLayout | None = None
    # Optional unquantized activation retained for fused side branches (e.g. LoRA).
    source: torch.Tensor | None = None

    def flatten(self) -> "QuantizedActivation":
        """Return a view with all leading dimensions collapsed into one.

        Scales with one entry per token (per-token or per-group) are flattened
        with the data; per-tensor and pre-flattened (e.g. swizzled) scales are
        kept as they are.
        """
        data, scale, source = self.data, self.scale, self.source
        if data.ndim > 2:
            if scale.ndim == data.ndim:
                scale = scale.view(-1, scale.shape[-1])
            data = data.view(-1, data.shape[-1])
        if source is not None and source.ndim > 2:
            source = source.view(-1, source.shape[-1])
        *lead, hidden = self.orig_shape
        orig_shape = torch.Size((math.prod(lead), hidden))
        return replace(
            self, data=data, scale=scale, orig_shape=orig_shape, source=source
        )

    def weak_ref(self) -> "QuantizedActivation":
        """Return a copy with non-owning tensor references for CUDA graph replay."""
        from vllm.utils.torch_utils import weak_ref_tensor

        return replace(
            self,
            data=weak_ref_tensor(self.data),
            scale=weak_ref_tensor(self.scale),
            source=None if self.source is None else weak_ref_tensor(self.source),
        )

    def to_unquantized(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return the unquantized activation, using `source` when present."""
        target_dtype = self.orig_dtype if dtype is None else dtype
        if self.source is not None:
            return self.source.to(target_dtype)
        if (
            self.scale_layout is not None
            or self.quant_key.scale2 is not None
            or not isinstance(self.quant_key.dtype, torch.dtype)
        ):
            raise ValueError(
                f"Cannot dequantize {self.quant_key} (layout={self.scale_layout}) "
                "without `source`."
            )
        scale_desc = self.quant_key.scale
        gs = scale_desc.group_shape
        scale = (
            torch.exp2(self.scale.to(torch.float32) - 127.0)
            if scale_desc.dtype == torch.uint8
            else self.scale.to(torch.float32)
        )
        x = self.data.to(torch.float32)
        if gs.is_per_tensor() or gs.is_per_token():
            return (x * scale).to(target_dtype)
        if gs.row == 1 and gs.col > 0:
            return (
                (x.unflatten(-1, (-1, gs.col)) * scale.unsqueeze(-1))
                .flatten(-2)
                .to(target_dtype)
            )
        raise ValueError(f"Unsupported QuantizedActivation {self.quant_key}.")


def expose_input_quant_key(layer: torch.nn.Module, kernel) -> None:
    """Store the kernel's pre-quantized input key and scale layout on the layer.

    This is the bridge from a kernel's input_quant_key() to the layer capability
    that fusion call sites read through get_input_quant_key. The raw key is left
    unset when the kernel quantizes its own input.

    TODO(mgoin): Producers also need the consumer's quantization scales (e.g.
    static input scale, global scale). Expose those here as well so producers
    do not reach into kernel-specific layer attributes.
    """
    key = kernel.input_quant_key()
    if key is not None:
        layer._input_quant_key = key
        layer._input_scale_layout = kernel.input_scale_layout()


def get_input_quant_key(
    layer: torch.nn.Module, scale_layout: ScaleLayout | None = None
) -> QuantKey | None:
    """Return the pre-quantized input key the complete layer can consume, when
    its kernel reads block scales laid out as `scale_layout`."""
    if getattr(layer, "requires_unquantized_input", False):
        return None
    if get_input_scale_layout(layer) != scale_layout:
        return None
    return getattr(layer, "_input_quant_key", None)


def get_input_scale_layout(layer: torch.nn.Module) -> ScaleLayout | None:
    """Return the block-scale layout the layer's kernel reads."""
    return getattr(layer, "_input_scale_layout", None)


def as_quantized_activation(
    x: "torch.Tensor | QuantizedActivation",
    expected_key: QuantKey | None,
    expected_layout: ScaleLayout | None = None,
) -> "QuantizedActivation | None":
    """Validate and narrow a pre-quantized activation for a consumer kernel.

    Returns the QuantizedActivation when x is one whose key and scale layout
    match the kernel's declared ones, and None when x is a plain tensor (the
    caller quantizes in-kernel). Raises on a mismatch so a wrongly routed
    activation fails loudly instead of being silently re-quantized.
    """
    if not isinstance(x, QuantizedActivation):
        return None
    assert x.quant_key == expected_key, (
        f"QuantizedActivation key {x.quant_key} != consumer kernel "
        f"input_quant_key {expected_key}"
    )
    assert x.scale_layout == expected_layout, (
        f"QuantizedActivation scale layout {x.scale_layout} != consumer kernel "
        f"input_scale_layout {expected_layout}"
    )
    return x
