# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A QuantizedActivation is a pre-quantized activation produced by a fused kernel
and consumed directly by a linear layer, letting the layer skip its own input
quantization. A linear advertises the key its kernel can consume via
expose_input_quant_key; the kernel validates and reads the activation via
as_quantized_activation. Producers query the effective capability through
get_input_quant_key, which hides the key when another consumer branch needs the
original activation. A consumer that runs some rows unquantized sets
needs_unquantized_rows; producers then also hand over the unquantized rows.
"""

import math
from dataclasses import dataclass, replace

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey


@dataclass(slots=True)
class QuantizedActivation:
    """A quantized activation paired with its scale and original metadata.

    The quant_key describes how data and scale are to be interpreted (dtype,
    scale granularity, value packing). Details the key does not capture, such
    as blockscale layout or activation padding, must follow the consumer
    kernel's convention.

    TODO(mgoin): Encode layout and padding requirements in the contract so
    producers can match consumer kernels without relying on convention.
    """

    data: torch.Tensor
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: torch.Size
    quant_key: QuantKey
    # The activation before quantization (orig_dtype, orig_shape, same rows),
    # for consumers that set needs_unquantized_rows; None otherwise.
    unquantized: torch.Tensor | None = None

    def flatten(self) -> "QuantizedActivation":
        """Return a view with all leading dimensions collapsed into one.

        Scales with one entry per token (per-token or per-group) are flattened
        with the data; per-tensor and pre-flattened (e.g. swizzled) scales are
        kept as they are.
        """
        data, scale, unquantized = self.data, self.scale, self.unquantized
        if data.ndim > 2:
            if scale.ndim == data.ndim:
                scale = scale.view(-1, scale.shape[-1])
            data = data.view(-1, data.shape[-1])
        *lead, hidden = self.orig_shape
        orig_shape = torch.Size((math.prod(lead), hidden))
        if unquantized is not None:
            unquantized = unquantized.view(orig_shape)
        return replace(
            self,
            data=data,
            scale=scale,
            orig_shape=orig_shape,
            unquantized=unquantized,
        )

    def weak_ref(self) -> "QuantizedActivation":
        """Return a copy with non-owning tensor references for CUDA graph replay."""
        from vllm.utils.torch_utils import weak_ref_tensor

        return replace(
            self,
            data=weak_ref_tensor(self.data),
            scale=weak_ref_tensor(self.scale),
            unquantized=None
            if self.unquantized is None
            else weak_ref_tensor(self.unquantized),
        )


def expose_input_quant_key(layer: torch.nn.Module, kernel) -> None:
    """Store the kernel's pre-quantized input key on the layer, if any.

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


def get_input_quant_key(layer: torch.nn.Module) -> QuantKey | None:
    """Return the pre-quantized input key the complete layer can consume.

    A layer whose key depends on the step (for example none for decode-only
    steps) provides `input_quant_key_for_step`, called on every query."""
    if getattr(layer, "requires_unquantized_input", False):
        return None
    for_step = getattr(layer, "input_quant_key_for_step", None)
    if for_step is not None:
        return for_step()
    return getattr(layer, "_input_quant_key", None)


def needs_unquantized_rows(layer: torch.nn.Module) -> bool:
    """Whether `layer` runs some rows on the unquantized activation, so a
    producer that quantizes for it must also fill `unquantized` (all rows).
    A producer that cannot do so hands over the plain activation instead."""
    return bool(getattr(layer, "needs_unquantized_rows", False))


def as_quantized_activation(
    x: "torch.Tensor | QuantizedActivation", expected_key: QuantKey | None
) -> "QuantizedActivation | None":
    """Validate and narrow a pre-quantized activation for a consumer kernel.

    Returns the QuantizedActivation when x is one whose key matches the
    kernel's declared expected_key, and None when x is a plain tensor (the
    caller quantizes in-kernel). Raises on a key mismatch so a wrongly routed
    activation fails loudly instead of being silently re-quantized.
    """
    if not isinstance(x, QuantizedActivation):
        return None
    assert x.quant_key == expected_key, (
        f"QuantizedActivation key {x.quant_key} != consumer kernel "
        f"input_quant_key {expected_key}"
    )
    return x
