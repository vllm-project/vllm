# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 MXFP8 checkpoint scale formats for the target and MTP drafter."""

from collections.abc import Iterable

import torch

from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8Config


def use_mxfp8_weights(quant_config: QuantizationConfig | None) -> None:
    """Keep an MXFP8 checkpoint's UE8M0 scales (E4M3 with one scale per 1x32)
    as stored. A 128x128 block-FP8 checkpoint loads as standard block FP8."""
    if not isinstance(quant_config, Fp8Config):
        return
    if quant_config.weight_block_size == [128, 128]:
        return
    if quant_config.weight_block_size != [1, 32]:
        raise ValueError(
            "GLM Loop needs an MXFP8 (1x32) or block-FP8 (128x128) checkpoint; "
            f"got FP8 weight blocks {quant_config.weight_block_size}."
        )
    quant_config.is_scale_e8m0 = True  # ty: ignore[missing-attribute]
    # DeepGEMM takes per-128 activation groups against the 1x32 weight scales.
    quant_config.activation_group_size = 128  # ty: ignore[missing-attribute]


def remap_mxfp8_scales(
    weights: Iterable[tuple[str, torch.Tensor]], quant_config: QuantizationConfig | None
) -> Iterable[tuple[str, torch.Tensor]]:
    """Load the same UE8M0 bytes under the name and dtype each backend expects."""
    modelopt = quant_config is not None and quant_config.get_name() == "modelopt_mxfp8"
    for name, tensor in weights:
        if name.endswith("weight_scale_inv") and tensor.dtype == torch.uint8:
            if modelopt:
                name = name.removesuffix("_inv")
            else:
                tensor = tensor.view(torch.float8_e8m0fnu)
        yield name, tensor
