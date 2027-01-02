# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quark MXFP4 (W4A16) token embedding."""

import math

import torch

from vllm.model_executor.layers.quantization.quark.quark import QuarkLinearMethod
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

# The decode kernel only takes multiples of this many values.
_DECODE_MULTIPLE = 512

MXFP4_EMBEDDING_TIED = (
    "Quark MXFP4 embeddings cannot be tied to an LM head; "
    "quantize the LM head separately"
)


class QuarkMxfp4EmbeddingMethod(QuarkLinearMethod):
    """Keeps the table packed and decodes only the rows that are looked up.

    The parameters are those of Quark's OCP MX linear scheme.
    """

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        layer.output_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The linear kernel would convert the weight to its own layout.
        return

    def apply(self, layer, x, bias=None):
        # Reached only when a model uses the embedding as its LM head.
        raise NotImplementedError(MXFP4_EMBEDDING_TIED)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        ids = input_.reshape(-1)
        num_ids = ids.shape[0]
        hidden = layer.weight.shape[1] * 2
        row_multiple = _DECODE_MULTIPLE // math.gcd(_DECODE_MULTIPLE, hidden)
        if row_multiple > 1:
            ids = torch.nn.functional.pad(ids, (0, -num_ids % row_multiple))
        out = dequant_mxfp4(
            layer.weight[ids], layer.weight_scale[ids], layer.output_dtype
        )
        return out[:num_ids].view(*input_.shape, hidden)
