# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from torch import nn

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)


def check_dspine_lm_head(lm_head: nn.Module) -> None:
    """Both DSpine generations read token rows directly from the head."""
    if not isinstance(
        lm_head.quant_method,
        (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
    ):
        raise ValueError("DSpine needs an unquantized lm_head.")
