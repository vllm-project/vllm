# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 query absorption for GLM-5.3's strided NoPE slice."""

import torch

from vllm.models.glm5next.nvidia.specialized_decode.dsa_attention import head_gemv


def absorb_query(q: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = q.new_empty((*q.shape[:2], weight.shape[-1]))
    return head_gemv(q, weight, out)
