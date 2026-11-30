# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.v1.attention.backends.linear_attn import (
    BailingLinearAttentionMetadataBuilder,
)
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata


def test_bailing_linear_attention_gets_spec_decode_metadata():
    """Without num_accepted_tokens the builder treats verification steps as
    prefills, so the recurrent state absorbs rejected draft tokens."""
    metadata = MambaHybridAttnMetadata(
        is_prefilling=torch.zeros(4, dtype=torch.bool),
        num_accepted_tokens=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([3, 3, 2, 1], dtype=torch.int32),
    )
    builder = object.__new__(BailingLinearAttentionMetadataBuilder)

    kwargs = metadata.get_extra_attn_kwargs(builder, num_reqs=2)

    assert kwargs["num_accepted_tokens"].tolist() == [1, 2]
    assert kwargs["num_decode_draft_tokens_cpu"].tolist() == [3, 3]
