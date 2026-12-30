# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import mock

import pytest
import torch

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.platforms import current_platform


def test_qwen4_mtp_local_argmax(default_vllm_config):
    if current_platform.is_cuda():
        from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP
    elif current_platform.is_xpu():
        from vllm.models.qwen4_exp.xpu.mtp import Qwen4ExpMTP
    else:
        pytest.skip("Qwen4 MTP local argmax requires CUDA or XPU")

    model = object.__new__(Qwen4ExpMTP)
    torch.nn.Module.__init__(model)
    vocab_size = 100
    embedding = "vllm.model_executor.layers.vocab_parallel_embedding"
    with (
        mock.patch(f"{embedding}.get_tensor_model_parallel_rank", return_value=0),
        mock.patch(f"{embedding}.get_tensor_model_parallel_world_size", return_value=1),
    ):
        model.lm_head = ParallelLMHead(vocab_size, 32)
    model.logits_processor = LogitsProcessor(vocab_size)
    with torch.no_grad():
        model.lm_head.weight.normal_(generator=torch.Generator().manual_seed(7))
        model.lm_head.weight[vocab_size:].fill_(100)
    model.to(current_platform.device_type)
    hidden_states = torch.eye(32, device=current_platform.device_type)
    logits = model.compute_logits(hidden_states)
    assert logits is not None
    expected = logits.argmax(dim=-1)
    assert torch.equal(model.get_top_tokens(hidden_states), expected) 
    assert torch.equal(model.get_top_tokens(hidden_states, spec_step_idx=6), expected)
