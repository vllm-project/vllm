# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end test of `token_values` through `LLM`: an OPT model registered
in-process declares two columns and, through its model state's
`custom_sampler`, reports each sampled token's ID and its log-probability.
Every output carries one row per token, and the model's tokens and logprobs
equal those of the stock model."""

import numpy as np
import pytest
import torch

from vllm import ModelRegistry, SamplingParams
from vllm.model_executor.models.opt import OPTForCausalLM
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

if not current_platform.is_cuda_alike():
    pytest.skip("Requires the GPU model runner", allow_module_level=True)

MODEL = "facebook/opt-125m"
ARCH = "TokenValuesOPTForTest"
PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
    "The future of AI is",
]


class _TokenValuesSampler:
    """The default sampler, reporting `(token ID, logprob)` per sampled token."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __getattr__(self, name):
        return getattr(self.sampler, name)

    def __call__(self, logits, input_batch):
        logprobs = logits.float().log_softmax(dim=-1)
        output = self.sampler(logits, input_batch)
        token_ids = output.sampled_token_ids
        output.token_values = torch.stack(
            (token_ids.float(), logprobs.gather(-1, token_ids)), dim=-1
        )
        return output


class _TokenValuesModelState(DefaultModelState):
    def custom_sampler(self, sampler):
        return _TokenValuesSampler(sampler), None


class TokenValuesOPTForTest(OPTForCausalLM):
    token_value_names = ("token_id", "logprob")

    @staticmethod
    def get_model_state_cls():
        return _TokenValuesModelState


def _generate(vllm_runner, **kwargs):
    params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=0)
    with vllm_runner(MODEL, max_model_len=256, **kwargs) as runner:
        return runner.llm.generate(PROMPTS, params)


def test_token_values_through_llm(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    ModelRegistry.register_model(ARCH, TokenValuesOPTForTest)

    stock = _generate(vllm_runner)
    declared = _generate(vllm_runner, hf_overrides={"architectures": [ARCH]})

    for stock_output, output in zip(stock, declared):
        (stock_completion,) = stock_output.outputs
        (completion,) = output.outputs
        assert stock_completion.token_values is None
        assert list(completion.token_ids) == list(stock_completion.token_ids)
        assert completion.logprobs == stock_completion.logprobs
        token_values = completion.token_values
        assert token_values is not None
        assert token_values.shape == (len(completion.token_ids), 2)
        np.testing.assert_array_equal(token_values[:, 0], completion.token_ids)
        assert completion.logprobs is not None
        np.testing.assert_allclose(
            token_values[:, 1],
            [
                position[token_id].logprob
                for position, token_id in zip(completion.logprobs, completion.token_ids)
            ],
            rtol=1e-5,
            atol=1e-5,
        )
