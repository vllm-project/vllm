# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`reproducible=True` fails closed on servers that cannot honor it."""

from typing import Any

import pytest

import vllm.envs as envs
from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.v1.engine.input_processor import InputProcessor

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.fixture(scope="module")
def input_processor() -> InputProcessor:
    vllm_config = EngineArgs(
        model="facebook/opt-125m", skip_tokenizer_init=True
    ).create_engine_config()
    return InputProcessor(vllm_config)


def process(input_processor: InputProcessor, params: SamplingParams):
    return input_processor.process_inputs(
        "req", TokensPrompt(prompt_token_ids=[1, 2, 3]), params, ("generate",)
    )


def test_reproducible_rejected_without_batch_invariance(input_processor, monkeypatch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    process(input_processor, SamplingParams(temperature=0.0, max_tokens=4))
    with pytest.raises(VLLMValidationError, match="VLLM_BATCH_INVARIANT") as exc:
        process(
            input_processor,
            SamplingParams(temperature=0.0, max_tokens=4, reproducible=True),
        )
    assert exc.value.parameter == "reproducible"


def test_reproducible_sampling_requires_seed(input_processor, monkeypatch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    request = process(
        input_processor,
        SamplingParams(temperature=0.0, max_tokens=4, reproducible=True),
    )
    assert request.sampling_params.reproducible
    process(
        input_processor,
        SamplingParams(temperature=0.7, seed=1, max_tokens=4, reproducible=True),
    )
    with pytest.raises(VLLMValidationError, match="requires a seed") as exc:
        process(
            input_processor,
            SamplingParams(temperature=0.7, max_tokens=4, reproducible=True),
        )
    assert exc.value.parameter == "seed"


def test_reproducible_sampling_rejects_top_p_and_top_k(input_processor, monkeypatch):
    """The top-k/top-p kernel splits its work by batch size, so a sampled
    reproducible request may not filter with it; greedy requests clear both."""
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    process(
        input_processor,
        SamplingParams(temperature=0.0, top_p=0.9, top_k=20, reproducible=True),
    )
    for name, value in [("top_p", 0.9), ("top_k", 20)]:
        params = SamplingParams(
            temperature=0.7, seed=1, reproducible=True, **{name: value}
        )
        with pytest.raises(VLLMValidationError, match="top_p or top_k") as exc:
            process(input_processor, params)
        assert exc.value.parameter == name


@pytest.mark.parametrize("request_cls", [CompletionRequest, ChatCompletionRequest])
def test_reproducible_rejected_with_beam_search(request_cls):
    """Beam search builds its own sampling params without `reproducible`, so
    the pair is rejected instead of silently dropping the requirement."""
    body: dict[str, Any] = {"model": "m", "reproducible": True, "use_beam_search": True}
    body |= (
        {"prompt": "hi"}
        if request_cls is CompletionRequest
        else {"messages": [{"role": "user", "content": "hi"}]}
    )
    with pytest.raises(VLLMValidationError, match="beam search"):
        request_cls.model_validate(body)
