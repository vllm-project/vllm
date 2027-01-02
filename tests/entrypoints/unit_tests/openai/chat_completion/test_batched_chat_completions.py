# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

import pytest

from tests.entrypoints.unit_tests.openai.chat_completion.test_serving_chat import (
    BASE_MODEL_PATHS,
    CHAT_TEMPLATE,
    MockHFConfig,
    MockModelConfig,
    MockParallelConfig,
    MockVllmConfig,
    _build_renderer,
)
from tests.entrypoints.unit_tests.openai.chat_completion.test_serving_chat import (
    MODEL_NAME as MOCK_MODEL_NAME,
)
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.chat_completion.batch_serving import (
    OpenAIServingChatBatch,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import VLLMValidationError
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.reasoning import ReasoningParserManager
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.types import ChatTemplateConfig
from vllm.v1.engine.async_llm import AsyncLLM


def _make_request_output(
    prompt_idx: int,
    text: str,
    prompt_token_ids: list[int] | None = None,
) -> RequestOutput:
    return RequestOutput(
        request_id=f"req-{prompt_idx}",
        prompt=None,
        prompt_token_ids=prompt_token_ids or [1, 2, 3],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=[4, 5],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            )
        ],
        finished=True,
    )


async def _generator(
    prompt_idx: int,
    text: str,
    prompt_token_ids: list[int] | None = None,
) -> AsyncGenerator[RequestOutput, None]:
    yield _make_request_output(prompt_idx, text, prompt_token_ids)


@pytest.fixture
def serving() -> OpenAIServingChatBatch:
    config = MockVllmConfig(MockModelConfig(), MockParallelConfig())
    engine = MagicMock(spec=AsyncLLM)
    engine.model_config = config.model_config
    engine.input_processor = None
    engine.renderer = HfRenderer(config, tokenizer=MagicMock())
    return OpenAIServingChatBatch(
        engine,
        OpenAIServingModels(engine, BASE_MODEL_PATHS),
        response_role="assistant",
        online_renderer=OnlineRenderer(
            engine.model_config, engine.renderer, request_logger=None
        ),
        request_logger=None,
    )


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_batched_echo_does_not_prepend_user_prompt(serving) -> None:
    """Echo must only echo the assistant turn, never the user's prompt.

    With `add_generation_prompt` (the default) the response role is `assistant`
    while the last conversation message is the user's, so there is nothing to
    echo; without the role check the user prompt leaks into the answer.
    """
    conversations = [[{"role": "user", "content": "USER PROMPT"}]]
    request = ChatCompletionRequest(
        model="test-model",
        messages=conversations[0],
        echo=True,
    )

    response = await serving.chat_completion_full_generator_batch(
        single_requests=[request],
        all_conversations=conversations,
        generators=[_generator(0, "ASSISTANT ANSWER")],
        request_id="req-echo",
        model_name="test-model",
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="req-echo"),
    )

    assert not isinstance(response, ErrorResponse)
    assert response.choices[0].message.content == "ASSISTANT ANSWER"


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_batched_echo_prepends_matching_assistant_prefix(serving) -> None:
    """A trailing assistant turn is a real prefix and must still be echoed."""
    conversations = [
        [
            {"role": "user", "content": "USER PROMPT"},
            {"role": "assistant", "content": "PREFIX "},
        ]
    ]
    request = ChatCompletionRequest(
        model="test-model",
        messages=conversations[0],
        echo=True,
        add_generation_prompt=False,
        continue_final_message=True,
    )

    response = await serving.chat_completion_full_generator_batch(
        single_requests=[request],
        all_conversations=conversations,
        generators=[_generator(0, "ASSISTANT ANSWER")],
        request_id="req-echo-2",
        model_name="test-model",
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="req-echo-2"),
    )

    assert not isinstance(response, ErrorResponse)
    assert response.choices[0].message.content == "PREFIX ASSISTANT ANSWER"


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_batched_harmony_response_format_uses_structural_tag() -> None:
    """Harmony must constrain only the final channel of every conversation."""
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.model_config = MockModelConfig()
    mock_engine.errored = False
    mock_engine.input_processor = MagicMock()
    mock_engine.model_config.hf_config = MockHFConfig(model_type="gpt_oss")
    mock_engine.renderer = _build_renderer(mock_engine.model_config)
    mock_engine.generate.side_effect = lambda *args, **kwargs: _generator(0, "ok")

    models = OpenAIServingModels(mock_engine, BASE_MODEL_PATHS)
    online_renderer = OnlineRenderer(
        model_config=mock_engine.model_config,
        renderer=mock_engine.renderer,
        request_logger=None,
        reasoning_parser="openai_gptoss",
    )
    serving = OpenAIServingChatBatch(
        mock_engine,
        models,
        response_role="assistant",
        online_renderer=online_renderer,
        request_logger=None,
    )

    request = BatchChatCompletionRequest(
        model=MOCK_MODEL_NAME,
        messages=[
            [{"role": "user", "content": "France?"}],
            [{"role": "user", "content": "Japan?"}],
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {"type": "object"}},
        },
    )
    await serving.create_batch_chat_completion(request)

    calls = mock_engine.generate.call_args_list
    assert len(calls) == 2
    for call in calls:
        assert call.args[1].structured_outputs.structural_tag is not None


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_batched_chat_logs_outputs_when_enabled() -> None:
    """`--enable-log-outputs` logs each conversation under its sub-request id."""
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.model_config = MockModelConfig()
    mock_engine.errored = False
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = _build_renderer(mock_engine.model_config)
    texts = ["Hello", "Goodbye"]
    mock_engine.generate.side_effect = lambda prompt, params, request_id, **kw: (
        _generator(0, texts[int(request_id.rsplit("_", 1)[1])])
    )

    models = OpenAIServingModels(mock_engine, BASE_MODEL_PATHS)
    mock_engine.renderer.set_chat_template_config(
        ChatTemplateConfig(chat_template=CHAT_TEMPLATE)
    )
    online_renderer = OnlineRenderer(
        model_config=mock_engine.model_config,
        renderer=mock_engine.renderer,
        request_logger=None,
    )
    request_logger = MagicMock(spec=RequestLogger)
    serving = OpenAIServingChatBatch(
        mock_engine,
        models,
        response_role="assistant",
        online_renderer=online_renderer,
        request_logger=request_logger,
        enable_log_outputs=True,
    )

    response = await serving.create_batch_chat_completion(
        BatchChatCompletionRequest(
            model=MOCK_MODEL_NAME,
            messages=[
                [{"role": "user", "content": "Say hi"}],
                [{"role": "user", "content": "Say bye"}],
            ],
        )
    )

    assert not isinstance(response, ErrorResponse)
    input_ids = [call.args[0] for call in request_logger.log_inputs.call_args_list]
    assert input_ids == [f"{response.id}_0", f"{response.id}_1"]
    logged = [call.kwargs for call in request_logger.log_outputs.call_args_list]
    assert logged == [
        {
            "request_id": request_id,
            "outputs": text,
            "output_token_ids": [4, 5],
            "finish_reason": "stop",
            "is_streaming": False,
            "delta": False,
        }
        for request_id, text in zip(input_ids, texts)
    ]


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("value", ["1", True, False, 1.5])
def test_batch_rejects_invalid_prompt_logprobs(value):
    with pytest.raises(
        VLLMValidationError, match="`prompt_logprobs` must be an integer"
    ):
        BatchChatCompletionRequest(
            messages=[[{"role": "user", "content": "Hello"}]],
            prompt_logprobs=value,
        )


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "return_ids, k, echo",
    [
        (False, None, False),
        (True, None, False),
        (False, 0, False),
        (False, 1, False),
        (True, 1, False),
        (False, None, True),
        (False, 0, True),
    ],
)
async def test_singleton_batch_prompt_metadata(serving, return_ids, k, echo) -> None:
    """Mirror explicitly requested fields, even when echo also computes scores."""
    messages = [{"role": "user", "content": "Hello"}]
    batch = BatchChatCompletionRequest(
        messages=[messages], return_token_ids=return_ids, prompt_logprobs=k, echo=echo
    )
    request = batch.to_chat_completion_request(messages)
    if k is not None:
        assert request.to_sampling_params(1, {}).prompt_logprobs == k

    async def generate():
        result = _make_request_output(0, "Hi", [1, 2, 3])
        if k is not None or echo:
            result.prompt_logprobs = [
                None,
                {2: Logprob(logprob=-0.25)},
                {3: Logprob(logprob=float("-inf"))},
            ]
        yield result

    response = await serving.chat_completion_full_generator_batch(
        single_requests=[request],
        all_conversations=[messages],
        generators=[generate()],
        request_id="req-prompt",
        model_name="test-model",
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="req-prompt"),
    )

    assert not isinstance(response, ErrorResponse)
    data = response.model_dump()
    choice = data["choices"][0]
    assert choice["token_ids"] == ([4, 5] if return_ids else None)
    assert ("prompt_token_ids" in choice) == return_ids
    assert choice.get("prompt_token_ids") == data["prompt_token_ids"]
    assert data["prompt_token_ids"] == ([1, 2, 3] if return_ids else None)
    assert ("prompt_logprobs" in choice) == (k is not None)
    assert choice.get("prompt_logprobs") == data["prompt_logprobs"]
    if k is not None:
        assert choice["prompt_logprobs"][0] is None
        assert choice["prompt_logprobs"][1][2]["logprob"] == -0.25
        assert choice["prompt_logprobs"][2][3]["logprob"] == -9999.0


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_batch_prompt_scores_follow_input_index(serving) -> None:
    """Equal lengths and the same scored token cannot identify the prompt."""
    conversations = [[{"role": "user", "content": x}] for x in ("A", "B")]
    batch = BatchChatCompletionRequest(
        messages=conversations, return_token_ids=True, prompt_logprobs=0
    )
    second_consumed = asyncio.Event()

    async def generate(i):
        if i == 0:
            await asyncio.wait_for(second_consumed.wait(), timeout=5)
        result = _make_request_output(i, "Hi", [10 + i, 3])
        result.outputs[0].token_ids = [4 + i]
        result.prompt_logprobs = [None, {3: Logprob(logprob=(-0.25, -0.5)[i])}]
        yield result
        if i == 1:
            second_consumed.set()

    response = await serving.chat_completion_full_generator_batch(
        single_requests=[batch.to_chat_completion_request(m) for m in conversations],
        all_conversations=conversations,
        generators=[generate(0), generate(1)],
        request_id="req-order",
        model_name="test-model",
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="req-order"),
    )
    assert not isinstance(response, ErrorResponse)
    choices = response.model_dump()["choices"]
    assert [c["index"] for c in choices] == [0, 1]
    assert [c["prompt_token_ids"] for c in choices] == [[10, 3], [11, 3]]
    assert [c["prompt_logprobs"][1][3]["logprob"] for c in choices] == [-0.25, -0.5]
    assert [c["token_ids"] for c in choices] == [[4], [5]]


@pytest.mark.skip_global_cleanup
def test_batch_rejects_kv_transfer_prompt_token_ids():
    """One pre-tokenized prompt cannot stand in for every conversation."""
    with pytest.raises(
        VLLMValidationError, match=r"parameter=kv_transfer_params\.prompt_token_ids"
    ):
        BatchChatCompletionRequest(
            model="test-model",
            messages=[
                [{"role": "user", "content": "first"}],
                [{"role": "user", "content": "second"}],
            ],
            kv_transfer_params={"prompt_token_ids": [10, 20, 30]},
        )


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("flag", ["do_remote_prefill", "do_remote_decode"])
def test_batch_rejects_pd_kv_transfer_for_several_conversations(flag):
    """One P/D KV transfer covers one conversation."""
    first = [{"role": "user", "content": "first"}]
    second = [{"role": "user", "content": "second"}]
    BatchChatCompletionRequest(
        model="test-model", messages=[first], kv_transfer_params={flag: True}
    )
    with pytest.raises(VLLMValidationError, match="cannot serve several"):
        BatchChatCompletionRequest(
            model="test-model",
            messages=[first, second],
            kv_transfer_params={flag: True},
        )


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_batched_parser_receives_each_prompt_prefix(serving) -> None:
    prefixes = []

    class RecordingParser:
        def __init__(self, *args, model_config, **kwargs):
            assert model_config is serving.model_config
            self.prompt_token_ids = None

        def set_prompt_token_ids(self, prompt_token_ids):
            self.prompt_token_ids = prompt_token_ids

        def parse(self, model_output, **kwargs):
            prefixes.append(self.prompt_token_ids)
            return None, model_output, None

        def count_reasoning_tokens(self, token_ids):
            return 0

    serving.online_renderer.parser = RecordingParser

    conversations = [
        [{"role": "user", "content": "first"}],
        [{"role": "user", "content": "second"}],
    ]
    response = await serving.chat_completion_full_generator_batch(
        single_requests=[
            ChatCompletionRequest(model="test-model", messages=messages)
            for messages in conversations
        ],
        all_conversations=conversations,
        generators=[_generator(0, "one", [1]), _generator(1, "two", [2])],
        request_id="req-prefix",
        model_name="test-model",
        tokenizer=object(),
        request_metadata=RequestResponseMetadata(request_id="req-prefix"),
    )

    assert not isinstance(response, ErrorResponse)
    assert prefixes == [[1], [2]]


REASONING_PARSER = "kimi_k3"


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_batched_reasoning_wiring_matches_single_chat() -> None:
    """`/v1/chat/completions/batch` must hand the engine the same reasoning
    wiring as `/v1/chat/completions`.

    Both `reasoning_ended` and `reasoning_parser_kwargs` are carried on the
    request into `EngineCoreRequest`, where
    `StructuredOutputManager._get_reasoner()` rebuilds the request-local
    reasoning parser from the forwarded `chat_template_kwargs` -- "so the
    structured-output gate observes the same template kwargs used by the
    frontend". A divergence makes a template-kwarg-driven parser fall back to
    its default (`thinking` on) for a request that disabled thinking, so
    `is_reasoning_end()` keeps reporting False, the structured-output gate
    never opens, and the grammar is silently never applied.

    Both frontends run over one and the same model and renderer, so the only
    thing that can differ between the two calls is the serving code itself.
    """
    mock_model_config = MockModelConfig()
    shared_renderer = _build_renderer(mock_model_config)

    def _build_serving(cls):
        mock_engine = MagicMock(spec=AsyncLLM)
        mock_engine.model_config = mock_model_config
        mock_engine.errored = False
        mock_engine.input_processor = MagicMock()
        mock_engine.renderer = shared_renderer
        mock_engine.generate.side_effect = lambda *args, **kwargs: _generator(0, "ok")

        models = OpenAIServingModels(mock_engine, BASE_MODEL_PATHS)
        shared_renderer.set_chat_template_config(
            ChatTemplateConfig(chat_template=CHAT_TEMPLATE)
        )
        online_renderer = OnlineRenderer(
            model_config=mock_model_config,
            renderer=mock_engine.renderer,
            request_logger=None,
            reasoning_parser=REASONING_PARSER,
        )
        return mock_engine, cls(
            mock_engine,
            models,
            response_role="assistant",
            online_renderer=online_renderer,
            request_logger=None,
        )

    conversation = [{"role": "user", "content": "What is the capital of France?"}]
    chat_template_kwargs = {"enable_thinking": False}

    single_engine, single_serving = _build_serving(OpenAIServingChat)
    await single_serving.create_chat_completion(
        ChatCompletionRequest(
            model=MOCK_MODEL_NAME,
            messages=conversation,
            chat_template_kwargs=chat_template_kwargs,
        )
    )
    single_call = single_engine.generate.call_args_list[-1]

    batch_engine, batch_serving = _build_serving(OpenAIServingChatBatch)
    await batch_serving.create_batch_chat_completion(
        BatchChatCompletionRequest(
            model=MOCK_MODEL_NAME,
            messages=[conversation],
            chat_template_kwargs=chat_template_kwargs,
        )
    )
    batch_call = batch_engine.generate.call_args_list[-1]

    # Guard against a vacuous comparison: the reference path must be wired up.
    assert single_call.kwargs["reasoning_ended"] is not None
    assert single_call.kwargs["reasoning_parser_kwargs"] is not None

    assert batch_call.kwargs["reasoning_ended"] == single_call.kwargs["reasoning_ended"]
    assert (
        batch_call.kwargs["reasoning_parser_kwargs"]
        == single_call.kwargs["reasoning_parser_kwargs"]
    )

    # ...and the forwarded kwargs must actually turn thinking off for the
    # engine-side parser, i.e. the structured-output gate opens right away.
    engine_chat_template_kwargs = batch_call.kwargs["reasoning_parser_kwargs"][
        "chat_template_kwargs"
    ]
    reasoner = ReasoningParserManager.get_reasoning_parser(REASONING_PARSER)(
        tokenizer=batch_engine.renderer.tokenizer,
        chat_template_kwargs=engine_chat_template_kwargs,
    )
    assert reasoner.is_reasoning_end([]) is True
