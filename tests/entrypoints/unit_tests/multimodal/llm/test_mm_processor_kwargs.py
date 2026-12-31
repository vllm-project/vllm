# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.config_utils import create_test_vllm_config
from vllm import LLM, SamplingParams
from vllm.entrypoints.common.offline import OfflineInferenceMixin
from vllm.inputs import TextPrompt, tokens_input
from vllm.outputs import RequestOutput
from vllm.renderers import ChatParams, RawMMParams
from vllm.renderers.chat_utils import ChatCompletionMessageParam, ChatTemplateConfig
from vllm.renderers.hf import HfRenderer


def _make_mock_llm() -> LLM:
    llm = object.__new__(LLM)
    llm.model_config = SimpleNamespace(
        runner_type="generate", enable_prompt_embeds=False
    )
    return llm


def test_generate_forwards_mm_processor_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"num_crops": 4}
    sampling_params = SamplingParams(max_tokens=1)

    _run_completion = Mock(return_value=["ok"])
    monkeypatch.setattr(llm, "_run_completion", _run_completion)

    outputs = llm.generate(
        "prompt",
        sampling_params=sampling_params,
        mm_processor_kwargs=mm_processor_kwargs,
    )

    assert outputs == ["ok"]
    assert _run_completion.call_args.kwargs["mm_processor_kwargs"] == (
        mm_processor_kwargs
    )


def test_enqueue_forwards_mm_processor_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"do_resize": False}
    sampling_params = SamplingParams(max_tokens=1)

    _add_completion_requests = Mock(return_value=["req-0"])
    monkeypatch.setattr(llm, "_add_completion_requests", _add_completion_requests)

    request_ids = llm.enqueue(
        "prompt",
        sampling_params=sampling_params,
        use_tqdm=False,
        mm_processor_kwargs=mm_processor_kwargs,
    )

    assert request_ids == ["req-0"]
    assert _add_completion_requests.call_args.kwargs["mm_processor_kwargs"] == (
        mm_processor_kwargs
    )


def test_chat_forwards_mm_processor_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"do_pan_and_scan": True}
    sampling_params = SamplingParams(max_tokens=1)
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "hello"}]

    _run_chat = Mock(return_value=["ok"])
    monkeypatch.setattr(llm, "_run_chat", _run_chat)

    outputs = llm.chat(
        messages,
        sampling_params=sampling_params,
        mm_processor_kwargs=mm_processor_kwargs,
    )

    assert outputs == ["ok"]
    assert _run_chat.call_args.kwargs["mm_processor_kwargs"] == mm_processor_kwargs


def test_enqueue_chat_forwards_mm_processor_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"do_pan_and_scan": True}
    sampling_params = SamplingParams(max_tokens=1)
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "hello"}]

    _add_chat_requests = Mock(return_value=["req-0"])
    monkeypatch.setattr(llm, "_add_chat_requests", _add_chat_requests)

    request_ids = llm.enqueue_chat(
        messages,
        sampling_params=sampling_params,
        use_tqdm=False,
        mm_processor_kwargs=mm_processor_kwargs,
    )

    assert request_ids == ["req-0"]
    assert _add_chat_requests.call_args.kwargs["mm_processor_kwargs"] == (
        mm_processor_kwargs
    )


def test_run_chat_forwards_mm_processor_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"num_crops": 8}
    sampling_params = SamplingParams(max_tokens=1)
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "hello"}]
    sentinel_output = ["done"]

    _add_chat_requests = Mock()
    monkeypatch.setattr(llm, "_add_chat_requests", _add_chat_requests)
    _run_engine = Mock(return_value=sentinel_output)
    monkeypatch.setattr(llm, "_run_engine", _run_engine)

    outputs = llm._run_chat(
        messages=messages,
        params=sampling_params,
        output_type=RequestOutput,
        use_tqdm=False,
        mm_processor_kwargs=mm_processor_kwargs,
    )

    assert outputs == sentinel_output
    assert _add_chat_requests.call_args.kwargs["mm_processor_kwargs"] == (
        mm_processor_kwargs
    )


def test_run_completion_forwards_mm_processor_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"min_pixels": 4 * 28 * 28}
    sampling_params = SamplingParams(max_tokens=1)
    sentinel_output = ["done"]

    _add_completion_requests = Mock()
    monkeypatch.setattr(llm, "_add_completion_requests", _add_completion_requests)
    _run_engine = Mock(return_value=sentinel_output)
    monkeypatch.setattr(llm, "_run_engine", _run_engine)

    outputs = llm._run_completion(
        prompts=["prompt"],
        params=sampling_params,
        output_type=RequestOutput,
        use_tqdm=False,
        mm_processor_kwargs=mm_processor_kwargs,
    )

    assert outputs == sentinel_output
    assert _add_completion_requests.call_args.kwargs["mm_processor_kwargs"] == (
        mm_processor_kwargs
    )


# =========================================================================
# Offline request batches
# =========================================================================
class _BatchRecorder(OfflineInferenceMixin):
    def __init__(self, renderer: HfRenderer):
        self.renderer = renderer
        self.llm_engine = Mock(spec_set=["abort_request"])
        self.mm_params: list[RawMMParams | None] = []

    def _record_prompt(self, text, mm_params):
        self.mm_params.append(mm_params)
        return [tokens_input([1], prompt=text)]

    def _preprocess_cmpl(self, prompts, tokenization_kwargs=None, *, mm_params=None):
        (prompt,) = prompts
        return self._record_prompt(prompt, mm_params)

    def _preprocess_chat(
        self,
        conversations,
        chat_params=None,
        tokenization_kwargs=None,
        *,
        mm_params=None,
    ):
        (conversation,) = conversations
        return self._record_prompt(conversation[0]["content"], mm_params)

    def _add_request(self, prompt, params, lora_request=None, priority=0):
        return prompt["prompt"]


def _call_add_requests(recorder, chat, processor):
    prompts = ["first", "second"]
    kwargs = dict(
        params=SamplingParams(max_tokens=1),
        use_tqdm=False,
        mm_processor_kwargs=processor,
    )
    if chat:
        messages = [[{"role": "user", "content": text}] for text in prompts]
        return recorder._add_chat_requests(messages, **kwargs)
    return recorder._add_completion_requests(prompts, **kwargs)


class TestOfflineRequestBatch:
    """Chat and completion share one set of processor overrides per batch."""

    @pytest.fixture(scope="class")
    def batch_renderer(self):
        renderer = HfRenderer(create_test_vllm_config(), tokenizer=None)
        yield renderer
        renderer.shutdown()

    @pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
    @pytest.mark.parametrize(
        "processor",
        [None, {}, {"do_resize": False, "max_dynamic_patch": 4}],
        ids=["unset", "empty", "explicit"],
    )
    def test_batch_preserves_order_and_reuses_mm_params(
        self, batch_renderer, chat, processor
    ):
        recorder = _BatchRecorder(batch_renderer)
        expected = RawMMParams(
            mm_processor_kwargs=None if processor is None else processor.copy()
        )
        request_ids = _call_add_requests(recorder, chat, processor)

        assert request_ids == ["first", "second"]
        assert processor == expected.mm_processor_kwargs
        first, second = recorder.mm_params
        assert first == expected
        assert first is second


# =========================================================================
# Prompt preprocessing
# =========================================================================
def test_preprocess_cmpl_applies_mm_processor_kwargs_to_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"num_crops": 8}
    prompt: TextPrompt = {"prompt": "<image>", "multi_modal_data": {"image": object()}}

    renderer = Mock()
    renderer.default_cmpl_tok_params = Mock()
    renderer.default_cmpl_tok_params.with_kwargs.return_value = "tok-params"
    renderer.render_cmpl.return_value = ["engine-input"]
    llm.renderer = renderer

    monkeypatch.setattr(
        "vllm.entrypoints.common.offline.parse_model_prompt",
        lambda _model_config, parsed_prompt: parsed_prompt,
    )

    outputs = llm._preprocess_cmpl(
        [prompt],
        mm_params=RawMMParams(mm_processor_kwargs=mm_processor_kwargs),
    )

    assert outputs == ["engine-input"]
    renderer.render_cmpl.assert_called_once_with(
        [prompt],
        "tok-params",
        mm_params=RawMMParams(mm_processor_kwargs=mm_processor_kwargs),
    )


def test_preprocess_cmpl_keeps_prompt_mm_processor_kwargs_when_no_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _make_mock_llm()
    prompt: TextPrompt = {
        "prompt": "<image>",
        "multi_modal_data": {"image": object()},
        "mm_processor_kwargs": {"num_crops": 2},
    }

    renderer = Mock()
    renderer.default_cmpl_tok_params = Mock()
    renderer.default_cmpl_tok_params.with_kwargs.return_value = "tok-params"
    renderer.render_cmpl.return_value = ["engine-input"]
    llm.renderer = renderer

    monkeypatch.setattr(
        "vllm.entrypoints.common.offline.parse_model_prompt",
        lambda _model_config, parsed_prompt: parsed_prompt,
    )

    outputs = llm._preprocess_cmpl([prompt])

    assert outputs == ["engine-input"]
    renderer.render_cmpl.assert_called_once_with(
        [prompt],
        "tok-params",
        mm_params=None,
    )


@pytest.mark.parametrize("mm_processor_kwargs", [None, {"num_crops": 8}])
def test_preprocess_chat_passes_processor_kwargs_in_mm_params(mm_processor_kwargs):
    llm = _make_mock_llm()
    messages: list[list[ChatCompletionMessageParam]] = [
        [{"role": "user", "content": "Describe this image."}]
    ]
    renderer = Mock()
    renderer.default_chat_tok_params.with_kwargs.return_value = "tok-params"
    renderer.render_chat.return_value = (messages, ["engine-input"])
    llm.renderer = renderer
    params = ChatParams()
    mm_params = RawMMParams(mm_processor_kwargs=mm_processor_kwargs)

    inputs = llm._preprocess_chat(messages, params, mm_params=mm_params)
    assert inputs == ["engine-input"]
    renderer.render_chat.assert_called_once_with(
        messages, params, "tok-params", mm_params=mm_params
    )


def test_preprocess_chat_defaults_add_special_tokens_to_false() -> None:
    # Matches `ChatCompletionRequest.add_special_tokens` on the server.
    llm = _make_mock_llm()
    messages: list[list[ChatCompletionMessageParam]] = [
        [{"role": "user", "content": "hi"}]
    ]

    renderer = Mock(chat_template_config=ChatTemplateConfig())
    renderer.tokenizer = object()
    renderer.default_chat_tok_params = Mock()
    renderer.default_chat_tok_params.with_kwargs.return_value = "tok-params"
    renderer.render_chat.return_value = (messages, ["engine-input"])
    llm.renderer = renderer

    llm._preprocess_chat(messages)

    renderer.default_chat_tok_params.with_kwargs.assert_called_once_with(
        add_special_tokens=False
    )


def test_preprocess_chat_tokenization_kwargs_override_add_special_tokens() -> None:
    llm = _make_mock_llm()
    messages: list[list[ChatCompletionMessageParam]] = [
        [{"role": "user", "content": "hi"}]
    ]

    renderer = Mock(chat_template_config=ChatTemplateConfig())
    renderer.tokenizer = object()
    renderer.default_chat_tok_params = Mock()
    renderer.default_chat_tok_params.with_kwargs.return_value = "tok-params"
    renderer.render_chat.return_value = (messages, ["engine-input"])
    llm.renderer = renderer

    llm._preprocess_chat(
        messages,
        tokenization_kwargs={"add_special_tokens": True, "truncate_prompt_tokens": 8},
    )

    renderer.default_chat_tok_params.with_kwargs.assert_called_once_with(
        add_special_tokens=True, truncate_prompt_tokens=8
    )


@pytest.fixture(scope="module")
def llava_llm():
    from vllm.config import ModelConfig, VllmConfig
    from vllm.tokenizers import cached_tokenizer_from_config

    # A real multimodal model (Llama tokenizer, BOS=1) so that the real
    # processor default (`add_special_tokens=True`) is in play. Only
    # config/tokenizer/processor files are fetched, no weights.
    model_config = ModelConfig(model="llava-hf/llava-1.5-7b-hf", max_model_len=128)
    renderer = HfRenderer(
        VllmConfig(model_config=model_config),
        cached_tokenizer_from_config(model_config),
    )
    assert renderer.default_chat_tok_params.add_special_tokens is True

    llm = _make_mock_llm()
    # `_preprocess_cmpl` parses prompts against the real model config.
    llm.model_config = model_config
    llm.renderer = renderer
    return llm


class TestChatAddSpecialTokensDefault:
    """`LLM.chat()` renders the chat template to text and then tokenizes it.
    The multimodal processor default is `add_special_tokens=True`, so a
    template that emits `bos_token` used to get a second BOS from the
    tokenizer. `_preprocess_chat` now defaults `add_special_tokens=False`
    like the online chat API does (`ChatCompletionRequest`), unless the
    caller overrides it via `tokenization_kwargs`.
    """

    # Mirrors the Gemma 3 chat template and the bundled deepseek_vl2 /
    # deepseek_ocr templates, whose rendered output starts with the BOS token.
    BOS_TEMPLATE = (
        "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"
    )
    MESSAGES = [[{"role": "user", "content": "hi"}]]

    def _chat_token_ids(self, llm, **kwargs):
        (engine_input,) = llm._preprocess_chat(
            self.MESSAGES,
            ChatParams(
                chat_template=self.BOS_TEMPLATE,
                chat_template_kwargs=dict(tokenize=False, add_generation_prompt=False),
            ),
            **kwargs,
        )
        return engine_input["prompt_token_ids"]

    def test_chat_does_not_duplicate_template_bos(self, llava_llm):
        bos = llava_llm.renderer.tokenizer.bos_token_id
        prompt_token_ids = self._chat_token_ids(llava_llm)

        assert prompt_token_ids[0] == bos
        assert prompt_token_ids.count(bos) == 1

    def test_chat_matches_online_chat_api(self, llava_llm):
        from vllm.renderers.params import TokenizeParams

        # `ChatCompletionRequest.add_special_tokens` defaults to `False`.
        online_tok_params = TokenizeParams(
            max_total_tokens=llava_llm.renderer.model_config.max_model_len,
            add_special_tokens=False,
        )
        chat_params = ChatParams(
            chat_template=self.BOS_TEMPLATE,
            chat_template_kwargs=dict(tokenize=False, add_generation_prompt=False),
        )
        _, (online_input,) = llava_llm.renderer.render_chat(
            self.MESSAGES, chat_params, online_tok_params
        )

        assert self._chat_token_ids(llava_llm) == online_input["prompt_token_ids"]

    def test_explicit_tokenization_kwargs_override_default(self, llava_llm):
        bos = llava_llm.renderer.tokenizer.bos_token_id
        prompt_token_ids = self._chat_token_ids(
            llava_llm, tokenization_kwargs={"add_special_tokens": True}
        )

        assert prompt_token_ids.count(bos) == 2

    def test_generate_keeps_processor_default(self, llava_llm):
        # Raw prompts have no chat template to emit BOS, so `LLM.generate()`
        # must keep letting the tokenizer add it.
        bos = llava_llm.renderer.tokenizer.bos_token_id
        (engine_input,) = llava_llm._preprocess_cmpl(["hi"])

        assert engine_input["prompt_token_ids"][0] == bos
