# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from vllm import LLM, SamplingParams
from vllm.inputs import TextPrompt
from vllm.outputs import RequestOutput
from vllm.renderers import ChatParams
from vllm.renderers.chat_utils import ChatCompletionMessageParam, ChatTemplateConfig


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


def test_add_completion_requests_forwards_mm_processor_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"max_dynamic_patch": 4}
    sampling_params = SamplingParams(max_tokens=1)

    _params_to_seq = Mock(return_value=[sampling_params])
    monkeypatch.setattr(llm, "_params_to_seq", _params_to_seq)
    _lora_request_to_seq = Mock(return_value=[None])
    monkeypatch.setattr(llm, "_lora_request_to_seq", _lora_request_to_seq)
    _priority_to_seq = Mock(return_value=[0])
    monkeypatch.setattr(llm, "_priority_to_seq", _priority_to_seq)
    _preprocess_cmpl_one = Mock(return_value={"prompt_token_ids": [1]})
    monkeypatch.setattr(llm, "_preprocess_cmpl_one", _preprocess_cmpl_one)

    captured_prompts = []

    def fake_render_and_add_requests(*, prompts, **_kwargs):
        captured_prompts.extend(prompts)
        return ["req-0"]

    _render_and_add_requests = Mock(side_effect=fake_render_and_add_requests)
    monkeypatch.setattr(llm, "_render_and_add_requests", _render_and_add_requests)

    request_ids = llm._add_completion_requests(
        prompts=["prompt"],
        params=sampling_params,
        use_tqdm=False,
        mm_processor_kwargs=mm_processor_kwargs,
    )

    assert request_ids == ["req-0"]
    _preprocess_cmpl_one.assert_called_once_with(
        "prompt",
        None,
        mm_processor_kwargs=mm_processor_kwargs,
    )
    assert captured_prompts == [{"prompt_token_ids": [1]}]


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
        mm_processor_kwargs=mm_processor_kwargs,
    )

    assert outputs == ["engine-input"]
    renderer.render_cmpl.assert_called_once_with(
        [prompt],
        "tok-params",
        prompt_extras={"mm_processor_kwargs": mm_processor_kwargs},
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
        prompt_extras=None,
    )


def test_preprocess_chat_applies_mm_processor_kwargs_to_renderer() -> None:
    llm = _make_mock_llm()
    mm_processor_kwargs = {"num_crops": 8}
    messages: list[list[ChatCompletionMessageParam]] = [
        [{"role": "user", "content": "Describe this image."}]
    ]

    renderer = Mock(chat_template_config=ChatTemplateConfig())
    renderer.tokenizer = object()
    renderer.default_chat_tok_params = Mock()
    renderer.default_chat_tok_params.with_kwargs.return_value = "tok-params"
    renderer.render_chat.return_value = (messages, ["engine-input"])
    llm.renderer = renderer

    outputs = llm._preprocess_chat(
        messages,
        ChatParams(mm_processor_kwargs=mm_processor_kwargs),
    )

    assert outputs == ["engine-input"]
    call_args = renderer.render_chat.call_args
    assert call_args.args[0] == messages
    assert call_args.args[1].mm_processor_kwargs == mm_processor_kwargs
    assert call_args.args[2] == "tok-params"
    assert call_args.kwargs["prompt_extras"] == {
        "mm_processor_kwargs": mm_processor_kwargs
    }


def test_preprocess_chat_omits_mm_processor_kwargs_when_no_override() -> None:
    llm = _make_mock_llm()
    messages: list[list[ChatCompletionMessageParam]] = [
        [{"role": "user", "content": "Describe this image."}]
    ]

    renderer = Mock(chat_template_config=ChatTemplateConfig())
    renderer.tokenizer = object()
    renderer.default_chat_tok_params = Mock()
    renderer.default_chat_tok_params.with_kwargs.return_value = "tok-params"
    renderer.render_chat.return_value = (messages, ["engine-input"])
    llm.renderer = renderer

    outputs = llm._preprocess_chat(messages, ChatParams())

    assert outputs == ["engine-input"]
    call_args = renderer.render_chat.call_args
    assert call_args.args[0] == messages
    assert call_args.args[1].mm_processor_kwargs is None
    assert call_args.args[2] == "tok-params"
    assert call_args.kwargs["prompt_extras"] is None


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
    from vllm.renderers.hf import HfRenderer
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


def test_generate_merges_call_and_prompt_mm_processor_kwargs(vllm_runner) -> None:
    def image_prompt(max_pixels: int) -> TextPrompt:
        return TextPrompt(
            prompt="<|vision_start|><|image_pad|><|vision_end|>Describe.",
            multi_modal_data={"image": Image.new("RGB", (448, 448))},
            mm_processor_kwargs={"max_pixels": max_pixels},
        )

    with vllm_runner(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        max_model_len=2048,
        max_num_seqs=2,
        enforce_eager=True,
        load_format="dummy",
        limit_mm_per_prompt={"image": 1, "video": 0},
    ) as runner:
        image_pad = runner.llm.get_tokenizer().convert_tokens_to_ids("<|image_pad|>")
        outputs = runner.llm.generate(
            [image_prompt(4 * 28 * 28), image_prompt(9 * 28 * 28)],
            SamplingParams(max_tokens=1),
            mm_processor_kwargs={"do_convert_rgb": True},
        )

    assert [output.prompt_token_ids.count(image_pad) for output in outputs] == [4, 9]
