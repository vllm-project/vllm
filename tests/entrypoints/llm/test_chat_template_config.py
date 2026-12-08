# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from dataclasses import replace
from pathlib import Path

import pytest

from tests.utils import create_new_process_for_each_test
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.sampling_params import SamplingParams

# =============================================================================
# Test helpers
# =============================================================================


def _make_template_config(template_path: Path) -> ChatTemplateConfig:
    template_path.write_text(
        "{{ messages[-1].content[0].text }} {{ suffix }}"
        "{% if add_generation_prompt %} assistant{% endif %}",
        encoding="utf-8",
    )
    return ChatTemplateConfig(
        chat_template=str(template_path),
        chat_template_content_format="openai",
        default_chat_template_kwargs={
            "suffix": "default",
            "add_generation_prompt": False,
            "continue_final_message": True,
        },
    )


def _call_chat(llm, messages, params: SamplingParams | None = None, **kwargs):
    if params is None:
        params = SamplingParams(max_tokens=1, temperature=0)
    (output,) = llm.chat(messages, params, **kwargs)
    return output


# =============================================================================
# Offline chat template defaults and request overrides
# =============================================================================


def test_legacy_template_with_chat_template_config(vllm_runner, tmp_path):
    template_path = tmp_path / "template.jinja"
    config = replace(
        _make_template_config(template_path),
        chat_template=None,
        default_chat_template_kwargs={
            "suffix": "default",
            "add_generation_prompt": None,
            "continue_final_message": "auto",
        },
    )
    with (
        pytest.warns(DeprecationWarning, match=r"LLM\(chat_template="),
        vllm_runner(
            "Qwen/Qwen3-0.6B",
            enforce_eager=True,
            chat_template=template_path,
            chat_template_config=config,
        ) as runner,
    ):
        llm = runner.llm
        messages = [{"role": "user", "content": "Hi"}]
        output = _call_chat(llm, messages)
        assert output.prompt_token_ids == llm.get_tokenizer().encode(
            "Hi default assistant", add_special_tokens=False
        )


@pytest.mark.skip_global_cleanup
class TestChatTemplateDefaultsAndOverrides:
    """Unset flags inherit defaults. Explicit request values take precedence."""

    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]

    @pytest.fixture(scope="class")
    def llm(self, vllm_runner, tmp_path_factory):
        template_path = tmp_path_factory.mktemp("chat_template") / "template.jinja"
        config = _make_template_config(template_path)
        with vllm_runner(
            "Qwen/Qwen3-0.6B", enforce_eager=True, chat_template_config=config
        ) as runner:
            yield weakref.proxy(runner.llm)

    def test_omitted_flags_use_configured_defaults(self, llm):
        output = _call_chat(llm, self.messages)
        assert output.prompt_token_ids == llm.get_tokenizer().encode(
            "Hello", add_special_tokens=False
        )

    @pytest.mark.parametrize("method", ["chat", "enqueue_chat"])
    def test_template_kwargs_override_configured_flags(self, llm, method):
        result = getattr(llm, method)(
            self.messages,
            SamplingParams(max_tokens=1, temperature=0),
            chat_template_kwargs={
                "add_generation_prompt": True,
                "continue_final_message": False,
            },
        )
        if method == "enqueue_chat":
            result = llm.wait_for_completion()
        (output,) = result
        assert output.prompt_token_ids == llm.get_tokenizer().encode(
            "Hello default assistant", add_special_tokens=False
        )

    def test_legacy_template_attribute_updates_chat_and_enqueue_chat(self, llm):
        original = llm.chat_template
        assert original is not None and "{{ suffix }}" in original
        template = "{{ messages[-1].content[0].text }} {{ suffix }} updated"
        try:
            llm.chat_template = template
            assert llm.chat_template == template
            output = _call_chat(llm, self.messages, continue_final_message=False)
            llm.enqueue_chat(
                self.messages,
                SamplingParams(max_tokens=1, temperature=0),
                continue_final_message=False,
            )
            (queued_output,) = llm.wait_for_completion()
            expected = llm.get_tokenizer().encode(
                "Hello default updated", add_special_tokens=False
            )
            assert output.prompt_token_ids == queued_output.prompt_token_ids == expected
        finally:
            llm.chat_template = original

    @pytest.mark.parametrize(
        "continue_final_message,expected",
        [
            pytest.param(None, "Hello", id="none-inherits-default"),
            pytest.param(False, "Hello default", id="false-overrides-default"),
        ],
    )
    def test_continuation_flag_distinguishes_unset_and_false(
        self, llm, continue_final_message, expected
    ):
        output = _call_chat(
            llm, self.messages, continue_final_message=continue_final_message
        )
        assert output.prompt_token_ids == llm.get_tokenizer().encode(
            expected, add_special_tokens=False
        )

    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            pytest.param(
                {"chat_template_kwargs": {"suffix": "auto"}},
                "Hello default",
                id="auto-inherits-default",
            ),
            pytest.param(
                {"chat_template_kwargs": {"suffix": None}},
                "Hello default",
                id="none-inherits-default",
            ),
            pytest.param(
                {"add_generation_prompt": True},
                "Hello default assistant",
                id="enable-generation-prompt",
            ),
            pytest.param(
                {"chat_template_kwargs": {"suffix": "override"}},
                "Hello override",
                id="override-template-kwarg",
            ),
        ],
    )
    def test_request_values_merge_with_template_defaults(self, llm, kwargs, expected):
        output = _call_chat(llm, self.messages, continue_final_message=False, **kwargs)
        assert output.prompt_token_ids == llm.get_tokenizer().encode(
            expected, add_special_tokens=False
        )

    def test_explicit_template_values_without_defaults_are_preserved(self, llm):
        output = _call_chat(
            llm,
            self.messages,
            chat_template="{{ value is none }} {{ mode | default('missing') }}",
            chat_template_kwargs={"value": None, "mode": "auto"},
            continue_final_message=False,
        )
        assert output.prompt_token_ids == llm.get_tokenizer().encode(
            "True auto", add_special_tokens=False
        )

    def test_template_tokenize_cannot_bypass_tokenization_kwargs(self, llm):
        output = _call_chat(
            llm,
            self.messages,
            continue_final_message=False,
            chat_template_kwargs={"tokenize": True},
            tokenization_kwargs={"do_lower_case": True},
        )
        assert output.prompt_token_ids == llm.get_tokenizer().encode(
            "hello default", add_special_tokens=False
        )

    @pytest.mark.parametrize("method", ["chat", "enqueue_chat"])
    def test_empty_template_uses_configured_template(self, llm, method):
        chat = getattr(llm, method)
        params = SamplingParams(max_tokens=1, temperature=0)
        result = chat(
            self.messages, params, chat_template="", continue_final_message=False
        )
        if method == "enqueue_chat":
            result = llm.wait_for_completion()
        (output,) = result
        assert output.prompt_token_ids == llm.get_tokenizer().encode(
            "Hello default", add_special_tokens=False
        )


# =============================================================================
# Thinking and sampling parameter isolation
# =============================================================================


class TestThinkingSamplingIsolation:
    """Thinking preserves special tokens only for the request that enables it."""

    @staticmethod
    @create_new_process_for_each_test("spawn")
    def test_reused_sampling_params_respect_disabled_thinking(vllm_runner):
        config = ChatTemplateConfig(
            default_chat_template_kwargs={"enable_thinking": True}
        )
        messages = [{"role": "user", "content": "Hi"}]

        with vllm_runner(
            "google/gemma-4-E2B-it",
            enforce_eager=True,
            language_model_only=True,
            chat_template_config=config,
        ) as runner:
            llm = runner.llm
            marker = "<|channel>"
            marker_id = llm.get_tokenizer().get_vocab()[marker]
            params = SamplingParams(
                max_tokens=1, temperature=0, allowed_token_ids=[marker_id]
            )

            with_thinking = _call_chat(llm, messages, params)
            without_thinking = _call_chat(
                llm, messages, params, chat_template_kwargs={"enable_thinking": False}
            )

            assert with_thinking.outputs[0].token_ids == [marker_id]
            assert without_thinking.outputs[0].token_ids == [marker_id]
            assert marker in with_thinking.outputs[0].text
            assert without_thinking.outputs[0].text == ""
