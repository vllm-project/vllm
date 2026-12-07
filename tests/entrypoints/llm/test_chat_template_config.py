# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.sampling_params import SamplingParams


def test_chat_uses_template_config_defaults(vllm_runner, tmp_path):
    template_path = tmp_path / "chat_template.jinja"
    template_path.write_text(
        "{{ messages[-1].content[0].text }} {{ suffix }}"
        "{% if mode == 'auto' %} auto{% endif %}"
        "{% if marker is none %} none{% endif %}"
        "{% if add_generation_prompt %} assistant{% endif %}",
        encoding="utf-8",
    )
    config = ChatTemplateConfig(
        chat_template=template_path,
        chat_template_content_format="openai",
        default_chat_template_kwargs={
            "suffix": "default",
            "mode": "manual",
            "marker": "default",
            "add_generation_prompt": False,
            "continue_final_message": True,
        },
    )
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]
    sampling_params = SamplingParams(max_tokens=1, temperature=0)

    with vllm_runner(
        "Qwen/Qwen3-0.6B", enforce_eager=True, chat_template_config=config
    ) as runner:
        llm = runner.llm
        tokenizer = llm.get_tokenizer()
        for kwargs, expected in [
            ({}, "Hello"),
            ({"continue_final_message": False}, "Hello default"),
            (
                {
                    "continue_final_message": False,
                    "chat_template_kwargs": {"mode": "auto", "marker": None},
                },
                "Hello default auto none",
            ),
            (
                {
                    "add_generation_prompt": True,
                    "continue_final_message": False,
                    "chat_template_kwargs": {"suffix": "override"},
                },
                "Hello override assistant",
            ),
        ]:
            (output,) = llm.chat(messages, sampling_params, **kwargs)
            assert output.prompt_token_ids == tokenizer.encode(
                expected, add_special_tokens=False
            )

        for chat in (llm.chat, llm.enqueue_chat):
            with pytest.raises(
                VLLMValidationError, match="decoder prompt cannot be empty"
            ):
                chat(
                    messages,
                    sampling_params,
                    chat_template="",
                    continue_final_message=False,
                )


def test_chat_template_thinking_does_not_change_sampling_params(vllm_runner):
    config = ChatTemplateConfig(default_chat_template_kwargs={"enable_thinking": True})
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

        (with_thinking,) = llm.chat(messages, params)
        (without_thinking,) = llm.chat(
            messages, params, chat_template_kwargs={"enable_thinking": False}
        )

        assert with_thinking.outputs[0].token_ids == [marker_id]
        assert without_thinking.outputs[0].token_ids == [marker_id]
        assert marker in with_thinking.outputs[0].text
        assert without_thinking.outputs[0].text == ""
