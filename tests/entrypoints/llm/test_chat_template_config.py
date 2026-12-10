# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from tests.utils import create_new_process_for_each_test
from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.sampling_params import SamplingParams


@create_new_process_for_each_test("spawn")
def test_chat_uses_constructor_template_config(vllm_runner, tmp_path):
    template = tmp_path / "chat.jinja"
    template.write_text(
        "{{ messages[-1].content[0].text }} {{ suffix | join(' ') }}",
        encoding="utf-8",
    )
    config = ChatTemplateConfig(
        chat_template=template,
        chat_template_content_format="openai",
        default_chat_template_kwargs={"suffix": ["default"]},
    )
    with vllm_runner(
        "Qwen/Qwen3-0.6B", enforce_eager=True, chat_template_config=config
    ) as runner:
        messages = [{"role": "user", "content": "Hi"}]
        params = SamplingParams(temperature=0, max_tokens=1)
        (default_output,) = runner.llm.chat(messages, params)
        runner.llm.enqueue_chat(
            messages,
            params,
            chat_template_kwargs={"suffix": np.array(["explicit", "override"])},
        )
        (override_output,) = runner.llm.wait_for_completion()
        tokenizer = runner.llm.get_tokenizer()
        assert default_output.prompt_token_ids == tokenizer.encode(
            "Hi default", add_special_tokens=False
        )
        assert override_output.prompt_token_ids == tokenizer.encode(
            "Hi explicit override", add_special_tokens=False
        )


@create_new_process_for_each_test("spawn")
def test_chat_rejects_invalid_template_options(vllm_runner):
    with vllm_runner("Qwen/Qwen3-0.6B", enforce_eager=True) as runner:
        messages = [{"role": "user", "content": "Hi"}]
        params = SamplingParams(temperature=0, max_tokens=1)
        for chat in (runner.llm.chat, runner.llm.enqueue_chat):
            with pytest.raises(VLLMValidationError, match="Please use None"):
                chat(messages, params, chat_template="auto")
            with pytest.raises(
                ValueError, match="chat_template_content_format must be"
            ):
                chat(
                    messages,
                    params,
                    chat_template_content_format="opneai",  # type: ignore[arg-type]
                )
