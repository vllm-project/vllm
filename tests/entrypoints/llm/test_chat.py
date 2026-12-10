# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref

import numpy as np
import pytest

from tests.utils import create_new_process_for_each_test
from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.sampling_params import SamplingParams


@pytest.fixture(scope="function")
def text_llm(vllm_runner):
    with vllm_runner(
        "meta-llama/Llama-3.2-1B-Instruct", enforce_eager=True, seed=0
    ) as runner:
        # pytest caches yielded fixtures until after teardown, so use a proxy to
        # avoid retaining the LLM while VllmRunner.__exit__ releases ROCm memory.
        yield weakref.proxy(runner.llm)


@pytest.fixture(scope="function")
def llm_for_failure_test(vllm_runner):
    """Fixture for testing issue #26081.
    Uses a small max_model_len to easily trigger length errors.
    """
    with vllm_runner(
        "meta-llama/Llama-3.2-1B-Instruct",
        enforce_eager=True,
        seed=0,
        max_model_len=128,
        disable_log_stats=True,
    ) as runner:
        # pytest caches yielded fixtures until after teardown, so use a proxy to
        # avoid retaining the LLM while VllmRunner.__exit__ releases ROCm memory.
        yield weakref.proxy(runner.llm)


def test_chat(text_llm):
    prompt1 = "Explain the concept of entropy."
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": prompt1},
    ]
    outputs = text_llm.chat(messages)
    assert len(outputs) == 1


def test_multi_chat(text_llm):
    prompt1 = "Explain the concept of entropy."
    prompt2 = "Explain what among us is."

    conversation1 = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": prompt1},
    ]

    conversation2 = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": prompt2},
    ]

    messages = [conversation1, conversation2]

    outputs = text_llm.chat(messages)
    assert len(outputs) == 2


def test_chat_priority(text_llm):
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "Explain the concept of entropy."},
    ]

    # A single value is applied to every conversation.
    outputs = text_llm.chat(messages, priority=1)
    assert len(outputs) == 1

    outputs = text_llm.chat([messages, messages], priority=[0, 1])
    assert len(outputs) == 2

    # Exception raised, if the length of priority does not match the length of
    # conversations
    with pytest.raises(VLLMValidationError):
        text_llm.chat([messages, messages], priority=[0])


def test_llm_chat_tokenization_no_double_bos(text_llm):
    """LLM.chat() should not add special tokens when using chat templates.
    Check we get a single BOS token for llama chat.
    """
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "Hello!"},
    ]
    outputs = text_llm.chat(messages)
    assert len(outputs) == 1

    prompt_token_ids = outputs[0].prompt_token_ids
    assert prompt_token_ids is not None

    bos_token = text_llm.get_tokenizer().bos_token_id

    # Ensure we have a single BOS
    assert prompt_token_ids[0] == bos_token
    assert prompt_token_ids[1] != bos_token, "Double BOS"


@pytest.fixture(scope="function")
def thinking_llm(vllm_runner):
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        max_model_len=4096,
        enforce_eager=True,
        seed=0,
    ) as runner:
        # pytest caches yielded fixtures until after teardown, so use a proxy to
        # avoid retaining the LLM while VllmRunner.__exit__ releases ROCm memory.
        yield weakref.proxy(runner.llm)


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_chat_extra_kwargs(thinking_llm, enable_thinking):
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "What is 1+1?"},
    ]

    outputs = thinking_llm.chat(
        messages,
        chat_template_kwargs={"enable_thinking": enable_thinking},
    )
    assert len(outputs) == 1

    prompt_token_ids = outputs[0].prompt_token_ids
    assert prompt_token_ids is not None

    think_id = thinking_llm.get_tokenizer().get_vocab()["<think>"]

    if enable_thinking:
        assert think_id not in prompt_token_ids
    else:
        # The chat template includes dummy thinking process
        assert think_id in prompt_token_ids


@create_new_process_for_each_test("spawn")
def test_chat_reused_sampling_params_preserve_special_token_setting(vllm_runner):
    messages = [{"role": "user", "content": "Hi"}]
    with vllm_runner(
        "google/gemma-4-E2B-it",
        enforce_eager=True,
        language_model_only=True,
        max_model_len=1024,
    ) as runner:
        marker = "<|channel>"
        marker_id = runner.llm.get_tokenizer().get_vocab()[marker]
        params = SamplingParams(
            max_tokens=1, temperature=0, allowed_token_ids=[marker_id]
        )
        for enable_thinking, expected_text in ((True, marker), (False, "")):
            (output,) = runner.llm.chat(
                messages,
                params,
                chat_template_kwargs={"enable_thinking": enable_thinking},
            )
            (completion,) = output.outputs
            assert completion.token_ids == [marker_id]
            assert completion.text == expected_text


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


def test_chat_batch_failure_cleanup(llm_for_failure_test):
    """Tests that if a batch call to llm.chat() fails mid-way
    (e.g., due to one invalid prompt), the requests that
    were already enqueued are properly aborted and do not
    pollute the queue for subsequent calls.
    (Fixes Issue #26081)
    """
    llm = llm_for_failure_test
    valid_msg = [{"role": "user", "content": "Hello"}]
    long_text = "This is a very long text to test the error " * 50
    invalid_msg = [{"role": "user", "content": long_text}]

    batch_1 = [valid_msg, valid_msg, invalid_msg]
    batch_2 = [valid_msg, valid_msg]
    sampling_params = SamplingParams(temperature=0, max_tokens=10)

    with pytest.raises(VLLMValidationError, match="maximum context length is"):
        llm.chat(batch_1, sampling_params=sampling_params)
    assert llm.llm_engine.get_num_unfinished_requests() == 0

    outputs_2 = llm.chat(batch_2, sampling_params=sampling_params)
    assert len(outputs_2) == len(batch_2)
    assert llm.llm_engine.get_num_unfinished_requests() == 0
