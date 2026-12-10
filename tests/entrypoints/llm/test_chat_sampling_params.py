# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from tests.utils import create_new_process_for_each_test
from vllm.sampling_params import SamplingParams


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
