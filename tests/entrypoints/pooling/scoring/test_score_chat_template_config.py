# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import numpy as np
import pytest

from tests.utils import create_new_process_for_each_test
from vllm import PoolingParams
from vllm.renderers.chat_utils import ChatTemplateConfig

MODEL_NAME = "vllm/Qwen3-Reranker-0.6B-seq-cls"


@create_new_process_for_each_test("spawn")
def test_score_uses_constructor_template_config(vllm_runner):
    query = "What is the capital of France?"
    document = "The capital of France is Paris."
    config = ChatTemplateConfig(
        chat_template="{{ prefix | join(' ') }} {{ messages | tojson }}",
        chat_template_content_format="openai",
        default_chat_template_kwargs={"prefix": ["Rerank"]},
    )
    expected_prompt = "Rerank " + json.dumps(
        [
            {"role": "query", "content": [{"type": "text", "text": query}]},
            {"role": "document", "content": [{"type": "text", "text": document}]},
        ]
    )
    with vllm_runner(
        MODEL_NAME, enforce_eager=True, chat_template_config=config
    ) as runner:
        (scored,) = runner.llm.score(
            query,
            document,
            tokenization_kwargs={"add_special_tokens": False},
            use_tqdm=False,
        )
        assert scored.prompt_token_ids == runner.llm.get_tokenizer().encode(
            expected_prompt, add_special_tokens=False
        )
        (scored,) = runner.llm.score(
            query,
            document,
            pooling_params=PoolingParams(
                extra_kwargs={
                    "chat_template_kwargs": {"prefix": np.array([1, 2])}
                }
            ),
            tokenization_kwargs={"add_special_tokens": False},
            use_tqdm=False,
        )
        assert scored.prompt_token_ids == runner.llm.get_tokenizer().encode(
            expected_prompt.replace("Rerank", "1 2", 1), add_special_tokens=False
        )


@create_new_process_for_each_test("spawn")
def test_score_rejects_invalid_constructor_content_format(vllm_runner):
    config = ChatTemplateConfig(
        chat_template="{{ messages[0].content }} {{ messages[1].content }}",
        chat_template_content_format="opneai",  # type: ignore[arg-type]
    )
    with vllm_runner(
        MODEL_NAME, enforce_eager=True, chat_template_config=config
    ) as runner:
        with pytest.raises(ValueError, match="chat_template_content_format must be"):
            runner.llm.score("query", "document", use_tqdm=False)
