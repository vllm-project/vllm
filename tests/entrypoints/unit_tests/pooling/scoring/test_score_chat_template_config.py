# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

from vllm import PoolingParams
from vllm.renderers.chat_utils import ChatTemplateConfig

MODEL_NAME = "vllm/Qwen3-Reranker-0.6B-seq-cls"


def test_score_uses_constructor_template_config(vllm_runner):
    query = "What is the capital of France?"
    document = "The capital of France is Paris."
    config = ChatTemplateConfig(
        chat_template=(
            "{{ prefix | join(' ') }} {{ messages | tojson }}"
            "{% if add_generation_prompt %}assistant:{% endif %}"
        ),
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
        runner.llm.chat_template = (
            "Updated {{ prefix | join(' ') }} {{ messages | tojson }}"
        )
        (scored,) = runner.llm.score(
            query,
            document,
            pooling_params=PoolingParams(
                extra_kwargs={"chat_template_kwargs": {"prefix": [1, 2]}}
            ),
            tokenization_kwargs={"add_special_tokens": False},
            use_tqdm=False,
        )
        assert scored.prompt_token_ids == runner.llm.get_tokenizer().encode(
            "Updated " + expected_prompt.replace("Rerank", "1 2", 1),
            add_special_tokens=False,
        )
        template = "Nested {{ prefix | join(' ') }} {{ messages | tojson }}"
        (scored,) = runner.llm.score(
            query,
            document,
            pooling_params=PoolingParams(
                extra_kwargs={"chat_template_kwargs": {"chat_template": template}}
            ),
            tokenization_kwargs={"add_special_tokens": False},
            use_tqdm=False,
        )
        assert scored.prompt_token_ids == runner.llm.get_tokenizer().encode(
            "Nested " + expected_prompt, add_special_tokens=False
        )
