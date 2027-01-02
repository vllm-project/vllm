# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Param2-Embedding: vLLM vs the reference implementation in the HF repo.

Queries are encoded as `BOS + "<instruction>: " + text` and only the text
tokens are pooled (`pool_start`); documents are encoded without an instruction.
"""

import pytest
import torch

from vllm import PoolingParams
from vllm.inputs import TokensPrompt

from ...utils import check_embeddings_close

MODEL = "bharatgenai/Param2-Embedding-1.4B"
INSTRUCTION = "Retrieve text based on user query:"
QUERIES = [
    "What is the capital of India?",
    "भारत की राजधानी क्या है?",
    "இந்தியாவின் தேசிய விலங்கு எது?",
]
DOCUMENTS = [
    "New Delhi is the capital of India.",
    "नई दिल्ली भारत की राजधानी है।",
    "புலி இந்தியாவின் தேசிய விலங்கு.",
    "Mumbai is the capital of Maharashtra.",
]


def _with_instruction(tokenizer, text: str) -> tuple[list[int], int]:
    ids = [tokenizer.bos_token_id] + tokenizer(
        f"{INSTRUCTION} {text}", add_special_tokens=False
    ).input_ids
    n_text = len(tokenizer(text, add_special_tokens=False).input_ids)
    return ids, len(ids) - n_text


@pytest.fixture(scope="module")
def hf_embeddings():
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL, trust_remote_code=True, dtype=torch.bfloat16
    )
    model = model.to("cuda").eval()
    with torch.inference_mode():
        queries = model.encode(QUERIES, tokenizer, instruction=INSTRUCTION)
        documents = model.encode(DOCUMENTS, tokenizer)
    del model
    torch.accelerator.empty_cache()
    return queries.tolist(), documents.tolist()


def test_param2_embedding(vllm_runner, hf_embeddings) -> None:
    hf_queries, hf_documents = hf_embeddings

    with vllm_runner(
        MODEL, runner="pooling", max_model_len=512, enforce_eager=True
    ) as vllm_model:
        llm = vllm_model.get_llm()
        tokenizer = llm.get_tokenizer()

        prompts, params = [], []
        for query in QUERIES:
            ids, pool_start = _with_instruction(tokenizer, query)
            prompts.append(TokensPrompt(prompt_token_ids=ids))
            params.append(PoolingParams(extra_kwargs={"pool_start": pool_start}))
        vllm_queries = [
            out.outputs.embedding for out in llm.embed(prompts, pooling_params=params)
        ]
        vllm_documents = vllm_model.embed(DOCUMENTS)

        half = llm.embed(DOCUMENTS[:1], pooling_params=PoolingParams(dimensions=1024))
        assert len(half[0].outputs.embedding) == 1024

    check_embeddings_close(
        embeddings_0_lst=hf_queries,
        embeddings_1_lst=vllm_queries,
        name_0="hf",
        name_1="vllm",
        tol=1e-2,
    )
    check_embeddings_close(
        embeddings_0_lst=hf_documents,
        embeddings_1_lst=vllm_documents,
        name_0="hf",
        name_1="vllm",
        tol=1e-2,
    )
