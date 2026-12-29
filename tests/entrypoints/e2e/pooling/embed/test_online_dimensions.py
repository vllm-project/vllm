# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run `pytest tests/entrypoints/openai/test_embedding_dimensions.py`."""

import numpy as np
import openai
import pybase64 as base64
import pytest

from tests.conftest import HfRunner
from tests.models.language.pooling.embed_utils import (
    float_embeddings,
    run_embedding_correctness_test,
)
from tests.models.utils import EmbedModelInfo, check_embeddings_close
from tests.utils import ROCM_EXTRA_ARGS, RemoteOpenAIServer
from vllm.entrypoints.pooling.embed.protocol import EmbeddingResponse

MODELS = [
    EmbedModelInfo("vllm/multilingual-e5-small", is_matryoshka=False),
    EmbedModelInfo(
        "Snowflake/snowflake-arctic-embed-m-v1.5",
        is_matryoshka=True,
        matryoshka_dimensions=[256],
    ),
]


@pytest.fixture(scope="module", params=MODELS)
def model_info(request):
    return request.param


@pytest.fixture(scope="module", params=["bfloat16"])
def dtype(request):
    return request.param


@pytest.fixture(scope="module")
def server(model_info, dtype: str):
    args = [
        "--runner",
        "pooling",
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        dtype,
        "--enforce-eager",
        "--max-model-len",
        "512",
    ] + ROCM_EXTRA_ARGS

    if model_info.name == "Snowflake/snowflake-arctic-embed-m-v1.5":
        # Manually enable Matryoshka Embeddings
        args.extend(["--hf_overrides", '{"matryoshka_dimensions":[256]}'])

    with RemoteOpenAIServer(model_info.name, args) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def hf_model(hf_runner, model_info, dtype: str):
    with hf_runner(
        model_info.name, dtype=dtype, is_sentence_transformer=True
    ) as hf_model:
        yield hf_model


@pytest.mark.asyncio
async def test_matryoshka(
    model_info: EmbedModelInfo, server: RemoteOpenAIServer, hf_model: HfRunner
):
    client = server.get_async_client()

    prompts = ["The chef prepared a delicious meal."]
    if model_info.is_matryoshka:
        prompts.append("The train crossed a narrow bridge.")
    else:
        prompts *= 3

    async def make_request_and_correctness_test(dimensions):
        embedding_response = await client.embeddings.create(
            model=model_info.name,
            input=prompts,
            dimensions=dimensions if dimensions is not None else openai.omit,
            encoding_format="float",
        )
        embeddings = EmbeddingResponse.model_validate(
            embedding_response.model_dump(mode="json")
        )

        assert embeddings.id is not None
        assert len(embeddings.data) == len(prompts)
        assert len(embeddings.data[0].embedding) > 0
        assert embeddings.usage.completion_tokens == 0
        assert embeddings.usage.prompt_tokens > 0
        assert embeddings.usage.total_tokens > 0

        if dimensions is not None:
            assert len(embeddings.data[0].embedding) == dimensions

        vllm_outputs = float_embeddings(embeddings)
        run_embedding_correctness_test(hf_model, prompts, vllm_outputs, dimensions)

        if dimensions is not None:
            encoded = await client.embeddings.create(
                model=model_info.name,
                input=prompts,
                dimensions=dimensions,
                encoding_format="base64",
            )
            decoded = []
            for index, item in enumerate(encoded.data):
                assert item.index == index
                assert isinstance(item.embedding, str)
                row = np.frombuffer(base64.b64decode(item.embedding), dtype=np.float32)
                assert len(row) == dimensions
                decoded.append(row.tolist())
            check_embeddings_close(
                embeddings_0_lst=vllm_outputs,
                embeddings_1_lst=decoded,
                name_0="float",
                name_1="base64",
            )

    if model_info.is_matryoshka:
        valid_dimensions: list[int | None] = [None]
        if model_info.matryoshka_dimensions is not None:
            valid_dimensions += model_info.matryoshka_dimensions[:2]

        # Request the default size last to catch dimensions leaking across requests.
        for dimensions in reversed(valid_dimensions):
            await make_request_and_correctness_test(dimensions)

        invalid_dimensions: list[int | None] = [-1]
        if model_info.matryoshka_dimensions is not None:
            assert 5 not in model_info.matryoshka_dimensions
            invalid_dimensions.append(5)

        for dimensions in invalid_dimensions:
            with pytest.raises(openai.BadRequestError):
                await make_request_and_correctness_test(dimensions)

    else:
        for dimensions in [None]:
            await make_request_and_correctness_test(dimensions)

        for dimensions in [-1, 16]:
            with pytest.raises(openai.BadRequestError):
                await make_request_and_correctness_test(dimensions)
