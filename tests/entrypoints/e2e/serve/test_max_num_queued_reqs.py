# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import openai
import pytest

from tests.utils import RemoteOpenAIServer

# Both the Python and the Rust frontends serve this model.
MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"
MAX_NUM_QUEUED_REQS = 2


@pytest.fixture(scope="module")
def queued_reqs_server():
    args = [
        "--dtype",
        "float16",
        "--max-model-len",
        "512",
        "--enforce-eager",
        "--max-num-queued-reqs",
        str(MAX_NUM_QUEUED_REQS),
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_n_above_max_num_queued_reqs_is_a_400(queued_reqs_server, stream):
    """A request too large for the limit can never be admitted, so it is a
    client error, not the 503 that clients and load balancers retry."""
    client = queued_reqs_server.get_async_client()
    # Seeded, not greedy: both frontends reject n > 1 with temperature 0.
    with pytest.raises(openai.BadRequestError, match="more than --max-num-queued-reqs"):
        await client.completions.create(
            model=MODEL_NAME,
            prompt="Hello",
            n=MAX_NUM_QUEUED_REQS + 1,
            max_tokens=5,
            seed=0,
            stream=stream,
        )


def test_request_within_the_limit_is_served(queued_reqs_server):
    """The limit alone does not reject a request that fits an idle server."""
    client = queued_reqs_server.get_client()
    completion = client.completions.create(
        model=MODEL_NAME, prompt="Hello", n=MAX_NUM_QUEUED_REQS, max_tokens=5, seed=0
    )
    assert len(completion.choices) == MAX_NUM_QUEUED_REQS
