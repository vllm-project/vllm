# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2E test for `thinking_token_budget` with `--reasoning-parser deepseek_v3`.

A separate module because `test_thinking_token_budget.py` already keeps two
servers alive at once, and a third would not fit next to them.
"""

import pytest

from tests.entrypoints.e2e.openai.chat_completion.test_thinking_token_budget import (
    MESSAGES,
    MODEL_NAME,
    REASONING_END_STR,
    REASONING_START_STR,
    THINK_BUDGET,
    _count_reasoning_decode_token_ids_between_markers,
)
from tests.utils import RemoteOpenAIServer
from vllm.tokenizers import get_tokenizer


@pytest.fixture(scope="module")
def server():
    # No --reasoning-config: the budget token ids must come from the parser.
    args = [
        "--reasoning-parser",
        "deepseek_v3",
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.4",
        "--no-async-scheduling",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
async def test_deepseek_v3_parser_enforces_thinking_token_budget(server):
    """deepseek_v3 yields the budget's <think>/</think> ids without
    `--reasoning-config`, so a thinking request's budget is enforced
    instead of rejected (#49379)."""
    async with server.get_async_client() as client:
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=MESSAGES,
            max_tokens=100,
            temperature=0,
            extra_body={
                "thinking_token_budget": THINK_BUDGET,
                "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )

    tokenizer = get_tokenizer(tokenizer_name=MODEL_NAME)
    start_ids = tokenizer.encode(REASONING_START_STR, add_special_tokens=False)
    end_ids = tokenizer.encode(REASONING_END_STR, add_special_tokens=False)
    full_ids = response.prompt_token_ids + response.choices[0].token_ids
    n_reason = _count_reasoning_decode_token_ids_between_markers(
        full_ids, start_ids, end_ids
    )
    assert n_reason == THINK_BUDGET
