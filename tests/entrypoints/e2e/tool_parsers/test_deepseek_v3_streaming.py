# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import httpx
import pytest
import pytest_asyncio
from transformers import LlamaConfig

from tests.entrypoints.e2e.scale_out.derender.utils import stream_chat_derender
from vllm.tokenizers import get_tokenizer

pytestmark = pytest.mark.skip_rust_frontend(
    "does not support /v1/chat/completions/derender"
)

TOKENIZER = "deepseek-ai/DeepSeek-V3"
MODEL = "test-model"


@pytest_asyncio.fixture
async def client(tmp_path):
    from tests.utils import RemoteOpenAIServer

    # Derender replays fixed tokens, so only the tokenizer needs to match.
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=129280,
    ).save_pretrained(tmp_path)
    args = [
        "--host",
        "127.0.0.1",
        "--served-model-name",
        MODEL,
        "--tokenizer",
        TOKENIZER,
        "--load-format",
        "dummy",
        "--enforce-eager",
        "--kernel-config.enable_jit_warmup",
        "false",
        "--max-num-seqs",
        "2",
        "--kv-cache-memory-bytes",
        str(64 << 20),
        "--enable-scale-out",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "deepseek_v3",
    ]
    with RemoteOpenAIServer(
        str(tmp_path), args, env_dict={"VLLM_USE_RUST_FRONTEND": "0"}
    ) as server:
        async with httpx.AsyncClient(
            base_url=server.url_root, timeout=60, trust_env=False
        ) as client:
            yield client


@pytest.mark.asyncio
async def test_literal_call_begin_in_streamed_arguments(client):
    tokenizer = get_tokenizer(TOKENIZER)
    prompt = "Write a note."
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [{"type": "function", "function": {"name": "write_file"}}],
        "tool_choice": "auto",
        "skip_special_tokens": False,
    }
    # Split the literal marker so it is emitted as ordinary tokens.
    parts = [
        (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>write_file\n"
            '```json\n{"text": "before <｜'
        ),
        'tool▁call▁begin｜> after"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    ]
    ids = [
        token
        for part in parts
        for token in tokenizer.encode(part, add_special_tokens=False)
    ]
    result = await stream_chat_derender(
        client, ids, [1] * len(ids), request, len(prompt_ids), prompt_ids
    )
    (call,) = result["tool_calls"]
    assert call["name"] == "write_file"
    assert json.loads(call["arguments"]) == {
        "text": "before <｜tool▁call▁begin｜> after"
    }
    assert result["finish_reason"] == "tool_calls"
