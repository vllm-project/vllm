# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 checkpoints whose tokenizer EOS differs from the ChatML turn end."""

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from tests.utils import RemoteOpenAIServer
from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf

MODEL = "Qwen/Qwen3.5-0.8B"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    src = Path(download_weights_from_hf(MODEL, None, allow_patterns=["*"]))
    path = tmp_path_factory.mktemp("qwen35_chatml")
    # Keep the original weights and template, but use document EOS as on a
    # continued-pretraining checkpoint.
    for file in src.iterdir():
        if file.name not in ("tokenizer_config.json", "generation_config.json"):
            (path / file.name).symlink_to(file)
    cfg = json.loads((src / "tokenizer_config.json").read_text())
    cfg["eos_token"] = "<|endoftext|>"
    (path / "tokenizer_config.json").write_text(json.dumps(cfg))
    tok = AutoTokenizer.from_pretrained(path)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    assert end is not None and end != tok.eos_token_id
    args = [
        "--served-model-name",
        MODEL,
        "--reasoning-parser",
        "qwen3",
        "--tool-call-parser",
        "qwen3_coder",
        "--enable-auto-tool-choice",
        "--override-generation-config",
        '{"stop_token_ids":[43]}',
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "2",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.4",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
    ]
    with RemoteOpenAIServer(str(path), args) as remote:
        yield remote, end


@pytest.mark.parametrize(
    "token,ignore_eos,expected_tokens",
    [
        pytest.param(
            None,
            False,
            1,
            marks=pytest.mark.skip_rust_frontend(
                "Rust does not add the Qwen3.5 ChatML turn stop when EOS differs"
            ),
        ),
        (None, True, 3),
        (42, False, 1),
        pytest.param(
            43,
            False,
            1,
            marks=pytest.mark.skip_rust_frontend(
                "Rust does not merge server stop_token_ids with request stops"
            ),
        ),
    ],
    ids=["turn-end", "ignore-eos", "request-stop", "server-stop"],
)
def test_qwen35_turn_stop(server, token, ignore_eos, expected_tokens):
    remote, end = server
    with remote.get_client() as client:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0,
            max_tokens=3,
            extra_body={
                "allowed_token_ids": [end if token is None else token],
                "stop_token_ids": [42],
                "ignore_eos": ignore_eos,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
    assert response.choices[0].finish_reason == (
        "stop" if expected_tokens == 1 else "length"
    )
    assert response.usage.completion_tokens == expected_tokens
