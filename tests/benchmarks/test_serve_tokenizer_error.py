# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests the error surfaced by `vllm bench serve` when the tokenizer cannot be
initialized.

When `--model` is the name the server was started with (a `--served-model-name`
alias, or a local checkpoint path that does not exist on the benchmark host),
the benchmark client falls back to `--model` as the tokenizer id. The raw
Hugging Face error then only says "Repo id must be in the form ..." and gives
no hint about `--tokenizer`.
"""

import argparse
import asyncio
from unittest.mock import patch

import pytest

import vllm.benchmarks.serve as serve_module


def _args() -> argparse.Namespace:
    """Minimal Namespace covering the arguments main_async reads before the
    tokenizer is initialized."""
    return argparse.Namespace(
        max_concurrency=None,
        seed=0,
        plot_timeline=False,
        ramp_up_strategy=None,
        label=None,
        base_url="http://127.0.0.1:8000",
        endpoint="/v1/chat/completions",
        host="127.0.0.1",
        port=8000,
        header=None,
        insecure=False,
        model="qwen3-Omni",
        served_model_name="qwen3-Omni",
        skip_tokenizer_init=False,
        tokenizer=None,
        tokenizer_mode="auto",
        trust_remote_code=False,
    )


def test_tokenizer_error_points_to_tokenizer_option() -> None:
    args = _args()
    hf_error = OSError(
        "Repo id must be in the form 'repo_name' or 'namespace/repo_name': "
        "'qwen3-Omni'. Use `repo_type` argument if needed."
    )

    with patch.object(serve_module, "get_tokenizer", side_effect=hf_error):
        with pytest.raises(ValueError, match="--tokenizer") as exc_info:
            asyncio.run(serve_module.main_async(args))

    message = str(exc_info.value)
    assert "qwen3-Omni" in message
    # The original Hugging Face error must stay in the exception chain.
    assert isinstance(exc_info.value.__cause__, OSError)


def test_tokenizer_error_keeps_explicit_tokenizer_id() -> None:
    args = _args()
    args.model = "/home/serve-only/Qwen3-Omni"
    args.tokenizer = "/host/models/Qwen3-Omni"
    hf_error = OSError("No such file or directory")

    with patch.object(
        serve_module, "get_tokenizer", side_effect=hf_error
    ) as mocked:
        with pytest.raises(ValueError, match="/host/models/Qwen3-Omni"):
            asyncio.run(serve_module.main_async(args))

    mocked.assert_called_once()
    assert mocked.call_args.args[0] == "/host/models/Qwen3-Omni"
