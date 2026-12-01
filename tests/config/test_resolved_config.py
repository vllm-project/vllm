# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests of the resolved config logged after model load.
Only config files are fetched, no weights."""

import json
from pathlib import Path
from typing import Any

import pytest

from vllm.engine.arg_utils import EngineArgs
from vllm.resolved_config import WorkerBackends, resolved_config_json

MODEL = "hmellor/tiny-random-LlamaForCausalLM"
ATTENTION = {"kind": "attention", "backend": "FLASH_ATTN", "count": 2}
BACKENDS: WorkerBackends = {"target": [ATTENTION]}

pytestmark = pytest.mark.cpu_test  # apply to all tests in file


def test_covers_config_generation_config_and_backends():
    config: dict = resolved(EngineArgs(model=MODEL))
    model_config = config["vllm_config"]["model_config"]
    assert model_config["model"] == MODEL
    assert model_config["hf_text_config"]["num_hidden_layers"] == 2
    assert config["vllm_config"]["parallel_config"]["tensor_parallel_size"] == 1
    source = f"generation_config.json of {MODEL}"
    assert config["generation_config"]["source"] == source
    assert config["backends"] == BACKENDS


def test_unloadable_generation_config_is_named_as_the_reason(tmp_path: Path):
    """A typo in generation_config.json makes vLLM fall back to the model
    config without an error, so the source has to show it."""
    write_model_dir_with_broken_generation_config(tmp_path)
    args = EngineArgs(model=MODEL, generation_config=str(tmp_path))
    source = resolved(args)["generation_config"]["source"]
    assert source.startswith("model config (generation_config.json not loaded: ")
    assert "is not a valid JSON file" in source


def test_generation_config_vllm_is_named_as_the_source():
    args = EngineArgs(model=MODEL, generation_config="vllm")
    assert resolved(args)["generation_config"]["source"] == "vLLM defaults"


def resolved(args: EngineArgs) -> dict[str, Any]:
    """The resolved config as a log reader gets it."""
    return json.loads(resolved_config_json(args.create_engine_config(), BACKENDS))


def write_model_dir_with_broken_generation_config(path: Path) -> None:
    model_config = EngineArgs(model=MODEL).create_engine_config().model_config
    model_config.hf_config.save_pretrained(path)
    (path / "generation_config.json").write_text('{"temperature": 0.3,, "top_p": 1}')
