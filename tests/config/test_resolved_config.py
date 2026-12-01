# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests of the resolved config logged after model load.
Only config files are fetched, no weights."""

import json
from pathlib import Path
from typing import Any

import pytest

from vllm.engine.arg_utils import EngineArgs
from vllm.resolved_config import (
    WorkerBackends,
    _to_json,
    merge_pipeline_stages,
    resolved_config_json,
)
from vllm.transformers_utils.configs.speculators.base import SpeculatorsConfig

MODEL = "vllm/tiny-random-LlamaForCausalLM"
ATTENTION = {"kind": "attention", "backend": "FLASH_ATTN", "n_layers": 2}
BACKENDS: WorkerBackends = {"target": [ATTENTION]}

pytestmark = pytest.mark.cpu_test  # apply to all tests in file


def test_covers_config_generation_config_and_backends():
    config: dict = resolved(EngineArgs(model=MODEL))
    model_config = config["vllm_config"]["model_config"]
    assert model_config["model"] == MODEL
    assert model_config["hf_text_config"]["num_hidden_layers"] == 2
    assert model_config["runner_type"] == "generate"  # set outside the fields
    assert config["vllm_config"]["parallel_config"]["tensor_parallel_size"] == 1
    source = f"generation_config.json of {MODEL}"
    assert config["generation_config_source"] == source
    assert config["backends"] == BACKENDS


def test_unloadable_generation_config_is_named_as_the_reason(tmp_path: Path):
    """A typo in generation_config.json makes vLLM fall back to the model
    config without an error, so the source has to show it."""
    write_model_dir_with_broken_generation_config(tmp_path)
    args = EngineArgs(model=MODEL, generation_config=str(tmp_path))
    source = resolved(args)["generation_config_source"]
    assert source.startswith("model config (generation_config.json not loaded: ")
    assert "is not a valid JSON file" in source


def test_quantization_config_shows_its_settings():
    """It has no readable repr, and holds slotted dataclasses."""
    args = EngineArgs(model=MODEL, quantization="fp8")
    quant_config = resolved(args)["vllm_config"]["quant_config"]
    assert quant_config["type"] == "OnlineQuantizationConfig"


def test_speculator_settings_outside_the_dataclass_fields_are_logged():
    """A speculators config keeps the draft model's settings outside its
    dataclass fields. Leaving them out would look like a missing RoPE config."""
    config = SpeculatorsConfig.from_pretrained("RedHatAI/Qwen3-32B-speculator.eagle3")
    logged = json.loads(json.dumps(config, default=_to_json))
    assert logged["rope_parameters"]["rope_theta"] == 1000000


def test_pipeline_stages_are_added_up():
    """Each stage holds some layers, and the draft model is on the last one."""
    first_stage: WorkerBackends = {"target": [ATTENTION]}
    last_stage: WorkerBackends = {"target": [ATTENTION], "draft": [ATTENTION]}
    per_worker = [first_stage, first_stage, last_stage, last_stage]  # TP=2
    merged = merge_pipeline_stages(per_worker, pp_size=2)
    assert merged == {"target": [{**ATTENTION, "n_layers": 4}], "draft": [ATTENTION]}


def resolved(args: EngineArgs) -> dict[str, Any]:
    """The resolved config as a log reader gets it."""
    return json.loads(resolved_config_json(args.create_engine_config(), BACKENDS))


def write_model_dir_with_broken_generation_config(path: Path) -> None:
    model_config = EngineArgs(model=MODEL).create_engine_config().model_config
    model_config.hf_config.save_pretrained(path)
    (path / "generation_config.json").write_text('{"temperature": 0.3,, "top_p": 1}')
