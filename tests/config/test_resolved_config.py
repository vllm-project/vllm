# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests of the settings that vLLM logs at startup and after model load.
Only config files are fetched, no weights."""

import json
from pathlib import Path

import pytest

from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs

MODEL = "vllm/tiny-random-LlamaForCausalLM"

pytestmark = pytest.mark.cpu_test  # apply to all tests in file


def test_summary_shows_the_resolved_settings():
    args = EngineArgs(model=MODEL, max_model_len=1024)
    summary = _logged_summary(args.create_engine_config())
    assert summary["model"] == MODEL
    assert summary["max_seq_len"] == 1024
    assert summary["hf_config"]["num_hidden_layers"] == 2
    assert summary["draft"] is None


def test_secrets_are_not_logged():
    """Only listed settings are logged, so secrets in nested configs are not."""
    secret = "SECRET-987654321"
    extra_config = {"s3_secret_access_key": secret}
    args = EngineArgs(
        model=MODEL, hf_token=secret, model_loader_extra_config=extra_config
    )
    vllm_config = args.create_engine_config()
    assert secret not in json.dumps(vllm_config.resolved_dict_summary(), default=str)
    assert secret not in str(vllm_config)


def test_summary_is_strict_json():
    """Mamba configs hold `inf` (e.g. `time_step_limit`), which `json.dumps()`
    writes as `Infinity`, which strict JSON parsers reject."""
    overrides = {"time_step_limit": [0.0, float("inf")]}
    args = EngineArgs(model=MODEL, hf_overrides=overrides)
    summary = args.create_engine_config().resolved_dict_summary()
    line = json.dumps(summary, default=str, allow_nan=False)
    assert json.loads(line)["hf_config"]["time_step_limit"] == [0.0, "inf"]


def test_unloadable_generation_config_is_named_as_the_reason(tmp_path: Path):
    """A typo in generation_config.json makes vLLM fall back to the model
    config without an error, so the source has to show it."""
    _write_model_dir_with_broken_generation_config(tmp_path)
    args = EngineArgs(model=MODEL, generation_config=str(tmp_path))
    defaults = args.create_engine_config().model_config.generation_defaults()
    source = defaults["generation_config_source"]
    assert source.startswith("model config (generation_config.json not loaded: ")
    assert "is not a valid JSON file" in source


def test_default_sampling_params_include_the_overrides():
    override = {"temperature": 0.5}
    args = EngineArgs(
        model=MODEL, generation_config="vllm", override_generation_config=override
    )
    defaults = args.create_engine_config().model_config.generation_defaults()
    assert defaults == {
        "generation_config_source": "vLLM defaults",
        "default_sampling_params": override,
    }


def _logged_summary(vllm_config: VllmConfig) -> dict:
    """The summary as a log reader gets it."""
    return json.loads(json.dumps(vllm_config.resolved_dict_summary(), default=str))


def _write_model_dir_with_broken_generation_config(path: Path) -> None:
    model_config = EngineArgs(model=MODEL).create_engine_config().model_config
    model_config.hf_config.save_pretrained(path)
    (path / "generation_config.json").write_text('{"temperature": 0.3,, "top_p": 1}')
