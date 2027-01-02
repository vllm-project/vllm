# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ObservabilityConfig validation."""

import logging
import subprocess
import sys

import pytest
from pydantic import ValidationError

from vllm.config.observability import ObservabilityConfig


def test_custom_histogram_buckets_default_none():
    assert ObservabilityConfig().custom_histogram_buckets is None


def test_custom_histogram_buckets_valid():
    config = ObservabilityConfig(
        custom_histogram_buckets={
            "request_latency": [0.01, 0.05, 0.1, 0.5],
            "time_to_first_token": [1, 2, 5],
        }
    )
    assert config.custom_histogram_buckets == {
        "request_latency": [0.01, 0.05, 0.1, 0.5],
        "time_to_first_token": [1.0, 2.0, 5.0],
    }


@pytest.mark.parametrize(
    ("buckets", "match"),
    [
        ({"bogus": [1.0, 2.0]}, "unknown bucket family 'bogus'"),
        ({"request_latency": []}, "must not be empty"),
        ({"request_latency": [0.0, 1.0]}, "must be finite and greater than 0"),
        ({"request_latency": [-1.0, 1.0]}, "must be finite and greater than 0"),
        (
            {"request_latency": [1.0, float("inf")]},
            "must be finite and greater than 0",
        ),
        ({"request_latency": [float("nan")]}, "must be finite and greater than 0"),
        ({"request_latency": [1.0, 1.0]}, "must be strictly increasing"),
        ({"request_latency": [2.0, 1.0]}, "must be strictly increasing"),
        ({"request_latency": [True, 2.0]}, "must be a number, not a boolean"),
        ({"request_latency": [False]}, "must be a number, not a boolean"),
        (
            {"request_latency": [1.0, 2.0], "request_tokens": [16, 8]},
            r"request_tokens.*must be strictly increasing",
        ),
    ],
)
def test_custom_histogram_buckets_rejects_invalid(buckets, match):
    """Each validation rule must name the field, the value, and the rule."""
    with pytest.raises(ValidationError, match=match):
        ObservabilityConfig(custom_histogram_buckets=buckets)


@pytest.mark.parametrize("bounds", [[0], [8, 8], [32, 8], [True]])
def test_ttft_uncached_prompt_token_bounds_reject_invalid_values(bounds):
    with pytest.raises(ValidationError, match="ttft_uncached_prompt_token_bounds"):
        ObservabilityConfig(ttft_uncached_prompt_token_bounds=bounds)


def test_enable_layerwise_nvtx_tracing_is_deprecated(caplog_vllm):
    msg = "enable_layerwise_nvtx_tracing is deprecated"
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        ObservabilityConfig()
        assert msg not in caplog_vllm.text
        ObservabilityConfig(enable_layerwise_nvtx_tracing=True)
    assert msg in caplog_vllm.text


def test_otlp_traces_endpoint_requires_opentelemetry():
    """A broken OpenTelemetry install must stop startup, not the first request."""
    code = (
        "import sys\n"
        "sys.modules['opentelemetry.exporter.otlp.proto.grpc'] = None\n"
        "from vllm.config.observability import ObservabilityConfig\n"
        "ObservabilityConfig(otlp_traces_endpoint='http://localhost:4317')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "OpenTelemetry is not available" in result.stderr, result.stderr


def test_log_model_inspection_default_and_deprecated_env(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    monkeypatch.delenv("VLLM_LOG_MODEL_INSPECTION", raising=False)
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        assert ObservabilityConfig().log_model_inspection is False
    assert "VLLM_LOG_MODEL_INSPECTION" not in caplog_vllm.text

    caplog_vllm.clear()
    monkeypatch.setenv("VLLM_LOG_MODEL_INSPECTION", "1")
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        cfg = ObservabilityConfig()
    assert cfg.log_model_inspection is True
    assert "VLLM_LOG_MODEL_INSPECTION" in caplog_vllm.text
    assert "v0.38.0" in caplog_vllm.text
    assert "--log-model-inspection" in caplog_vllm.text

    # Explicit True takes precedence over env=0 without emitting a warning.
    caplog_vllm.clear()
    monkeypatch.setenv("VLLM_LOG_MODEL_INSPECTION", "0")
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        cfg_explicit = ObservabilityConfig(log_model_inspection=True)
    assert cfg_explicit.log_model_inspection is True
    assert "VLLM_LOG_MODEL_INSPECTION" not in caplog_vllm.text

    # Explicit env=0 with default False emits deprecation warning and stays False.
    caplog_vllm.clear()
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        cfg_zero = ObservabilityConfig()
    assert cfg_zero.log_model_inspection is False
    assert "VLLM_LOG_MODEL_INSPECTION" in caplog_vllm.text

    # CLI wiring via EngineArgs.
    monkeypatch.delenv("VLLM_LOG_MODEL_INSPECTION", raising=False)
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args(["--log-model-inspection"])
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.create_observability_config().log_model_inspection is True


def test_log_model_inspection_base_loader_uses_config_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog_vllm,
    disable_log_dedup,
):
    import torch.nn as nn

    from vllm.config import VllmConfig
    from vllm.model_executor.model_loader.base_loader import log_model_inspection

    model = nn.Linear(2, 2)
    monkeypatch.delenv("VLLM_LOG_MODEL_INSPECTION", raising=False)

    cfg_off = VllmConfig(observability_config=ObservabilityConfig())
    with caplog_vllm.at_level(logging.INFO, logger="vllm"):
        log_model_inspection(model, cfg_off)
    assert "vLLM model structure:" not in caplog_vllm.text

    caplog_vllm.clear()
    cfg_on = VllmConfig(
        observability_config=ObservabilityConfig(log_model_inspection=True)
    )
    with caplog_vllm.at_level(logging.INFO, logger="vllm"):
        log_model_inspection(model, cfg_on)
    assert "vLLM model structure:" in caplog_vllm.text
    assert "VLLM_LOG_MODEL_INSPECTION" not in caplog_vllm.text

    # 1-arg call remains backward-compatible for out-of-tree loaders.
    caplog_vllm.clear()
    monkeypatch.setenv("VLLM_LOG_MODEL_INSPECTION", "1")
    with caplog_vllm.at_level(logging.INFO, logger="vllm"):
        log_model_inspection(model)
    assert "vLLM model structure:" in caplog_vllm.text
    assert "VLLM_LOG_MODEL_INSPECTION" in caplog_vllm.text
