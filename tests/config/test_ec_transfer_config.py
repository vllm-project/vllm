# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ECTransferConfig checks that depend on the model config."""

from unittest.mock import MagicMock

import pytest
import torch

from vllm.config.ec_transfer import ECTransferConfig

pytestmark = pytest.mark.cpu_test


def _model_config(dtype=torch.float16, input_embeds_size=8):
    model_config = MagicMock()
    model_config.dtype = dtype
    model_config.get_inputs_embeds_size.return_value = input_embeds_size
    return model_config


def _ec_config(
    extra_config: dict, connector: str = "ECCPUConnector"
) -> ECTransferConfig:
    return ECTransferConfig(
        ec_connector=connector,
        ec_role="ec_both",
        ec_connector_extra_config=extra_config,
    )


@pytest.mark.parametrize(
    ("extra_config", "match"),
    [
        ({}, "must be specified"),
        ({"ec_cpu_bytes": None}, "integer byte count"),
        ({"ec_cpu_bytes": "64.5"}, "integer byte count"),
        ({"ec_cpu_bytes": 64.5}, "integer byte count"),
        ({"ec_cpu_bytes": 0}, "must be positive"),
        ({"ec_cpu_bytes": -64}, "must be positive"),
        # Width 8 x fp16 = one 16-byte block, so 15 bytes cannot hold one.
        ({"ec_cpu_bytes": 15}, "smaller than one encoder block"),
    ],
)
def test_verify_rejects_invalid_ec_cpu_bytes(extra_config, match):
    with pytest.raises(ValueError, match=match):
        _ec_config(extra_config).verify_with_model_config(_model_config())


@pytest.mark.parametrize("cpu_bytes", [16, 64, "1024"])
def test_verify_accepts_usable_ec_cpu_bytes(cpu_bytes):
    _ec_config({"ec_cpu_bytes": cpu_bytes}).verify_with_model_config(_model_config())


def test_verify_uses_model_dtype_for_the_minimum_block_size():
    # Width 8 x fp32 = 32 bytes, so 31 bytes cannot hold one block.
    with pytest.raises(ValueError, match="smaller than one encoder block"):
        _ec_config({"ec_cpu_bytes": 31}).verify_with_model_config(
            _model_config(dtype=torch.float32)
        )


def test_verify_requires_ec_cpu_bytes_for_tiering():
    # ECTieringConnector always builds the ECCPUScheduler and its CPU region.
    with pytest.raises(ValueError, match="must be specified"):
        _ec_config({}, connector="ECTieringConnector").verify_with_model_config(
            _model_config()
        )


def test_verify_ignores_connectors_that_do_not_read_ec_cpu_bytes():
    _ec_config(
        {"ec_cpu_bytes": 15}, connector="ECExampleConnector"
    ).verify_with_model_config(_model_config())
