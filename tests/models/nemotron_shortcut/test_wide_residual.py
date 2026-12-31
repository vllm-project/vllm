# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wide-residual ports compute their factors once, at load, with the
values the per-forward sigmoids gave."""

import pytest
import torch

from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.nemotron_shortcut.nvidia.model import (
    NemotronShortcutWideResidualConnection,
    NemotronShortcutWideResidualRead,
)
from vllm.utils.torch_utils import set_default_torch_dtype

from .utils import make_config


@pytest.mark.cpu_test
def test_bf16_model_preserves_fp32_gate_logits():
    config = make_config()
    # These distinct checkpoint logits both round to 1 in BF16.
    logits = torch.tensor([1.0, 1.001], dtype=torch.float32)
    with set_default_torch_dtype(torch.bfloat16):
        read = NemotronShortcutWideResidualRead(config)
        conn = NemotronShortcutWideResidualConnection(config)
        ports = torch.nn.ModuleList([read, conn])
        weights = ((name, logits) for name, _ in ports.named_parameters())
        AutoWeightsLoader(ports).load_weights(weights)
        finalize_model_weights(ports)

    for param in ports.parameters():
        torch.testing.assert_close(param, logits, rtol=0, atol=0)
    factors = logits.sigmoid()
    assert torch.equal(read.factors, factors)
    assert torch.equal(conn.read_factors, factors)
    assert torch.equal(conn.write_factors, 2.0 * factors)
    retention = 1.0 - conn.retention_max_forget * (-logits).sigmoid()
    assert torch.equal(conn.retention_factors, retention)


def _loaded(module: torch.nn.Module) -> torch.nn.Module:
    torch.manual_seed(0)
    for param in module.parameters():
        param.data.normal_(std=3.0)
    module.process_weights_after_loading()
    return module


@pytest.mark.parametrize("learned_retention", [True, False])
def test_write_uses_the_per_forward_factors(learned_retention):
    config = make_config(wide_residual_learned_retention=learned_retention)
    conn = _loaded(NemotronShortcutWideResidualConnection(config))
    streams = torch.randn(5, conn.num_streams * 16)
    update = torch.randn(5, 16)

    expected = streams.unflatten(-1, (conn.num_streams, -1))
    if learned_retention:
        retention = 1.0 - conn.retention_max_forget * torch.sigmoid(
            -conn.retention_logit.float()
        )
        expected = expected * retention.unsqueeze(-1)
    write = 2.0 * torch.sigmoid(conn.write_logit.float())
    expected = torch.addcmul(expected, update.unsqueeze(-2), write.unsqueeze(-1))
    assert torch.equal(conn.write(streams, update), expected.flatten(-2))


@torch.inference_mode()
def test_read_uses_the_per_forward_factors():
    read = _loaded(NemotronShortcutWideResidualRead(make_config()))
    streams = torch.randn(5, read.num_streams * 16)

    factors = torch.sigmoid(read.logit.float())
    expected = torch.matmul(factors, streams.unflatten(-1, (read.num_streams, -1)))
    assert torch.equal(read(streams), expected)
