# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend isolation and wide residual behavior for Mistral Large 5."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral import mistral_large5
from vllm.models.mistral.mistral_large5.amd.wide_residual import WideResidualConnection


@pytest.mark.parametrize("rocm,backend", [(True, "amd"), (False, "nvidia")])
def test_model_and_quantization_dispatch(monkeypatch, rocm, backend):
    imported = []
    model, draft, quant, bf16_quant = [object() for _ in range(4)]
    quant_key = "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
    bf16_key = "mistral_bf16_mxfp4_mxfp8_routed_experts"

    def fake_import(name, package):
        assert package == mistral_large5.__name__
        imported.append(name)
        return {
            f".{backend}.model": SimpleNamespace(
                MistralLarge5ForCausalLM=model,
                MistralLarge5ForConditionalGeneration=model,
            ),
            f".{backend}.mtp": SimpleNamespace(MistralLarge5MTP=draft),
            f".{backend}.mxfp4_routed_experts": SimpleNamespace(
                ML5_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION=quant_key,
                ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION=bf16_key,
                MistralModelOptMxfp4Mxfp8RoutedExpertsConfig=quant,
                MistralBf16Mxfp4Mxfp8RoutedExpertsConfig=bf16_quant,
            ),
        }[name]

    monkeypatch.setattr(mistral_large5.current_platform, "is_rocm", lambda: rocm)
    monkeypatch.setattr(mistral_large5, "import_module", fake_import)
    assert mistral_large5.MistralLarge5ForCausalLM is model
    assert mistral_large5.MistralLarge5ForConditionalGeneration is model
    assert mistral_large5.MistralLarge5MTP is draft
    assert mistral_large5.get_routed_experts_quant_config(quant_key) is quant
    assert mistral_large5.get_routed_experts_quant_config(bf16_key) is bf16_quant
    assert len(imported) == 5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wide_residual_writes_each_stream(dtype):
    connection = WideResidualConnection(num_residuals=3, max_forget=0.1)
    with torch.no_grad():
        connection.read_logit.copy_(torch.tensor([-1.0, 0.0, 1.0]))
        connection.write_logit.copy_(torch.tensor([0.5, 1.0, -0.5]))
        connection.retention_logit.copy_(torch.tensor([2.0, -1.0, 0.0]))
    streams = torch.arange(24, dtype=dtype).reshape(2, 3, 4)
    update = torch.tensor([[2, -3, 4, -5], [6, 7, -8, 9]], dtype=dtype)

    retention = (1 - 0.1 * torch.sigmoid(-connection.retention_logit)).to(dtype)
    write = (2 * torch.sigmoid(connection.write_logit)).to(dtype)
    written = connection.write(streams.flatten(-2), update)
    expected = torch.addcmul(
        streams * retention[None, :, None], update[:, None, :], write[None, :, None]
    )
    torch.testing.assert_close(written, expected.flatten(-2))
    expected_read = torch.einsum(
        "r,brd->bd", torch.sigmoid(connection.read_logit).to(dtype), expected
    )
    torch.testing.assert_close(connection.read(written), expected_read)
