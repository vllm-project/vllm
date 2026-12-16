# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the XPU Qwen3.5/3.6 MoE layer seam without weights or a device."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.model_executor import specialized_decode as sd
from vllm.model_executor.model_loader import utils as loader
from vllm.models.qwen3_5.xpu import model as xpu
from vllm.models.qwen3_5.xpu.specialized_decode import is_requested


@pytest.mark.parametrize(
    "cls", [xpu.Qwen3_5MoeForCausalLM, xpu.Qwen3_5MoeForConditionalGeneration]
)
def test_named_provider_preserves_builtin(monkeypatch, cls):
    config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=[cls.__name__]),
        kernel_config=SimpleNamespace(monokernel=False),
        additional_config={},
        quant_config=None,
        speculative_config=None,
    )
    monkeypatch.setattr(sd, "_providers", {})
    monkeypatch.setattr(sd, "_platform", lambda: "xpu")
    monkeypatch.setattr(
        loader, "set_current_vllm_config", lambda *a, **kw: nullcontext()
    )

    def init(self, *, vllm_config, prefix):
        nn.Module.__init__(self)
        self.builtin = is_requested(vllm_config)

    monkeypatch.setattr(cls, "__init__", init)
    provider = sd.DecodeProvider("test_plugin", priority=100)
    sd.register_decode_provider(cls.__name__, "xpu", provider)
    for backend in ("auto", "latency_specialized", "test_plugin"):
        config.additional_config["decode_backend"] = backend
        model = loader.initialize_model(config, model_class=cls)
        assert model.builtin == (backend == "latency_specialized")
        expected = provider if backend == "test_plugin" else None
        assert getattr(model, "decode_provider", None) is expected
    config.additional_config["decode_backend"] = "unknown"
    with pytest.raises(ValueError, match="no such specialized decode provider"):
        loader.initialize_model(config, model_class=cls)


def test_layer_fallback_in_xpu_forward(monkeypatch):
    monkeypatch.setattr(
        xpu,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        xpu, "get_forward_context", lambda: SimpleNamespace(additional_kwargs={})
    )
    stock = Mock(
        side_effect=lambda positions, hidden_states, residual: (
            hidden_states + 1,
            residual,
        )
    )
    replacement = Mock(
        side_effect=lambda positions, hidden_states, residual: (
            hidden_states + 10,
            residual,
        )
    )
    backbone = SimpleNamespace(
        use_residual_sequence_parallel=False,
        residual_sp_min_tokens=0,
        use_sequence_parallel_moe=False,
        start_layer=0,
        end_layer=2,
        layers=[stock, stock],
        norm=lambda h, r: (h, r),
        _maybe_add_hidden_state=lambda aux, *args: aux,
    )
    step = Mock()
    step.layer.side_effect = [replacement, None]
    executor = Mock()
    executor.plan.side_effect = [step, None]
    sd.attach_executor(backbone, executor)
    for expected in (11, 2):
        out = xpu.Qwen3_5Model.forward(
            backbone, None, torch.arange(1), inputs_embeds=torch.zeros(1)
        )
        assert out.item() == expected
    assert replacement.call_count == 1
    assert stock.call_count == 3
