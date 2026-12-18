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
from vllm.models.qwen3_5.xpu import specialized_decode as builtin
from vllm.models.qwen3_5.xpu.specialized_decode import config as admission
from vllm.models.qwen3_5.xpu.specialized_decode.model_state import Qwen3_5XPUModelState
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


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

    monkeypatch.setattr(cls, "__init__", init)
    qualify = Mock(return_value=[])
    monkeypatch.setattr(admission, "deployment_reasons", qualify)
    builtin.register_fused_moe()
    plugin = sd.DecodeProvider("test_plugin", priority=-1)
    sd.register_decode_provider(cls.__name__, "xpu", plugin)

    def load(backend):
        config.additional_config["decode_backend"] = backend
        return loader.initialize_model(config, model_class=cls)

    for backend in ("auto", "test_plugin"):
        model = load(backend)
        assert model.get_model_state_cls() is MambaHybridModelState
        model.process_weights_after_loading()  # must not bind in-tree weights
    qualify.assert_not_called()
    for backend in ("latency_specialized", "xpu_fused_moe"):
        model = load(backend)
        assert model.decode_provider is builtin.FUSED_MOE
        assert model.get_model_state_cls() is Qwen3_5XPUModelState
        assert sd.build_decode_executor(model, config) is None
    assert qualify.call_count == 2
    qualify.return_value = ["TP rank 1: requires FP16"]
    assert load("latency_specialized").decode_provider is plugin
    with pytest.raises(ValueError, match="TP rank 1: requires FP16"):
        load("xpu_fused_moe")
    with pytest.raises(ValueError, match="no such specialized decode provider"):
        load("unknown")


def test_remote_rank_refusal(monkeypatch):
    def gather(result, local, group):
        result[:] = [local, ["missing fused kernel"]]

    monkeypatch.setattr(
        admission, "get_tp_group", lambda: SimpleNamespace(world_size=2, cpu_group=None)
    )
    monkeypatch.setattr(admission.dist, "all_gather_object", gather)
    assert admission._collect_reasons([]) == ["TP rank 1: missing fused kernel"]
    with pytest.raises(ValueError, match="TP rank 1: missing fused kernel"):
        admission.agree([])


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
