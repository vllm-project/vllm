# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm.config import ActivationMonitorConfig
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.activation_monitor import (
    ActivationMonitorRunner,
    load_linear_probe,
    set_activation_monitor_aux_layers,
)


class _DummyEagle3Model(EagleModelMixin, nn.Module, SupportsEagle3):
    def __init__(self, drafter_layers: tuple[int, ...]):
        super().__init__()
        self.drafter_layers = drafter_layers
        self.configured_layers: tuple[int, ...] = ()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.configured_layers = layers

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.drafter_layers


class _DummyPPEagle3Model(_DummyEagle3Model):
    supports_aux_hidden_states_over_pp = True


def _write_probe(
    tmp_path, tap_ids, tensors=None, score_type="logit"
) -> ActivationMonitorConfig:
    if tensors is not None:
        save_file(tensors, str(tmp_path / "probe.safetensors"))
    spec = {
        "weights": "probe.safetensors",
        "tap_ids": tap_ids,
        "outputs": [{"name": "a", "score_type": score_type}],
    }
    (tmp_path / "config.json").write_text(json.dumps(spec))
    return ActivationMonitorConfig(model=str(tmp_path))


def test_linear_probe_and_validation(tmp_path):
    torch.manual_seed(0)
    w1, w4, b = torch.randn(1, 8), torch.randn(1, 8), torch.randn(1)
    tensors = {"layers.1.weight": w1, "layers.4.weight": w4, "bias": b}
    cpu = torch.device("cpu")
    cfg = _write_probe(tmp_path, ["model.final_residual", "layer.1.input"], tensors)
    weight, bias = load_linear_probe(cfg, 8, 4, cpu)
    x1, x4 = torch.randn(3, 8), torch.randn(3, 8)
    actual = torch.addmm(bias, torch.cat([x1, x4], dim=-1), weight)
    torch.testing.assert_close(actual, x1 @ w1.T + x4 @ w4.T + b)
    reordered = _write_probe(tmp_path, ["layer.1.input", "model.final_residual"])
    assert cfg.compile_factors() == reordered.compile_factors()
    other_cfg = _write_probe(tmp_path, ["layer.2.input"])
    assert cfg.compile_factors() != other_cfg.compile_factors()
    (tmp_path / "config.json").unlink()
    assert copy.deepcopy(cfg).spec == cfg.spec
    with pytest.raises(ValueError):
        _write_probe(tmp_path, ["layer.1.input"], score_type="prob")
    with pytest.raises(ValueError):
        load_linear_probe(cfg, 16, 4, cpu)
    for bad_tap in ("layer.4.input", "layer..input", "layer.bad.input"):
        with pytest.raises(ValueError):
            load_linear_probe(_write_probe(tmp_path, [bad_tap]), 8, 4, cpu)
    path = str(tmp_path / "probe.safetensors")
    for bad in (torch.full((1, 8), float("nan")), torch.ones(1, 8, dtype=torch.int32)):
        save_file({**tensors, "layers.1.weight": bad}, path)
        with pytest.raises(ValueError, match="finite floating-point"):
            load_linear_probe(cfg, 8, 4, cpu)


def test_shared_aux_hidden_states_with_drafter_and_pp(tmp_path):
    w1, w4 = torch.randn(1, 8), torch.randn(1, 8)
    taps = ["layer.4.input", "layer.1.input"]
    cfg = _write_probe(tmp_path, taps, {"layers.1.weight": w1, "layers.4.weight": w4})
    spec = NS(uses_aux_hidden_states=True, draft_model_config=None)
    vllm_cfg = NS(
        activation_monitor_config=cfg,
        model_config=NS(hf_text_config=NS(hidden_size=8, num_hidden_layers=8)),
        parallel_config=NS(pipeline_parallel_size=1),
        speculative_config=spec,
    )
    cpu = torch.device("cpu")
    model = _DummyEagle3Model((6, 4, 2))
    runner = ActivationMonitorRunner(model, vllm_cfg, cpu)
    assert model.configured_layers == (1, 2, 4, 6)

    aux = [torch.randn(3, 8) for _ in range(4)]
    drafter_aux = runner.drafter_aux_hidden_states(aux)
    assert drafter_aux is not None and [id(a) for a in drafter_aux] == [
        id(b) for b in aux[1:]
    ]

    batch = NS(
        req_ids=["r0"],
        logits_indices=torch.tensor([0, 2]),
        cu_num_logits_np=np.array([0, 2], dtype=np.int32),
    )
    assert runner.score(aux, batch) is None
    runner.add_request("r0", SamplingParams(return_activation_scores=True))
    out = runner.score(aux, batch)
    assert out is not None and out[1] is not batch.cu_num_logits_np
    expected = aux[0][batch.logits_indices] @ w1.T + aux[2][batch.logits_indices] @ w4.T
    torch.testing.assert_close(out[0], expected)

    spec.uses_aux_hidden_states = False
    no_aux = ActivationMonitorRunner(model, vllm_cfg, cpu)
    assert no_aux.drafter_aux_hidden_states(aux) is None

    vllm_cfg.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline parallelism"):
        set_activation_monitor_aux_layers(model, vllm_cfg)
    pp_model = _DummyPPEagle3Model((6, 4, 2))
    set_activation_monitor_aux_layers(pp_model, vllm_cfg)
    assert pp_model.configured_layers == (1, 4)
