# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm.config import ActivationMonitorConfig
from vllm.model_executor.layers.activation_monitor import load_activation_monitor
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import ActivationScores
from vllm.v1.worker.gpu.activation_monitor import (
    ActivationMonitorRunner,
    set_activation_monitor_aux_layers,
)


class _DummyEagle3Model(EagleModelMixin, nn.Module, SupportsEagle3):
    def __init__(
        self, drafter_layers: tuple[int, ...], supports_pp: bool = False
    ) -> None:
        super().__init__()
        self.drafter_layers = drafter_layers
        self.configured_layers: tuple[int, ...] = ()
        self.supports_aux_hidden_states_over_pp = supports_pp

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.configured_layers = layers

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.drafter_layers


def test_linear_probe_and_validation(tmp_path):
    torch.manual_seed(0)
    w1, w4, b = torch.randn(1, 8), torch.randn(1, 8), torch.randn(1)
    tensors = {"layers.1.weight": w1, "layers.4.weight": w4, "bias": b}
    save_file(tensors, str(tmp_path / "probe.safetensors"))
    cpu = torch.device("cpu")

    def make_config(tap_ids):
        data = {
            "weights": "probe.safetensors",
            "tap_ids": tap_ids,
            "outputs": [{"name": "a", "score_type": "logit"}],
        }
        (tmp_path / "config.json").write_text(json.dumps(data))
        return ActivationMonitorConfig(model=str(tmp_path))

    cfg = make_config(["model.final_residual", "layer.1.input"])
    monitor = load_activation_monitor(cfg, 8, 4, cpu)
    assert monitor.aux_layers == (1, 4)
    x1, x4 = torch.randn(3, 8), torch.randn(3, 8)
    torch.testing.assert_close(monitor([x1, x4]), x1 @ w1.T + x4 @ w4.T + b)
    assert cfg.compile_factors() != make_config(["layer.2.input"]).compile_factors()
    with pytest.raises(ValueError):
        load_activation_monitor(cfg, 16, 4, cpu)
    with pytest.raises(ValueError):
        load_activation_monitor(make_config(["layer.4.input"]), 8, 4, cpu)
    for bad in (torch.full((1, 8), float("nan")), torch.ones(1, 8, dtype=torch.int32)):
        save_file(
            {**tensors, "layers.1.weight": bad}, str(tmp_path / "probe.safetensors")
        )
        with pytest.raises(ValueError, match="finite floating-point"):
            load_activation_monitor(cfg, 8, 4, cpu)
    with pytest.raises(ValueError, match="Invalid activation score slice"):
        ActivationScores(np.zeros((1, 2), np.float32), np.array([0, 1])).slice_request(
            0, 2
        )


def test_shared_aux_hidden_states_with_drafter_and_pp(tmp_path):
    w1, w4 = torch.randn(1, 8), torch.randn(1, 8)
    save_file({"layers.1.weight": w1, "layers.4.weight": w4}, str(tmp_path / "p.st"))
    spec = {
        "weights": "p.st",
        "tap_ids": ["layer.4.input", "layer.1.input"],
        "outputs": [{"name": "a", "score_type": "logit"}],
    }
    (tmp_path / "config.json").write_text(json.dumps(spec))
    vllm_cfg = SimpleNamespace(
        activation_monitor_config=ActivationMonitorConfig(model=str(tmp_path)),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hidden_size=8, num_hidden_layers=8)
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=SimpleNamespace(
            uses_aux_hidden_states=True, draft_model_config=None
        ),
    )
    model = _DummyEagle3Model(drafter_layers=(6, 4, 2))
    runner = ActivationMonitorRunner(model, vllm_cfg, torch.device("cpu"))
    assert model.configured_layers == (1, 2, 4, 6)

    aux = [torch.randn(3, 8) for _ in range(4)]
    drafter_aux = runner.drafter_aux_hidden_states(aux)
    assert drafter_aux is not None and len(drafter_aux) == 3
    assert all(a is b for a, b in zip(drafter_aux, aux[1:]))

    batch = SimpleNamespace(
        req_ids=["r0"],
        logits_indices=torch.tensor([0, 2]),
        cu_num_logits_np=np.array([0, 2], dtype=np.int32),
    )
    assert runner.score(aux, batch) is None
    runner.add_request("r0", SamplingParams(return_activation_scores=True))
    out = runner.score(aux, batch)
    assert out is not None
    expected = aux[0][batch.logits_indices] @ w1.T + aux[2][batch.logits_indices] @ w4.T
    torch.testing.assert_close(out[0], expected)

    vllm_cfg.speculative_config.uses_aux_hidden_states = False
    no_aux_runner = ActivationMonitorRunner(model, vllm_cfg, torch.device("cpu"))
    assert no_aux_runner.drafter_aux_hidden_states(aux) is None

    vllm_cfg.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline parallelism"):
        set_activation_monitor_aux_layers(model, vllm_cfg)
    pp_model = _DummyEagle3Model(drafter_layers=(6, 4, 2), supports_pp=True)
    set_activation_monitor_aux_layers(pp_model, vllm_cfg)
    assert pp_model.configured_layers == (1, 4)
