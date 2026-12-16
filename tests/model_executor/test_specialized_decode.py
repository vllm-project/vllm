# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config.kernel import KernelConfig
from vllm.config.vllm import VllmConfig
from vllm.model_executor import specialized_decode as sd


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(sd, "_providers", {})
    monkeypatch.setattr(sd, "_selected", {})
    monkeypatch.setattr(sd, "_platform", lambda: "xpu")


def _cfg(
    *,
    arch: str = "Qwen3MoeForCausalLM",
    monokernel: bool = False,
    additional_config: dict | None = None,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=[arch]),
        kernel_config=SimpleNamespace(monokernel=monokernel),
        additional_config=additional_config if additional_config is not None else {},
    )


# ------------------------------------------------------------------ static switch


def test_switch_defaults_off():
    cfg = _cfg()
    assert sd.decode_backend(cfg) == sd.AUTO
    assert sd.resolve_decode_provider(cfg) is None
    assert sd.selected_decode_provider(cfg) is None


def test_vllm_config_resolve_switch_bidirectional():
    # --monokernel -> decode_backend=latency_specialized
    c1 = SimpleNamespace(
        kernel_config=KernelConfig(monokernel=True),
        additional_config={},
    )
    VllmConfig._resolve_specialized_decode_switch(c1)
    assert c1.additional_config["decode_backend"] == "latency_specialized"

    # decode_backend=latency_specialized -> monokernel=True
    c2 = SimpleNamespace(
        kernel_config=KernelConfig(monokernel=False),
        additional_config={"decode_backend": "latency_specialized"},
    )
    VllmConfig._resolve_specialized_decode_switch(c2)
    assert c2.kernel_config.monokernel is True

    # decode_backend=<provider_name> -> monokernel=True
    c3 = SimpleNamespace(
        kernel_config=KernelConfig(monokernel=False),
        additional_config={"decode_backend": "qwen3_moe_plugin_provider"},
    )
    VllmConfig._resolve_specialized_decode_switch(c3)
    assert c3.kernel_config.monokernel is True

    # conflict: --monokernel + decode_backend=auto -> ValueError
    c4 = SimpleNamespace(
        kernel_config=KernelConfig(monokernel=True),
        additional_config={"decode_backend": "auto"},
    )
    with pytest.raises(ValueError, match="conflicts"):
        VllmConfig._resolve_specialized_decode_switch(c4)


# ----------------------------------------------- static provider selection & refusal


def test_priority_and_experimental_selection():
    low = sd.DecodeProvider(name="low", priority=10, auto=True)
    high = sd.DecodeProvider(name="high", priority=100, auto=True)
    exp = sd.DecodeProvider(name="exp", priority=200, auto=False)
    sd.register_decode_provider("Qwen3MoeForCausalLM", "xpu", low)
    sd.register_decode_provider("Qwen3MoeForCausalLM", "xpu", high)
    sd.register_decode_provider("Qwen3MoeForCausalLM", "xpu", exp)

    # latency_specialized picks highest-priority automatic provider (skips exp)
    p = sd.resolve_decode_provider(_cfg(monokernel=True))
    assert p is high

    # explicit name selects experimental provider
    p_exp = sd.resolve_decode_provider(
        _cfg(additional_config={"decode_backend": "exp"})
    )
    assert p_exp is exp


def test_platform_scoping(monkeypatch):
    xpu_p = sd.DecodeProvider(name="xpu_mono", priority=100)
    cuda_p = sd.DecodeProvider(name="cuda_mono", priority=100)
    sd.register_decode_provider("Qwen3MoeForCausalLM", "xpu", xpu_p)
    sd.register_decode_provider("Qwen3MoeForCausalLM", "cuda", cuda_p)

    assert sd.resolve_decode_provider(_cfg(monokernel=True)) is xpu_p
    monkeypatch.setattr(sd, "_platform", lambda: "cuda")
    assert sd.resolve_decode_provider(_cfg(monokernel=True)) is cuda_p


def test_stage1_refusal_reports_all_reasons():
    p1 = sd.DecodeProvider(
        name="p1",
        priority=100,
        config_reasons=lambda cfg: ["TP must be 4", "dtype must be bf16"],
    )
    p2 = sd.DecodeProvider(
        name="p2",
        priority=50,
        config_reasons=lambda cfg: ["requires another ISA"],
    )
    sd.register_decode_provider("Qwen3MoeForCausalLM", "xpu", p1)
    sd.register_decode_provider("Qwen3MoeForCausalLM", "xpu", p2)

    with pytest.raises(ValueError) as exc:
        sd.resolve_decode_provider(_cfg(monokernel=True))
    msg = str(exc.value)
    assert "[p1]" in msg
    assert "TP must be 4" in msg
    assert "dtype must be bf16" in msg
    assert "[p2]" in msg
    assert "requires another ISA" in msg


def test_unknown_explicit_provider_raises():
    sd.register_decode_provider(
        "Qwen3MoeForCausalLM", "xpu", sd.DecodeProvider(name="known_p")
    )
    with pytest.raises(ValueError, match="no such specialized decode provider"):
        sd.resolve_decode_provider(
            _cfg(additional_config={"decode_backend": "missing_p"})
        )


# ------------------------------------------------ dynamic plan() & layer routing


def test_dynamic_plan_batch_size_routing():
    backbone = nn.Module()
    positions_small = torch.zeros(4, dtype=torch.long)
    positions_large = torch.zeros(8, dtype=torch.long)

    # No executor attached -> no-op
    assert sd.specialized_decode_plan(backbone, positions_small, None) is None

    calls: list[tuple[str, int]] = []

    class FakeStep:
        def layer(self, idx: int):
            if idx == 1:
                return None  # stock layer
            return lambda pos, h, r: (calls.append(("mono", idx)) or h, r)

    class FakeExecutor:
        def plan(self, positions, intermediate_tensors):
            if intermediate_tensors is not None:
                return None
            # Dynamic gate: only rows <= 4 use mono
            return FakeStep() if positions.shape[0] <= 4 else None

        def bind_caches(self):
            pass

        def after_step(self):
            pass

    sd.attach_executor(backbone, FakeExecutor())

    # rows=4 -> mono for layers 0, 2; stock for layer 1
    step = sd.specialized_decode_plan(backbone, positions_small, None)
    assert step is not None
    h = torch.zeros(4, 8)
    for i in range(3):
        k = step.layer(i)
        if k is not None:
            k(positions_small, h, None)
        else:
            calls.append(("stock", i))
    assert calls == [("mono", 0), ("stock", 1), ("mono", 2)]

    # rows=8 -> dynamic fallback to stock
    assert sd.specialized_decode_plan(backbone, positions_large, None) is None


# ----------------------------------------- MRV2 ModelState lifecycle wrapping


def test_model_state_with_provider_lifecycle():
    events: list[str] = []

    class BaseState:
        def __init__(self, vllm_config, model, *args, **kwargs):
            events.append("base_init")

        def initialize_kv_cache(self, *args, **kwargs):
            events.append("base_init_kv")

        def rebind_kv_cache(self, *args, **kwargs):
            events.append("base_rebind_kv")

        def compute_sample_logits(self, hidden_states):
            events.append("base_logits")
            return hidden_states + 1

    # No provider -> class unchanged
    m_plain = nn.Module()
    m_plain.decode_provider = None
    assert sd.model_state_with_provider(BaseState, m_plain) is BaseState

    # Provider without build -> class unchanged
    m_self_wired = nn.Module()
    m_self_wired.decode_provider = sd.DecodeProvider(name="self_wired", build=None)
    assert sd.model_state_with_provider(BaseState, m_self_wired) is BaseState

    # Provider with build -> full lifecycle
    class FakeExec:
        def plan(self, positions, intermediate_tensors):
            return None

        def bind_caches(self):
            events.append("exec_bind")

        def after_step(self):
            events.append("exec_after_step")

    def build(model, vllm_config):
        events.append("exec_build")
        return FakeExec()

    m = nn.Module()
    m.decode_provider = sd.DecodeProvider(name="q3moe_mono", build=build)
    wrapped_cls = sd.model_state_with_provider(BaseState, m)
    assert wrapped_cls is not BaseState

    state = wrapped_cls(_cfg(), m)
    state.initialize_kv_cache()
    state.rebind_kv_cache()
    out = state.compute_sample_logits(torch.tensor([1.0]))
    assert torch.equal(out, torch.tensor([2.0]))
    assert events == [
        "base_init",
        "exec_build",
        "base_init_kv",
        "exec_bind",
        "base_rebind_kv",
        "exec_bind",
        "base_logits",
        "exec_after_step",
    ]


def test_specialized_decode_layers_helper():
    calls: list[tuple[str, int]] = []

    class StockLayer(nn.Module):
        def __init__(self, idx: int):
            super().__init__()
            self.idx = idx

        def forward(self, pos, h, r):
            calls.append(("stock", self.idx))
            return h, r

    backbone = nn.Module()
    backbone.layers = nn.ModuleList([StockLayer(i) for i in range(4)])
    backbone.start_layer = 1
    backbone.end_layer = 4

    pos_small = torch.zeros(4, dtype=torch.long)
    pos_large = torch.zeros(8, dtype=torch.long)
    h = torch.zeros(4, 8)

    # No executor attached -> plain stock layers 1..3
    for _, layer in sd.specialized_decode_layers(backbone, pos_small, None):
        layer(pos_small, h, None)
    assert calls == [("stock", 1), ("stock", 2), ("stock", 3)]

    class FakeStep:
        def layer(self, idx: int):
            if idx == 2:
                return None  # mixed: layer 2 stays stock
            return lambda pos, x, r: (calls.append(("mono", idx)) or x, r)

    class FakeExecutor:
        def plan(self, positions, intermediate_tensors):
            return FakeStep() if positions.shape[0] <= 4 else None

        def bind_caches(self):
            pass

        def after_step(self):
            pass

    sd.attach_executor(backbone, FakeExecutor())

    # Dynamic gate: rows <= 4 -> mono for 1 & 3, stock for 2
    calls.clear()
    for _, layer in sd.specialized_decode_layers(backbone, pos_small, None):
        layer(pos_small, h, None)
    assert calls == [("mono", 1), ("stock", 2), ("mono", 3)]

    # Dynamic gate: rows > 4 -> all stock
    calls.clear()
    for _, layer in sd.specialized_decode_layers(backbone, pos_large, None):
        layer(pos_large, h, None)
    assert calls == [("stock", 1), ("stock", 2), ("stock", 3)]


# ------------------------------------------------- the optional drafter / sampling


def test_drafter_registration_and_plan(monkeypatch):
    monkeypatch.setattr(sd, "_drafters", [])
    predictor = nn.Module()
    # nothing requested: not registered, no plan
    sd.register_drafter(predictor, _cfg())
    assert sd.drafters() == []
    assert sd.specialized_draft_plan(predictor, torch.zeros(2)) is None
    # requested (the switch): registered, and the attached executor plans it
    sd.register_drafter(predictor, _cfg(monokernel=True))
    assert sd.drafters() == [predictor]

    class Exec:
        def plan_draft(self, positions):
            return ("draft", positions.numel())

    sd.attach_draft_executor(predictor, Exec())
    assert sd.specialized_draft_plan(predictor, torch.zeros(2)) == ("draft", 2)


def test_model_state_delegates_the_sampling():
    events: list[str] = []

    class BaseState:
        def __init__(self, vllm_config, model, *args, **kwargs):
            self.vllm_config = SimpleNamespace(speculative_config="spec")
            self.device = "dev"
            self.model = model

        def prepare_inputs(self, input_batch, req_states):
            events.append("base_prepare")
            return {}

        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            events.append("base_dummy")
            return {}

        def custom_sampler(self, sampler):
            return None

        def compute_sample_logits(self, hidden_states):
            return hidden_states + 1

    class Sampling:
        def prepare_inputs(self, input_batch):
            events.append(f"batch:{input_batch}")

        def custom_sampler(self, sampler, speculative_config, device):
            events.append(f"sampler:{speculative_config}:{device}")
            return ("s", "r")

        def compute_sample_logits(self, model, hidden_states, fallback):
            events.append("candidates")
            return fallback(hidden_states) * 10

    class Exec:
        sampling = Sampling()

        def bind_caches(self):
            pass

        def after_step(self):
            events.append("after_step")

    m = nn.Module()
    m.decode_provider = sd.DecodeProvider(name="p", build=lambda model, cfg: Exec())
    state = sd.model_state_with_provider(BaseState, m)(_cfg(), m)
    state.prepare_inputs("batch", None)
    state.prepare_dummy_inputs(1, 1)
    assert state.custom_sampler(object()) == ("s", "r")
    assert torch.equal(state.compute_sample_logits(torch.tensor([1.0])), torch.tensor([20.0]))
    assert events == [
        "batch:batch", "base_prepare", "batch:None", "base_dummy",
        "sampler:spec:dev", "candidates", "after_step",
    ]
