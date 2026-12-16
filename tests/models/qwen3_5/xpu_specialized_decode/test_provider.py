# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Provider selection of the Qwen3.5 XPU specialized decode (CPU only).

The fused MoE is a provider of the specialized decode seam
(``vllm.model_executor.specialized_decode``); a plugin's mono decode registers
beside it and wins when it can serve."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.model_executor import specialized_decode as sd
from vllm.models.qwen3_5.xpu.specialized_decode import FUSED_MOE, is_requested
from vllm.models.qwen3_5.xpu.specialized_decode import provider as fused_provider
from vllm.models.qwen3_5.xpu.specialized_decode.config import deployment_reasons

ARCH = "Qwen3_5MoeForCausalLM"


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(sd, "_providers", {})
    monkeypatch.setattr(sd, "_selected", {})
    monkeypatch.setattr(sd, "_platform", lambda: "xpu")


def _cfg(*, backend: str | None = None, monokernel: bool = False, arch: str = ARCH):
    extra = {} if backend is None else {"decode_backend": backend}
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=[arch]),
        kernel_config=SimpleNamespace(monokernel=monokernel),
        additional_config=extra,
    )


def _register_fused(monkeypatch, reasons: list[str]):
    monkeypatch.setattr(fused_provider, "deployment_reasons", lambda cfg: reasons)
    fused_provider.register()


def _plugin(name: str = "plugin_mono", reasons: list[str] | None = None):
    return sd.DecodeProvider(
        name=name, config_reasons=lambda cfg: list(reasons or []), priority=100
    )


# ---------------------------------------------------------------- registration


def test_fused_moe_is_registered_for_both_architectures():
    fused_provider.register()
    for arch in fused_provider.ARCHITECTURES:
        (p,) = sd.decode_providers(arch, "xpu")
        assert p.name == FUSED_MOE
        assert p.build is None  # it wires itself through the model hooks
        assert p.priority < 100 and p.auto


def test_default_backend_selects_nothing():
    fused_provider.register()
    cfg = _cfg()
    assert sd.resolve_decode_provider(cfg) is None
    assert not is_requested(cfg)


# ------------------------------------------------------------------- selection


def test_latency_specialized_prefers_the_plugin_over_the_fused_moe(monkeypatch):
    _register_fused(monkeypatch, [])
    plugin = _plugin()
    sd.register_decode_provider(ARCH, "xpu", plugin)
    cfg = _cfg(backend="latency_specialized")
    assert sd.resolve_decode_provider(cfg) is plugin
    # the model hooks of the fused MoE stay off: the plugin's kernels read the
    # stock shared expert layout the fused MoE re-packs
    assert not is_requested(cfg)


def test_monokernel_switch_is_latency_specialized(monkeypatch):
    _register_fused(monkeypatch, [])
    plugin = _plugin()
    sd.register_decode_provider(ARCH, "xpu", plugin)
    assert sd.resolve_decode_provider(_cfg(monokernel=True)) is plugin


def test_fused_moe_serves_when_the_plugin_cannot(monkeypatch):
    _register_fused(monkeypatch, [])
    sd.register_decode_provider(ARCH, "xpu", _plugin(reasons=["TP 4 (TP 2)"]))
    cfg = _cfg(backend="latency_specialized")
    assert sd.resolve_decode_provider(cfg).name == FUSED_MOE
    assert is_requested(cfg)


def test_fused_moe_by_name_even_with_a_plugin(monkeypatch):
    _register_fused(monkeypatch, [])
    sd.register_decode_provider(ARCH, "xpu", _plugin())
    cfg = _cfg(backend=FUSED_MOE)
    assert sd.resolve_decode_provider(cfg).name == FUSED_MOE
    assert is_requested(cfg)


def test_is_requested_by_name_needs_no_resolution(monkeypatch):
    # asked for by name, the fused MoE is requested without resolving (the seam
    # qualified it when the model was built): a unit-level caller with a small
    # synthetic config is not refused here
    _register_fused(monkeypatch, ["requires validated MoE dimensions"])
    assert is_requested(_cfg(backend=FUSED_MOE))
    assert not is_requested(_cfg(backend="some_plugin_provider"))
    assert not is_requested(_cfg())


def test_plugin_by_name_does_not_fall_back(monkeypatch):
    _register_fused(monkeypatch, [])
    sd.register_decode_provider(ARCH, "xpu", _plugin(reasons=["dtype float32"]))
    with pytest.raises(ValueError, match=r"\[plugin_mono\] dtype float32"):
        sd.resolve_decode_provider(_cfg(backend="plugin_mono"))


def test_nothing_fits_lists_every_reason(monkeypatch):
    _register_fused(monkeypatch, ["requires TP2"])
    sd.register_decode_provider(ARCH, "xpu", _plugin(reasons=["TP 4 (TP 2)"]))
    with pytest.raises(ValueError) as exc:
        sd.resolve_decode_provider(_cfg(backend="latency_specialized"))
    msg = str(exc.value)
    assert f"[{FUSED_MOE}] requires TP2" in msg
    assert "[plugin_mono] TP 4 (TP 2)" in msg


def test_unknown_provider_name_is_refused(monkeypatch):
    _register_fused(monkeypatch, [])
    with pytest.raises(ValueError, match="no such specialized decode provider"):
        sd.resolve_decode_provider(_cfg(backend="nope"))


# ------------------------------------------------------ the fused MoE stage-1 check


def _deployment(**changes):
    """A config inside the qualified envelope of the fused MoE (README)."""
    text = SimpleNamespace(
        hidden_size=2048,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts=256,
        num_experts_per_tok=8,
        num_hidden_layers=40,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text,
            dtype=torch.float16,
            quantization="fp8_per_tensor",
            multimodal_config=None,
            enable_sleep_mode=False,
            enable_prompt_embeds=False,
            max_model_len=40960,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            use_sequence_parallel_moe=False,
            enable_dbo=False,
            ubatch_size=1,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False,
            cache_dtype="auto",
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
            use_replayssm=False,
            kv_sharing_fast_prefill=False,
            enable_extensible_kv_cache=False,
            kv_offloading_size=None,
        ),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        compilation_config=SimpleNamespace(
            mode=0, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
        kernel_config=SimpleNamespace(linear_backend="auto"),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        weight_transfer_config=None,
    )
    for path, value in changes.items():
        obj, _, attr = path.partition(".")
        if attr:
            setattr(getattr(cfg, obj), attr, value)
        else:
            setattr(cfg, obj, value)
    return cfg


def test_deployment_reasons_accept_the_qualified_envelope(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform.__class__, "is_xpu", lambda self: True)
    assert deployment_reasons(_deployment()) == []


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"parallel_config.tensor_parallel_size": 4}, "requires TP2"),
        ({"model_config.dtype": torch.bfloat16}, "FP16 activations"),
        ({"speculative_config": object()}, "speculative decoding"),
        ({"cache_config.enable_prefix_caching": True}, "prefix caching"),
        ({"compilation_config.mode": 3}, "eager compilation mode=0"),
    ],
)
def test_deployment_reasons_refuse(monkeypatch, change, reason):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform.__class__, "is_xpu", lambda self: True)
    assert any(reason in r for r in deployment_reasons(_deployment(**change)))
