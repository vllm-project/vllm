# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the Gemma 4 2-CTA FP8 h512 prefill switch: env and runtime
switch, layer and call eligibility, and the dev-mode worker methods."""

from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.v1.attention.ops import gemma4_h512_prefill as h512

FP8 = torch.float8_e4m3fn

GEMMA4_FULL = dict(
    num_heads=32,
    num_kv_heads=4,
    head_size=512,
    kv_cache_dtype="fp8",
    window_left=-1,
    has_sinks=False,
    has_alibi=False,
    logits_soft_cap=None,
)


@pytest.fixture
def switch(monkeypatch):
    """Reset the runtime switch so each test reads the env again."""
    monkeypatch.setattr(h512, "_enabled", None)
    yield
    h512._enabled = None


@pytest.mark.parametrize(
    ("value", "expected"), [(None, True), ("0", False), ("1", True)]
)
def test_env_sets_the_switch(monkeypatch, switch, value, expected):
    if value is None:
        monkeypatch.delenv("VLLM_GEMMA4_H512_2CTA_PREFILL", raising=False)
    else:
        monkeypatch.setenv("VLLM_GEMMA4_H512_2CTA_PREFILL", value)
    assert h512.is_enabled() is expected
    h512.set_enabled(not expected)
    assert h512.is_enabled() is (not expected)


def test_switch_does_not_key_compile_caches():
    assert "VLLM_GEMMA4_H512_2CTA_PREFILL" not in envs.compile_factors()


def test_cpu_platform_is_unsupported():
    assert not h512.is_platform_supported()
    assert not h512.supports_layer(**GEMMA4_FULL)


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"kv_cache_dtype": "fp8_e4m3"},
        {"num_heads": 16, "num_kv_heads": 2},
        {"head_size": 256},
        {"kv_cache_dtype": "auto"},
        {"kv_cache_dtype": "fp8_e5m2"},
        {"kv_cache_dtype": "nvfp4"},
        {"window_left": 1023},
        {"has_sinks": True},
        {"has_alibi": True},
        {"logits_soft_cap": 30.0},
        {"num_heads": 30, "num_kv_heads": 4},
    ],
)
def test_layer_eligibility(monkeypatch, switch, change):
    monkeypatch.setattr(h512, "is_device_supported", lambda: True)
    monkeypatch.setattr(h512, "is_platform_supported", lambda: True)
    eligible = set(change) <= {"kv_cache_dtype", "num_heads", "num_kv_heads"} and (
        change.get("kv_cache_dtype", "fp8") in ("fp8", "fp8_e4m3")
        and change.get("num_heads", 32) % change.get("num_kv_heads", 4) == 0
    )
    assert h512.supports_layer(**(GEMMA4_FULL | change)) is eligible


def test_disabled_skips_platform_import_check(monkeypatch, switch):
    monkeypatch.setenv("VLLM_GEMMA4_H512_2CTA_PREFILL", "0")
    monkeypatch.setattr(h512, "is_device_supported", lambda: True)
    monkeypatch.setattr(
        h512,
        "is_platform_supported",
        lambda: pytest.fail("disabled switch must not import quack/CuTe DSL"),
    )
    assert h512.supports_layer(**GEMMA4_FULL) is True

    h512.set_enabled(True)
    monkeypatch.setattr(h512, "is_platform_supported", lambda: False)
    assert h512.supports_layer(**GEMMA4_FULL) is False


def _call(page_size=32, q_dtype=FP8, kv_dtype=FP8, out_dtype=torch.bfloat16):
    kv = torch.zeros(2, 4, page_size, 1024, dtype=torch.uint8).view(kv_dtype)
    query = torch.zeros(3, 32, 512, dtype=torch.uint8).view(q_dtype)
    return query, kv[..., :512], kv[..., 512:], torch.empty(3, 32, 512, dtype=out_dtype)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"page_size": 64}, False),
        ({"page_size": 16}, False),
        ({"q_dtype": torch.bfloat16}, False),
        ({"kv_dtype": torch.float8_e5m2}, False),
        ({"out_dtype": FP8}, False),
        ({"out_dtype": torch.float16}, False),
    ],
)
def test_call_eligibility(kwargs, expected):
    query, k_cache, v_cache, out = _call(**kwargs)
    assert h512.can_run(query, k_cache, v_cache, out) is expected


def test_fused_fp4_output_is_not_eligible():
    query, k_cache, v_cache, _ = _call()
    fp4_out = SimpleNamespace(data=torch.empty(3, 32, 256, dtype=torch.uint8))
    assert not h512.can_run(query, k_cache, v_cache, fp4_out)


def test_overlapping_kv_views_are_eligible():
    """640-byte tokens with K = [128:640] and V = [0:512] of one buffer."""
    kv = torch.zeros(2, 4, 32, 640, dtype=torch.uint8).view(FP8)
    query = torch.zeros(3, 32, 512, dtype=torch.uint8).view(FP8)
    out = torch.empty(3, 32, 512, dtype=torch.bfloat16)
    assert h512.can_run(query, kv[..., 128:640], kv[..., :512], out)
    # Non-unit last stride must be rejected.
    bad_k = torch.zeros(2, 4, 32, 512, 2, dtype=torch.uint8).view(FP8)[..., 0]
    assert bad_k.stride(-1) == 2
    assert not h512.can_run(query, bad_k, kv[..., :512], out)


def _worker(impls, *, page_size=32, fuse_attn_quant=False):
    from vllm.v1.worker.gpu_worker import Worker

    worker = object.__new__(Worker)
    layers = {
        f"model.layers.{i}.self_attn.attn": SimpleNamespace(impl=impl)
        for i, impl in enumerate(impls)
    }
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context=layers,
            pass_config=SimpleNamespace(fuse_attn_quant=fuse_attn_quant),
        )
    )
    worker.model_runner = SimpleNamespace(
        attn_groups=[[SimpleNamespace(layer_names=list(layers))]],
        kernel_block_sizes=[page_size],
    )
    worker.device = torch.device("cpu")
    return worker


def test_worker_rpc_requires_dev_mode(monkeypatch, switch):
    worker = _worker([])
    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", False)
    with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
        worker.get_h512_2cta_prefill()
    with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
        worker.set_h512_2cta_prefill(True)


def test_worker_rpc_switches_and_warms_up(monkeypatch, switch):
    monkeypatch.setenv("VLLM_GEMMA4_H512_2CTA_PREFILL", "0")
    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", True)
    monkeypatch.setattr(h512, "is_platform_supported", lambda: True)
    warmed = []
    monkeypatch.setattr(h512, "warmup", lambda *args: warmed.append(args))
    full = SimpleNamespace(
        h512_2cta_prefill=True,
        supports_quant_query_input=True,
        num_heads=32,
        num_kv_heads=4,
    )
    sliding = SimpleNamespace(
        h512_2cta_prefill=False,
        supports_quant_query_input=True,
        num_heads=32,
        num_kv_heads=16,
    )
    worker = _worker([sliding, full, full, sliding])

    assert worker.get_h512_2cta_prefill() == {
        "enabled": False,
        "supported": True,
        "applies_from_recorder_step": None,
    }
    with pytest.raises(ValueError, match="bool"):
        worker.set_h512_2cta_prefill(1)  # type: ignore[arg-type]
    assert not warmed

    assert worker.set_h512_2cta_prefill(True)["enabled"] is True
    assert h512.is_enabled()
    # Compiled once per head configuration, before the switch flips.
    assert warmed == [(torch.device("cpu"), 32, 4)]

    assert worker.set_h512_2cta_prefill(False)["enabled"] is False
    assert not h512.is_enabled()
    assert len(warmed) == 1


@pytest.mark.parametrize(
    ("page_size", "supports_q", "fuse_attn_quant"),
    [
        (64, True, False),
        (32, False, False),
        (32, True, True),
    ],
)
def test_worker_rpc_unsupported_runtime_config(
    monkeypatch, switch, page_size, supports_q, fuse_attn_quant
):
    monkeypatch.setenv("VLLM_GEMMA4_H512_2CTA_PREFILL", "1")
    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", True)
    monkeypatch.setattr(h512, "is_platform_supported", lambda: True)
    monkeypatch.setattr(h512, "warmup", lambda *args: pytest.fail("no warmup"))
    full = SimpleNamespace(
        h512_2cta_prefill=True,
        supports_quant_query_input=supports_q,
        num_heads=32,
        num_kv_heads=4,
    )
    worker = _worker([full], page_size=page_size, fuse_attn_quant=fuse_attn_quant)
    assert worker.get_h512_2cta_prefill() == {
        "enabled": False,
        "supported": False,
        "applies_from_recorder_step": None,
    }
    h512.set_enabled(False)
    assert worker.set_h512_2cta_prefill(True) == {
        "enabled": False,
        "supported": False,
        "applies_from_recorder_step": None,
    }
    assert not h512.is_enabled()


def test_worker_rpc_unsupported_without_eligible_layers(monkeypatch, switch):
    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", True)
    monkeypatch.setattr(h512, "is_platform_supported", lambda: True)
    monkeypatch.setattr(h512, "warmup", lambda *args: pytest.fail("no warmup"))
    sliding = SimpleNamespace(
        h512_2cta_prefill=False,
        supports_quant_query_input=True,
        num_heads=32,
        num_kv_heads=16,
    )
    worker = _worker([sliding, SimpleNamespace()])
    assert worker.get_h512_2cta_prefill()["supported"] is False
    h512.set_enabled(False)
    assert worker.set_h512_2cta_prefill(True)["enabled"] is False
    assert not h512.is_enabled()
