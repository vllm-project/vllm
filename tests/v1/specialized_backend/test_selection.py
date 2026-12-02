# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`decode_backend` / `prefill_backend` selection through `--additional-config`,
and how it maps onto upstream's `--monokernel` / `latency_specialized` switch."""

import sys
import types
from types import SimpleNamespace

import pytest

from vllm.config.vllm import VllmConfig
from vllm.v1.specialized_backend import selection
from vllm.v1.specialized_backend.plugin import SpecializedBackendPlugin

pytestmark = pytest.mark.cpu_test


def _cfg(extra=None, monokernel=False):
    return SimpleNamespace(
        additional_config=extra if extra is not None else {},
        kernel_config=SimpleNamespace(monokernel=monokernel),
    )


def _resolve(cfg):
    VllmConfig._resolve_specialized_decode_switch(cfg)
    return cfg


def test_defaults_are_stock():
    cfg = _cfg()
    assert selection.decode_backend(cfg) == "auto"
    assert selection.prefill_backend(cfg) == "auto"
    assert selection.specialized_decode_backend(cfg) is None
    assert selection.specialized_prefill_backend(cfg) is None
    assert selection.selected_backends(cfg) == {}
    assert selection.load_plugins(cfg) == ()
    # A missing or non-dict additional_config reads as nothing selected.
    for extra in (None, "x"):
        cfg = SimpleNamespace(additional_config=extra)
        assert selection.decode_backend(cfg) == "auto"
        assert selection.prefill_backend(cfg) == "auto"
    assert _resolve(_cfg()).kernel_config.monokernel is False


def test_sides_select_independently():
    cfg = _cfg({"decode_backend": "sm107_specialized"})
    assert selection.specialized_decode_backend(cfg) == "sm107_specialized"
    assert selection.specialized_prefill_backend(cfg) is None
    assert selection.selected_backends(cfg) == {"decode": "sm107_specialized"}

    cfg = _cfg({"prefill_backend": "sm107_specialized"})
    assert selection.specialized_decode_backend(cfg) is None
    assert selection.specialized_prefill_backend(cfg) == "sm107_specialized"
    assert selection.selected_backends(cfg) == {"prefill": "sm107_specialized"}

    both = {
        "decode_backend": "sm107_specialized",
        "prefill_backend": "sm107_specialized",
    }
    assert selection.selected_backends(_cfg(both)) == {
        "decode": "sm107_specialized",
        "prefill": "sm107_specialized",
    }
    # The mapping itself is accepted as the config argument.
    assert selection.decode_backend(both) == "sm107_specialized"


def test_monokernel_mapping():
    # Upstream behaviour kept: --monokernel <-> latency_specialized.
    cfg = _resolve(_cfg({"decode_backend": "latency_specialized"}))
    assert cfg.kernel_config.monokernel is True
    cfg = _resolve(_cfg({}, monokernel=True))
    assert cfg.additional_config == {"decode_backend": "latency_specialized"}
    assert selection.specialized_decode_backend(cfg) == "latency_specialized"
    # Even before resolution, --monokernel reads as latency_specialized.
    assert selection.specialized_decode_backend(_cfg({}, monokernel=True)) == (
        "latency_specialized"
    )
    # latency_specialized is the generic switch: no named-backend plugin.
    assert selection.selected_backends(cfg) == {}

    # sm107_specialized is a named backend: it does not set --monokernel (so
    # models that only read the generic switch are unaffected) ...
    cfg = _resolve(_cfg({"decode_backend": "sm107_specialized"}))
    assert cfg.kernel_config.monokernel is False
    # ... and --monokernel with a named decode backend is a conflict.
    with pytest.raises(ValueError, match="conflicts"):
        _resolve(_cfg({"decode_backend": "sm107_specialized"}, monokernel=True))


def test_prefill_backend_validation():
    _resolve(_cfg({"prefill_backend": "auto"}))
    _resolve(_cfg({"prefill_backend": "sm107_specialized"}))
    with pytest.raises(ValueError, match="prefill_backend"):
        _resolve(_cfg({"prefill_backend": "fast"}))


def test_prefill_backend_validation_accepts_registered(monkeypatch):
    # An out-of-tree backend declared for the prefill side can be selected.
    monkeypatch.setattr(selection, "_PLUGIN_MODULES", {})
    selection.register_plugin_module("oot_backend", "decode", "oot.plugin")
    with pytest.raises(ValueError, match="prefill_backend"):
        _resolve(_cfg({"prefill_backend": "oot_backend"}))
    selection.register_plugin_module("oot_backend", "prefill", "oot.plugin")
    _resolve(_cfg({"prefill_backend": "oot_backend"}))


def test_plugins_load_only_when_selected(monkeypatch):
    name = "_test_specialized_backend_plugin"

    class Plugin(SpecializedBackendPlugin):
        pass

    module = types.ModuleType(name)
    module.PLUGIN = Plugin()
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(selection, "_PLUGIN_MODULES", {})
    selection.register_plugin_module("test_backend", "decode", name)
    selection.register_plugin_module("test_backend", "prefill", name)
    with pytest.raises(ValueError):
        selection.register_plugin_module("test_backend", "both", name)

    assert selection.load_plugins(_cfg()) == ()
    one = _cfg({"decode_backend": "test_backend", "prefill_backend": "test_backend"})
    # One plugin per distinct module, however many sides select it.
    assert selection.load_plugins(one) == (module.PLUGIN,)
    # A selected backend without a plugin module installs no core hooks.
    assert selection.load_plugins(_cfg({"decode_backend": "sm107_specialized"})) == ()


def test_kimi_k3_decode_selector_accepts_named_backend(monkeypatch):
    runtime = pytest.importorskip(
        "vllm.models.kimi_k3.nvidia.specialized_decode.runtime"
    )
    monkeypatch.setattr(runtime, "unsupported", lambda cfg: "a test deployment")
    assert runtime.specialized_decode_config(_cfg()) is None
    for backend in ("latency_specialized", "sm107_specialized"):
        # Reaches the deployment check, i.e. the value is accepted.
        with pytest.raises(ValueError, match="does not support a test deployment"):
            runtime.specialized_decode_config(_cfg({"decode_backend": backend}))
    with pytest.raises(ValueError, match="Supported decode_backend values"):
        runtime.specialized_decode_config(_cfg({"decode_backend": "other"}))


def _attn_cfg(extra, logits_dtype="auto"):
    from vllm.config.attention import AttentionConfig

    cfg = _cfg(extra)
    cfg.attention_config = AttentionConfig(indexer_logits_dtype=logits_dtype)
    return cfg


@pytest.mark.parametrize("mx_scales", [True, False])
def test_indexer_logits_dtype_follows_selected_backend(monkeypatch, mx_scales):
    # sm107_specialized on either side resolves "auto" to the dev build's logits
    # dtype (BF16 where the MQA logits kernels take MX scales, i.e. SM10x).
    import vllm.utils.deep_gemm as deep_gemm

    monkeypatch.setattr(deep_gemm, "mqa_logits_use_mx_scales", lambda: mx_scales)
    expected = "bfloat16" if mx_scales else "float32"
    for extra in (
        {"decode_backend": "sm107_specialized"},
        {"prefill_backend": "sm107_specialized"},
        {"decode_backend": "sm107_specialized", "prefill_backend": "sm107_specialized"},
    ):
        cfg = _resolve(_attn_cfg(extra))
        assert cfg.attention_config.indexer_logits_dtype == expected
        assert cfg.attention_config.resolve_indexer_logits_dtype("float32") == expected
        # An explicit value wins.
        for explicit in ("float32", "bfloat16"):
            cfg = _resolve(_attn_cfg(extra, explicit))
            assert cfg.attention_config.indexer_logits_dtype == explicit

    # Not selected (or only the generic monokernel switch): stock "auto" stays,
    # and stock consumers resolve it to FP32.
    for extra in (
        {},
        {"decode_backend": "auto"},
        {"decode_backend": "latency_specialized"},
    ):
        cfg = _resolve(_attn_cfg(extra))
        assert cfg.attention_config.indexer_logits_dtype == "auto"
        assert cfg.attention_config.resolve_indexer_logits_dtype("float32") == "float32"
    cfg = _attn_cfg({})
    cfg.additional_config = None
    assert _resolve(cfg).attention_config.indexer_logits_dtype == "auto"
