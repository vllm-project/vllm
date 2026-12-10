# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer linear backends from `kernel_config.linear_backend_targets`."""

import argparse
from types import SimpleNamespace

import pytest
import torch

from vllm.config import KernelConfig
from vllm.engine.arg_utils import _parse_linear_backend, _split_linear_backend
from vllm.model_executor.kernels.linear import _get_linear_backend
from vllm.model_executor.layers import linear as linear_module
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.linear_backend_targets import (
    current_layer_linear_backend,
    draft_model_scope,
    layer_linear_backend_scope,
    matching_name,
    resolve_layer_linear_backend,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase


@pytest.fixture
def use_config(monkeypatch):
    """Make a config with these kernel settings the current one. Only the
    kernel config is read here, so no device or model is needed."""

    def use(**kernel):
        config = SimpleNamespace(kernel_config=KernelConfig(**kernel))
        monkeypatch.setattr(
            "vllm.config.get_current_vllm_config_or_none", lambda: config
        )
        monkeypatch.setattr(
            linear_module, "get_current_vllm_config_or_none", lambda: config
        )
        return config

    return use


# --- config and CLI ---------------------------------------------------------


def test_targets_normalize_backend_names_only():
    config = KernelConfig(
        linear_backend_targets={"*.MLP.*": "B12X", "re:.*q-proj": "flashinfer-cutlass"}
    )
    assert config.linear_backend_targets == {
        "*.MLP.*": "b12x",
        "re:.*q-proj": "flashinfer_cutlass",
    }


@pytest.mark.parametrize(
    "targets",
    [
        {"*": "b12x"},  # the default is linear_backend
        {"re:(": "b12x"},  # invalid regex
        {"*.mlp.*": "no_such_backend"},
        {},
    ],
)
def test_invalid_targets_are_rejected(targets):
    with pytest.raises(ValueError):
        KernelConfig(linear_backend_targets=targets)


def test_cli_value_is_a_backend_or_a_dict():
    assert _parse_linear_backend("Flashinfer-Cutlass") == "flashinfer_cutlass"
    assert _parse_linear_backend('{"*": "B12X", "model.Layers.0.*": "auto"}') == {
        "*": "b12x",
        "model.Layers.0.*": "auto",
    }
    for bad in ("no_such_backend", "{not json", '["b12x"]', '{"*.mlp.*": "nope"}'):
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_linear_backend(bad)


def test_cli_dict_splits_into_default_and_targets():
    assert _split_linear_backend("b12x") == ("b12x", None)
    assert _split_linear_backend({"*": "b12x"}) == ("b12x", None)
    assert _split_linear_backend({"draft_model.*": "auto"}) == (
        "auto",
        {"draft_model.*": "auto"},
    )
    assert _split_linear_backend({"*": "b12x", "*.lm_head": "auto"}) == (
        "b12x",
        {"*.lm_head": "auto"},
    )


def test_targets_change_compile_factors():
    plain = KernelConfig().compile_factors()
    assert "linear_backend_targets" not in plain
    factors = KernelConfig(linear_backend_targets={"*.mlp.*": "b12x"}).compile_factors()
    assert "linear_backend_targets" in factors


# --- matching ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("model.layers.0.mlp.down_proj", "b12x"),  # fnmatch
        ("model.layers.3.self_attn.o_proj", "cutlass"),  # re:
        ("lm_head", "auto"),  # exact
        ("model.layers.0.self_attn.qkv_proj", None),  # no match
    ],
)
def test_resolve_matches_like_quantization_targets(use_config, prefix, expected):
    targets = {
        "*.mlp.*": "b12x",
        "re:model\\.layers\\.\\d+\\.self_attn\\.o_proj": "cutlass",
        "lm_head": "auto",
    }
    use_config(linear_backend_targets=targets)
    assert resolve_layer_linear_backend(prefix) == expected


def test_resolve_without_targets_is_none(use_config):
    use_config(linear_backend="b12x")
    assert resolve_layer_linear_backend("model.layers.0.mlp.down_proj") is None


def test_a_layer_matching_two_patterns_is_an_error(use_config):
    targets = {"*.mlp.*": "b12x", "*.down_proj": "cutlass"}
    use_config(linear_backend_targets=targets)
    with pytest.raises(ValueError, match="more than one"):
        resolve_layer_linear_backend("model.layers.0.mlp.down_proj")


_PACKED = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
_QKV = "model.layers.0.self_attn.qkv_proj"


@pytest.mark.parametrize(
    ("targets", "expected"),
    [
        ({"*.qkv_proj": "b12x", "*.q_proj": "cutlass"}, "b12x"),  # fused name wins
        ({"re:.*\\.[qkv]_proj": "cutlass"}, "cutlass"),  # all shards, one backend
        (
            {"*.q_proj": "cutlass", "*.k_proj": "cutlass", "*.v_proj": "cutlass"},
            "cutlass",
        ),
    ],
)
def test_fused_layers_match_by_name_or_all_shards(use_config, targets, expected):
    use_config(linear_backend_targets=targets)
    assert resolve_layer_linear_backend(_QKV, _PACKED) == expected


@pytest.mark.parametrize(
    ("targets", "error"),
    [
        ({"*.q_proj": "cutlass"}, "Only some shards"),
        ({"*.q_proj": "cutlass", "re:.*\\.[kv]_proj": "b12x"}, "different backends"),
    ],
)
def test_fused_layer_shards_must_agree(use_config, targets, error):
    use_config(linear_backend_targets=targets)
    with pytest.raises(ValueError, match=error):
        resolve_layer_linear_backend(_QKV, _PACKED)


def test_draft_layers_match_under_draft_model_prefix(use_config):
    assert (
        matching_name("model.layers.0.mlp.down_proj") == "model.layers.0.mlp.down_proj"
    )
    with draft_model_scope():
        assert matching_name("model.layers.0.mlp.down_proj") == (
            "draft_model.model.layers.0.mlp.down_proj"
        )
        assert matching_name("lm_head") == "draft_model.lm_head"
        # A drafter built under a `draft_model` prefix is qualified once.
        assert matching_name("draft_model.lm_head") == "draft_model.lm_head"
        assert matching_name("") == "draft_model"

    # EAGLE reuses the target's layer names: only the draft layer matches.
    targets = {"draft_model.*": "auto", "*.mlp.*": "b12x"}
    use_config(linear_backend_targets=targets)
    assert resolve_layer_linear_backend("model.layers.0.mlp.down_proj") == "b12x"
    with draft_model_scope():
        assert resolve_layer_linear_backend("model.layers.0.self_attn.o_proj") == "auto"
        # `*.mlp.*` matches the draft name as well.
        with pytest.raises(ValueError, match="more than one"):
            resolve_layer_linear_backend("model.layers.0.mlp.down_proj")


# --- precedence --------------------------------------------------------------


def test_layer_pattern_wins_over_per_quant_and_global(use_config):
    use_config(linear_backend="cutlass", linear_backend_per_quant={"fp8_w8a8": "b12x"})
    assert _get_linear_backend(quantization="fp8_w8a8") == "b12x"
    assert _get_linear_backend(quantization="nvfp4") == "cutlass"
    layer = torch.nn.Module()
    layer.linear_backend_override = "auto"  # an explicit `auto` counts
    with layer_linear_backend_scope(layer):
        assert _get_linear_backend(quantization="fp8_w8a8") == "auto"
        # A layer without a pattern inside a patterned one falls back.
        with layer_linear_backend_scope(torch.nn.Module()):
            assert current_layer_linear_backend() is None
            assert _get_linear_backend(quantization="fp8_w8a8") == "b12x"
    assert current_layer_linear_backend() is None


# --- layers -------------------------------------------------------------------


class _RecordingMethod(QuantizeMethodBase):
    """Records the backend a kernel selector would see at each stage."""

    def __init__(self, seen: list):
        self.seen = seen
        seen.append(("build", _get_linear_backend(quantization="fp8_w8a8")))

    def create_weights(self, layer, *args, **kwargs):
        self.seen.append(("create", _get_linear_backend(quantization="fp8_w8a8")))
        layer.register_parameter(
            "weight", torch.nn.Parameter(torch.empty(4, 4), requires_grad=False)
        )

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError

    def process_weights_after_loading(self, layer):
        self.seen.append(("process", _get_linear_backend(quantization="fp8_w8a8")))


def _quantized_layer(monkeypatch, prefix: str, seen: list) -> ReplicatedLinear:
    monkeypatch.setattr(
        linear_module,
        "resolve_quant_method",
        lambda quant_config, layer, prefix: _RecordingMethod(seen),
    )
    quant_config = SimpleNamespace(packed_modules_mapping={})
    return ReplicatedLinear(
        4, 4, bias=False, quant_config=quant_config, prefix=prefix, disable_tp=True
    )


def test_linear_layer_selects_with_its_pattern(use_config, monkeypatch):
    targets = {"*.mlp.*": "auto"}
    use_config(linear_backend="b12x", linear_backend_targets=targets)
    seen: list = []
    mlp = _quantized_layer(monkeypatch, "model.layers.0.mlp.down_proj", seen)
    attn = _quantized_layer(monkeypatch, "model.layers.0.self_attn.o_proj", seen)
    assert mlp.linear_backend_override == "auto"
    assert attn.linear_backend_override is None
    assert seen == [
        ("build", "auto"),
        ("create", "auto"),
        ("build", "b12x"),
        ("create", "b12x"),
    ]


def test_post_load_reselection_sees_the_layer_pattern(use_config, monkeypatch):
    """Weight post-processing runs outside the layer's construction, e.g. for
    ModelOpt MXFP8 BMM reselection."""
    from vllm.model_executor.model_loader import utils as loader_utils

    use_config(linear_backend="b12x", linear_backend_targets={"*.mlp.*": "auto"})
    seen: list = []
    model = torch.nn.Module()
    model.mlp = _quantized_layer(monkeypatch, "model.layers.0.mlp.down_proj", seen)
    model.o_proj = _quantized_layer(monkeypatch, "model.layers.0.o_proj", seen)
    seen.clear()
    monkeypatch.setattr(loader_utils, "maybe_retie_word_embeddings", lambda *a: None)
    monkeypatch.setattr(loader_utils, "finalize_model_weights", lambda *a: None)
    loader_utils.process_weights_after_loading(
        model, SimpleNamespace(), torch.device("cpu")
    )
    assert seen == [("process", "auto"), ("process", "b12x")]


def test_unquantized_layer_dispatches_with_its_pattern(use_config, monkeypatch):
    dispatched = []
    monkeypatch.setattr(
        linear_module,
        "dispatch_unquantized_gemm",
        lambda backend: dispatched.append(backend),
    )
    # Only the backend picked at construction matters here.
    monkeypatch.setattr(
        linear_module.UnquantizedLinearMethod,
        "create_weights",
        lambda self, layer, *args, **kwargs: None,
    )
    use_config(linear_backend="b12x", linear_backend_targets={"*.mlp.*": "auto"})
    ReplicatedLinear(
        4, 4, bias=False, prefix="model.layers.0.mlp.up_proj", disable_tp=True
    )
    ReplicatedLinear(4, 4, bias=False, prefix="model.layers.0.o_proj", disable_tp=True)
    assert dispatched == ["auto", "b12x"]


# --- consumers of the global value ------------------------------------------


def test_deep_gemm_request_follows_the_layer():
    from vllm.utils.deep_gemm import is_deep_gemm_fp8_linear_requested

    config = KernelConfig(linear_backend_targets={"*.mlp.*": "deep_gemm"})
    # The model-level decision keeps DeepGEMM available for the patterned layers.
    assert is_deep_gemm_fp8_linear_requested(config, any_layer=True)
    assert not is_deep_gemm_fp8_linear_requested(config)
    layer = torch.nn.Module()
    layer.linear_backend_override = "deep_gemm"
    with layer_linear_backend_scope(layer):
        assert is_deep_gemm_fp8_linear_requested(config)


def test_weight_cache_key_tracks_targets(tmp_path):
    from vllm.config import CacheConfig
    from vllm.preload.protocol import WeightCacheKey

    model_config = SimpleNamespace(
        model=str(tmp_path),
        dtype=torch.bfloat16,
        quantization=None,
        quantization_config=None,
        revision=None,
        hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        hf_text_config=SimpleNamespace(),
        multimodal_config=None,
    )

    def key(targets):
        return WeightCacheKey.from_model_config(
            model_config,
            1,
            0,
            cache_config=CacheConfig(),
            kernel_config=KernelConfig(linear_backend_targets=targets),
        )

    a = key({"*.mlp.*": "b12x", "lm_head": "auto"})
    assert a == key({"lm_head": "auto", "*.mlp.*": "b12x"})
    assert a.mismatched_fields(key({"*.mlp.*": "cutlass", "lm_head": "auto"})) == [
        "linear_backend_targets"
    ]
