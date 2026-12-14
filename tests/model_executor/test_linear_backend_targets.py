# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer linear backends from `kernel_config.linear_backend_targets`."""

import argparse
from types import SimpleNamespace

import pytest
import torch

from vllm.config import KernelConfig
from vllm.engine.arg_utils import (
    _apply_linear_backend,
    _parse_linear_backend,
    _split_linear_backend,
)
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
    # Without `"*"`, `linear_backend` is left alone.
    assert _split_linear_backend({"draft_model.*": "auto"}) == (
        None,
        {"draft_model.*": "auto"},
    )
    assert _split_linear_backend({"*": "b12x", "*.lm_head": "auto"}) == (
        "b12x",
        {"*.lm_head": "auto"},
    )


def test_regex_keys_use_the_matcher_regex_engine():
    # `\p{L}` is valid for `regex`, which the shared matcher uses, but not
    # for the stdlib `re`.
    config = KernelConfig(linear_backend_targets={r"re:\p{L}+\.lm_head": "auto"})
    assert config.linear_backend_targets == {r"re:\p{L}+\.lm_head": "auto"}


@pytest.mark.parametrize(
    "value",
    [
        {"*": "no_such_backend"},
        {"*": "b12x", "re:(": "auto"},
        {"*": 3},
        {"*": None},
    ],
)
def test_python_dict_values_are_validated(value):
    # EngineArgs can be built in Python, bypassing the CLI parser.
    with pytest.raises(ValueError):
        _split_linear_backend(value)


@pytest.mark.parametrize(
    ("value", "backend", "targets"),
    [
        ("auto", "cutlass", None),  # the default keeps kernel_config's value
        ("B12X", "b12x", None),
        ({"*": "auto"}, "auto", None),  # an explicit `"*"` overrides
        ({"*": "B12X", "*.lm_head": "Auto"}, "b12x", {"*.lm_head": "auto"}),
        ({"*.lm_head": "auto"}, "cutlass", {"*.lm_head": "auto"}),
    ],
)
def test_engine_args_value_applies_to_kernel_config(value, backend, targets):
    kernel_config = KernelConfig(linear_backend="cutlass")
    _apply_linear_backend(kernel_config, value)
    assert kernel_config.linear_backend == backend
    assert kernel_config.linear_backend_targets == targets


@pytest.mark.parametrize(
    ("value", "targets"),
    [
        ("b12x", {"lm_head": "auto"}),
        ({"*": "b12x"}, {"lm_head": "auto"}),  # no patterns: kept
        ({"*": "b12x", "*.mlp.*": "cutlass"}, {"*.mlp.*": "cutlass"}),  # replaced
    ],
)
def test_engine_args_patterns_replace_kernel_config_targets(value, targets):
    kernel_config = KernelConfig(linear_backend_targets={"lm_head": "auto"})
    _apply_linear_backend(kernel_config, value)
    assert kernel_config.linear_backend == "b12x"
    assert kernel_config.linear_backend_targets == targets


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
        # An unnamed draft layer is still covered by `draft_model.*`.
        assert matching_name("") == "draft_model."

    # EAGLE reuses the target's layer names: only the draft layer matches.
    targets = {"draft_model.*": "auto", "*.mlp.*": "b12x"}
    use_config(linear_backend_targets=targets)
    assert resolve_layer_linear_backend("model.layers.0.mlp.down_proj") == "b12x"
    with draft_model_scope():
        assert resolve_layer_linear_backend("model.layers.0.self_attn.o_proj") == "auto"
        assert resolve_layer_linear_backend("") == "auto"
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


def test_drafter_lm_head_copy_matches_as_draft_model(use_config, monkeypatch):
    """The quantized lm_head copy a drafter uses, on creation and refresh."""
    from vllm.model_executor.layers.quantization.online import lm_head
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    seen: list = []

    class Method(_RecordingMethod):
        def __init__(self):
            super().__init__(seen)

    monkeypatch.setitem(lm_head._LM_HEAD_METHODS, "fp8", Method)
    targets = {
        "language_model.lm_head": "b12x",
        "draft_model.language_model.lm_head": "auto",
    }
    use_config(linear_backend="cutlass", linear_backend_targets=targets)
    source = SimpleNamespace(
        num_embeddings=64,
        embedding_dim=4,
        weight=torch.nn.Parameter(
            torch.zeros(64, 4, dtype=torch.bfloat16), requires_grad=False
        ),
        quant_method=UnquantizedEmbeddingMethod(),
        org_vocab_size=64,
        padding_size=64,
        prefix="language_model.lm_head",
        disable_tp=True,
    )
    model = torch.nn.Module()
    model.head = lm_head.quantized_lm_head_copy(source, "fp8")
    assert seen == [("build", "auto"), ("create", "auto"), ("process", "auto")]
    seen.clear()
    lm_head.refresh_quantized_lm_heads(model)
    assert seen == [("build", "auto"), ("create", "auto"), ("process", "auto")]
    # The target's own head keeps its pattern.
    assert resolve_layer_linear_backend("language_model.lm_head") == "b12x"


_NO_KERNEL = "Failed to find a kernel."


@pytest.mark.parametrize(
    ("kernel", "error", "hint"),
    [
        ({"linear_backend": "b12x"}, _NO_KERNEL, True),
        ({"linear_backend_per_quant": {"fp8_w8a8": "b12x"}}, _NO_KERNEL, True),
        ({}, _NO_KERNEL, False),  # automatic selection: nothing to override
        # Only other schemes, or this one left automatic, are forced.
        ({"linear_backend_per_quant": {"nvfp4_w4a16": "b12x"}}, _NO_KERNEL, False),
        (
            {
                "linear_backend": "b12x",
                "linear_backend_per_quant": {"fp8_w8a8": "auto"},
            },
            _NO_KERNEL,
            False,
        ),
        (
            {
                "linear_backend": "b12x",
                "linear_backend_targets": {"draft_model.*": "cutlass"},
            },
            _NO_KERNEL,
            False,  # already given its own backend
        ),
        # Not a kernel-selection failure.
        ({"linear_backend": "b12x"}, "in_features must be divisible by 16", False),
    ],
)
def test_drafter_lm_head_copy_error_names_its_pattern(
    use_config, monkeypatch, kernel, error, hint
):
    """When a forced backend cannot run the drafter's head copy, the error
    names the pattern that selects another backend for it (#70671)."""
    from vllm.model_executor.layers.quantization.online import lm_head
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    class NoKernel(_RecordingMethod):
        def __init__(self):
            raise ValueError(error)

    monkeypatch.setitem(lm_head._LM_HEAD_METHODS, "fp8", NoKernel)
    use_config(**kernel)
    source = SimpleNamespace(
        num_embeddings=64,
        embedding_dim=4,
        weight=torch.nn.Parameter(
            torch.zeros(64, 4, dtype=torch.bfloat16), requires_grad=False
        ),
        quant_method=UnquantizedEmbeddingMethod(),
        org_vocab_size=64,
        padding_size=64,
        prefix="language_model.lm_head",
        disable_tp=True,
    )
    with pytest.raises(ValueError, match=error) as exc:
        lm_head.quantized_lm_head_copy(source, "fp8")
    expected = '"draft_model.language_model.lm_head": "auto"'
    assert (expected in str(exc.value)) is hint


@pytest.mark.parametrize("is_draft", [False, True])
def test_weight_cache_daemon_builds_a_drafter_under_the_draft_prefix(
    monkeypatch, is_draft
):
    """A draft daemon must select the same kernels, and so build the same
    weight layouts, as the engine's drafter."""
    from contextlib import nullcontext

    from vllm.preload import daemon

    for name in ("set_device_index", "empty_cache"):
        monkeypatch.setattr(torch.accelerator, name, lambda *a: None)
    for name in ("memory_allocated", "memory_reserved"):
        monkeypatch.setattr(torch.accelerator, name, lambda *a: 0)
    for name in ("init_distributed_environment", "ensure_model_parallel_initialized"):
        monkeypatch.setattr(daemon, name, lambda *a, **k: None)
    monkeypatch.setattr(daemon, "set_current_vllm_config", lambda c: nullcontext())
    monkeypatch.setattr(daemon, "single_pp_stage", nullcontext)
    server = object.__new__(daemon.WeightCacheDaemon)
    server.device_index = server.global_rank = 0
    server.world_size = server.tp_size = server.pp_size = 1
    server.distributed_init_method = "unused"
    server.serves_model, server.warmup_caches = True, []
    server.vllm_config, server.is_draft = None, is_draft
    server.role = "draft" if is_draft else "target"
    server.get_model = lambda: matching_name("lm_head")
    server.load_model()
    assert server.model == ("draft_model.lm_head" if is_draft else "lm_head")


def test_drafter_fused_layers_match_by_the_model_class_shards(use_config, monkeypatch):
    """A drafter's own quant config has no packed modules mapping: shards are
    matched by the mapping of the model class being built."""
    from contextlib import nullcontext

    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models import expert_substitution
    from vllm.model_executor.models import utils as model_utils

    # Only the construction itself is under test.
    monkeypatch.setattr(
        loader_utils, "set_current_vllm_config", lambda *a, **k: nullcontext()
    )
    monkeypatch.setattr(loader_utils, "record_metadata_for_reloading", lambda m: None)
    monkeypatch.setattr(
        model_utils, "build_target_embed_for_drafter", lambda *a, **k: None
    )
    monkeypatch.setattr(loader_utils, "maybe_offload_embeddings", lambda *a: None)
    monkeypatch.setattr(
        expert_substitution, "as_expert_substitution_model", lambda cls, c: cls
    )
    use_config(linear_backend_targets={"draft_model.*.[qkv]_proj": "cutlass"})

    class Drafter(torch.nn.Module):
        packed_modules_mapping = _PACKED

        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            self.backend = resolve_layer_linear_backend(_QKV, {})
            self.unquantized = resolve_layer_linear_backend(_QKV, None)

    vllm_config = SimpleNamespace(quant_config=None)
    model_config = SimpleNamespace()
    with draft_model_scope():
        assert resolve_layer_linear_backend(_QKV, {}) is None
        drafter = loader_utils.initialize_model(
            vllm_config, model_class=Drafter, model_config=model_config
        )
    assert drafter.backend == "cutlass"
    # An unquantized layer (no quant config mapping) matches by its name only.
    assert drafter.unquantized is None
