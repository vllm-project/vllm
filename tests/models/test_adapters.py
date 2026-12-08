# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for model adapter weight loading (adapters.py)."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import BertConfig, Gemma3Config, PreTrainedConfig, Qwen2Config

from vllm.config import LoadConfig, ModelConfig, VllmConfig
from vllm.model_executor.models.adapters import (
    _create_pooling_model_cls,
    _load_dense_weights,
    _load_st_projector,
    _resolve_num_labels,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
)
from vllm.transformers_utils.config import InvalidSentenceTransformersModulePath

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "escape", ["absolute", "parent", "directory_symlink", "file_symlink"]
)
@pytest.mark.parametrize("filename", ["model.safetensors", "pytorch_model.bin"])
def test_dense_weights_reject_outside_model(tmp_path, escape, filename):
    model = tmp_path / "model"
    model.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / filename).touch()

    if escape == "absolute":
        folder = str(victim)
    elif escape == "parent":
        folder = "../victim"
    elif escape == "directory_symlink":
        (model / "linked").symlink_to(victim, target_is_directory=True)
        folder = "linked"
    else:
        (model / "module").mkdir()
        (model / "module" / filename).symlink_to(victim / filename)
        folder = "module"

    config = SimpleNamespace(model=str(model), revision=None)
    with pytest.raises(InvalidSentenceTransformersModulePath):
        _load_dense_weights(torch.nn.Linear(4, 2), folder, config)


@pytest.mark.parametrize(
    "safetensors_error",
    [None, "shape", "bias"],
    ids=["complete", "shape-fallback", "bias-fallback"],
)
def test_dense_weights_load_within_model(
    tmp_path, dense_model_config, safetensors_error
):
    folder = tmp_path / "2_Dense"
    folder.mkdir()
    weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    bias = torch.tensor([1.0, -2.0])
    weights = {"linear.weight": weight, "linear.bias": bias}
    safetensors_weights = weights.copy()
    if safetensors_error == "shape":
        safetensors_weights["linear.weight"] = weight.T.contiguous()
    elif safetensors_error == "bias":
        safetensors_weights = {"linear.weight": torch.zeros_like(weight)}
    save_file(safetensors_weights, folder / "model.safetensors")
    if safetensors_error is not None:
        torch.save(weights, folder / "pytorch_model.bin")

    linear = torch.nn.Linear(4, 2)
    _load_dense_weights(linear, "2_Dense", dense_model_config)
    torch.testing.assert_close(linear.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(linear.bias, bias, rtol=0, atol=0)


@pytest.fixture
def dense_model_config(tmp_path):
    BertConfig(
        architectures=["BertModel"],
        hidden_size=4,
        num_attention_heads=1,
        num_hidden_layers=1,
    ).save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path), runner="pooling", dtype="float32")


def _write_dense_modules(
    model_path,
    *folders,
    module_type="sentence_transformers.models.Dense",
    out_features=3,
    activation="torch.nn.modules.linear.Identity",
):
    (model_path / "modules.json").write_text(
        json.dumps([{"type": module_type, "path": folder} for folder in folders])
    )
    config = {
        "in_features": 4,
        "out_features": out_features,
        "bias": False,
        "activation_function": activation,
    }
    for folder in folders:
        module_path = model_path / folder
        module_path.mkdir()
        (module_path / "config.json").write_text(json.dumps(config))


def test_st_projector_is_optional_without_dense(dense_model_config):
    assert _load_st_projector(dense_model_config) is None


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("config", r"config\.json.*not found"),
        ("weights", r"model\.safetensors.*not found.*pytorch_model\.bin.*not found"),
        ("shape", r"torch\.Size\(\[2, 4\]\).*torch\.Size\(\[3, 4\]\)"),
        ("activation", r"unsupported_act.*not supported"),
    ],
    ids=["missing-config", "missing-weights", "weight-shape", "activation"],
)
def test_st_projector_reports_dense_load_failure(
    tmp_path, dense_model_config, failure, reason
):
    _write_dense_modules(
        tmp_path,
        "2_Dense",
        activation="unsupported_act" if failure == "activation" else "relu",
    )
    module_path = tmp_path / "2_Dense"
    if failure != "weights":
        weight = torch.ones(2 if failure == "shape" else 3, 4)
        save_file({"linear.weight": weight}, module_path / "model.safetensors")
    if failure == "config":
        (module_path / "config.json").unlink()

    with pytest.raises(ValueError, match=rf"2_Dense.*{reason}"):
        _load_st_projector(dense_model_config)


def test_st_projector_rejects_partial_dense_stack(tmp_path, dense_model_config):
    _write_dense_modules(
        tmp_path,
        "2_Dense",
        "3_Dense",
        "4_Dense",
        module_type="pylate.models.Dense.Dense",
        out_features=4,
    )
    for folder in ("2_Dense", "4_Dense"):
        save_file(
            {"linear.weight": torch.eye(4)}, tmp_path / folder / "model.safetensors"
        )

    with pytest.raises(ValueError, match=r"3_Dense.*model\.safetensors.*not found"):
        _load_st_projector(dense_model_config)


def test_st_projector_rejects_outside_weight_file(tmp_path):
    model = tmp_path / "model"
    folder = model / "2_Dense"
    folder.mkdir(parents=True)
    victim = tmp_path / "victim.safetensors"
    victim.touch()
    (folder / "model.safetensors").symlink_to(victim)
    (folder / "config.json").write_text(
        json.dumps({"in_features": 4, "out_features": 2, "bias": False})
    )
    (model / "modules.json").write_text(
        json.dumps([{"type": "sentence_transformers.models.Dense", "path": "2_Dense"}])
    )

    config = SimpleNamespace(model=str(model), revision=None, head_dtype=torch.float32)
    with pytest.raises(InvalidSentenceTransformersModulePath):
        _load_st_projector(config)


class SimpleInnerModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(4, 8, bias=False)
        self.layer0 = torch.nn.Linear(8, 8, bias=False)
        self.layer1 = torch.nn.Linear(8, 8, bias=False)
        self.norm = torch.nn.Linear(8, 4, bias=False)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if name in params:
                params[name].data.copy_(tensor)
                loaded.add(name)
        return loaded


class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleInnerModel()
        self.lm_head = torch.nn.Linear(8, 16, bias=False)

    def load_weights(self, weights):
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)


class PackedWeightInnerModel(torch.nn.Module):
    """Remaps q_proj/k_proj into a fused qkv_proj (Qwen2/Llama pattern)."""

    def __init__(self):
        super().__init__()
        self.qkv_proj = torch.nn.Linear(4, 16, bias=False)
        self.out = torch.nn.Linear(8, 4, bias=False)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if name == "q_proj.weight":
                params["qkv_proj.weight"].data[:8].copy_(tensor)
                loaded.add("qkv_proj.weight")
            elif name == "k_proj.weight":
                params["qkv_proj.weight"].data[8:].copy_(tensor)
                loaded.add("qkv_proj.weight")
            elif name in params:
                params[name].data.copy_(tensor)
                loaded.add(name)
        return loaded


class PackedWeightModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = PackedWeightInnerModel()
        self.lm_head = torch.nn.Linear(4, 8, bias=False)

    def load_weights(self, weights):
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)


def _buffer_reusing_iterator(weight_dict):
    """Yield weights through a shared buffer overwritten each step.

    Mimics `runai_model_streamer` with `RUNAI_STREAMER_MEMORY_LIMIT=0`.
    """
    buf = None
    for name, tensor in weight_dict.items():
        if buf is None or buf.numel() < tensor.numel():
            buf = torch.empty(tensor.numel(), dtype=tensor.dtype)
        view = buf[: tensor.numel()].view(tensor.shape)
        view.copy_(tensor)
        yield name, view


def _make_pooling_model(base_cls=SimpleModel, load_format="fastsafetensors"):
    PoolingModel = _create_pooling_model_cls(base_cls)
    model = base_cls()
    model.__class__ = PoolingModel
    model.vllm_config = VllmConfig(load_config=LoadConfig(load_format=load_format))
    model.lm_head = StageMissingLayer("output", model.lm_head)
    return model


def _make_reference_weights():
    torch.manual_seed(42)
    return {
        "model.embed.weight": torch.randn(8, 4),
        "model.layer0.weight": torch.randn(8, 8),
        "model.layer1.weight": torch.randn(8, 8),
        "model.norm.weight": torch.randn(4, 8),
        "lm_head.weight": torch.randn(16, 8),
    }


def _make_packed_reference_weights():
    torch.manual_seed(42)
    return {
        "model.q_proj.weight": torch.randn(8, 4),
        "model.k_proj.weight": torch.randn(8, 4),
        "model.out.weight": torch.randn(4, 8),
        "lm_head.weight": torch.randn(8, 4),
    }


def _load_and_compare(model, ref, expected):
    for p in model.parameters():
        p.data.zero_()
    model.load_weights(_buffer_reusing_iterator(ref))
    for name, param in model.named_parameters():
        assert torch.equal(param.data, expected[name]), name


def test_pooling_load_weights_with_buffer_reuse():
    """Ensure ModelForPooling.load_weights works with buffer-reusing iterators."""
    ref = _make_reference_weights()

    ground_truth = SimpleModel()
    ground_truth.load_weights(ref.items())
    expected = {n: p.data.clone() for n, p in ground_truth.named_parameters()}

    _load_and_compare(_make_pooling_model(), ref, expected)


def test_pooling_load_weights_clones_probed_weights():
    """Ensure probed weights survive buffer reuse during packed remapping."""
    ref = _make_packed_reference_weights()

    ground_truth = PackedWeightModel()
    ground_truth.load_weights(ref.items())
    expected = {n: p.data.clone() for n, p in ground_truth.named_parameters()}

    _load_and_compare(_make_pooling_model(PackedWeightModel), ref, expected)


class _LanguageModelInner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(4, 8, bias=False)
        self.layer0 = torch.nn.Linear(8, 8, bias=False)


class _LanguageModelWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _LanguageModelInner()


class ModelWithWeightsMapper(torch.nn.Module):
    """Stand-in for models whose keys only align after hf_to_vllm_mapper.

    Checkpoint keys like `model.language_model.*` never match
    `""` / `model.` + raw name against `language_model.model.*` params.
    The pooling prefix probe must consult the mapper so it can early-exit.
    """

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "language_model.model.",
        }
    )

    def __init__(self):
        super().__init__()
        self.language_model = _LanguageModelWrapper()
        self.lm_head = torch.nn.Linear(8, 16, bias=False)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        self.seen_names = []
        for name, tensor in weights:
            self.seen_names.append(name)
            mapped = self.hf_to_vllm_mapper._map_name(name)
            if mapped is not None and mapped in params:
                params[mapped].data.copy_(tensor)
                loaded.add(mapped)
        return loaded


def test_pooling_prefix_probe_uses_hf_to_vllm_mapper(monkeypatch):
    """Mapper lets the prefix probe early-exit without cloning the full ckpt.

    Checkpoint keys only align after `hf_to_vllm_mapper`. The probe must use
    the mapped name for membership, keep forwarding original names to the
    parent loader, and stop after the first hit instead of cloning everything.
    """
    ref = {
        "model.language_model.embed.weight": torch.randn(8, 4),
        "model.language_model.layer0.weight": torch.randn(8, 8),
        "model.language_model.extra0.weight": torch.randn(8, 8),
        "model.language_model.extra1.weight": torch.randn(8, 8),
        "model.language_model.extra2.weight": torch.randn(8, 8),
    }

    # Sanity: none of these keys match the generic "" / "model." probe.
    model = _make_pooling_model(ModelWithWeightsMapper)
    params = dict(model.named_parameters())
    for name in ref:
        assert name not in params
        assert f"model.{name}" not in params

    clone_count = 0
    original_clone = torch.Tensor.clone

    def counting_clone(self, *args, **kwargs):
        nonlocal clone_count
        clone_count += 1
        return original_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", counting_clone)

    loaded = model.load_weights(iter(ref.items()))

    # First key maps onto a param, so the probe clones once and breaks.
    assert clone_count == 1
    assert clone_count < len(ref)
    # Parent still receives original (unmapped, unprefixed) checkpoint names.
    assert model.seen_names == list(ref.keys())
    assert loaded == {
        "language_model.model.embed.weight",
        "language_model.model.layer0.weight",
    }


def test_pooling_load_weights_skips_clone_for_owned_tensor_formats(monkeypatch):
    """Whitelisted load formats yield owned tensors, so probing must not clone."""
    ref = _make_reference_weights()
    model = _make_pooling_model(load_format="runai_streamer")

    clone_count = 0
    original_clone = torch.Tensor.clone

    def counting_clone(self, *args, **kwargs):
        nonlocal clone_count
        clone_count += 1
        return original_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", counting_clone)
    model.load_weights(iter(ref.items()))

    assert clone_count == 0


def _composite_config(outer_labels=None, inner_labels=None):
    """Build a multimodal-style config whose text_config is a separate object."""
    config = Gemma3Config(text_config={"num_hidden_layers": 1})
    if outer_labels is not None:
        config.num_labels = outer_labels
    if inner_labels is not None:
        config.get_text_config().num_labels = inner_labels
    return config


def test_resolve_num_labels_text_only_config():
    config = Qwen2Config(num_labels=7)
    assert config.get_text_config() is config
    assert _resolve_num_labels(config, config.get_text_config()) == 7


def test_resolve_num_labels_defaults_when_undeclared():
    config = _composite_config()
    assert (
        _resolve_num_labels(config, config.get_text_config())
        == PreTrainedConfig().num_labels
    )


def test_resolve_num_labels_declared_on_outer_config():
    """Multimodal checkpoints keep id2label/problem_type on the top-level config."""
    config = _composite_config(outer_labels=20)
    assert config.get_text_config().num_labels == PreTrainedConfig().num_labels
    assert _resolve_num_labels(config, config.get_text_config()) == 20


def test_resolve_num_labels_declared_on_text_config():
    """Overrides written into text_config keep working."""
    config = _composite_config(inner_labels=5)
    assert _resolve_num_labels(config, config.get_text_config()) == 5


def test_resolve_num_labels_outer_wins_when_both_declared():
    config = _composite_config(outer_labels=20, inner_labels=5)
    assert _resolve_num_labels(config, config.get_text_config()) == 20
