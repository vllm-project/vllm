# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from unittest.mock import patch

import pytest
import torch

from tests.quantization.reference_mxfp4 import dq_mxfp4_torch
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.quark.embedding import (
    QuarkMxfp4EmbeddingMethod,
)
from vllm.model_executor.layers.quantization.quark.quark import (
    QuarkConfig,
    QuarkLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.utils.import_utils import has_quark

needs_quark_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_quark()),
    reason="MXFP4 decoding needs a GPU and the amd-quark package",
)

_MXFP4_WEIGHT = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "group_size": 32,
    "ch_axis": -1,
    "is_dynamic": False,
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
    "symmetric": None,
}
_WEIGHT_ONLY = {
    "weight": _MXFP4_WEIGHT,
    "input_tensors": None,
    "output_tensors": None,
    "bias": None,
}


def _config(embedding: dict | None = _WEIGHT_ONLY, exclude=()) -> QuarkConfig:
    layers = {} if embedding is None else {"model.embed_tokens": embedding}
    return QuarkConfig.from_config(
        copy.deepcopy(
            {
                "quant_method": "quark",
                "global_quant_config": _WEIGHT_ONLY,
                "layer_quant_config": layers,
                "layer_type_quant_config": {},
                "exclude": list(exclude),
                "export": {"kv_cache_group": [], "pack_method": "reorder"},
            }
        )
    )


def _build(cls, config, vocab=37, hidden=64, packed=True, prefix=None):
    if prefix is None:
        prefix = "lm_head" if cls is ParallelLMHead else "model.embed_tokens"
    if packed:
        config.weight_scale_names.add(f"{prefix}.weight_scale")
    return cls(
        vocab,
        hidden,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix=prefix,
    )


def _load(layer, vocab=37, hidden=64):
    """Load random MXFP4 data and return the table it stands for."""
    torch.manual_seed(0)
    weight = torch.randint(0, 256, (vocab, hidden // 2), dtype=torch.uint8)
    scale = torch.randint(118, 128, (vocab, hidden // 32), dtype=torch.uint8)
    layer.weight_loader(layer.weight, weight)
    layer.weight_loader(layer.weight_scale, scale)
    layer.cuda()
    layer.quant_method.process_weights_after_loading(layer)
    return dq_mxfp4_torch(weight, scale, torch.bfloat16).view(vocab, hidden)


@needs_quark_gpu
# 6656 is a multiple of the 512 values the decode kernel works on, the others are not.
@pytest.mark.parametrize("hidden", [64, 2880, 6656])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_mxfp4_embedding_matches_reference_dequant(default_vllm_config, hidden):
    layer = _build(VocabParallelEmbedding, _config(), hidden=hidden)
    assert isinstance(layer.quant_method, QuarkMxfp4EmbeddingMethod)
    table = _load(layer, hidden=hidden)
    assert layer.weight.dtype == torch.uint8

    ids = torch.tensor([[0, 5, 36], [5, 5, 1]])
    torch.testing.assert_close(layer(ids.cuda()).cpu(), table[ids], rtol=0, atol=0)
    compiled = torch.compile(layer, fullgraph=True, dynamic=True)
    for num_ids in (1, 2, 7, 33):
        ids = torch.arange(num_ids)
        out = compiled(ids.cuda()).cpu()
        torch.testing.assert_close(out, table[ids], rtol=0, atol=0)

    with pytest.raises(NotImplementedError, match="cannot be tied"):
        layer.quant_method.apply(layer, torch.zeros(1, hidden, dtype=torch.bfloat16))


@needs_quark_gpu
@pytest.mark.parametrize("dequant_at_load", ["0", "1"])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_mxfp4_lm_head_matches_reference_dequant(
    default_vllm_config, monkeypatch, dequant_at_load
):
    monkeypatch.setenv("VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD", dequant_at_load)
    layer = _build(ParallelLMHead, _config())
    assert type(layer.quant_method) is QuarkLinearMethod
    table = _load(layer).cuda()
    x = torch.randn(3, 64, dtype=torch.bfloat16, device="cuda")
    out = layer.quant_method.apply(layer, x)[:, : len(table)]
    expected = torch.nn.functional.linear(x, table)
    torch.testing.assert_close(out, expected)


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_unquantized_vocab_layers(default_vllm_config):
    # The global config covers both, but the checkpoint has no packed weight.
    for cls in (VocabParallelEmbedding, ParallelLMHead):
        layer = _build(cls, _config(embedding=None), packed=False)
        assert layer.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_lm_head_with_nested_prefix(default_vllm_config, packed):
    # Multimodal exports name the head `lm_head`, both in `exclude` and in the
    # checkpoint, while vLLM calls the layer `language_model.lm_head`.
    config = _config(embedding=None, exclude=[] if packed else ["lm_head"])
    if packed:
        config.weight_scale_names = {"lm_head.weight_scale"}
    else:
        act = {**_MXFP4_WEIGHT, "is_dynamic": True}
        config.quant_config["global_quant_config"] = {
            **_WEIGHT_ONLY,
            "input_tensors": act,
        }
    config.apply_vllm_mapper(
        WeightsMapper(orig_to_new_prefix={"lm_head.": "language_model.lm_head."})
    )
    layer = _build(
        ParallelLMHead, config, packed=False, prefix="language_model.lm_head"
    )
    assert layer.weight.dtype == (torch.uint8 if packed else torch.bfloat16)


@pytest.mark.parametrize("cls", [VocabParallelEmbedding, ParallelLMHead])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_vocab_layers_without_prefix_stay_unquantized(default_vllm_config, cls):
    # Some models build these layers without a prefix, which must not pick up the
    # config of an unrelated layer.
    config = _config(embedding=None)
    act = {**_MXFP4_WEIGHT, "is_dynamic": True}
    config.quant_config["layer_quant_config"] = {
        "model.layers.0.mlp.down_proj": {**_WEIGHT_ONLY, "input_tensors": act}
    }
    layer = cls(37, 64, params_dtype=torch.bfloat16, quant_config=config)
    assert layer.weight.dtype == torch.bfloat16


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_mxfp4_embedding_rejects_quantized_input(default_vllm_config):
    act = {**_MXFP4_WEIGHT, "is_dynamic": True}
    with pytest.raises(NotImplementedError, match="only support MXFP4 weights"):
        _build(VocabParallelEmbedding, _config({**_WEIGHT_ONLY, "input_tensors": act}))


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_tied_lm_head():
    # OPT ties its word embeddings to the LM head.
    config = VllmConfig(model_config=ModelConfig("facebook/opt-125m"))
    with set_current_vllm_config(config):
        with pytest.raises(ValueError, match="cannot be tied"):
            _build(VocabParallelEmbedding, _config())
        layer = _build(VocabParallelEmbedding, _config(embedding=None), packed=False)
        assert layer.weight.dtype == torch.bfloat16


def test_wildcard_patterns_resolve_to_checkpoint_names():
    config = _config(embedding=None)
    pattern = "*language_model.embed_tokens"
    config.quant_config["layer_quant_config"] = {pattern: _WEIGHT_ONLY}
    names = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight_scale",
        "model.language_model.norm.weight",
    ]
    with patch(
        "vllm.model_executor.layers.quantization.quark.quark."
        "get_safetensors_params_metadata",
        return_value=dict.fromkeys(names, {}),
    ):
        config._expand_layer_patterns("model", None)
    assert list(config.quant_config["layer_quant_config"]) == [
        "model.language_model.embed_tokens",
        pattern,
    ]


def _update_config(config, names):
    with patch(
        "vllm.model_executor.layers.quantization.quark.quark."
        "get_safetensors_params_metadata",
        return_value=dict.fromkeys(names, {}),
    ):
        config.maybe_update_config("model")


def test_expanded_names_do_not_match_parent_modules():
    config = _config(embedding=None)
    child = {**_WEIGHT_ONLY, "input_tensors": {**_MXFP4_WEIGHT, "is_dynamic": True}}
    config.quant_config["layer_quant_config"] = {"*mlp.experts.*.down_proj": child}
    _update_config(config, ["model.layers.1.mlp.experts.0.down_proj.weight"])
    name = "model.layers.1.mlp.experts.0.down_proj"
    assert config.get_layer_quant_config_from_name(name) == child
    assert config.get_layer_quant_config_from_name("model.layers.1.mlp.experts") is None


def test_lm_head_entry_follows_the_vllm_name():
    config = _config(embedding=None)
    head = {**_WEIGHT_ONLY, "weight": {**_MXFP4_WEIGHT, "group_size": 64}}
    config.quant_config["layer_quant_config"] = {"lm_head": head}
    _update_config(config, ["lm_head.weight", "lm_head.weight_scale"])
    config.apply_vllm_mapper(
        WeightsMapper(orig_to_new_prefix={"lm_head.": "language_model.lm_head."})
    )
    assert config.get_layer_quant_config_from_name("language_model.lm_head") == head
