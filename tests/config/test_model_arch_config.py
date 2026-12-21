# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ModelArchitectureConfig and its integration with ModelConfig."""

import json
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from transformers import DiffusionGemmaConfig, PreTrainedConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.config.model_arch import ModelArchitectureConfig
from vllm.transformers_utils.model_arch_config_convertor import (
    MODEL_ARCH_CONFIG_CONVERTORS,
    Gemma4ModelArchConfigConvertor,
    ModelArchConfigConvertorBase,
)

BASE_TRUST_REMOTE_CODE_MODELS = {
    "nvidia/Llama-3_3-Nemotron-Super-49B-v1",
    "XiaomiMiMo/MiMo-7B-RL",
    # Excluded: Not available online right now
    # "FreedomIntelligence/openPangu-Ultra-MoE-718B-V1.1",
}

BASE_MODELS_TO_TEST = [
    "vllm/mamba2-130m-hf",
    "mistralai/Mamba-Codestral-7B-v0.1",
    # Excluded: terratorch/torchgeo version mismatch in CPU CI environment
    # (NonGeoDataset import error). Tested in model initialization tests.
    # "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11",
    "Zyphra/Zamba2-7B-instruct",
    "tiiuae/falcon-7b",
    "tiiuae/falcon-40b",
    "vllm/deepseek_mtp_main_random",
    "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "tiny-random/qwen3-next-moe",
    "zai-org/GLM-4.5",
    "baidu/ERNIE-4.5-21B-A3B-PT",
    # Models using base convertor
    "lmsys/gpt-oss-20b-bf16",
    "deepseek-ai/DeepSeek-V3.2-Exp",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "stepfun-ai/Step-3.5-Flash",
    "meituan-longcat/LongCat-Flash-Chat",
] + list(BASE_TRUST_REMOTE_CODE_MODELS)

# (target_model, draft_model)
SPECULATIVE_MODELS = [
    ("vllm/deepseek_mtp_main_random", "vllm/deepseek_mtp_draft_random"),
    ("vllm/deepseek-v3-random", "vllm/eagle-deepseek-v3-random"),
    ("meta-llama/Meta-Llama-3-8B-Instruct", "vllm/EAGLE-LLaMA3-Instruct-8B"),
    ("meta-llama/Llama-3.1-8B-Instruct", "vllm/EAGLE3-LLaMA3.1-Instruct-8B"),
]


def _load_groundtruth(filename: str) -> dict:
    """Load groundtruth JSON from the test directory."""
    groundtruth_path = Path(__file__).parent / filename
    with open(groundtruth_path) as f:
        return json.load(f)


@pytest.mark.parametrize("has_joint_head", [False, True])
@pytest.mark.parametrize(
    "architecture", ["Qwen3_5ForConditionalGeneration", "ColQwen3_5"]
)
def test_qwen35_joint_head_selects_clef_flash(tmp_path, has_joint_head, architecture):
    """Only a Qwen3.5 generation checkpoint with a joint head selects Clef."""
    from transformers import Qwen3_5Config

    head_config = {
        "hidden_size": 4096,
        "width": 1024,
        "routing_layers": 2,
        "layers": 4,
        "heads": 16,
        "feedforward": 4096,
    }
    if has_joint_head:
        (tmp_path / "joint_head_config.json").write_text(json.dumps(head_config))
    config = Qwen3_5Config(architectures=[architecture])
    config.name_or_path = str(tmp_path)
    model_config = SimpleNamespace(
        hf_config=config,
        hf_text_config=config.text_config,
        _supports_multimodal_for_mm_prefix=lambda: True,
    )
    converted = ModelConfig.get_model_arch_config(model_config)
    if has_joint_head and architecture == "Qwen3_5ForConditionalGeneration":
        assert converted.architectures == ["ClefFlashForJointSchema"]
        assert config.joint_head_config == head_config
    else:
        assert converted.architectures == [architecture]
        assert not hasattr(config, "joint_head_config")


@pytest.mark.parametrize("has_joint_head", [False, True])
@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen4MoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    ],
)
def test_qwen4_joint_head_selects_clef2(tmp_path, has_joint_head, architecture):
    """Only a Qwen4 multimodal checkpoint with a joint head selects Clef-2."""
    from transformers import Qwen4ExpConfig

    head_config = {
        "hidden_size": 2048,
        "width": 1024,
        "routing_layers": 2,
        "layers": 4,
        "heads": 16,
        "feedforward": 4096,
    }
    if has_joint_head:
        (tmp_path / "joint_head_config.json").write_text(json.dumps(head_config))
    config = Qwen4ExpConfig(architectures=[architecture])
    config.name_or_path = str(tmp_path)
    model_config = SimpleNamespace(
        hf_config=config,
        hf_text_config=config.text_config,
        _supports_multimodal_for_mm_prefix=lambda: True,
    )
    converted = ModelConfig.get_model_arch_config(model_config)
    if has_joint_head and architecture != "Qwen4ExpForCausalLM":
        assert converted.architectures == ["Clef2ForJointSchema"]
        assert config.joint_head_config == head_config
    else:
        assert converted.architectures == [architecture]
        assert not hasattr(config, "joint_head_config")


@pytest.mark.parametrize("has_decision_config", [False, True])
@pytest.mark.parametrize(
    "architecture", ["Qwen3_5Model", "Qwen3_5ForConditionalGeneration"]
)
def test_qwen35_decision_config_selects_d3(tmp_path, has_decision_config, architecture):
    """Only a bare Qwen3.5 backbone with a decision_config.json selects d3."""
    from transformers import Qwen3_5Config

    decision_config = {
        "format_version": 1,
        "codes": ["A", "B"],
        "token_ids": [32, 33],
        "attention_mode": "noncausal_full_attention",
    }
    if has_decision_config:
        (tmp_path / "decision_config.json").write_text(json.dumps(decision_config))
    config = Qwen3_5Config(architectures=[architecture])
    config.name_or_path = str(tmp_path)
    model_config = SimpleNamespace(
        hf_config=config,
        hf_text_config=config.text_config,
        _supports_multimodal_for_mm_prefix=lambda: True,
    )
    converted = ModelConfig.get_model_arch_config(model_config)
    if has_decision_config and architecture == "Qwen3_5Model":
        assert converted.architectures == ["D3ForSequenceClassification"]
        assert config.decision_config == decision_config
    else:
        assert converted.architectures == [architecture]
        assert not hasattr(config, "decision_config")


def _assert_model_arch_config(model_config, expected: dict):
    """Assert model_arch_config matches expected values."""
    model_arch_config = model_config.model_arch_config
    assert model_arch_config.architectures == expected["architectures"]
    assert model_arch_config.model_type == expected["model_type"]
    assert model_arch_config.text_model_type == expected["text_model_type"]
    assert model_arch_config.hidden_size == expected["hidden_size"]
    assert (
        model_arch_config.total_num_hidden_layers == expected["total_num_hidden_layers"]
    )
    assert (
        model_arch_config.total_num_attention_heads
        == expected["total_num_attention_heads"]
    )
    assert model_arch_config.vocab_size == expected["vocab_size"]
    assert model_arch_config.total_num_kv_heads == expected["total_num_kv_heads"]
    assert model_arch_config.num_experts == expected["num_experts"]
    assert model_arch_config.is_deepseek_mla == expected["is_deepseek_mla"]

    torch_dtype = ModelArchConfigConvertorBase.get_torch_dtype(
        model_config.hf_config,
        model_config.model,
        revision=model_config.revision,
        config_format="hf",
    )
    assert str(torch_dtype) == expected["dtype"]
    assert model_arch_config.head_size == expected["head_size"]


def _assert_model_config_methods(model_config, expected: dict):
    """Assert model_config methods return expected values."""
    assert model_config.architectures == expected["architectures"]
    assert model_config.get_vocab_size() == expected["vocab_size"]
    assert model_config.get_hidden_size() == expected["hidden_size"]
    assert model_config.get_total_num_kv_heads() == expected["total_num_kv_heads"]
    assert model_config.get_num_experts() == expected["num_experts"]
    assert (
        model_config.get_total_num_hidden_layers()
        == expected["total_num_hidden_layers"]
    )
    assert model_config.get_head_size() == expected["head_size"]


def test_head_size_falls_back_when_head_dim_is_zero():
    """Regression test for configs that materialize missing head_dim as 0."""
    hf_config = PreTrainedConfig(
        model_type="deepseek_vl_v2",
        hidden_size=1280,
        num_attention_heads=10,
        num_key_value_heads=10,
        head_dim=0,
        kv_lora_rank=None,
    )

    convertor = ModelArchConfigConvertorBase(hf_config, hf_config)

    assert convertor.get_head_size() == 128


@pytest.mark.parametrize(
    ("kv_lora_rank", "qk_rope_head_dim", "is_mla", "head_size"),
    [(512, 64, True, 576), (256, 32, False, 64)],
)
def test_transformers_backend_mla_from_kv_lora_rank(
    kv_lora_rank, qk_rope_head_dim, is_mla, head_size
):
    """On the Transformers backend, any model type with a `kv_lora_rank` uses MLA,
    unless no MLA kernel supports its latent size (e.g. MiniCPM3's 288)."""
    hf_config = PreTrainedConfig(
        model_type="unlisted_mla",
        head_dim=64,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )
    convertor = ModelArchConfigConvertorBase(hf_config, hf_config)
    convertor.transformers_backend = True
    assert convertor.is_deepseek_mla() == is_mla
    assert convertor.get_head_size() == head_size


def test_qk_rope_head_dim_recovery_uses_model_revision(monkeypatch: pytest.MonkeyPatch):
    hf_config = PreTrainedConfig(
        model_type="deepseek_v2",
        qk_rope_head_dim=128,
        qk_nope_head_dim=128,
    )
    hf_config.name_or_path = "org/model"
    get_hf_file_to_dict = Mock(return_value={"qk_rope_head_dim": 64})

    monkeypatch.setattr(
        "vllm.transformers_utils.repo_utils.get_hf_file_to_dict",
        get_hf_file_to_dict,
    )

    convertor = ModelArchConfigConvertorBase(
        hf_config,
        hf_config,
        revision="pinned-revision",
    )

    assert convertor._get_qk_rope_head_dim() == 64
    get_hf_file_to_dict.assert_called_once_with(
        "config.json", "org/model", "pinned-revision"
    )


@pytest.mark.parametrize(
    "attribute",
    [
        "num_experts_per_tok",
        "num_experts_per_token",
        "top_k_experts",
        "moe_topk",
        "moe_top_k",
    ],
)
def test_num_experts_per_tok_aliases(attribute: str):
    hf_config = PreTrainedConfig(**{attribute: 4})
    convertor = ModelArchConfigConvertorBase(hf_config, hf_config)
    model_config = cast(
        ModelConfig,
        SimpleNamespace(
            model_arch_config=SimpleNamespace(
                num_experts_per_token=convertor.get_num_experts_per_token()
            )
        ),
    )

    assert ModelConfig.get_num_experts_per_tok(model_config) == 4


def test_num_experts_per_tok_none_is_normalized():
    hf_config = PreTrainedConfig(top_k_experts=None)
    convertor = ModelArchConfigConvertorBase(hf_config, hf_config)

    assert convertor.get_num_experts_per_token() == 0


def test_legacy_modelopt_config_without_producer_is_normalized():
    quantization_config = {
        "quantization": {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": [],
            "modelopt_quant_config": {"quant_cfg": {}},
        }
    }
    hf_config = PreTrainedConfig(quantization_config=quantization_config)

    convertor = ModelArchConfigConvertorBase(hf_config, hf_config)

    assert convertor.get_quantization_config()["quant_method"] == "modelopt_fp4"


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("quant_algo", ["MIXED_PRECISION", "mixed_precision"])
def test_modelopt_mixed_precision_config_is_normalized(legacy, quant_algo):
    quantized_layers = {"model.layers.0.mlp.down_proj": {"quant_algo": "FP8"}}
    quantization = {
        "quant_algo": quant_algo,
        "quantized_layers": quantized_layers,
    }
    quantization_config = {"quantization": quantization}
    if legacy:
        quantization["modelopt_quant_config"] = {"quant_cfg": {}}
    else:
        quantization_config["producer"] = {"name": "modelopt"}
    hf_config = PreTrainedConfig(quantization_config=quantization_config)
    convertor = ModelArchConfigConvertorBase(hf_config, hf_config)

    normalized = convertor.get_quantization_config()

    assert normalized["quant_method"] == "modelopt_mixed"
    assert normalized["quantization"]["quantized_layers"] == {
        "model.layers.0.mlp.down_proj": {"quant_algo": "FP8"}
    }


def _layer(**overrides) -> ModelArchitectureConfig:
    fields = dict(
        architectures=["X"],
        model_type="x",
        text_model_type=None,
        hidden_size=64,
        total_num_hidden_layers=3,
        total_num_attention_heads=8,
        head_size=16,
        vocab_size=32,
        total_num_kv_heads=4,
        num_experts=0,
        num_experts_per_token=0,
        quantization_config=None,
        is_deepseek_mla=False,
        is_mm_prefix_lm=False,
        rswa_window=None,
        derived_max_model_len_and_key=(1.0, None),
    )
    return ModelArchitectureConfig(**(fields | overrides))


def test_from_layers_collapses_to_the_largest_layer():
    """The whole-model config must size buffers for every layer."""
    arch = ModelArchitectureConfig.from_layers(
        [_layer(), _layer(), _layer(head_size=32, total_num_kv_heads=8)]
    )

    assert (arch.head_size, arch.total_num_kv_heads) == (32, 8)
    assert [arch[i].head_size for i in range(3)] == [16, 16, 32]
    assert [arch[i].total_num_kv_heads for i in range(3)] == [4, 4, 8]
    # A layer view is itself homogeneous, so reading from it cannot recurse.
    assert arch[0].per_layer_overrides is None


def test_layer_view_follows_later_edits_to_the_whole_model_config():
    """`model_arch_config` is edited after construction in a few places."""
    arch = ModelArchitectureConfig.from_layers(
        [_layer(), _layer(), _layer(head_size=32)]
    )

    arch.is_mm_prefix_lm = True

    assert all(arch[i].is_mm_prefix_lm for i in range(3))
    assert [arch[i].head_size for i in range(3)] == [16, 16, 32]


def test_uniform_layers_stay_homogeneous():
    """A checkpoint can vary attributes vLLM never reads."""
    arch = ModelArchitectureConfig.from_layers([_layer()] * 3)

    assert arch.per_layer_overrides is None
    assert arch[1] is arch


def test_getitem_rejects_negative_indices():
    """Wrapping would only misbehave on heterogeneous models, so reject both."""
    homogeneous = _layer()
    heterogeneous = ModelArchitectureConfig.from_layers(
        [_layer(), _layer(), _layer(head_size=32)]
    )

    for arch in (homogeneous, heterogeneous):
        with pytest.raises(IndexError):
            arch[-1]


@pytest.mark.parametrize(
    "varying",
    [
        # `bool` is an `int`; collapsing this one with `max` would make `use_mla`
        # true model wide and silently discard every per-layer KV head count.
        {"is_deepseek_mla": True},
        {"quantization_config": {"quant_method": "fp8"}},
        {"rswa_window": 512},
    ],
)
def test_from_layers_rejects_fields_with_no_whole_model_value(varying: dict):
    with pytest.raises(ValueError, match="varies across layers"):
        ModelArchitectureConfig.from_layers([_layer(), _layer(), _layer(**varying)])


def test_from_layers_rejects_a_layer_count_mismatch():
    """Draft configs can inherit a target's per-layer spec."""
    with pytest.raises(ValueError, match="per-layer configs"):
        ModelArchitectureConfig.from_layers([_layer(), _layer(head_size=32)])


def _gemma4_text_config(**overrides) -> Gemma4TextConfig:
    """A six layer Gemma4 whose last layer is wider than the rest."""
    fields = dict(
        num_hidden_layers=6,
        hidden_size=64,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        global_head_dim=32,
        # Transformers forces the last layer to full attention.
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
    )
    return Gemma4TextConfig(**(fields | overrides))


def test_gemma4_head_dims_vary_by_layer_type():
    """Gemma4's full attention layers are wider than its sliding ones."""
    text_config = _gemma4_text_config(
        num_global_key_value_heads=8, attention_k_eq_v=True
    )

    arch = Gemma4ModelArchConfigConvertor(text_config, text_config).convert()

    assert (arch.head_size, arch.total_num_kv_heads) == (32, 8)
    assert [arch[i].head_size for i in range(6)] == [16] * 5 + [32]
    assert [arch[i].total_num_kv_heads for i in range(6)] == [4] * 5 + [8]
    # The model files read the same per-layer configs, so the KV cache vLLM
    # allocates and the projections the model builds cannot disagree.
    assert [text_config.per_layer_config[i].head_dim for i in range(6)] == [
        arch[i].head_size for i in range(6)
    ]


def test_gemma4_without_global_kv_heads():
    """`num_global_key_value_heads` defaults to `None`, not to a head count."""
    text_config = _gemma4_text_config()

    arch = Gemma4ModelArchConfigConvertor(text_config, text_config).convert()

    assert arch.total_num_kv_heads == 4
    assert [arch[i].head_size for i in range(6)] == [16] * 5 + [32]


def test_gemma4_layer_count_comes_from_num_hidden_layers():
    """`dummy_hf_overrides` shrinks the stack but leaves `layer_types` long."""
    text_config = _gemma4_text_config()
    text_config.num_hidden_layers = 3

    arch = Gemma4ModelArchConfigConvertor(text_config, text_config).convert()

    assert arch.total_num_hidden_layers == 3
    # Only sliding layers survive the truncation, so nothing varies.
    assert arch.per_layer_overrides is None


def test_gemma4_uniform_head_dims_are_homogeneous():
    text_config = _gemma4_text_config(global_head_dim=16)

    arch = Gemma4ModelArchConfigConvertor(text_config, text_config).convert()

    assert arch.per_layer_overrides is None
    assert arch[3] is arch


class _HeterogeneousConfig(PreTrainedConfig):
    """A heterogeneous config with no convertor of its own.

    Mirrors the parts vLLM uses: per-layer configs are shallow copies with the
    varying attributes applied and heterogeneity stripped, so they do not recurse."""

    is_heterogeneous = True

    def __init__(self, per_layer: dict[str, list], **kwargs):
        # Set before `super().__init__` because it validates `per_layer_config`
        self._per_layer = per_layer
        super().__init__(**kwargs)

    @property
    def per_layer_config(self) -> list[PreTrainedConfig]:
        layers = []
        for i in range(self.num_hidden_layers):
            layer = copy(self)
            layer.is_heterogeneous = False
            for name, values in self._per_layer.items():
                setattr(layer, name, values[i])
            layers.append(layer)
        return layers


def test_transformers_heterogeneous_config_is_resolved_per_layer():
    hf_config = _HeterogeneousConfig(
        per_layer={"head_dim": [16, 16, 32], "num_key_value_heads": [4, 4, 8]},
        num_hidden_layers=3,
        hidden_size=64,
        num_attention_heads=8,
    )

    arch = ModelArchConfigConvertorBase(hf_config, hf_config).convert()

    assert (arch.head_size, arch.total_num_kv_heads) == (32, 8)
    assert [arch[i].head_size for i in range(3)] == [16, 16, 32]
    assert [arch[i].total_num_kv_heads for i in range(3)] == [4, 4, 8]


def test_heterogeneous_config_varying_nothing_vllm_reads():
    """Transformers prunes nothing for us: the diff has to notice."""
    hf_config = _HeterogeneousConfig(
        per_layer={"bos_token_id": [1, 2, 3]},
        num_hidden_layers=3,
        hidden_size=64,
        num_attention_heads=8,
        head_dim=16,
    )

    arch = ModelArchConfigConvertorBase(hf_config, hf_config).convert()

    assert arch.per_layer_overrides is None
    assert arch[2] is arch


@pytest.mark.parametrize("model", BASE_MODELS_TO_TEST)
def test_base_model_arch_config(model: str):
    """Test model architecture config for base models."""
    groundtruth = _load_groundtruth("base_model_arch_groundtruth.json")
    expected = groundtruth[model]

    model_config = ModelConfig(
        model, trust_remote_code=model in BASE_TRUST_REMOTE_CODE_MODELS
    )

    _assert_model_arch_config(model_config, expected)
    _assert_model_config_methods(model_config, expected)


@pytest.mark.parametrize("target_model,draft_model", SPECULATIVE_MODELS)
def test_draft_model_arch_config(target_model: str, draft_model: str):
    """Test model architecture config for draft/speculative models."""
    groundtruth = _load_groundtruth("draft_model_arch_groundtruth.json")
    expected = groundtruth[draft_model]

    target_model_config = ModelConfig(target_model)
    speculative_config = SpeculativeConfig(
        model=draft_model,
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=ParallelConfig(),
    )
    model_config = speculative_config.draft_model_config

    _assert_model_arch_config(model_config, expected)
    _assert_model_config_methods(model_config, expected)


def test_deepseek_v4_convertor_splits_vision_architecture():
    """The vision checkpoint shares model_type/architectures with the
    text-only DeepSeek-V4; the convertor routes it to the VL wrapper class
    by rewriting hf_config.architectures (model-class resolution reads the
    raw attribute)."""
    from transformers import DeepseekV4Config

    from vllm.transformers_utils.model_arch_config_convertor import (
        DeepseekV4ModelArchConfigConvertor,
    )

    text_cfg = DeepseekV4Config(architectures=["DeepseekV4ForCausalLM"])
    conv = DeepseekV4ModelArchConfigConvertor(text_cfg, text_cfg)
    assert conv.get_architectures() == ["DeepseekV4ForCausalLM"]
    assert text_cfg.architectures == ["DeepseekV4ForCausalLM"]

    vl_cfg = DeepseekV4Config(
        architectures=["DeepseekV4ForCausalLM"], vision_n_layers=32
    )
    conv = DeepseekV4ModelArchConfigConvertor(vl_cfg, vl_cfg)
    assert conv.get_architectures() == ["DeepseekV4ForConditionalGeneration"]
    assert vl_cfg.architectures == ["DeepseekV4ForConditionalGeneration"]

    # Speculative-draft configs (set by SpeculativeConfig.hf_config_override)
    # keep their own architecture even with a vision tower in the config.
    for draft_arch in ("DSparkDraftModel", "DeepSeekV4MTPModel"):
        draft_cfg = DeepseekV4Config(architectures=[draft_arch], vision_n_layers=32)
        conv = DeepseekV4ModelArchConfigConvertor(draft_cfg, draft_cfg)
        assert conv.get_architectures() == [draft_arch]
        assert draft_cfg.architectures == [draft_arch]


def test_nex_n3_native_config_loads_without_remote_code(tmp_path):
    """Native `nex_n3` configs load standalone without auto_map."""
    import json

    from vllm.transformers_utils.configs import NexN3Config

    config_dict = {
        "model_type": "nex_n3",
        "architectures": ["NexN3ForCausalLM"],
        "vocab_size": 1024,
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "intermediate_size": 512,
        "moe_intermediate_size": 128,
        "first_k_dense_replace": 1,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 128,
        "expert_dtype": "bfloat16",
        "compress_ratios": [0, 4, 128, 4],
        "num_hash_layers": 0,
        "torch_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(config_dict))

    nex_n3 = ModelConfig(
        model=str(tmp_path),
        max_model_len=1024,
        trust_remote_code=False,
    )
    assert type(nex_n3.hf_config) is NexN3Config
    assert nex_n3.architectures == ["NexN3ForCausalLM"]
    assert nex_n3.tokenizer_mode == "deepseek_v4"
    assert nex_n3.get_head_size() == 512
    assert nex_n3.get_num_attention_heads(ParallelConfig()) == 4
    assert nex_n3.hf_config.intermediate_size == 512
    assert nex_n3.hf_config.moe_intermediate_size == 128
    assert nex_n3.hf_config.mlp_layer_types == ["moe"] * 4
    assert nex_n3.hf_config.layer_types == [
        "sliding_attention",
        "compressed_sparse_attention",
        "heavily_compressed_attention",
        "compressed_sparse_attention",
    ]

    # Official checkpoints may also ship an auto_map shim for external transformers.
    config_dict["auto_map"] = {"AutoConfig": "configuration_nex_n3.NexN3Config"}
    (tmp_path / "config.json").write_text(json.dumps(config_dict))
    with_auto_map = ModelConfig(
        model=str(tmp_path),
        max_model_len=1024,
        trust_remote_code=False,
    )
    assert type(with_auto_map.hf_config) is NexN3Config
    assert with_auto_map.tokenizer_mode == "deepseek_v4"


def test_diffusion_gemma_head_dims_vary_by_layer_type():
    """Checkpoints carry model_type `diffusion_gemma` at the top level. Under
    the base convertor every layer reports the sliding head dim, Gemma4Config
    skips its head-dim handling, and the full-attention KV-cache group falls to
    FlashInfer, which cannot take a per-request causal tensor."""
    text_config = dict(
        num_hidden_layers=6,
        hidden_size=64,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        global_head_dim=32,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
    )
    hf_config = DiffusionGemmaConfig(text_config=text_config)

    convertor_cls = MODEL_ARCH_CONFIG_CONVERTORS[hf_config.model_type]
    assert convertor_cls is Gemma4ModelArchConfigConvertor
    arch = convertor_cls(hf_config, hf_config.text_config).convert()

    assert [arch[i].head_size for i in range(6)] == [16] * 5 + [32]
