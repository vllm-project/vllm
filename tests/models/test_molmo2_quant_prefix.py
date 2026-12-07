# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from vllm.config import (
    CacheConfig,
    ModelConfig,
    MultiModalConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.molmo2 import Molmo2ForConditionalGeneration


def _make_tiny_molmo2_hf_config() -> SimpleNamespace:
    vit_config = SimpleNamespace(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
        image_default_input_size=(28, 28),
        image_patch_size=14,
        image_num_pos=4,
    )
    adapter_config = SimpleNamespace(
        vit_layers=(-1, -2),
        pooling_attention_mask=False,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        hidden_act="silu",
        intermediate_size=128,
        text_hidden_size=128,
    )
    text_config = SimpleNamespace(
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        additional_vocab_size=16,
        qkv_bias=True,
        num_hidden_layers=2,
        intermediate_size=256,
        hidden_act="silu",
        max_position_embeddings=512,
        rope_theta=10000.0,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        use_qk_norm=False,
        qk_norm_type="olmo",
        layer_norm_eps=1e-6,
        norm_after=False,
        rope_scaling_layers=None,
    )
    return SimpleNamespace(
        vit_config=vit_config,
        adapter_config=adapter_config,
        text_config=text_config,
        image_patch_id=257,
        model_type="molmo2",
    )


def _build_molmo2(
    quant_config: QuantizationConfig | None, prefix: str = ""
) -> Molmo2ForConditionalGeneration:
    hf_config = _make_tiny_molmo2_hf_config()
    model_config = ModelConfig(dtype="bfloat16")
    model_config.hf_config = hf_config
    model_config.hf_text_config = hf_config.text_config
    model_config.multimodal_config = MultiModalConfig()
    model_config.max_model_len = 512

    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(),
        parallel_config=ParallelConfig(),
        quant_config=quant_config,
    )
    if quant_config is not None:
        configure_quant_config(quant_config, Molmo2ForConditionalGeneration)
    with set_current_vllm_config(vllm_config):
        model_cls = cast(Any, Molmo2ForConditionalGeneration)
        return model_cls(vllm_config=vllm_config, prefix=prefix)


def _get_quant_method(
    model: torch.nn.Module, module_path: str
) -> QuantizeMethodBase | None:
    module = dict(model.named_modules())[module_path]
    assert isinstance(module, (LinearBase, VocabParallelEmbedding))
    return module.quant_method


class _RecordingQuantConfig(QuantizationConfig):
    def __init__(self) -> None:
        super().__init__()
        self.seen_prefixes: list[str] = []

    def get_name(self) -> QuantizationMethods:
        return "fp8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "_RecordingQuantConfig":
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        self.seen_prefixes.append(prefix)
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None


@pytest.mark.parametrize("top_prefix", ["", "wrapper"])
def test_molmo2_quant_prefixes_match_module_paths(dist_init, top_prefix: str):
    quant_config = _RecordingQuantConfig()
    _build_molmo2(quant_config, prefix=top_prefix)

    pfx = f"{top_prefix}." if top_prefix else ""
    expected_text_and_head_prefixes = {
        f"{pfx}model.embed_tokens",
        f"{pfx}model.layers.0.self_attn.qkv_proj",
        f"{pfx}model.layers.0.self_attn.attn",
        f"{pfx}model.layers.0.self_attn.o_proj",
        f"{pfx}model.layers.0.mlp.up_gate_proj",
        f"{pfx}model.layers.0.mlp.down_proj",
        f"{pfx}model.layers.1.self_attn.qkv_proj",
        f"{pfx}model.layers.1.self_attn.attn",
        f"{pfx}model.layers.1.self_attn.o_proj",
        f"{pfx}model.layers.1.mlp.up_gate_proj",
        f"{pfx}model.layers.1.mlp.down_proj",
        f"{pfx}lm_head",
    }

    assert "" not in quant_config.seen_prefixes
    assert expected_text_and_head_prefixes.issubset(set(quant_config.seen_prefixes))


def test_molmo2_compressed_tensors_ignore_prefixes(dist_init):
    quant_config = CompressedTensorsConfig.from_config(
        {
            "format": "float-quantized",
            "quant_method": "compressed-tensors",
            "ignore": [
                "lm_head",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.down_proj",
                r"re:^vision_backbone\..*",
            ],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "tensor",
                        "dynamic": False,
                        "symmetric": True,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "tensor",
                        "dynamic": True,
                        "symmetric": True,
                    },
                }
            },
        }
    )
    model = _build_molmo2(quant_config)

    assert isinstance(_get_quant_method(model, "lm_head"), UnquantizedEmbeddingMethod)
    assert isinstance(
        _get_quant_method(model, "vision_backbone.image_projector.down_proj"),
        UnquantizedLinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.0.self_attn.o_proj"),
        UnquantizedLinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.0.mlp.down_proj"),
        UnquantizedLinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.0.self_attn.qkv_proj"),
        CompressedTensorsLinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.0.mlp.up_gate_proj"),
        CompressedTensorsLinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.1.self_attn.o_proj"),
        CompressedTensorsLinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.1.mlp.down_proj"),
        CompressedTensorsLinearMethod,
    )


def test_molmo2_fp8_ignored_layers_prefixes(dist_init):
    quant_config = Fp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "ignored_layers": [
                "model.layers.0.self_attn.qkv_proj",
                "model.layers.0.mlp.up_gate_proj",
            ],
        }
    )
    model = _build_molmo2(quant_config)

    assert isinstance(
        _get_quant_method(model, "model.layers.0.self_attn.qkv_proj"),
        UnquantizedLinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.0.mlp.up_gate_proj"),
        UnquantizedLinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.1.self_attn.qkv_proj"),
        Fp8LinearMethod,
    )
    assert isinstance(
        _get_quant_method(model, "model.layers.1.mlp.up_gate_proj"),
        Fp8LinearMethod,
    )
