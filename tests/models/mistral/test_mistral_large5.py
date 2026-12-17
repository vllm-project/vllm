# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vLLM-native Mistral Large 5 config, pattern, and weight mapping."""

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    get_quantization_config,
)
from vllm.models.mistral.common.layer_pattern import (
    blocks_of_sublayers,
    get_ml5_layer_specs,
    parse_hybrid_layer_pattern,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    pick_geometry,
)
from vllm.models.mistral.mistral_large5.nvidia.indexer import packed_hybrid_block_size
from vllm.models.mistral.mistral_large5.nvidia.model import (
    dequantize_fp8_weight_to_bf16,
    map_ml5_weight_name,
    mxfp8_scale_exponents,
    prepare_ml5_weights,
    quantize_weight_to_mxfp8,
)
from vllm.models.mistral.mistral_large5.nvidia.mtp import map_ml5_mtp_weight_name
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
    MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQABackend,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.mistral import (
    adapt_config_dict,
    drop_trunk_quantization_without_scales,
    get_mistral_large_5_mtp_config,
)

ML5_FLASH_PATTERN = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM"
    "*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
)

ML5_NANO_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def _ml5_flash_params(*, with_vision: bool = True) -> dict:
    sharing = ["off"] * len(ML5_FLASH_PATTERN)
    for idx, ch in enumerate(ML5_FLASH_PATTERN):
        if ch == "*":
            sharing[idx] = "full"
    params = {
        "dim": 5632,
        "n_layers": len(ML5_FLASH_PATTERN),
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "residual_in_fp32": True,
        "unemb_logits_in_fp32": True,
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "hybrid_layer_pattern": ML5_FLASH_PATTERN,
        "layer_naming_convention": "megatron",
        "nope": "nope",
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "fp8_indexer_q_amax_floor": 0.0,
            "fp8_indexer_k_amax_floor": 0.0,
            "fp8_kv_cache_scale_floor": 0.0,
            "match_nope": True,
            "ssmax_scaling": False,
            "sharing": ",".join(sharing),
        },
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "quantization": {
            "qformat_weight": "fp8_e4m3",
            "qformat_act": "fp8_e4m3",
            "qformat_classif": None,
            "qscheme_weight": "BLOCK",
            "qscheme_act": "BLOCK",
            "block_size_in": 32,
            "block_size_out": 1,
            "use_ue8m0_for_qscales": True,
            "quantize_indexer_q_projection": True,
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
        },
        "mtp": {"n_layers": 1, "depth": 3},
        "max_seq_len": 1048576,
        # Simulate MistralConfigParser's float32 inference from BF16 + F32 scales.
        "dtype": torch.float32,
    }
    if with_vision:
        params["multimodal"] = {
            "encoder_type": "vit_packed_sequence",
            "vision_encoder_args": {
                "hidden_size": 2048,
                "patch_size": 14,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "num_channels": 3,
                "max_image_size": 1540,
                "rope_theta": 10000.0,
            },
            "image_token_id": 10,
            "mm_projector_id": "patch_merge",
            "projector_gelu_tanh_approximate": True,
            "use_mlp_bias": False,
            "add_pre_mm_projector_layer_norm": True,
            "spatial_merge_size": 2,
        }
    return params


def test_ml5_flash_pattern_parsing():
    layer_types, ffn_types = parse_hybrid_layer_pattern(ML5_FLASH_PATTERN)
    assert len(layer_types) == 52
    assert layer_types.count("full_attention") == 12
    assert layer_types.count("linear_attention") == 40
    assert ffn_types.count("dense") == 4
    assert ffn_types.count("moe") == 36
    assert ffn_types.count("none") == 12

    sublayer_blocks = blocks_of_sublayers(ML5_FLASH_PATTERN)
    assert len(sublayer_blocks) == 92
    # Slot 0 (M) + Slot 1 (-) -> block 0; Slot 2 (M) + Slot 3 (-) -> block 1;
    # Slot 4 (M) -> block 2; Slot 5 (*) + Slot 6 (E) -> block 3;
    # Slot 7 (M) + Slot 8 (E) -> block 4.
    assert sublayer_blocks[:9] == [0, 0, 1, 1, 2, 3, 3, 4, 4]


def test_ml5_flash_config_adaptation_multimodal():
    config = adapt_config_dict(_ml5_flash_params(with_vision=True), defaults={})
    assert config.architectures == ["MistralLarge5ForConditionalGeneration"]
    assert config.model_type == "pixtral"
    assert config.head_dtype == "float32"

    text = config.text_config
    assert text.architectures == ["MistralLarge5ForCausalLM"]
    assert text.model_type == "mistral_large5"
    assert text.dtype in ("bfloat16", torch.bfloat16)
    assert text.max_position_embeddings == 1048576
    assert text.num_hidden_layers == 52
    assert text.hidden_size == 5632
    assert text.intermediate_size == 22528
    assert text.num_attention_heads == 32
    assert text.num_key_value_heads == 1
    assert text.head_dim == 256
    assert text.num_residual_streams == 3
    assert text.wide_residual_max_forget == pytest.approx(0.1)
    assert text.residual_in_fp32 is True
    assert text.head_dtype == "float32"
    assert text.linear_attention_type == "gdp"
    assert text.linear_num_key_heads == 40
    assert text.linear_num_value_heads == 40
    assert text.linear_key_head_dim == 128
    assert text.linear_value_head_dim == 64
    assert text.linear_num_householder == 3
    assert text.linear_decay_lower_bound == pytest.approx(-20.0)
    assert text.n_routed_experts == 512
    assert text.num_experts_per_tok == 10
    assert text.moe_intermediate_size == 7168
    assert text.moe_latent_size == 1536
    assert text.scoring_func == "sigmoid"
    assert text.router_bias_space == "logit"
    assert text.index_topk == 2048
    assert text.index_n_heads == 8
    assert text.index_head_dim == 128
    assert text.dsa_fp8_kv_cache is True
    assert text.index_topk_pattern.count("F") == 12
    assert text.index_topk_pattern.count("D") == 40

    qcfg = config.quantization_config
    assert qcfg["quant_method"] == "modelopt"
    assert qcfg["quantization"]["quant_algo"] == "MXFP8"
    assert "*lm_head" in qcfg["quantization"]["exclude_modules"]

    vis = config.vision_config
    assert vis.hidden_size == 2048
    assert vis.patch_size == 14
    assert vis.spatial_merge_size == 2
    assert vis.mm_projector_id == "patch_merge"
    assert vis.add_pre_mm_projector_layer_norm is True
    assert vis.projector_gelu_tanh_approximate is True

    specs = get_ml5_layer_specs(text)
    assert len(specs) == 52
    assert specs[0].is_linear_attention and specs[0].ffn_type == "dense"
    assert specs[2].is_linear_attention and not specs[2].has_ffn
    assert not specs[3].is_linear_attention and specs[3].use_sparse and specs[3].is_moe
    assert specs[4].is_linear_attention and specs[4].is_moe


def test_ml5_flash_config_adaptation_text_only_and_nano():
    text_cfg = adapt_config_dict(_ml5_flash_params(with_vision=False), defaults={})
    assert text_cfg.architectures == ["MistralLarge5ForCausalLM"]
    assert text_cfg.num_hidden_layers == 52

    nano_params = copy.deepcopy(_ml5_flash_params(with_vision=False))
    nano_params["dim"] = 3072
    nano_params["hidden_dim"] = 12288
    nano_params["n_heads"] = 16
    nano_params["n_layers"] = len(ML5_NANO_PATTERN)
    nano_params["hybrid_layer_pattern"] = ML5_NANO_PATTERN
    nano_params["residual_in_fp32"] = False
    nano_params["gdp"]["n_qk_heads"] = 24
    nano_params["gdp"]["n_v_heads"] = 24
    nano_params["gdp"]["decay"]["lower_bound"] = None
    nano_params["dsa"]["n_heads"] = 4
    nano_params["dsa"]["sharing"] = ",".join(
        "full" if ch == "*" else "off" for ch in ML5_NANO_PATTERN
    )
    nano_params["moe"]["expert_hidden_dim"] = 4096
    nano_params["moe"]["expert_latent_dim"] = 768
    nano_params["moe"]["router_bias_space"] = "score"

    nano_cfg = adapt_config_dict(nano_params, defaults={})
    assert nano_cfg.architectures == ["MistralLarge5ForCausalLM"]
    assert nano_cfg.num_hidden_layers == 40
    assert nano_cfg.linear_decay_lower_bound is None
    assert nano_cfg.router_bias_space == "score"
    assert nano_cfg.index_topk_pattern.count("F") == 8


def test_ml5_weight_name_mapping():
    sublayer_blocks = blocks_of_sublayers(ML5_FLASH_PATTERN)

    cases = {
        "mm_embeddings.tok_embeddings.weight": "model.embed_tokens.weight",
        "norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
        "wide_residual_readout.read_logit": "model.wide_residual_readout.read_logit",
        # Type #0: standalone GDP (slot 0 -> block 0)
        "layers.0.attention_norm.weight": "model.layers.0.input_layernorm.weight",
        "layers.0.attention_connection.reader.read_logit": (
            "model.layers.0.attention_wide_residual.read_logit"
        ),
        "layers.0.attention_connection.writer.write_logit": (
            "model.layers.0.attention_wide_residual.write_logit"
        ),
        "layers.0.attention_connection.writer.discount.retention_logit": (
            "model.layers.0.attention_wide_residual.retention_logit"
        ),
        "layers.0.attention.decay.A_log": "model.layers.0.self_attn.A_log",
        "layers.0.attention.decay.dt_bias": "model.layers.0.self_attn.dt_bias",
        "layers.0.attention.wq.weight": "model.layers.0.self_attn.wq.weight",
        "layers.0.attention.wo.weight": "model.layers.0.self_attn.o_proj.weight",
        # Type #1: standalone dense FFN (slot 1 -> block 0)
        "layers.1.ffn_norm.weight": "model.layers.0.post_attention_layernorm.weight",
        "layers.1.ffn_connection.reader.read_logit": (
            "model.layers.0.ffn_wide_residual.read_logit"
        ),
        "layers.1.ffn.ffn.w1.weight": "model.layers.0.mlp.w1.weight",
        "layers.1.ffn.ffn.w2.qscale_weight": "model.layers.0.mlp.w2.qscale_weight",
        # Type #2: fused DSA + shortcut MoE (slot 5 -> block 3)
        "layers.5.attention.wq.qscale_weight": (
            "model.layers.3.self_attn.wq.qscale_weight"
        ),
        "layers.5.attention.wo.weight": "model.layers.3.self_attn.o_proj.weight",
        "layers.5.attention.indexer.wq_b.weight": (
            "model.layers.3.self_attn.indexer.wq_b.weight"
        ),
        "layers.5.shortcut_moe_pre_norm.weight": (
            "model.layers.3.mlp.shortcut_norm.weight"
        ),
        "layers.5.shortcut_moe_reader.read_logit": (
            "model.layers.3.mlp.shortcut_wide_residual.read_logit"
        ),
        "layers.5.gate.weight": "model.layers.3.mlp.gate.weight",
        "layers.5.router_biases": "model.layers.3.mlp.router_biases",
        "layers.5.routed_expert_down_proj.weight": (
            "model.layers.3.mlp.routed_expert_down_proj.weight"
        ),
        "layers.5.experts.17.w1.weight": "model.layers.3.mlp.experts.17.w1.weight",
        "layers.5.shared_experts.w2.qscale_weight": (
            "model.layers.3.mlp.shared_experts.w2.qscale_weight"
        ),
        # Skipped keys
        "mtp_layers.0.attention.wq.weight": None,
        "mtp_norm.weight": None,
        "mm_embeddings.vision_encoder.patch_conv.weight": None,
    }
    for src, expected in cases.items():
        assert map_ml5_weight_name(src, sublayer_blocks) == expected


def test_mxfp8_quantize_and_dequantize_roundtrip():
    torch.manual_seed(0)
    weight = torch.randn(64, 128, dtype=torch.bfloat16) * 0.5
    # Power-of-two per-block scales [64, 4]
    exponents = torch.randint(-6, 4, (64, 4), dtype=torch.int32)
    scale = torch.pow(2.0, exponents.float())

    qweight, qscale = quantize_weight_to_mxfp8(weight, scale)
    assert qweight.dtype == torch.float8_e4m3fn
    assert qscale.dtype == torch.uint8
    assert torch.equal(qscale.cpu(), mxfp8_scale_exponents(scale))

    deq = dequantize_fp8_weight_to_bf16(qweight.cpu(), scale)
    assert deq.dtype == torch.bfloat16
    assert torch.allclose(deq.cpu(), weight, atol=0.15, rtol=0.15)

    deq_u8 = dequantize_fp8_weight_to_bf16(qweight.cpu(), qscale.cpu())
    assert deq_u8.dtype == torch.bfloat16
    assert torch.allclose(deq_u8.cpu(), weight, atol=0.15, rtol=0.15)


def test_ml5_dsa_sharing_pattern_and_packed_block_size():
    params = _ml5_flash_params(with_vision=False)
    pattern = "M-*E*E*E"
    params["hybrid_layer_pattern"] = pattern
    params["n_layers"] = len(pattern)
    # 3 full-attention slots: first owns an indexer ("full"), second shares
    # it ("shared"), third is dense ("off").
    params["dsa"]["sharing"] = ",".join(
        ["off", "off", "full", "off", "shared", "off", "off", "off"]
    )
    cfg = adapt_config_dict(params, defaults={})
    assert cfg.index_topk_pattern == ["D", "F", "S", "D"]

    specs = get_ml5_layer_specs(cfg)
    assert [(s.mixer_type, s.use_sparse, s.has_indexer) for s in specs] == [
        ("linear_attention", False, False),
        ("full_attention", True, True),
        ("full_attention", True, False),
        ("full_attention", False, False),
    ]

    # Packed hybrid block size must count only the 1 active indexer, not all 3
    # full-attention layers.
    vllm_cfg: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg),
        cache_config=SimpleNamespace(block_size=16),
    )
    all_full_cfg = copy.deepcopy(cfg)
    all_full_cfg.index_topk_pattern = ["D", "F", "F", "F"]
    vllm_all_full: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=all_full_cfg),
        cache_config=SimpleNamespace(block_size=16),
    )
    bs_shared = packed_hybrid_block_size(vllm_cfg, 528, 1 << 20, 16)
    bs_all_full = packed_hybrid_block_size(vllm_all_full, 528, 1 << 20, 16)
    assert bs_shared is not None and bs_all_full is not None
    # Fewer indexers => smaller row_bytes_per_token => larger block_size.
    assert bs_shared > bs_all_full


def test_ml5_interleaved_is_moe_layer():
    # Interleaved pattern: block 0 dense, block 1 none, block 2 moe,
    # block 3 none, block 4 none, block 5 moe.
    pattern = "M-M*EMM*E"
    for with_vision in (False, True):
        params = _ml5_flash_params(with_vision=with_vision)
        params["hybrid_layer_pattern"] = pattern
        params["n_layers"] = len(pattern)
        params["dsa"]["sharing"] = None
        cfg = adapt_config_dict(params, defaults={})
        text_cfg = cfg.text_config if with_vision else cfg
        assert text_cfg.ffn_layer_types == [
            "dense",
            "none",
            "moe",
            "none",
            "none",
            "moe",
        ]
        assert [text_cfg.is_moe_layer(i) for i in range(6)] == [
            False,
            False,
            True,
            False,
            False,
            True,
        ]
        # Cumulative MoE count before each layer (mirrors
        # ModelConfig.get_total_num_moe_layers(layer_id)).
        assert [sum(map(text_cfg.is_moe_layer, range(i))) for i in range(7)] == [
            0,
            0,
            0,
            1,
            1,
            1,
            2,
        ]
        # Ensure PreTrainedConfig JSON serialization stays clean.
        assert isinstance(text_cfg.to_json_string(), str)


def test_ml5_packed_mxfp4_flag_and_quant_registration():
    params = _ml5_flash_params(with_vision=True)
    params["converted"] = {"PackMxfp4RoutedExperts": True}
    cfg = adapt_config_dict(params, defaults={})
    assert (
        cfg.quantization_config["quantization"]["packed_mxfp4_routed_experts"] is True
    )

    mxfp8_mxfp4 = "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
    bf16_mxfp4 = "mistral_bf16_mxfp4_mxfp8_routed_experts"
    assert mxfp8_mxfp4 in QUANTIZATION_METHODS
    assert bf16_mxfp4 in QUANTIZATION_METHODS
    mxfp8_cls = get_quantization_config(mxfp8_mxfp4)
    bf16_cls = get_quantization_config(bf16_mxfp4)
    backend = "amd" if current_platform.is_rocm() else "nvidia"
    assert mxfp8_cls.__module__.endswith(f".{backend}.mxfp4_routed_experts")
    assert bf16_cls.__module__.endswith(f".{backend}.mxfp4_routed_experts")

    q_mxfp8 = mxfp8_cls.from_config(cfg.quantization_config)
    assert q_mxfp8.packed_routed_experts is True
    q_bf16 = bf16_cls.from_config(cfg.quantization_config)
    assert q_bf16.packed_routed_experts is True
    assert q_bf16.get_config_filenames() == []


def test_ml5_mtp_config_weight_mapping_and_packed_block_size():
    params = _ml5_flash_params(with_vision=True)
    params["mtp"] = {
        "n_layers": 1,
        "depth": 5,
        "norm_strategy": "megatron",
        "is_moe": True,
        "shortcut_moe": False,
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "fp8_indexer_q_amax_floor": 0.0,
            "fp8_indexer_k_amax_floor": 0.0,
        },
    }
    cfg = adapt_config_dict(params, defaults={})
    text = cfg.text_config
    assert text.mtp_config["depth"] == 5
    assert text.mtp_config["norm_strategy"] == "megatron"

    draft = get_mistral_large_5_mtp_config(text)
    assert draft.model_type == "mistral_large5_mtp"
    assert draft.architectures == ["MistralLarge5MTP"]
    assert draft.num_hidden_layers == 1
    assert draft.n_predict == 1
    assert draft.mtp_depth == 5
    assert draft.num_residual_streams == 1
    assert draft.latent_moe_shortcut is False
    assert draft.mtp_norm_strategy == "megatron"
    assert draft.index_topk == 2048
    assert draft.dsa_fp8_kv_cache is True

    # Draft layer weight mapping (target has 52 layers -> offset 52).
    assert (
        map_ml5_mtp_weight_name("mtp_linear.weight", 52, latent_moe_shortcut=False)
        == "model.eagle_linear.weight"
    )
    assert (
        map_ml5_mtp_weight_name("mtp_norm_e.weight", 52, latent_moe_shortcut=False)
        == "model.norm_e.weight"
    )
    assert (
        map_ml5_mtp_weight_name("mtp_norm_h.weight", 52, latent_moe_shortcut=False)
        == "model.norm_h.weight"
    )
    assert (
        map_ml5_mtp_weight_name("mtp_norm.weight", 52, latent_moe_shortcut=False)
        == "model.norm.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "mtp_layers.0.attention.wo.weight", 52, latent_moe_shortcut=False
        )
        == "model.layers.52.self_attn.o_proj.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "mtp_layers.0.feed_forward.w1.weight", 52, latent_moe_shortcut=False
        )
        == "model.layers.52.mlp.w1.weight"
    )
    assert (
        map_ml5_mtp_weight_name(
            "layers.0.attention.wq.weight", 52, latent_moe_shortcut=False
        )
        is None
    )
    with pytest.raises(ValueError, match="shortcut_moe"):
        map_ml5_mtp_weight_name(
            "mtp_layers.0.shortcut_moe_pre_norm.weight",
            52,
            latent_moe_shortcut=False,
        )

    # Adding an MTP draft layer increases row_bytes_per_token, reducing block size.
    vllm_no_mtp: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=None,
    )
    vllm_with_mtp: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft)
        ),
    )
    bs_no_mtp = packed_hybrid_block_size(vllm_no_mtp, 528, 1 << 21, 64)
    bs_with_mtp = packed_hybrid_block_size(vllm_with_mtp, 528, 1 << 21, 64)
    assert bs_no_mtp is not None and bs_with_mtp is not None
    assert bs_with_mtp < bs_no_mtp


def test_prepare_ml5_weights_cpu_staging_and_bf16_stray_qscale():
    class _DummyLinear(LinearBase):
        def __init__(self, dtype: torch.dtype, unquantized: bool) -> None:
            torch.nn.Module.__init__(self)
            self.quant_method = UnquantizedLinearMethod() if unquantized else None
            self.weight = torch.nn.Parameter(
                torch.empty(64, 128, dtype=dtype), requires_grad=False
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    root = torch.nn.Module()
    root.fp8_proj = _DummyLinear(torch.float8_e4m3fn, unquantized=False)
    root.bf16_proj = _DummyLinear(torch.bfloat16, unquantized=True)

    torch.manual_seed(1)
    bf16_w = torch.randn(64, 128, dtype=torch.bfloat16) * 0.5
    scale = torch.pow(2.0, torch.randint(-4, 3, (64, 4), dtype=torch.int32).float())

    # Reverse arrival order (BF16 weight before qscale_weight) for MXFP8 target,
    # and BF16 target with stray qscale_weight/qscale_act (BF16+MXFP4 preset).
    stream = [
        ("fp8_proj.weight", bf16_w),
        ("fp8_proj.qscale_act", torch.ones(1)),
        ("bf16_proj.qscale_weight", scale),
        ("bf16_proj.qscale_act", torch.ones(1)),
        ("bf16_proj.weight", bf16_w),
        ("fp8_proj.qscale_weight", scale),
    ]
    out = dict(prepare_ml5_weights(root, {}, stream, lambda n: n))
    assert set(out) == {"fp8_proj.weight", "fp8_proj.weight_scale", "bf16_proj.weight"}
    assert out["fp8_proj.weight"].dtype == torch.float8_e4m3fn
    assert out["fp8_proj.weight_scale"].dtype == torch.uint8
    assert torch.equal(out["bf16_proj.weight"], bf16_w)


def test_ml5_kv_connector_and_ar_wide_geometry():
    assert MistralSparseMQABackend.supports_kv_connector() is True
    for hidden_size in (3072, 5632):
        for num_tokens in (1, 16, 48, 128):
            _, cs, th = pick_geometry(hidden_size, num_tokens)
            assert cs in (1, 2, 4, 8)
            assert 32 <= th <= 1024 and th % 32 == 0


# Model-variant coverage: behavior that differs between ML5 nano and flash, and
# vLLM-native helper plumbing.


def _ml5_nano_params(*, with_vision: bool = True) -> dict:
    params = copy.deepcopy(_ml5_flash_params(with_vision=with_vision))
    params.update(
        dim=3072,
        hidden_dim=12288,
        n_heads=16,
        n_layers=len(ML5_NANO_PATTERN),
        hybrid_layer_pattern=ML5_NANO_PATTERN,
        residual_in_fp32=False,
    )
    params["gdp"].update(n_qk_heads=24, n_v_heads=24)
    params["gdp"]["decay"]["lower_bound"] = None
    params["dsa"]["n_heads"] = 4
    params["dsa"]["sharing"] = ",".join(
        "full" if ch == "*" else "off" for ch in ML5_NANO_PATTERN
    )
    params["moe"].update(
        expert_hidden_dim=4096, expert_latent_dim=768, router_bias_space="score"
    )
    return params


ML5_SIZES = {
    "nano": (_ml5_nano_params, None, False),
    "flash": (_ml5_flash_params, -20.0, True),
}


@pytest.mark.parametrize("size", list(ML5_SIZES))
def test_ml5_size_specific_config(size: str):
    make_params, lower_bound, residual_in_fp32 = ML5_SIZES[size]
    text = adapt_config_dict(make_params(with_vision=False), defaults={})
    assert text.architectures == ["MistralLarge5ForCausalLM"]
    assert text.linear_decay_lower_bound == lower_bound
    assert text.residual_in_fp32 is residual_in_fp32


@pytest.mark.parametrize("size", list(ML5_SIZES))
def test_ml5_vision_config_builds_pixtral_encoder_args(size: str):
    """Upstream Pixtral's VisionEncoderArgs needs image_size and image_token_id,
    which ML5 keeps as `max_image_size` and next to the encoder args."""
    from dataclasses import fields

    from vllm.model_executor.models.pixtral import VisionEncoderArgs

    config = adapt_config_dict(ML5_SIZES[size][0](with_vision=True), defaults={})
    names = {f.name for f in fields(VisionEncoderArgs)}
    vision_args = VisionEncoderArgs(
        **{k: v for k, v in config.vision_config.to_dict().items() if k in names}
    )
    assert vision_args.image_size == 1540
    assert vision_args.image_token_id == 10
    assert vision_args.spatial_merge_size == 2
    assert vision_args.adapter_bias is False


@pytest.mark.parametrize("size", list(ML5_SIZES))
@pytest.mark.parametrize("fp8_indexer", [True, False])
def test_ml5_indexer_prefill_buffer_size(size: str, fp8_indexer: bool):
    from vllm.models.mistral.mistral_large5.nvidia.indexer import (
        _max_prefill_buffer_size,
        indexer_cache_row,
    )

    params = ML5_SIZES[size][0](with_vision=False)
    params["dsa"]["fp8_indexer"] = fp8_indexer
    text = adapt_config_dict(params, defaults={})
    head_dim, dtype = indexer_cache_row(text)
    assert (head_dim, dtype) == (
        (132, torch.uint8) if fp8_indexer else (128, torch.bfloat16)
    )

    def vllm_config(hf_text_config: Any) -> SimpleNamespace:
        return SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=65536, hf_text_config=hf_text_config
            ),
            attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=5),
        )

    # ML5 has no MLA latent: it uses DeepSeek-V3.2's sizing.
    assert _max_prefill_buffer_size(vllm_config(text), head_dim, dtype) == (
        65536 * (576 * 2 // 132) * 5
    )
    # With an MLA latent, the budget is counted in entries of the cache row and
    # always holds at least one full-length request.
    mla = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    entry_bytes = head_dim * dtype.itemsize
    expected = 65536 * max(1, (576 * 2 // entry_bytes) * 5)
    assert _max_prefill_buffer_size(vllm_config(mla), head_dim, dtype) == expected
    tiny = SimpleNamespace(kv_lora_rank=1, qk_rope_head_dim=1)
    assert _max_prefill_buffer_size(vllm_config(tiny), head_dim, dtype) == 65536


@pytest.mark.parametrize("decay_lower_bound", [None, -20.0])
@pytest.mark.parametrize("cake_has_lower_bound", [True, False])
def test_ml5_cake_gdp_gating_on_decay_lower_bound(
    monkeypatch: pytest.MonkeyPatch,
    decay_lower_bound: float | None,
    cake_has_lower_bound: bool,
):
    """Released FlashInfer's Cake GDP kernel cannot clamp the log decay: flash's
    layers (lower bound -20) must leave those windows to FLA, nano's may use it."""
    from vllm.models.mistral.mistral_large5.nvidia import gdp

    monkeypatch.setattr(gdp, "_HAS_CAKE_GDP", True)
    monkeypatch.setattr(gdp, "_CAKE_HAS_DECAY_LOWER_BOUND", cake_has_lower_bound)
    monkeypatch.setattr(gdp, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(gdp, "is_cake_gdp_supported", lambda *args: True, raising=False)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    layer = SimpleNamespace(
        get_state_dtype=lambda: (torch.bfloat16, torch.float32),
        decay_lower_bound=decay_lower_bound,
        head_k_dim=128,
        head_v_dim=64,
        local_k_heads=10,
        local_v_heads=10,
        num_householder=3,
    )
    supported = gdp.MistralGDPAttention._cake_supports_windows(layer, 4)
    assert supported == (decay_lower_bound is None or cake_has_lower_bound)


@pytest.mark.parametrize("decay_lower_bound", [None, -20.0])
def test_ml5_cake_gdp_call_passes_decay_lower_bound_only_when_set(
    monkeypatch: pytest.MonkeyPatch, decay_lower_bound: float | None
):
    from vllm.models.mistral.mistral_large5.nvidia import gdp

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        gdp,
        "cake_gated_delta_product_mtp",
        lambda *args, **kwargs: calls.append(kwargs),
        raising=False,
    )
    tokens, heads, householder = 2, 4, 3
    gdp.gated_delta_net_decode_fp32_state(
        q=torch.zeros(tokens, heads, 128),
        k=torch.zeros(tokens, heads, householder, 128),
        v=torch.zeros(tokens, heads, householder, 64),
        decay=torch.zeros(tokens, heads),
        beta_logits=torch.zeros(tokens, heads, householder),
        a_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads),
        decay_lower_bound=decay_lower_bound,
        ssm_state=torch.zeros(4, heads, 64, 128),
        state_indices=torch.tensor([[0], [1]]),
        num_accepted_tokens=None,
        output=torch.zeros(tokens, heads, 64),
    )
    assert len(calls) == 1
    if decay_lower_bound is None:
        assert "decay_lower_bound" not in calls[0]
    else:
        assert calls[0]["decay_lower_bound"] == decay_lower_bound


def test_ml5_sparse_mqa_sm100_kernel_selection():
    """Selects vLLM's FlashMLA sparse-MQA kernels when this build has them, else
    None (the Triton kernels)."""
    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa

    sparse_mqa._sm100_sparse_mqa_kernels.cache_clear()
    try:
        kernels = sparse_mqa._sm100_sparse_mqa_kernels()
        has_flashmla = False
        try:
            import vllm._flashmla_C  # noqa: F401

            has_flashmla = hasattr(torch.ops._flashmla_C, "sparse_mqa_prefill_fwd")
        except ImportError:
            pass
        if has_flashmla:
            assert kernels is not None and all(callable(k) for k in kernels)
            assert [k.__name__ for k in kernels] == list(
                sparse_mqa._SPARSE_MQA_KERNEL_NAMES
            )
        else:
            assert kernels is None
    finally:
        sparse_mqa._sm100_sparse_mqa_kernels.cache_clear()


def test_ml5_clamped_relu2_moe_activation_plumbing():
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )

    activation = MoEActivation.CLAMPED_RELU2_NO_MUL
    assert MoEActivation(activation.value) is activation
    assert not activation.is_gated
    moe_config = SimpleNamespace(
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        activation_clamped_relu2_limit=16.0,
    )
    quant_config = SimpleNamespace(
        gemm1_clamp_limit=None, gemm1_alpha=None, gemm1_beta=None
    )
    config = ApplyMoEActivationConfig.from_configs(moe_config, quant_config)
    assert config.activation_clamped_relu2_limit == 16.0


def test_ml5_clamped_relu2_flashinfer_activation_type():
    pytest.importorskip("flashinfer")
    from flashinfer.fused_moe.core import ActivationType

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_type,
    )

    if not hasattr(ActivationType, "ClampedRelu2"):
        with pytest.raises(ValueError, match="ClampedRelu2"):
            activation_to_flashinfer_type(MoEActivation.CLAMPED_RELU2_NO_MUL)
        return
    assert (
        activation_to_flashinfer_type(MoEActivation.CLAMPED_RELU2_NO_MUL)
        == ActivationType.ClampedRelu2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_online_mxfp4_quantize_streams_cpu_staged_experts():
    """CPU-staged experts quantize on the accelerator, one expert at a time, to
    the same values as experts already on it."""
    from vllm.model_executor.layers.quantization.online.mxfp4 import (
        _quantize_mxfp4_moe_weight,
    )

    torch.manual_seed(0)
    weight = torch.randn(4, 256, 512, dtype=torch.bfloat16)
    q_cpu, s_cpu = _quantize_mxfp4_moe_weight(weight)
    q_gpu, s_gpu = _quantize_mxfp4_moe_weight(weight.cuda())
    assert q_cpu.device.type == s_cpu.device.type == "cuda"
    assert torch.equal(q_cpu, q_gpu)
    assert torch.equal(s_cpu, s_gpu)


@pytest.mark.parametrize(
    ("version", "safe"),
    [("0.7.6.post1", False), ("0.7.7", True), ("0.8.0rc1", True)],
)
def test_ml5_swap_ab_moe_pdl_gated_on_flashinfer_version(version: str, safe: bool):
    from vllm.models.mistral.mistral_large5.nvidia.flashinfer_cutedsl_mxfp4_moe import (  # noqa: E501
        swap_ab_pdl_is_safe,
    )

    assert swap_ab_pdl_is_safe(version) is safe


def test_ml5_routed_moe_overlap_is_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
):
    """Without VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1 the routed experts stay on the
    main stream, even when a policy file exists for their shape."""
    import json

    from vllm.models.mistral.mistral_large5.nvidia import routed_moe_overlap as rmo

    experts_cls = rmo._SUPPORTED_EXPERTS[0]
    moe_config = SimpleNamespace(
        num_experts=512,
        experts_per_token=10,
        hidden_dim=1536,
        intermediate_size_per_partition=1792,
    )
    monkeypatch.setattr(rmo, "_config_device_name", lambda: "NVIDIA_B300")
    name = rmo.policy_file_name(experts_cls, 512, 10, 1536, 1792)
    (tmp_path / name).write_text(
        json.dumps(
            {
                "side_all_reduce_max_tokens": 0,
                "green_min_tokens": 128,
                "clc_min_tokens": 128,
                "green_sm_count": 104,
            }
        )
    )
    monkeypatch.setenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP", raising=False)
    assert rmo._policy_for(experts_cls, moe_config) is None
    monkeypatch.setenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP", "1")
    policy = rmo._policy_for(experts_cls, moe_config)
    assert policy is not None and policy.green_sm_count == 104


@pytest.mark.parametrize("max_seq_len", [335872, 1048576])
def test_ml5_max_position_embeddings_from_max_seq_len(max_seq_len: int):
    """Real ML5 params.json has `max_seq_len` but no `max_position_embeddings`;
    the derived max length must follow `max_seq_len`, not the generic 128000."""
    params = _ml5_nano_params(with_vision=False)
    params["max_seq_len"] = max_seq_len
    params.pop("max_position_embeddings", None)
    text = adapt_config_dict(params, defaults={})
    assert text.max_position_embeddings == max_seq_len


def test_ml5_cudnn_gdp_prefill_casts_beta_logits_to_fp32(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify cuDNN GDP prefill casts BF16 beta_logits to FP32 before the kernel."""
    from vllm.models.mistral.mistral_large5.nvidia import gdp

    captured: dict[str, torch.Tensor] = {}

    def fake_run_gdp_fwd(q, k, v, decay, beta_logits, cu_seqlens, n_hh, **kwargs):
        del k, v, decay, cu_seqlens, n_hh, kwargs
        captured["beta_logits"] = beta_logits
        return (torch.zeros_like(q),)

    monkeypatch.setattr(
        gdp,
        "cudnn_gdp",
        SimpleNamespace(fprop_cache={}, run_gdp_fwd=fake_run_gdp_fwd),
        raising=False,
    )
    monkeypatch.setattr(gdp, "_GDP_IN_POOL_GRAPHS", {})

    tokens, heads, n_hh, dim = 4, 2, 2, 8
    q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
    k = torch.zeros(tokens, heads, n_hh, dim, dtype=torch.bfloat16)
    v = torch.zeros(tokens, heads, n_hh, dim, dtype=torch.bfloat16)
    decay = torch.zeros(tokens, heads, dtype=torch.bfloat16)
    beta_logits = torch.full((tokens, heads, n_hh), 7.0, dtype=torch.bfloat16)
    a_log = torch.zeros(heads, dtype=torch.float32)
    dt_bias = torch.zeros(heads, dtype=torch.float32)
    ssm_state = torch.zeros(2, heads, dim, dim, dtype=torch.float32)
    state_indices = torch.tensor([0], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32)

    gdp.gated_delta_net_prefill_cudnn_in_pool(
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        None,
        ssm_state,
        state_indices,
        cu_seqlens,
    )
    assert captured["beta_logits"].dtype == torch.float32
    assert captured["beta_logits"].shape == (tokens, n_hh, heads)
    assert captured["beta_logits"].is_contiguous()


@pytest.mark.parametrize("quantization_value", [None, "omit"])
def test_ml5_bf16_packed_mxfp4_without_quantization_block(quantization_value):
    """BF16 checkpoints with converted.PackMxfp4RoutedExperts must select the
    BF16+MXFP4 routed-experts quantization config even without `quantization`."""
    params = _ml5_flash_params(with_vision=True)
    if quantization_value == "omit":
        params.pop("quantization", None)
    else:
        params["quantization"] = quantization_value
    params["converted"] = {"PackMxfp4RoutedExperts": True}

    cfg = adapt_config_dict(params, defaults={})
    assert cfg.quantization_config["quant_method"] == (
        "mistral_bf16_mxfp4_mxfp8_routed_experts"
    )
    assert (
        cfg.quantization_config["quantization"]["packed_mxfp4_routed_experts"] is True
    )


_MXFP8_TRUNK = {
    "qformat_weight": "fp8_e4m3",
    "qformat_act": "fp8_e4m3",
    "qscheme_weight": "BLOCK",
    "qscheme_act": "BLOCK",
    "block_size_in": 32,
    "block_size_out": 1,
    "use_ue8m0_for_qscales": True,
    "qdynamic_act": True,
}
_BF16_TRUNK_NAMES = [
    "layers.0.attention.wq.weight",
    "layers.12.experts.0.w1.weight",
    "layers.12.experts.0.w1.weight_scale",
]
_MXFP8_TRUNK_NAMES = [*_BF16_TRUNK_NAMES, "layers.12.attention.wq.qscale_weight"]


@pytest.mark.parametrize(
    ("packed", "param_names", "expected_method"),
    [
        # Release layout: params.json declares MXFP8, tensors are a BF16 trunk.
        (True, _BF16_TRUNK_NAMES, "mistral_bf16_mxfp4_mxfp8_routed_experts"),
        # Nano-style MXFP8 trunk layers ship qscale_weight: keep MXFP8.
        (True, _MXFP8_TRUNK_NAMES, "modelopt"),
        # Unpacked MXFP8 checkpoints are never touched.
        (False, _BF16_TRUNK_NAMES, "modelopt"),
        # Without tensor metadata there is nothing to contradict params.json.
        (True, [], "modelopt"),
    ],
)
def test_ml5_trunk_quantization_follows_stored_scales(
    packed: bool, param_names: list[str], expected_method: str
):
    params = _ml5_flash_params(with_vision=True)
    params["quantization"] = dict(_MXFP8_TRUNK)
    if packed:
        params["converted"] = {"PackMxfp4RoutedExperts": True}

    dropped = drop_trunk_quantization_without_scales(params, param_names)

    assert dropped is (expected_method != "modelopt")
    cfg = adapt_config_dict(params, defaults={})
    assert cfg.quantization_config["quant_method"] == expected_method


def test_ml5_sigmoid_bias_routing_resolves_padding_mask(
    monkeypatch: pytest.MonkeyPatch,
):
    """CUDA-graph padding rows from get_moe_padding_mask must route to -1 / 0."""
    from vllm.models.mistral.mistral_large5.nvidia import moe

    padding = torch.tensor([False, True, False, True])
    monkeypatch.setattr(moe, "get_moe_padding_mask", lambda n: padding[:n])

    gating = torch.randn(4, 16, dtype=torch.bfloat16)
    bias = torch.zeros(16, dtype=torch.float32)
    topk_weights, topk_ids = moe.sigmoid_bias_routing(
        hidden_states=torch.empty(0),
        gating_output=gating,
        topk=4,
        renormalize=True,
        router_biases=bias,
        routed_scale=1.0,
        bias_space="score",
    )
    assert torch.all(topk_ids[padding] == -1)
    assert torch.all(topk_weights[padding] == 0.0)
    assert torch.all(topk_ids[~padding] >= 0)
    assert torch.allclose(topk_weights[~padding].sum(dim=-1), torch.ones(2), atol=1e-5)


def test_ml5_blackwell_vit_defaults_to_torch_sdpa(monkeypatch: pytest.MonkeyPatch):
    """Blackwell ML5 multimodal defaults mm_encoder_attn_backend to TORCH_SDPA
    without clobbering an explicit user choice or changing non-Blackwell GPUs."""
    from vllm.model_executor.models import config as models_config
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    def _make_vllm_config(mm_backend):
        text_cfg = SimpleNamespace(index_topk=None)
        mm_cfg = SimpleNamespace(mm_encoder_attn_backend=mm_backend)
        model_cfg = SimpleNamespace(
            hf_text_config=text_cfg,
            multimodal_config=mm_cfg,
            quantization=None,
        )
        return SimpleNamespace(
            model_config=model_cfg,
            quant_config=None,
            cache_config=SimpleNamespace(
                cache_dtype="auto", user_specified_block_size=False, block_size=16
            ),
            kernel_config=SimpleNamespace(enable_flashinfer_autotune=False),
            compilation_config=SimpleNamespace(_attention_ops=[], splitting_ops=[]),
        )

    monkeypatch.setattr(
        models_config.HybridAttentionMambaModelConfig,
        "verify_and_update_config",
        staticmethod(lambda _cfg: None),
    )
    monkeypatch.setattr(
        "vllm.models.mistral.mistral_large5.nvidia.fp8_scales."
        "exclude_ml5_modules_without_fp8_scales",
        lambda _cfg: None,
    )

    monkeypatch.setattr(models_config.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(models_config.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        models_config.current_platform,
        "is_device_capability_family",
        lambda fam: fam == 100,
    )
    cfg = _make_vllm_config(None)
    models_config.MistralLarge5ForCausalLMConfig.verify_and_update_config(cfg)
    assert (
        cfg.model_config.multimodal_config.mm_encoder_attn_backend
        == AttentionBackendEnum.TORCH_SDPA
    )

    explicit = _make_vllm_config(AttentionBackendEnum.FLASH_ATTN)
    models_config.MistralLarge5ForCausalLMConfig.verify_and_update_config(explicit)
    assert (
        explicit.model_config.multimodal_config.mm_encoder_attn_backend
        == AttentionBackendEnum.FLASH_ATTN
    )

    monkeypatch.setattr(
        models_config.current_platform,
        "is_device_capability_family",
        lambda _fam: False,
    )
    hopper = _make_vllm_config(None)
    models_config.MistralLarge5ForCausalLMConfig.verify_and_update_config(hopper)
    assert hopper.model_config.multimodal_config.mm_encoder_attn_backend is None


def test_ml5_packed_mxfp4_auto_selects_without_user_quantization():
    """Packed MXFP4 checkpoints must auto-select the ML5 MXFP4 quant method when
    `--quantization` is omitted instead of being hijacked to `modelopt_mxfp8`."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    mxfp8_mxfp4 = "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
    bf16_mxfp4 = "mistral_bf16_mxfp4_mxfp8_routed_experts"

    def _resolve(quant_cfg: dict[str, Any], user_quant: str | None) -> str | None:
        # Mirror ModelConfig._verify_quantization override priority order.
        for cls in (
            MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
            MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
            ModelOptMxFp8Config,
        ):
            override = cls.override_quantization_method(quant_cfg, user_quant)
            if override is not None:
                return override
        return quant_cfg.get("quant_method")

    nano_packed = _ml5_nano_params(with_vision=True)
    nano_packed["converted"] = {"PackMxfp4RoutedExperts": True}
    nano_qcfg = adapt_config_dict(nano_packed, defaults={}).quantization_config
    assert _resolve(nano_qcfg, None) == mxfp8_mxfp4
    assert _resolve(nano_qcfg, mxfp8_mxfp4) == mxfp8_mxfp4
    assert _resolve(nano_qcfg, bf16_mxfp4) == bf16_mxfp4

    flash_packed = _ml5_flash_params(with_vision=True)
    flash_packed["quantization"] = None
    flash_packed["converted"] = {"PackMxfp4RoutedExperts": True}
    flash_qcfg = adapt_config_dict(flash_packed, defaults={}).quantization_config
    assert _resolve(flash_qcfg, None) == bf16_mxfp4
    assert _resolve(flash_qcfg, bf16_mxfp4) == bf16_mxfp4
    assert (
        MistralModelOptMxfp4Mxfp8RoutedExpertsConfig.override_quantization_method(
            flash_qcfg, mxfp8_mxfp4
        )
        is None
    )

    nano_unpacked = _ml5_nano_params(with_vision=True)
    nano_unpacked_qcfg = adapt_config_dict(
        nano_unpacked, defaults={}
    ).quantization_config
    assert _resolve(nano_unpacked_qcfg, None) == "modelopt_mxfp8"
    assert _resolve(nano_unpacked_qcfg, mxfp8_mxfp4) == mxfp8_mxfp4


def test_ml5_humming_clamped_relu2_activation():
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
        apply_moe_activation_supported,
    )
    from vllm.model_executor.layers.quantization.utils.humming.activation import (
        get_humming_activation,
    )

    assert not apply_moe_activation_supported(MoEActivation.CLAMPED_RELU2_NO_MUL)
    with pytest.raises(ValueError, match="activation_clamped_relu2_limit"):
        get_humming_activation(MoEActivation.CLAMPED_RELU2_NO_MUL)

    act = get_humming_activation(
        MoEActivation.CLAMPED_RELU2_NO_MUL,
        ApplyMoEActivationConfig(activation_clamped_relu2_limit=16.0),
    )
    assert act["activation_type"] == "unary"
    assert "__float2bfloat16_rn((16.0f) * tanhf(a / (16.0f)))" in act["activation_impl"]


def test_ml5_humming_clamped_relu2_supported_and_guarded():
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Static,
    )

    assert HummingIndexedExperts._supports_activation(
        MoEActivation.CLAMPED_RELU2_NO_MUL
    )
    auto_cfg = SimpleNamespace(
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        moe_backend="auto",
    )
    ok, reason = HummingIndexedExperts.is_supported_config(
        HummingIndexedExperts,
        auto_cfg,  # type: ignore[arg-type]
        kMxfp4Static,
        None,
        FusedMoEActivationFormat.PaddedStandard,
    )
    assert not ok and reason is not None and "requested" in reason


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "cfg_cls",
    [
        MistralModelOptMxfp4Mxfp8RoutedExpertsConfig,
        MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
    ],
)
def test_ml5_hopper_mxfp4_quant_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    cfg_cls: type[MistralModelOptMxfp4Mxfp8RoutedExpertsConfig],
    packed: bool,
):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.models.mistral.mistral_large5.nvidia import (
        mxfp4_routed_experts as mre,
    )

    assert cfg_cls.get_min_capability() == 90

    qcfg = cfg_cls.from_config(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["*lm_head"],
                "packed_mxfp4_routed_experts": packed,
            },
        }
    )

    sentinel_packed = object()
    sentinel_online = object()

    class _DummyPacked(Mxfp4MoEMethod):
        def __init__(self, *, moe: Any) -> None:
            self.tag = sentinel_packed
            self.moe = moe

    class _DummyOnline(mre.MistralHopperOnlineMxfp4MoEMethod):
        def __init__(self, *, moe: Any) -> None:
            self.tag = sentinel_online
            self.moe = moe

    monkeypatch.setattr(
        mre.current_platform, "is_device_capability", lambda cap: cap == 90
    )
    monkeypatch.setattr(mre, "Mxfp4MoEMethod", _DummyPacked)
    monkeypatch.setattr(mre, "MistralHopperOnlineMxfp4MoEMethod", _DummyOnline)

    fake_layer = object.__new__(RoutedExperts)
    fake_layer.moe_config = SimpleNamespace(moe_backend="humming")

    method = qcfg.get_quant_method(fake_layer, "model.layers.0.mlp.experts")
    if packed:
        assert isinstance(method, _DummyPacked) and method.tag is sentinel_packed
    else:
        assert isinstance(method, _DummyOnline) and method.tag is sentinel_online


def test_ml5_mtp_propagates_target_max_model_len(monkeypatch: pytest.MonkeyPatch):
    from vllm.models.mistral.mistral_large5.nvidia import mtp as mtp_mod
    from vllm.models.mistral.mistral_large5.nvidia.indexer import (
        _max_prefill_buffer_size,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        _prefill_workspace_rows,
    )

    draft_hf = SimpleNamespace(
        vocab_size=131072,
        hidden_size=256,
        softmax_tanh_gating=None,
    )
    draft_hf.get_text_config = lambda: draft_hf

    target_model_config = SimpleNamespace(
        max_model_len=1_048_576,
        get_total_num_hidden_layers=lambda: 40,
    )
    draft_model_config = SimpleNamespace(
        max_model_len=128_000,
        hf_config=draft_hf,
        hf_text_config=draft_hf,
    )
    vllm_config = SimpleNamespace(
        model_config=target_model_config,
        quant_config=None,
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=2),
        speculative_config=SimpleNamespace(
            draft_model_config=draft_model_config,
            draft_load_config=None,
        ),
        load_config=SimpleNamespace(load_format="auto"),
    )

    observed: dict[str, int] = {}

    class _DummyMTPModel(torch.nn.Module):
        def __init__(self, *, vllm_config: Any, **_kwargs: Any) -> None:
            super().__init__()
            observed["max_model_len"] = vllm_config.model_config.max_model_len
            observed["workspace_rows"] = _prefill_workspace_rows(vllm_config)
            observed["indexer_buf"] = _max_prefill_buffer_size(
                vllm_config, 132, torch.uint8
            )

    monkeypatch.setattr(mtp_mod, "MistralLarge5MTPModel", _DummyMTPModel)
    monkeypatch.setattr(mtp_mod, "get_draft_quant_config", lambda _cfg: None)
    monkeypatch.setattr(
        mtp_mod, "ParallelLMHead", lambda *_a, **_kw: torch.nn.Identity()
    )
    monkeypatch.setattr(
        mtp_mod, "LogitsProcessor", lambda *_a, **_kw: torch.nn.Identity()
    )

    mtp_mod.MistralLarge5MTP(vllm_config=vllm_config)  # type: ignore[arg-type]

    assert observed["max_model_len"] == 1_048_576
    assert observed["workspace_rows"] == 1_048_576 * 2
    assert observed["indexer_buf"] == 1_048_576 * (576 * 2 // 132) * 2
    assert vllm_config.model_config is target_model_config
    assert draft_model_config.max_model_len == 128_000


def test_ml5_local_tensor_names_do_not_need_runai(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from vllm.models.mistral.mistral_large5.nvidia import fp8_scales

    def unexpected(*args, **kwargs):
        raise AssertionError("Run:ai is only for object storage")

    monkeypatch.setattr(fp8_scales, "list_safetensors", unexpected)
    with pytest.raises(FileNotFoundError):
        fp8_scales._read_tensor_names(str(tmp_path))
    save_file({"a.weight": torch.zeros(1)}, tmp_path / "consolidated.safetensors")
    assert fp8_scales._read_tensor_names(str(tmp_path)) == {"a.weight"}
