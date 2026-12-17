# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import math
from collections.abc import Iterable
from typing import Any

import torch
from transformers import PreTrainedConfig, WhisperConfig

from vllm.logger import init_logger
from vllm.models.mistral.common.layer_pattern import parse_hybrid_layer_pattern

logger = init_logger(__name__)


class MistralLarge5Config(PreTrainedConfig):
    """PreTrainedConfig subclass for Mistral Large 5 with per-layer MoE lookup.

    ML5 interleaves dense, no-FFN, and MoE blocks across the trunk, so
    `first_k_dense_replace` alone cannot identify which layers are MoE for
    `ModelConfig.get_total_num_moe_layers` / EPLB accounting.
    """

    model_type = "mistral_large5"

    def is_moe_layer(self, layer_idx: int) -> bool:
        ffn_types = getattr(self, "ffn_layer_types", None)
        if ffn_types is not None and 0 <= layer_idx < len(ffn_types):
            return ffn_types[layer_idx] == "moe"
        return False


def adapt_config_dict(
    config_dict: dict[str, Any],
    defaults: dict[str, Any],
) -> PreTrainedConfig:
    config_dict = _remap_general_mistral_args(config_dict)
    config_dict = _remap_mistral_sliding_window(config_dict)

    is_mistral_large_5 = bool(config_dict.get("hybrid_layer_pattern")) and bool(
        config_dict.get("gdp")
    )

    if bool(config_dict.get("quantization")) or bool(
        (config_dict.get("converted") or {}).get("PackMxfp4RoutedExperts")
    ):
        config_dict = _remap_mistral_quantization_args(
            config_dict, is_dsa=bool(config_dict.get("dsa"))
        )

    is_mla = bool(config_dict.get("qk_nope_head_dim"))
    if is_mla:
        config_dict = _remap_mistral_mla_args(config_dict)

    is_moe = bool(config_dict.get("moe"))
    is_mistral_large_3 = (
        not is_mistral_large_5
        and is_moe
        and (config_dict["moe"].get("num_shared_experts") or 0) > 0
    )
    is_dsa = bool(config_dict.get("dsa"))
    if config_dict.get("model_type") == "mamba":
        config_dict["architectures"] = ["Mamba2ForCausalLM"]
    elif is_mistral_large_5:
        config_dict = _remap_mistral_large5_args(config_dict)
        config_dict["architectures"] = ["MistralLarge5ForCausalLM"]
    elif is_dsa:
        assert is_mla and is_mistral_large_3, "Mistral DSA requires MLA + MoE."
        config_dict = _remap_moe_args(config_dict)
        config_dict = _remap_mistral_large_4_args(config_dict)
        config_dict["model_type"] = "mistral_large_4"
        config_dict["architectures"] = ["MistralLarge4ForCausalLM"]
    elif is_moe and is_mistral_large_3:
        config_dict = _remap_moe_args(config_dict)
        config_dict["model_type"] = "deepseek_v3"
        config_dict["architectures"] = ["MistralLarge3ForCausalLM"]

        assert "llama_4_scaling" in config_dict, (
            "MistralLarge3 expect llama4 scaling config."
        )
        llama_4_scaling_config_keys = ["original_max_position_embeddings", "beta"]
        assert all(
            [
                key in config_dict["llama_4_scaling"]
                for key in llama_4_scaling_config_keys
            ]
        ), (
            "llama_4_scaling config should define the keys: "
            f"{','.join(llama_4_scaling_config_keys)}"
        )
    elif is_moe:
        config_dict["architectures"] = ["MixtralForCausalLM"]
    else:
        config_dict["architectures"] = ["MistralForCausalLM"]

    if bool(config_dict.get("yarn")):
        config_dict = _remap_mistral_yarn_args(config_dict)

    if bool(config_dict.get("llama_4_scaling")):
        llama_4_scaling_config_keys = ["original_max_position_embeddings", "beta"]
        assert all(
            [
                key in config_dict["llama_4_scaling"]
                for key in llama_4_scaling_config_keys
            ]
        ), (
            "llama_4_scaling config should define the keys: "
            f"{','.join(llama_4_scaling_config_keys)}"
        )

    is_vision = (config_dict.get("multimodal") or {}).get(
        "vision_encoder_args"
    ) or config_dict.get("vision_encoder")
    is_audio = bool(
        ((config_dict.get("multimodal") or {}).get("whisper_model_args") or {}).get(
            "encoder_args"
        )
    )

    assert not (is_vision and is_audio), "Vision and audio are mutually exclusive"

    if is_vision:
        config_dict = _remap_mistral_vision_args(config_dict)
    if is_audio:
        config_dict = _remap_mistral_audio_args(config_dict)

    for k, v in defaults.items():
        config_dict.setdefault(k, v)

    config_cls: type[PreTrainedConfig] = (
        MistralLarge5Config
        if is_mistral_large_5 and not is_vision and not is_audio
        else PreTrainedConfig
    )
    config = config_cls.from_dict(config_dict)

    logger.debug("Initialized config %s", config)

    return config


def _remap_mistral_vision_args(config: dict) -> dict:
    is_ml5 = config.get("architectures") == ["MistralLarge5ForCausalLM"]
    if config.get("multimodal"):
        multimodal = config.pop("multimodal")
        if is_ml5 and "vision_encoder_args" in multimodal:
            vision_config = dict(multimodal["vision_encoder_args"])
            for old_name, new_name in (
                ("use_mlp_bias", "adapter_bias"),
                ("mm_projector_id", "mm_projector_id"),
                ("projector_gelu_tanh_approximate", "projector_gelu_tanh_approximate"),
                ("spatial_merge_size", "spatial_merge_size"),
                ("add_pre_mm_projector_layer_norm", "add_pre_mm_projector_layer_norm"),
            ):
                if old_name in multimodal:
                    vision_config[new_name] = multimodal[old_name]
                elif old_name in vision_config:
                    vision_config[new_name] = vision_config.pop(old_name)
            # Pixtral's VisionEncoderArgs requires these; ML5 stores the image
            # size cap as `max_image_size` and the token id next to the encoder.
            vision_config.setdefault("image_size", vision_config["max_image_size"])
            vision_config.setdefault("image_token_id", multimodal["image_token_id"])
        else:
            vision_config = multimodal
    else:
        vision_config = config.pop("vision_encoder")

    quant_config = config.get("quantization_config")
    head_dtype = config.get("head_dtype")
    arch = (
        "MistralLarge5ForConditionalGeneration"
        if is_ml5
        else "PixtralForConditionalGeneration"
    )
    text_config_cls: type[PreTrainedConfig] = (
        MistralLarge5Config if is_ml5 else PreTrainedConfig
    )
    config = {
        "model_type": "pixtral",
        "architectures": [arch],
        "text_config": text_config_cls.from_dict(config),
        "vision_config": PreTrainedConfig.from_dict(vision_config),
    }
    if quant_config:
        config["quantization_config"] = quant_config
    if head_dtype is not None:
        config["head_dtype"] = head_dtype
    return config


def _remap_mistral_yarn_args(config: dict) -> dict:
    yarn_config_map = {
        "factor": ("factor", float),
        "original_max_position_embeddings": ("original_max_position_embeddings", int),
        "beta": ("beta_fast", float),
        "alpha": ("beta_slow", float),
    }

    yarn_config = config.get("yarn") or {}
    config["rope_parameters"] = {
        "rope_type": "yarn",
        "mscale_all_dim": 1,
    }

    if rope_theta := config.pop("rope_theta", None):
        config["rope_parameters"]["rope_theta"] = rope_theta

    for old_name, (new_name, cast) in yarn_config_map.items():
        if old_name in yarn_config:
            # Cast to remove Transformers > v5 type warnings
            config["rope_parameters"][new_name] = cast(yarn_config.pop(old_name))

    # `apply_scale: false` means no magnitude correction, which Transformers
    # spells as an explicit attention_factor of 1.
    if not yarn_config.pop("apply_scale", True):
        config["rope_parameters"]["attention_factor"] = 1.0

    assert len(yarn_config) == 0, f"Unparsed yarn config: {yarn_config}"

    return config


def _remap_general_mistral_args(config: dict) -> dict:
    # Mistral key -> HF key
    config_mapping = {
        "dim": "hidden_size",
        "norm_eps": "rms_norm_eps",
        "n_kv_heads": "num_key_value_heads",
        "n_layers": "num_hidden_layers",
        "n_heads": "num_attention_heads",
        "hidden_dim": "intermediate_size",
    }
    # HF key -> (Mistral key, default value)
    top_level_mapping_with_default = {
        "model_type": ("model_type", "transformer"),
        "hidden_act": ("activation", "silu"),
        "tie_word_embeddings": ("tied_embeddings", False),
        "max_seq_len": ("max_seq_len", config.get("max_position_embeddings", 128_000)),
        "max_position_embeddings": ("max_position_embeddings", 128_000),
        "dtype": ("dtype", config.get("dtype")),
    }

    for key, new_key in config_mapping.items():
        if key in config:
            config[new_key] = config.pop(key)

    for new_key, (key, default_value) in top_level_mapping_with_default.items():
        config[new_key] = config.pop(key, default_value)

    return config


def _remap_mistral_sliding_window(config: dict) -> dict:
    # Remap sliding_window (list) -> layer_types (list) + sliding window (int)
    # for HF compatibility
    # Mistral configs may define sliding_window as list[int]. Convert it
    # to int and add the layer_types list[str] to make it HF compatible
    if sliding_window := config.get("sliding_window"):
        if isinstance(sliding_window, list):
            pattern_repeats = config["num_hidden_layers"] // len(sliding_window)
            layer_types = sliding_window * pattern_repeats
            config["layer_types"] = [
                "full_attention" if layer_type is None else "sliding_attention"
                for layer_type in layer_types
            ]
            assert len(set(sliding_window) - {None}) <= 1, sliding_window
            config["sliding_window"] = next(filter(None, sliding_window), None)
        elif isinstance(sliding_window, int) and config.get("layer_types") is None:
            config["layer_types"] = ["sliding_attention"] * config["num_hidden_layers"]
        else:
            raise ValueError(f"Unsupported sliding_window type: {sliding_window}")

    return config


def _is_ocp_mxfp8(quantization: dict[str, Any]) -> bool:
    return (
        quantization.get("qformat_weight") == "fp8_e4m3"
        and quantization.get("qscheme_weight") == "BLOCK"
        and (quantization.get("block_size_out"), quantization.get("block_size_in"))
        == (1, 32)
        and bool(quantization.get("use_ue8m0_for_qscales", False))
    )


def drop_trunk_quantization_without_scales(
    config: dict[str, Any], param_names: Iterable[str]
) -> bool:
    """Treat a packed-MXFP4 checkpoint's trunk as BF16 when it stores no scales.

    Some release checkpoints declare an MXFP8 trunk in `params.json` but store
    the trunk in BF16: only their packed MXFP4 routed experts are quantized.
    MXFP8 trunks always ship `qscale_weight` tensors, so their absence means the
    `quantization` block does not describe the stored weights. Dropping it
    selects the BF16-trunk path (`mistral_bf16_mxfp4_mxfp8_routed_experts`).

    Returns:
        Whether the `quantization` block was dropped.

    """
    if not (
        (config.get("converted") or {}).get("PackMxfp4RoutedExperts")
        and config.get("quantization")
    ):
        return False
    names = list(param_names)
    if not names or any(name.endswith("qscale_weight") for name in names):
        return False
    logger.warning_once(
        "params.json declares a quantized trunk, but the checkpoint stores no "
        "qscale_weight tensors: loading the trunk as BF16 with packed MXFP4 "
        "routed experts."
    )
    config["quantization"] = None
    return True


def _remap_mistral_quantization_args(config: dict, *, is_dsa: bool = False) -> dict:
    if config.get("quantization"):
        quantization = config.pop("quantization", {})
        if _is_ocp_mxfp8(quantization):
            if quantization.get("qformat_classif") is not None:
                raise NotImplementedError(
                    "MXFP8 checkpoints with a quantized output head are not supported"
                )
            excluded = ["*lm_head", "*output"]
            if is_dsa and not quantization.get("quantize_indexer_q_projection", False):
                excluded.append("*self_attn.indexer.wq_b")
            modelopt_quantization: dict[str, Any] = {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": excluded,
            }
            if (config.get("converted") or {}).get("PackMxfp4RoutedExperts"):
                modelopt_quantization["packed_mxfp4_routed_experts"] = True
            config["quantization_config"] = {
                "quant_method": "modelopt",
                "quantization": modelopt_quantization,
            }
        elif quantization.get("qformat_weight") == "fp8_e4m3":
            qscheme_act = quantization.get("qscheme_act")
            qscheme_weight = quantization.get("qscheme_weight")
            assert qscheme_act in ("NO_SCALES", "TENSOR", "BLOCK", None), (
                "Only NO_SCALES, TENSOR (default) and BLOCK are supported for "
                "qscheme_act"
            )
            assert (qscheme_act == "BLOCK") == (qscheme_weight == "BLOCK"), (
                "BLOCK quantization must be used for both weights and activations"
            )
            is_dynamic = qscheme_act in ("NO_SCALES", "BLOCK")
            config["quantization_config"] = {
                "quant_method": "fp8",
                "activation_scheme": "dynamic" if is_dynamic else "static",
            }
            if qscheme_weight == "BLOCK":
                config["quantization_config"]["weight_block_size"] = [
                    quantization["block_size_out"],
                    quantization["block_size_in"],
                ]
                if quantization.get("use_ue8m0_for_qscales"):
                    config["quantization_config"]["scale_fmt"] = "ue8m0"
        elif (
            str(quantization.get("quant_method", "")).lower().replace("_", "-")
            == "compressed-tensors"
        ):
            # Pass through compressed-tensors config, while normalizing
            # quant_method to the canonical community spelling.
            quantization["quant_method"] = "compressed-tensors"
            config["quantization_config"] = quantization
        else:
            raise ValueError(f"Found unknown quantization='{quantization}' in config")
    elif (config.get("converted") or {}).get("PackMxfp4RoutedExperts"):
        config["quantization_config"] = {
            "quant_method": "mistral_bf16_mxfp4_mxfp8_routed_experts",
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["*lm_head", "*output"],
                "packed_mxfp4_routed_experts": True,
            },
        }

    return config


def _remap_mistral_audio_args(config: dict) -> dict:
    whisper_args = config["multimodal"].pop("whisper_model_args")
    encoder_args = whisper_args["encoder_args"]
    downsample_args = whisper_args["downsample_args"]
    downsample_factor = downsample_args["downsample_factor"]

    # make sure that k/v blocks can be allocated with
    # unified k/v cache class and pool whisper k/v cache blocks
    # with downsample_factor:1 ratio
    if encoder_args.get("causal"):
        block_pool_size = downsample_factor
        config["projection_size"] = downsample_factor * encoder_args["dim"]
    else:
        block_pool_size = 1

    architecture = (
        "VoxtralRealtimeGeneration"
        if encoder_args.get("causal")
        else "VoxtralForConditionalGeneration"
    )

    quant_config = config.get("quantization_config")
    config = {
        "model_type": "voxtral",
        "architectures": [architecture],
        "text_config": PreTrainedConfig.from_dict(config),
        "audio_config": WhisperConfig(
            num_mel_bins=encoder_args["audio_encoding_args"]["num_mel_bins"],
            window_size=encoder_args["audio_encoding_args"]["window_size"],
            sampling_rate=encoder_args["audio_encoding_args"]["sampling_rate"],
            hop_length=encoder_args["audio_encoding_args"]["hop_length"],
            downsample_factor=downsample_factor,
            d_model=encoder_args["dim"],
            encoder_layers=encoder_args["n_layers"],
            encoder_ffn_dim=encoder_args["hidden_dim"],
            encoder_attention_heads=encoder_args["n_heads"],
            encoder_head_dim=encoder_args["head_dim"],
            vocab_size=encoder_args["vocab_size"],
            is_encoder_decoder=False,  # Override WhisperConfig default
            is_causal=encoder_args.get("causal", False),
            sliding_window=encoder_args.get("sliding_window", None),
            block_pool_size=block_pool_size,
            pos_embed=encoder_args.get("pos_embed", "sinusoidal"),
            global_log_mel_max=encoder_args["audio_encoding_args"].get(
                "global_log_mel_max"
            ),
            # only needed for RoPE
            max_position_embeddings=block_pool_size * config["max_position_embeddings"],
        ),
    }
    # Sometimes max_source_positions is explicitly set to None in params.json but this
    # is not a valid value for WhisperConfig (or downstream code that uses it).
    if (max_source_positions := encoder_args.get("max_source_positions")) is not None:
        config["audio_config"].max_source_positions = max_source_positions
    if quant_config:
        config["quantization_config"] = quant_config
    return config


def _remap_moe_args(config: dict) -> dict:
    moe_config_map = {
        "route_every_n": "moe_layer_freq",
        "first_k_dense_replace": "first_k_dense_replace",
        "num_experts_per_tok": "num_experts_per_tok",
        "num_experts": "n_routed_experts",
        "expert_hidden_dim": "moe_intermediate_size",
        "routed_scale": "routed_scaling_factor",
        "num_shared_experts": "n_shared_experts",
        "num_expert_groups": "n_group",
        "num_expert_groups_per_tok": "topk_group",
    }
    moe_config = config.get("moe", {})
    for old_name, new_name in moe_config_map.items():
        if old_name in moe_config:
            value = moe_config.pop(old_name)
            config[new_name] = value

    config["topk_method"] = None
    config["norm_topk_prob"] = True
    config["scoring_func"] = "softmax"

    return config


def _remap_mistral_mla_args(config: dict) -> dict:
    if not config.get("moe"):
        moe = {
            "num_experts": 1,
            "first_k_dense_replace": config.get("num_hidden_layers"),
            "route_every_n": 1,
            "num_shared_experts": 1,
            "expert_hidden_dim": config.get("intermediate_size"),
            "num_experts_per_tok": 1,
            "routed_scale": 1.0,
            "renorm_strategy": "WEIGHTS",
            "use_load_balancing_bias": False,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
        }
        config["moe"] = moe
    return config


def _expand_ml5_layer_pattern(values: list[str], target_len: int) -> list[str]:
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand pattern of length {len(values)} to {target_len}")


def _remap_mistral_large5_args(config: dict[str, Any]) -> dict[str, Any]:
    """Map Mistral Large 5 params.json fields into vLLM-native config fields."""
    # Consolidated ML5 checkpoints store BF16 weights alongside FP32 scales and
    # router biases, causing generic safetensors dtype inference to pick FP32.
    if config.get("dtype") in (torch.float32, "float32"):
        config["dtype"] = "bfloat16"

    # ML5 params.json states its context as `max_seq_len` and has no
    # `max_position_embeddings`, which the generic remap defaults to 128000:
    # serving the checkpoint's length then needs VLLM_ALLOW_LONG_MAX_MODEL_LEN.
    config["max_position_embeddings"] = max(
        config.get("max_position_embeddings") or 0,
        config.get("max_seq_len") or 128_000,
    )

    gdp = config.pop("gdp")
    wide_residual = config.pop("residual")["wide_residual"]
    moe = config.pop("moe")

    for name, value, required in (
        ("layer_naming_convention", config.pop("layer_naming_convention"), "megatron"),
        ("ffn_type", config.pop("ffn_type"), "squared_relu"),
        ("nope", config.get("nope"), "nope"),
        ("moe.shortcut_moe_pos1", moe.pop("shortcut_moe_pos1"), True),
        ("moe.expert_latent_rms_norm", moe.pop("expert_latent_rms_norm"), True),
    ):
        if value != required:
            raise ValueError(
                f"MistralLarge5 expects {name}={required!r}, got {value!r}."
            )

    config["hidden_act"] = "clamped_relu2"
    config["activation_tanh_clamp_scale"] = float(
        config.pop("squared_relu_tanh_clamp_scale")
    )

    pattern = config["hybrid_layer_pattern"]
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    if len(pattern) != config["num_hidden_layers"]:
        raise ValueError(
            f"hybrid_layer_pattern={pattern!r} has {len(pattern)} sublayers, "
            f"but n_layers={config['num_hidden_layers']}."
        )
    config["num_hidden_layers"] = len(layer_types)
    config["layer_types"] = layer_types
    config["ffn_layer_types"] = ffn_layer_types
    config["first_k_dense_replace"] = next(
        (idx for idx, ffn in enumerate(ffn_layer_types) if ffn == "moe"),
        len(ffn_layer_types),
    )

    # GDP linear attention
    decay = gdp.get("decay") or {
        "activation": "softplus",
        "lower_bound": gdp.get("decay_lower_bound"),
    }
    if (
        gdp["n_v_heads"] != gdp["n_qk_heads"]
        or gdp["output_gate"] != "mamba2"
        or decay["activation"] != "softplus"
    ):
        raise ValueError(
            "MistralLarge5 GDP requires n_qk_heads == n_v_heads, "
            f"output_gate='mamba2', and softplus decay, got {gdp}."
        )
    config["linear_attention_type"] = "gdp"
    config["linear_num_key_heads"] = gdp["n_qk_heads"]
    config["linear_num_value_heads"] = gdp["n_v_heads"]
    config["linear_key_head_dim"] = gdp["qk_head_dim"]
    config["linear_value_head_dim"] = gdp["v_head_dim"]
    config["linear_conv_kernel_dim"] = gdp["conv_kernel_size"]
    config["linear_num_householder"] = gdp["num_householder"]
    config["linear_decay_lower_bound"] = decay["lower_bound"]

    # Wide residual
    config["num_residual_streams"] = wide_residual["num_residuals"]
    config["wide_residual_max_forget"] = float(wide_residual["retention"]["max_forget"])

    # Latent shortcut MoE
    config["n_routed_experts"] = moe["num_experts"]
    config["num_experts_per_tok"] = moe["num_experts_per_tok"]
    config["moe_intermediate_size"] = moe["expert_hidden_dim"]
    config["moe_latent_size"] = moe["expert_latent_dim"]
    config["n_shared_experts"] = moe.get("num_shared_experts", 1)
    config["routed_scaling_factor"] = float(moe.get("routed_scale", 1.0))
    config["n_group"] = moe.get("num_expert_groups", 1)
    config["topk_group"] = moe.get("num_expert_groups_per_tok", 1)
    config["use_load_balancing_bias"] = bool(moe.get("use_load_balancing_bias", True))
    config["router_bias_space"] = moe.get("router_bias_space", "score")
    renorm_strategy = moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
    config["scoring_func"] = (
        "sigmoid" if renorm_strategy == "NORMALIZED_SIGMOID" else "softmax"
    )
    config["norm_topk_prob"] = renorm_strategy in (
        "NORMALIZED_SIGMOID",
        "WEIGHTS",
    )

    # DSA sparse MQA & indexer
    dsa = config.pop("dsa", None)
    if dsa and dsa.get("topk"):
        config["index_topk"] = int(dsa["topk"])
        config["index_n_heads"] = int(dsa["n_heads"])
        config["index_head_dim"] = int(dsa["head_dim"])
        config["indexer_norm_eps"] = float(dsa.get("norm_eps", 1e-6))
        config["dsa_fp8_indexer"] = bool(dsa.get("fp8_indexer", True))
        config["dsa_fp8_kv_cache"] = bool(dsa.get("fp8_kv_cache", False))
        config["dsa_fp8_kv_cache_scale_floor"] = float(
            dsa.get("fp8_kv_cache_scale_floor") or 0.0
        )
        config["dsa_fp8_indexer_k_amax_floor"] = float(
            dsa.get("fp8_indexer_k_amax_floor") or 0.0
        )
        config["dsa_fp8_indexer_q_amax_floor"] = float(
            dsa.get("fp8_indexer_q_amax_floor") or 0.0
        )
        config["indexer_ssmax_scaling"] = bool(dsa.get("ssmax_scaling", False))
        config["index_kv_dtype"] = "fp8" if config["dsa_fp8_indexer"] else "bf16"
        sharing_str = dsa.get("sharing")
        if sharing_str is not None:
            sublayer_sharing = _expand_ml5_layer_pattern(
                sharing_str.split(","), len(pattern)
            )
            block_sharing = [
                mode
                for mode, ch in zip(sublayer_sharing, pattern, strict=True)
                if ch in "M*"
            ]
            config["index_topk_pattern"] = [
                {"full": "F", "shared": "S", "off": "D"}[mode] for mode in block_sharing
            ]
        else:
            config["index_topk_pattern"] = [
                "F" if lt == "full_attention" else "D" for lt in layer_types
            ]

    if config.pop("unemb_logits_in_fp32", False):
        config["head_dtype"] = "float32"

    mtp = config.pop("mtp", None)
    if isinstance(mtp, dict) and mtp:
        if mtp.get("index_share_for_mtp_iteration", False):
            raise NotImplementedError(
                "Mistral Large 5 MTP does not support index_share_for_mtp_iteration"
            )
        config["mtp_config"] = mtp
    config["model_type"] = "mistral_large5"
    return config


def _expand_layer_pattern(pattern: list[Any], num_layers: int) -> list[Any]:
    assert pattern, "Per-layer patterns must not be empty."
    return (pattern * math.ceil(num_layers / len(pattern)))[:num_layers]


# Unprefixed `dsa` keys (written by the Mistral checkpoint converter) -> the
# prefixed spelling of earlier checkpoints.
_DSA_KEY_ALIASES = {
    "topk": "index_topk",
    "n_heads": "index_n_heads",
    "head_dim": "index_head_dim",
    "rope_head_dim": "index_rope_head_dim",
    "nope": "index_nope",
    "match_nope": "indexer_match_nope",
    "ssmax_scaling": "indexer_ssmax_scaling",
    "norm_eps": "indexer_norm_eps",
    "sharing": "index_sharing",
}


def _normalize_dsa_keys(dsa: dict) -> dict:
    """Accept both the unprefixed and the prefixed `dsa` keys."""
    dsa = dict(dsa)
    for key, prefixed in _DSA_KEY_ALIASES.items():
        if key not in dsa:
            continue
        value = dsa.pop(key)
        assert dsa.get(prefixed, value) == value, (
            f"Conflicting dsa keys: {key}={value!r}, {prefixed}={dsa[prefixed]!r}"
        )
        dsa[prefixed] = value
    return dsa


def _remap_mistral_large_4_args(config: dict) -> dict:
    """Expand Mistral per-layer patterns into explicit per-layer lists.

    Scalar features (`ssmax_scaling`, `lerope`, `softmax_tanh_gating`)
    are passed through unchanged.
    """
    num_layers = config["num_hidden_layers"]

    nope = config.pop("nope", None)
    config["nope_layer_flags"] = (
        _expand_layer_pattern([v == "nope" for v in nope.split(",")], num_layers)
        if nope
        else [False] * num_layers
    )

    kv_sharing = config.pop("kv_sharing", None) or {}
    assert set(kv_sharing) <= {"source_layers_str"}, (
        f"Unsupported kv_sharing config: {kv_sharing}"
    )
    if source_layers_str := kv_sharing.get("source_layers_str"):
        sources = [int(v) for v in source_layers_str.split(",")]
    else:
        sources = list(range(num_layers))
    assert len(sources) == num_layers
    for layer, source in enumerate(sources):
        assert source <= layer and sources[source] == source, (
            f"Layer {layer} must share KV with an earlier, non-sharing layer"
        )
        assert config["nope_layer_flags"][layer] == config["nope_layer_flags"][source]
    config["kv_source_layers"] = sources

    dsa = _normalize_dsa_keys(config.pop("dsa"))
    for key in (
        "index_topk",
        "index_n_heads",
        "index_head_dim",
        "indexer_norm_eps",
        "indexer_ssmax_scaling",
    ):
        config[key] = dsa.pop(key)
    assert dsa.pop("index_rope_head_dim", None) in (
        None,
        -1,
        config["qk_rope_head_dim"],
    )
    assert not dsa.pop("index_nope", False), "index_nope is not supported"
    config["indexer_nope_layer_flags"] = (
        list(config["nope_layer_flags"])
        if dsa.pop("indexer_match_nope", False)
        else [False] * num_layers
    )
    assert dsa.pop("fp8_indexer", True), "Only the FP8 indexer cache is supported"
    # Default latent KV cache dtype; --kv-cache-dtype overrides it.
    config["fp8_kv_cache"] = dsa.pop("fp8_kv_cache", False)
    index_sharing = dsa.pop("index_sharing", None)
    config["index_sharing"] = (
        _expand_layer_pattern(index_sharing.split(","), num_layers)
        if index_sharing
        else ["full"] * num_layers
    )
    assert set(config["index_sharing"]) <= {"full", "shared"}
    assert config["index_sharing"][0] == "full"
    assert not dsa, f"Unparsed dsa config: {dsa}"
    if (mtp := config.pop("mtp", None)) is not None:
        config["mtp_config"] = mtp
    return config


def _parse_dspark_target_layers(serialized: str | None) -> list[int]:
    layers = [int(v) for v in (serialized or "").split(",") if v.strip()]
    assert layers, "DSpark requires mtp.target_activation_layers"
    assert all(layer >= 0 for layer in layers), (
        "DSpark target_activation_layers must be non-negative (-1, the final "
        f"post-norm hidden state, is not supported), got {layers}"
    )
    assert layers == sorted(set(layers)), (
        f"DSpark target_activation_layers must be unique and ascending, got {layers}"
    )
    return layers


def _parse_dspark_window(serialized: str | None) -> int | None:
    """`mtp.ragged_attention`: one sliding window for all draft layers."""
    if not serialized:
        return None
    windows = {int(v) for v in serialized.split(",")}
    if len(windows) != 1:
        raise NotImplementedError(
            f"DSpark draft layers must share one sliding window, got {serialized}"
        )
    window = windows.pop()
    assert window > 0, f"DSpark attention window must be positive, got {window}"
    return window


def get_mistral_large_4_dspark_config(
    text_config: PreTrainedConfig,
) -> PreTrainedConfig:
    """Build the DSpark draft config from a Mistral Large 4 `mtp` block.

    Mistral DSpark checkpoints describe the drafter in `params.json`::

        "mtp": {"n_layers": L, "depth": D, "target_activation_layers": "i,j,...",
                "ragged_attention": "W,..." | null,
                "dspark": {"markov_rank": r, "head_type": "vanilla" | "rnn",
                           "draft_input": "shared_mask" | "position_specific"}}

    and ship its BF16 weights in the target checkpoint (`mtp_dspark.*`).
    Draft layers are dense MLA blocks with the target's attention geometry,
    FFN width and RoPE (YaRN, without the target's LeRoPE alpha).
    """
    mtp = getattr(text_config, "mtp_config", None) or {}
    dspark = mtp.get("dspark")
    if dspark is None:
        raise ValueError(
            "Mistral Large 4 DSpark requires a checkpoint with an `mtp.dspark` block"
        )
    dspark = dict(dspark)
    head_type = str(dspark.pop("head_type", "vanilla"))
    draft_input = str(dspark.pop("draft_input", "shared_mask"))
    markov_rank = int(dspark.pop("markov_rank"))
    assert not dspark, f"Unparsed mtp.dspark config: {dspark}"
    if head_type not in ("vanilla", "rnn"):
        raise ValueError(f"Unsupported DSpark head type: {head_type!r}")
    if draft_input not in ("shared_mask", "position_specific"):
        raise ValueError(f"Unsupported DSpark draft input: {draft_input!r}")
    target_layers = _parse_dspark_target_layers(mtp.get("target_activation_layers"))
    n_layers = int(mtp["n_layers"])
    depth = int(mtp["depth"])
    if draft_input == "position_specific" and depth < 2:
        raise ValueError(f"Position-specific DSpark masks need depth > 1, got {depth}")
    window = _parse_dspark_window(mtp.get("ragged_attention"))

    config = copy.deepcopy(text_config)
    del config.mtp_config
    config.quantization_config = None
    vocab_size = config.vocab_size
    config.update(
        {
            "architectures": ["MistralLarge4DSparkModel"],
            "num_hidden_layers": n_layers,
            "layer_types": ["full_attention" if window is None else "sliding_attention"]
            * n_layers,
            "sliding_window": window,
            "n_predict": depth,
            "dspark_block_size": depth,
            "markov_rank": markov_rank,
            "dspark_head_type": head_type,
            "dspark_draft_input": draft_input,
            "draft_vocab_size": vocab_size,
            "target_hidden_size": config.hidden_size,
            "num_target_layers": len(target_layers),
            "sample_from_anchor": True,
            "ssmax_scaling": False,
            "dflash_config": {
                "causal": False,
                # Out-of-vocabulary sentinel replaced by the learned mask embedding.
                "mask_token_id": vocab_size,
                "target_layer_ids": target_layers,
                "use_aux_hidden_state": True,
            },
        }
    )
    return config


def get_mistral_large_5_mtp_config(text_config: Any) -> Any:
    """Build the draft HF config for a Mistral Large 5 sequential MTP head."""
    mtp = getattr(text_config, "mtp_config", None) or {}
    if not mtp or mtp.get("dspark") is not None:
        raise ValueError(
            "Mistral Large 5 MTP requires a sequential `mtp` block in params.json"
        )
    norm_strategy = str(mtp.get("norm_strategy", "eagle"))
    if norm_strategy not in ("eagle", "megatron"):
        raise NotImplementedError(
            f"Mistral Large 5 MTP does not support norm_strategy={norm_strategy!r}"
        )
    n_layers = int(mtp["n_layers"])
    depth = int(mtp["depth"])
    is_moe = bool(mtp.get("is_moe", False))

    config = copy.deepcopy(text_config)
    del config.mtp_config

    for inherited_field in (
        "hybrid_layer_pattern",
        "residual_max_forget",
        "index_topk",
        "index_n_heads",
        "index_head_dim",
        "index_kv_dtype",
        "index_topk_pattern",
        "indexer_norm_eps",
        "dsa_fp8_indexer",
        "dsa_fp8_indexer_k_amax_floor",
        "dsa_fp8_indexer_q_amax_floor",
        "indexer_ssmax_scaling",
    ):
        if hasattr(config, inherited_field):
            delattr(config, inherited_field)

    updates: dict[str, Any] = {
        "model_type": "mistral_large5_mtp",
        "architectures": ["MistralLarge5MTP"],
        "num_hidden_layers": n_layers,
        # MistralLarge5MTP is a single shared sequential MTP module repeated
        # num_speculative_tokens times; n_predict=1 keeps vLLM on the single-
        # module sequential MTP path instead of MultiModuleMTPSpeculator.
        "n_predict": 1,
        "mtp_depth": depth,
        "layer_types": ["full_attention"] * n_layers,
        "ffn_layer_types": ["moe" if is_moe else "dense"] * n_layers,
        "num_residual_streams": 1,
        "latent_moe_shortcut": bool(mtp.get("shortcut_moe", False)),
        "mtp_norm_strategy": norm_strategy,
    }

    dsa = mtp.get("dsa")
    if isinstance(dsa, dict) and dsa.get("topk"):
        if dsa.get("sharing") is not None:
            raise ValueError(
                "Invalid mtp.dsa draft config: mtp.dsa.sharing is not supported"
            )
        fp8_indexer = bool(dsa.get("fp8_indexer", True))
        updates.update(
            {
                "index_topk": int(dsa["topk"]),
                "index_n_heads": int(dsa["n_heads"]),
                "index_head_dim": int(dsa["head_dim"]),
                "indexer_norm_eps": float(dsa.get("norm_eps", 1e-6)),
                "dsa_fp8_indexer": fp8_indexer,
                "dsa_fp8_indexer_k_amax_floor": float(
                    dsa.get("fp8_indexer_k_amax_floor") or 0.0
                ),
                "dsa_fp8_indexer_q_amax_floor": float(
                    dsa.get("fp8_indexer_q_amax_floor") or 0.0
                ),
                "indexer_ssmax_scaling": bool(dsa.get("ssmax_scaling", False)),
                "index_kv_dtype": "fp8" if fp8_indexer else "bf16",
                "index_topk_pattern": ["F"] * n_layers,
            }
        )
        if "fp8_kv_cache" in dsa:
            updates["dsa_fp8_kv_cache"] = bool(dsa["fp8_kv_cache"])
        if "fp8_kv_cache_scale_floor" in dsa:
            updates["dsa_fp8_kv_cache_scale_floor"] = float(
                dsa["fp8_kv_cache_scale_floor"] or 0.0
            )
    else:
        for dsa_kv_field in ("dsa_fp8_kv_cache", "dsa_fp8_kv_cache_scale_floor"):
            if hasattr(config, dsa_kv_field):
                delattr(config, dsa_kv_field)

    config.update(updates)
    return config
