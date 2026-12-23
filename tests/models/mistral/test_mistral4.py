# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Hugging Face format Mistral Small 4 (`Mistral4ForCausalLM`)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import Mistral3Config, Mistral4Config, PixtralVisionConfig
from transformers.models.mistral4.modeling_mistral4 import (
    Mistral4RotaryEmbedding,
)
from transformers.models.pixtral import PixtralProcessor

from tests.config_utils import (
    create_test_model_config,
    create_test_vllm_config,
)
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import CacheConfig, DeviceConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.model_executor.models.mistral3 import (
    Mistral3ForConditionalGeneration,
    Mistral3MultiModalProcessor,
    Mistral3ProcessingInfo,
)
from vllm.model_executor.models.mistral4 import (
    Mistral4ForCausalLM,
    prepare_mistral4_config,
    unpack_mistral4_expert_weights,
)
from vllm.platforms import current_platform
from vllm.tokenizers.mistral import MistralTokenizer


def _make_mistral4_text_config(**overrides: object) -> Mistral4Config:
    defaults: dict[str, object] = {
        "architectures": ["Mistral4ForCausalLM"],
        "vocab_size": 1024,
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "q_lora_rank": 64,
        "kv_lora_rank": 256,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 0,
        "n_group": 1,
        "topk_group": 1,
        "rope_interleave": True,
        "max_position_embeddings": 64,
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": 2.0,
            "rope_theta": 10000.0,
            "original_max_position_embeddings": 32,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": 0.1,
            "partial_rotary_factor": 0.5,
        },
    }
    defaults.update(overrides)
    return Mistral4Config(**defaults)


def _make_mistral3_with_mistral4_config(**text_overrides: object) -> Mistral3Config:
    text_config = _make_mistral4_text_config(**text_overrides)
    vision_config = PixtralVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        head_dim=16,
        image_size=56,
        patch_size=14,
    )
    return Mistral3Config(
        architectures=["Mistral3ForConditionalGeneration"],
        vision_config=vision_config,
        text_config=text_config,
        image_token_index=10,
        spatial_merge_size=2,
    )


class _FakeTekken:
    """Mimic Tekken: control tokens live below `num_special_tokens` and
    `encode` produces only ordinary word pieces."""

    num_special_tokens = 32

    def encode(self, text: str, bos: bool, eos: bool) -> list[int]:
        assert not bos and not eos
        return [ord(char) + self.num_special_tokens for char in text]

    def decode(self, tokens: list[int], special_token_policy) -> str:
        assert special_token_policy is not None
        return "".join(chr(token - self.num_special_tokens) for token in tokens)


def _make_mistral4_processor(version: int = 15) -> Mistral3MultiModalProcessor:
    tokenizer = object.__new__(MistralTokenizer)
    tokenizer.version = version
    tokenizer.tokenizer = _FakeTekken()
    vocab = {"[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13}
    tokenizer.get_vocab = lambda: vocab
    hf_processor = SimpleNamespace(
        image_token="[IMG]",
        image_break_token="[IMG_BREAK]",
        image_end_token="[IMG_END]",
    )
    processor = object.__new__(Mistral3MultiModalProcessor)
    processor.info = SimpleNamespace(
        get_tokenizer=lambda: tokenizer,
        get_hf_processor=lambda: hf_processor,
    )
    return processor


def test_mistral4_registry_and_mla_detection() -> None:
    text_model_config = create_test_model_config(
        _make_mistral4_text_config(),
        max_model_len=64,
    )
    model_cls, arch = get_model_architecture(text_model_config)
    assert model_cls is Mistral4ForCausalLM
    assert arch == "Mistral4ForCausalLM"
    assert text_model_config.is_deepseek_mla
    assert text_model_config.use_mla
    assert text_model_config.get_head_size() == 320

    mm_model_config = create_test_model_config(
        _make_mistral3_with_mistral4_config(),
        max_model_len=64,
    )
    mm_cls, mm_arch = get_model_architecture(mm_model_config)
    assert mm_cls is Mistral3ForConditionalGeneration
    assert mm_arch == "Mistral3ForConditionalGeneration"
    assert mm_model_config.is_deepseek_mla
    assert mm_model_config.use_mla
    assert mm_model_config.get_head_size() == 320


def test_prepare_mistral4_config_sets_unscaled_yarn_and_llama4_scaling() -> None:
    vllm_config = create_test_vllm_config(
        _make_mistral4_text_config(),
        model_config_kwargs={"max_model_len": 64},
        device_config=DeviceConfig(device="cpu"),
    )
    text_config = vllm_config.model_config.hf_config
    original_rope_parameters = text_config.rope_parameters

    prepare_mistral4_config(vllm_config)

    assert text_config.llama_4_scaling == {
        "original_max_position_embeddings": 32,
        "beta": 0.1,
    }
    assert text_config.rope_parameters["partial_rotary_factor"] == 1.0
    assert text_config.rope_parameters["attention_factor"] == 1.0
    # Caller's original dict is copied rather than mutated in place.
    assert original_rope_parameters["partial_rotary_factor"] == 0.5
    assert "attention_factor" not in original_rope_parameters


@pytest.mark.parametrize(
    ("config_overrides", "error_match"),
    [
        ({"rope_interleave": False}, "rope_interleave=True"),
        ({"n_group": 2, "topk_group": 1}, "grouped expert routing"),
    ],
)
def test_prepare_mistral4_config_rejects_unsupported_semantics(
    config_overrides: dict[str, object],
    error_match: str,
) -> None:
    vllm_config = create_test_vllm_config(
        _make_mistral4_text_config(**config_overrides),
        model_config_kwargs={"max_model_len": 64},
        device_config=DeviceConfig(device="cpu"),
    )
    with pytest.raises(NotImplementedError, match=error_match):
        prepare_mistral4_config(vllm_config)


def test_prepared_rope_matches_transformers_rotary_dimensions() -> None:
    vllm_config = create_test_vllm_config(
        _make_mistral4_text_config(),
        model_config_kwargs={"max_model_len": 64},
        device_config=DeviceConfig(device="cpu"),
    )
    config = vllm_config.model_config.hf_config
    hf_rope = Mistral4RotaryEmbedding(config)
    positions = torch.arange(64).unsqueeze(0)
    hf_cos, hf_sin = hf_rope(torch.empty(1, 64, config.qk_rope_head_dim), positions)

    prepare_mistral4_config(vllm_config)
    # DeepseekV2Attention selects "deepseek_llama_scaling" when
    # attention_factor == 1.0.
    assert config.rope_parameters["attention_factor"] == 1.0
    config.rope_parameters["rope_type"] = "deepseek_llama_scaling"
    with set_current_vllm_config(vllm_config):
        vllm_rope = get_rope(
            config.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=config.rope_parameters,
            dtype=torch.float32,
        )
    vllm_cos, vllm_sin = vllm_rope.get_cos_sin(64)

    assert vllm_rope.rotary_dim == config.qk_rope_head_dim
    torch.testing.assert_close(vllm_cos.cpu(), hf_cos[0, :, :32])
    torch.testing.assert_close(vllm_sin.cpu(), hf_sin[0, :, :32])


def test_unpack_mistral4_expert_weights_bf16_and_per_tensor_fp8() -> None:
    gate_up = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(2, 6, 4)
    down = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    gate_up_scale = torch.tensor([[[0.25]], [[0.5]]], dtype=torch.bfloat16)
    down_scale = torch.tensor([[[0.75]], [[1.25]]], dtype=torch.bfloat16)
    gate_up_act = torch.tensor([0.1, 0.2], dtype=torch.bfloat16)
    down_act = torch.tensor([0.3, 0.4], dtype=torch.bfloat16)
    other = torch.ones(2)

    unpacked = dict(
        unpack_mistral4_expert_weights(
            [
                ("layers.0.mlp.experts.gate_up_proj", gate_up),
                ("layers.0.mlp.experts.down_proj", down),
                ("layers.0.mlp.experts.gate_up_proj_scale_inv", gate_up_scale),
                ("layers.0.mlp.experts.down_proj_scale_inv", down_scale),
                ("layers.0.mlp.experts.gate_up_proj_activation_scale", gate_up_act),
                ("layers.0.mlp.experts.down_proj_activation_scale", down_act),
                ("layers.0.input_layernorm.weight", other),
            ],
            num_experts=2,
        )
    )

    assert len(unpacked) == 19
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.0.gate_proj.weight"], gate_up[0, :3]
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.1.up_proj.weight"], gate_up[1, 3:]
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.1.down_proj.weight"], down[1]
    )
    assert unpacked["layers.0.mlp.experts.0.gate_proj.weight_scale"].shape == ()
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.0.gate_proj.weight_scale"],
        gate_up_scale[0].reshape(()),
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.1.up_proj.weight_scale"],
        gate_up_scale[1].reshape(()),
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.1.down_proj.weight_scale"],
        down_scale[1].reshape(()),
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.0.gate_proj.input_scale"],
        gate_up_act[0].reshape(()),
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.0.up_proj.input_scale"],
        gate_up_act[0].reshape(()),
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.1.down_proj.input_scale"],
        down_act[1].reshape(()),
    )
    assert unpacked["layers.0.input_layernorm.weight"] is other


def test_unpack_mistral4_expert_weights_block_scales_and_errors() -> None:
    gate_up_block = torch.arange(2 * 4 * 2, dtype=torch.float32).reshape(2, 4, 2)
    down_block = torch.arange(2 * 2 * 2, dtype=torch.float32).reshape(2, 2, 2)
    unpacked = dict(
        unpack_mistral4_expert_weights(
            [
                ("layers.0.mlp.experts.gate_up_proj_scale_inv", gate_up_block),
                ("layers.0.mlp.experts.down_proj_scale_inv", down_block),
            ],
            num_experts=2,
        )
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.0.gate_proj.weight_scale_inv"],
        gate_up_block[0, :2],
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.1.up_proj.weight_scale_inv"],
        gate_up_block[1, 2:],
    )
    torch.testing.assert_close(
        unpacked["layers.0.mlp.experts.1.down_proj.weight_scale_inv"],
        down_block[1],
    )

    with pytest.raises(ValueError, match="Unexpected packed Mistral 4 expert"):
        list(
            unpack_mistral4_expert_weights(
                [("layers.0.mlp.experts.gate_up_proj", torch.zeros(3, 6, 4))],
                num_experts=2,
            )
        )
    with pytest.raises(ValueError, match="must be even"):
        list(
            unpack_mistral4_expert_weights(
                [("layers.0.mlp.experts.gate_up_proj", torch.zeros(2, 5, 4))],
                num_experts=2,
            )
        )


def test_mistral4_processor_uses_checkpoint_hf_tokenizer() -> None:
    tokenizer = object.__new__(MistralTokenizer)
    tokenizer.version = 15
    hf_tokenizer = object()
    model_config = MagicMock()
    ctx = MagicMock(model_config=model_config)
    ctx.get_tokenizer.return_value = tokenizer
    ctx.get_merged_mm_kwargs.return_value = {
        "size": {"longest_edge": 1540},
        "tokenizer": hf_tokenizer,
    }
    expected_processor = MagicMock()

    with patch(
        "vllm.model_executor.models.mistral3.cached_processor_from_config",
        return_value=expected_processor,
    ) as get_processor:
        processor = Mistral3ProcessingInfo(ctx).get_hf_processor()

    assert processor is expected_processor
    get_processor.assert_called_once_with(
        model_config,
        processor_cls=PixtralProcessor,
        size={"longest_edge": 1540},
    )


def test_postprocess_prompt_restores_raw_image_placeholders() -> None:
    processor = _make_mistral4_processor()
    tekken = processor.info.get_tokenizer().tokenizer
    bos_id = 1

    dummy_prompt = [bos_id, *tekken.encode("[IMG]", bos=False, eos=False)]
    assert 10 not in dummy_prompt
    assert processor._postprocess_prompt(dummy_prompt) == [bos_id, 10]

    text = "describe [IMG_BREAK] then [IMG] and [IMG_END] now"
    prompt = [bos_id, *tekken.encode(text, bos=False, eos=False)]
    assert processor._postprocess_prompt(prompt) == [
        bos_id,
        *tekken.encode("describe ", bos=False, eos=False),
        12,
        *tekken.encode(" then ", bos=False, eos=False),
        10,
        *tekken.encode(" and ", bos=False, eos=False),
        13,
        *tekken.encode(" now", bos=False, eos=False),
    ]


def test_postprocess_prompt_leaves_protocol_and_older_tekken_untouched() -> None:
    processor = _make_mistral4_processor()
    tekken = processor.info.get_tokenizer().tokenizer

    plain = [1, *tekken.encode("no placeholder here [IM] [IMGX]", bos=False, eos=False)]
    assert processor._postprocess_prompt(plain) == plain

    from_chat_template = [
        1,
        3,
        *tekken.encode("what is in [IMG] this picture?", bos=False, eos=False),
        10,
        4,
    ]
    assert processor._postprocess_prompt(from_chat_template) is from_chat_template

    older = _make_mistral4_processor(version=14)
    old_tekken = older.info.get_tokenizer().tokenizer
    old_prompt = [1, *old_tekken.encode("[IMG]", False, False)]
    assert older._postprocess_prompt(old_prompt) is old_prompt


def _build_mistral3_synthetic_weights(
    model: Mistral3ForConditionalGeneration,
    *,
    num_experts: int,
    hidden_size: int,
    moe_intermediate_size: int,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> tuple[list[tuple[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Synthesize HF-format packed checkpoint tensors for `model`."""
    weights: list[tuple[str, torch.Tensor]] = []
    expected: dict[str, torch.Tensor] = {}
    kv_a_dim = kv_lora_rank + qk_rope_head_dim

    for name, param in model.named_parameters():
        if name.endswith("routed_experts.w13_weight"):
            prefix = name[: -len("routed_experts.w13_weight")]
            if param.dtype.is_floating_point and param.element_size() >= 2:
                tensor = torch.randn(
                    num_experts,
                    2 * moe_intermediate_size,
                    hidden_size,
                    dtype=param.dtype,
                )
            else:
                tensor = torch.zeros(
                    num_experts,
                    2 * moe_intermediate_size,
                    hidden_size,
                    dtype=param.dtype,
                )
            expected["w13_weight"] = tensor
            weights.append((f"{prefix}gate_up_proj", tensor))
        elif name.endswith("routed_experts.w2_weight"):
            prefix = name[: -len("routed_experts.w2_weight")]
            if param.dtype.is_floating_point and param.element_size() >= 2:
                tensor = torch.randn(
                    num_experts,
                    hidden_size,
                    moe_intermediate_size,
                    dtype=param.dtype,
                )
            else:
                tensor = torch.zeros(
                    num_experts,
                    hidden_size,
                    moe_intermediate_size,
                    dtype=param.dtype,
                )
            expected["w2_weight"] = tensor
            weights.append((f"{prefix}down_proj", tensor))
        elif name.endswith("routed_experts.w13_weight_scale"):
            prefix = name[: -len("routed_experts.w13_weight_scale")]
            tensor = torch.arange(1, num_experts + 1, dtype=torch.bfloat16).reshape(
                num_experts, 1, 1
            )
            tensor = tensor * 0.25
            expected["w13_weight_scale"] = tensor
            weights.append((f"{prefix}gate_up_proj_scale_inv", tensor))
        elif name.endswith("routed_experts.w2_weight_scale"):
            prefix = name[: -len("routed_experts.w2_weight_scale")]
            tensor = torch.arange(1, num_experts + 1, dtype=torch.bfloat16).reshape(
                num_experts, 1, 1
            )
            tensor = tensor * 0.125
            expected["w2_weight_scale"] = tensor
            weights.append((f"{prefix}down_proj_scale_inv", tensor))
        elif name.endswith("routed_experts.w13_input_scale"):
            prefix = name[: -len("routed_experts.w13_input_scale")]
            tensor = torch.arange(1, num_experts + 1, dtype=torch.bfloat16) * 0.1
            expected["w13_input_scale"] = tensor
            weights.append((f"{prefix}gate_up_proj_activation_scale", tensor))
        elif name.endswith("routed_experts.w2_input_scale"):
            prefix = name[: -len("routed_experts.w2_input_scale")]
            tensor = torch.arange(1, num_experts + 1, dtype=torch.bfloat16) * 0.2
            expected["w2_input_scale"] = tensor
            weights.append((f"{prefix}down_proj_activation_scale", tensor))
        elif "fused_qkv_a_proj." in name:
            prefix, suffix = name.split("fused_qkv_a_proj.")
            ckpt_suffix = {
                "weight_scale": "weight_scale_inv",
                "input_scale": "activation_scale",
            }.get(suffix, suffix)
            if suffix == "weight":
                weights.append(
                    (
                        f"{prefix}q_a_proj.{ckpt_suffix}",
                        torch.zeros(q_lora_rank, hidden_size, dtype=param.dtype),
                    )
                )
                weights.append(
                    (
                        f"{prefix}kv_a_proj_with_mqa.{ckpt_suffix}",
                        torch.zeros(kv_a_dim, hidden_size, dtype=param.dtype),
                    )
                )
            else:
                weights.append(
                    (
                        f"{prefix}q_a_proj.{ckpt_suffix}",
                        torch.tensor(0.25, dtype=torch.bfloat16),
                    )
                )
                weights.append(
                    (
                        f"{prefix}kv_a_proj_with_mqa.{ckpt_suffix}",
                        torch.tensor(0.5, dtype=torch.bfloat16),
                    )
                )
        elif "shared_experts.gate_up_proj." in name:
            prefix, suffix = name.split("shared_experts.gate_up_proj.")
            ckpt_suffix = {
                "weight_scale": "weight_scale_inv",
                "input_scale": "activation_scale",
            }.get(suffix, suffix)
            if suffix == "weight":
                weights.append(
                    (
                        f"{prefix}shared_experts.gate_proj.{ckpt_suffix}",
                        torch.zeros(
                            moe_intermediate_size, hidden_size, dtype=param.dtype
                        ),
                    )
                )
                weights.append(
                    (
                        f"{prefix}shared_experts.up_proj.{ckpt_suffix}",
                        torch.zeros(
                            moe_intermediate_size, hidden_size, dtype=param.dtype
                        ),
                    )
                )
            else:
                weights.append(
                    (
                        f"{prefix}shared_experts.gate_proj.{ckpt_suffix}",
                        torch.tensor(0.25, dtype=torch.bfloat16),
                    )
                )
                weights.append(
                    (
                        f"{prefix}shared_experts.up_proj.{ckpt_suffix}",
                        torch.tensor(0.5, dtype=torch.bfloat16),
                    )
                )
        elif "attention.qkv_proj.weight" in name:
            prefix = name.replace("attention.qkv_proj.weight", "")
            dim = param.shape[0] // 3
            for proj in ("q_proj", "k_proj", "v_proj"):
                weights.append(
                    (
                        f"{prefix}attention.{proj}.weight",
                        torch.zeros(dim, param.shape[1], dtype=param.dtype),
                    )
                )
        elif "feed_forward.gate_up_proj.weight" in name:
            prefix = name.replace("feed_forward.gate_up_proj.weight", "")
            dim = param.shape[0] // 2
            for proj in ("gate_proj", "up_proj"):
                weights.append(
                    (
                        f"{prefix}feed_forward.{proj}.weight",
                        torch.zeros(dim, param.shape[1], dtype=param.dtype),
                    )
                )
        elif name.endswith(".weight_scale"):
            weights.append(
                (
                    name[: -len(".weight_scale")] + ".weight_scale_inv",
                    torch.tensor(0.5, dtype=torch.bfloat16),
                )
            )
        elif name.endswith(".input_scale"):
            weights.append(
                (
                    name[: -len(".input_scale")] + ".activation_scale",
                    torch.tensor(0.5, dtype=torch.bfloat16),
                )
            )
        else:
            weights.append((name, torch.zeros_like(param, device="cpu")))

    return weights, expected


@pytest.mark.parametrize("use_fp8", [False, True])
def test_mistral3_loads_packed_mistral4_weights(use_fp8: bool) -> None:
    """Verify Mistral3 builds Mistral4ForCausalLM and loads packed BF16/FP8 weights."""
    device = torch.device("cpu" if current_platform.is_cpu() else "cuda")
    quant_config = (
        Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="static",
            ignored_layers=[
                "vision_tower.transformer.layers.0.attention.qkv_proj",
                "vision_tower.transformer.layers.0.attention.o_proj",
                "vision_tower.transformer.layers.0.feed_forward.gate_up_proj",
                "vision_tower.transformer.layers.0.feed_forward.down_proj",
                "multi_modal_projector.patch_merger.merging_layer",
                "multi_modal_projector.linear_1",
                "multi_modal_projector.linear_2",
                "language_model.lm_head",
            ],
            weight_block_size=None,
        )
        if use_fp8
        else None
    )
    vllm_config = create_test_vllm_config(
        _make_mistral3_with_mistral4_config(),
        model_config_kwargs={"max_model_len": 64, "dtype": "bfloat16"},
        cache_config=CacheConfig(enable_prefix_caching=False),
        device_config=DeviceConfig(device=device.type),
        quant_config=quant_config,
    )

    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(vllm_config),
        device,
    ):
        model = Mistral3ForConditionalGeneration(vllm_config=vllm_config)
        assert isinstance(model.language_model, Mistral4ForCausalLM)

        weights, expected = _build_mistral3_synthetic_weights(
            model,
            num_experts=4,
            hidden_size=128,
            moe_intermediate_size=64,
            q_lora_rank=64,
            kv_lora_rank=256,
            qk_rope_head_dim=64,
        )
        loaded = model.load_weights(weights)

    expected_names = set(dict(model.named_parameters()).keys())
    assert loaded == expected_names

    routed = model.language_model.model.layers[0].mlp.experts.routed_experts
    if use_fp8:
        torch.testing.assert_close(
            routed.w13_weight_scale.data.cpu()[:, 0],
            expected["w13_weight_scale"].reshape(-1).float(),
        )
        torch.testing.assert_close(
            routed.w13_weight_scale.data.cpu()[:, 1],
            expected["w13_weight_scale"].reshape(-1).float(),
        )
        torch.testing.assert_close(
            routed.w2_weight_scale.data.cpu(),
            expected["w2_weight_scale"].reshape(-1).float(),
        )
        torch.testing.assert_close(
            routed.w13_input_scale.data.cpu(),
            expected["w13_input_scale"].float(),
        )
        torch.testing.assert_close(
            routed.w2_input_scale.data.cpu(),
            expected["w2_input_scale"].float(),
        )
    else:
        torch.testing.assert_close(routed.w13_weight.data.cpu(), expected["w13_weight"])
        torch.testing.assert_close(routed.w2_weight.data.cpu(), expected["w2_weight"])
