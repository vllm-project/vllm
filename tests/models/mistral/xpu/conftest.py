# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generated tiny Mistral Large 4 checkpoints for the XPU model tests.

`_params` and `_checkpoint_tensors` are copied unchanged from
tests/models/mistral/test_ml4_compressed_tensors.py of
vllm-project/vllm#71088, whose module is gated to CUDA SM90+. Move them into a
helper shared by both tests once that PR merges.

The checkpoint is a scaled-down Mistral-format Mistral Large 4 with random
weights, laid out like RedHatAI/Mistral-Large-4-1T-A52B-MXFP4xFP8: block-FP8
`wo` in the target and the DSpark draft, block-FP8 draft `joint_proj` and
`target_projection`, BF16 elsewhere, and `"kv_cache_scheme": null`. Layer 0
is a dense RoPE layer, layer 1 a MoE NoPE layer; both carry the sparse
attention indexer.
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

_DIM = 512
_HEADS = 16
_NOPE, _ROPE, _KV_LORA, _V_DIM = 64, 64, 512, 128
_INDEX_HEADS, _INDEX_DIM = 32, 128
_DENSE_HIDDEN, _EXPERT_HIDDEN, _EXPERTS = 1024, 256, 8
_VOCAB = 32768
_MARKOV_RANK = 128
_FP8_BLOCK = 128


def _params() -> dict:
    return {
        "dim": _DIM,
        "n_layers": 2,
        "head_dim": _NOPE + _ROPE,
        "hidden_dim": _DENSE_HIDDEN,
        "n_heads": _HEADS,
        "n_kv_heads": _HEADS,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": _VOCAB,
        "tied_embeddings": False,
        "max_position_embeddings": 4096,
        "ragged_attention": None,
        "nope": "rope,nope",
        "softmax_tanh_gating": 30.0,
        "llama_4_scaling": None,
        "q_lora_rank": None,
        "qk_rope_head_dim": _ROPE,
        "qk_nope_head_dim": _NOPE,
        "kv_lora_rank": _KV_LORA,
        "v_head_dim": _V_DIM,
        "ssmax_scaling": True,
        "lerope": True,
        "dsa": {
            "topk": 2048,
            "n_heads": _INDEX_HEADS,
            "head_dim": _INDEX_DIM,
            "rope_head_dim": _ROPE,
            "match_nope": True,
            "ssmax_scaling": True,
            "norm_eps": 1e-6,
            "sharing": "full,full",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "yarn": {
            "original_max_position_embeddings": 512,
            "factor": 8,
            "apply_scale": False,
            "beta": 32,
            "alpha": 1,
        },
        "kv_sharing": {"source_layers_str": "0,1"},
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 1,
            "num_experts": _EXPERTS,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 1.0,
            "expert_hidden_dim": _EXPERT_HIDDEN,
            "num_shared_experts": 1,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "ragged_attention": "2048",
            "target_activation_layers": "0,1",
            "norm_strategy": "eagle",
            "dspark": {
                "markov_rank": _MARKOV_RANK,
                "head_type": "rnn",
                "draft_input": "position_specific",
            },
        },
        "quantization": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "quantization_status": "compressed",
            "config_groups": {
                "fp8_block": {
                    "format": "float-quantized",
                    "targets": [
                        r"re:model\.layers\.\d+\.self_attn\.o_proj$",
                        r"re:model\.joint_proj$",
                        r"re:model\.target_projection$",
                    ],
                    "weights": {
                        "block_structure": [_FP8_BLOCK, _FP8_BLOCK],
                        "dynamic": False,
                        "num_bits": 8,
                        "strategy": "block",
                        "symmetric": True,
                        "type": "float",
                    },
                    "input_activations": {
                        "dynamic": True,
                        "group_size": _FP8_BLOCK,
                        "num_bits": 8,
                        "strategy": "group",
                        "symmetric": True,
                        "type": "float",
                    },
                }
            },
            "ignore": [],
            "kv_cache_scheme": None,
        },
    }


def _checkpoint_tensors() -> dict[str, torch.Tensor]:
    """Checkpoint tensors in the Mistral layout, as in the RedHat checkpoint."""
    gen = torch.Generator().manual_seed(0)
    tensors: dict[str, torch.Tensor] = {}

    def dense(name: str, out_features: int, in_features: int) -> None:
        tensors[f"{name}.weight"] = (
            torch.randn(out_features, in_features, generator=gen) * 0.02
        ).bfloat16()

    def fp8(name: str, out_features: int, in_features: int) -> None:
        tensors[f"{name}.weight"] = torch.randn(
            out_features, in_features, generator=gen
        ).to(torch.float8_e4m3fn)
        tensors[f"{name}.weight_scale"] = torch.full(
            (-(-out_features // _FP8_BLOCK), -(-in_features // _FP8_BLOCK)),
            0.02,
            dtype=torch.bfloat16,
        )

    def norm(name: str, size: int, bias: bool = False) -> None:
        tensors[f"{name}.weight"] = torch.ones(size, dtype=torch.bfloat16)
        if bias:
            tensors[f"{name}.bias"] = torch.zeros(size, dtype=torch.bfloat16)

    def ssmax(name: str, heads: int) -> None:
        tensors[f"{name}.s"] = torch.ones(heads, dtype=torch.bfloat16)
        tensors[f"{name}.b"] = torch.zeros(heads, dtype=torch.bfloat16)

    def attention(prefix: str, rope: bool, indexer: bool) -> None:
        # A NoPE layer has no RoPE key and a full-width NoPE head.
        dense(f"{prefix}.wq", _HEADS * (_NOPE + _ROPE), _DIM)
        dense(f"{prefix}.wkv_a_with_mqa", _KV_LORA + (_ROPE if rope else 0), _DIM)
        norm(f"{prefix}.kv_a_norm", _KV_LORA)
        nope = _NOPE if rope else _NOPE + _ROPE
        dense(f"{prefix}.wkv_b", _HEADS * (nope + _V_DIM), _KV_LORA)
        fp8(f"{prefix}.wo", _DIM, _HEADS * _V_DIM)
        if indexer:
            ssmax(f"{prefix}.ssmax_scaling", _HEADS)
            dense(f"{prefix}.indexer.wq_b", _INDEX_HEADS * _INDEX_DIM, _DIM)
            dense(f"{prefix}.indexer.wk", _INDEX_DIM, _DIM)
            dense(f"{prefix}.indexer.weights_proj", _INDEX_HEADS, _DIM)
            norm(f"{prefix}.indexer.k_norm", _INDEX_DIM, bias=True)
            norm(f"{prefix}.indexer.q_input_norm", _DIM, bias=True)
            ssmax(f"{prefix}.indexer.ssmax_scaling", _INDEX_HEADS)

    def mlp(prefix: str, hidden: int) -> None:
        dense(f"{prefix}.w1", hidden, _DIM)
        dense(f"{prefix}.w2", _DIM, hidden)
        dense(f"{prefix}.w3", hidden, _DIM)

    dense("tok_embeddings", _VOCAB, _DIM)
    dense("output", _VOCAB, _DIM)
    norm("norm", _DIM)
    tensors["lerope.alpha"] = torch.ones(_ROPE // 2, dtype=torch.bfloat16)
    for layer in range(2):
        prefix = f"layers.{layer}"
        norm(f"{prefix}.attention_norm", _DIM)
        norm(f"{prefix}.ffn_norm", _DIM)
        attention(f"{prefix}.attention", rope=layer == 0, indexer=True)
        if layer == 0:
            mlp(f"{prefix}.feed_forward", _DENSE_HIDDEN)
        else:
            dense(f"{prefix}.gate", _EXPERTS, _DIM)
            mlp(f"{prefix}.shared_experts", _EXPERT_HIDDEN)
            for expert in range(_EXPERTS):
                mlp(f"{prefix}.experts.{expert}", _EXPERT_HIDDEN)

    draft = "mtp_dspark.backbone"
    norm(f"{draft}.layers.0.attention_norm", _DIM)
    norm(f"{draft}.layers.0.ffn_norm", _DIM)
    attention(f"{draft}.layers.0.attention", rope=True, indexer=False)
    mlp(f"{draft}.layers.0.feed_forward", _DENSE_HIDDEN)
    norm(f"{draft}.final_norm", _DIM)
    norm(f"{draft}.target_norm", _DIM)
    tensors[f"{draft}.mask_embedding"] = (
        torch.randn(2, _DIM, generator=gen) * 0.02
    ).bfloat16()
    fp8(f"{draft}.target_projection", _DIM, 2 * _DIM)
    head = "mtp_dspark.autoregressive_head"
    dense(f"{head}.embedding", _VOCAB, _MARKOV_RANK)
    dense(f"{head}.output", _VOCAB, _MARKOV_RANK)
    fp8(f"{head}.joint_proj", 3 * _MARKOV_RANK, _DIM + 2 * _MARKOV_RANK)
    tensors[f"{head}.joint_proj.bias"] = torch.zeros(
        3 * _MARKOV_RANK, dtype=torch.bfloat16
    )
    return tensors


# XPU-local additions (not in vllm-project/vllm#71088).

# A small Pixtral encoder section: the real checkpoints are multimodal, so they
# resolve to PixtralForConditionalGeneration and pass the image guard. No vision
# weights are written; a test that builds the vision tower fails at config time
# or does not build it (`language_model_only`).
_VISION_ENCODER = {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 256,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 128,
    "num_channels": 3,
    "image_size": 224,
    "max_image_size": 224,
    "patch_size": 14,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": True,
    "adapter_bias": False,
}


def _bf16_greedy_zero_tensors() -> dict[str, torch.Tensor]:
    """The checkpoint without quantization and with all-zero logits.

    The block-FP8 weights are dequantized to BF16 (a BF16 DSpark draft, which
    Mistral Large 4 builds on main). The target's final norm, the draft's final
    norm and the Markov head output are zero, so the target and the draft both
    produce all-zero logits and greedy decoding picks token 0 in both: every
    drafted token must be accepted, whatever the random weights compute.
    """
    tensors = _checkpoint_tensors()
    for name in [name for name in tensors if name.endswith(".weight_scale")]:
        scale = tensors.pop(name)
        weight_name = name.removesuffix("_scale")
        weight = tensors[weight_name].float()
        scale = scale.float().repeat_interleave(_FP8_BLOCK, 0)
        scale = scale.repeat_interleave(_FP8_BLOCK, 1)
        tensors[weight_name] = (
            weight * scale[: weight.shape[0], : weight.shape[1]]
        ).bfloat16()
    for name in (
        "norm.weight",
        "mtp_dspark.backbone.final_norm.weight",
        "mtp_dspark.autoregressive_head.output.weight",
    ):
        tensors[name] = torch.zeros_like(tensors[name])
    return tensors


def _write_checkpoint(path: Path, params: dict, tensors: dict) -> Path:
    (path / "params.json").write_text(json.dumps(params))
    save_file(tensors, path / "consolidated.safetensors")
    return path


@pytest.fixture(scope="module")
def ml4_multimodal_compressed_tensors_checkpoint(tmp_path_factory) -> Path:
    """The #71088 compressed-tensors checkpoint as a multimodal checkpoint."""
    params = {**_params(), "vision_encoder": _VISION_ENCODER}
    return _write_checkpoint(
        tmp_path_factory.mktemp("ml4_mm_compressed_tensors"),
        params,
        _checkpoint_tensors(),
    )


@pytest.fixture(scope="module")
def ml4_bf16_greedy_zero_checkpoint(tmp_path_factory) -> Path:
    """Text-only BF16 checkpoint with a BF16 DSpark draft and zero logits."""
    params = _params()
    del params["quantization"]
    return _write_checkpoint(
        tmp_path_factory.mktemp("ml4_bf16_greedy_zero"),
        params,
        _bf16_greedy_zero_tensors(),
    )
