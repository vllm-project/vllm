# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiny Cosmos4 vision-language and DSpec checkpoint directories for tests.

No Cosmos4 checkpoint is public yet, so the tests build a local one: a small
``cosmos4`` config with the vision tower and the audio branch, and the
tokenizer and processor settings of Qwen3-VL (which Cosmos4 uses) with the three
audio tokens and an audio branch in the chat template added. The VLM holds no
weights: the tests need the configuration and the processor only, or initialize
the model themselves. DSpec tests use a separate local text model and
seeded draft weights.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from vllm.transformers_utils.repo_utils import hf_api

QWEN3_VL = "Qwen/Qwen3-VL-2B-Instruct"
AUDIO_TOKENS = ["<audio_start>", "<audio_pad>", "<audio_end>"]
HIDDEN_SIZE = 128
AUDIO_D_MODEL = 80
AUDIO_PROJECTION = 96

_VIDEO_BRANCH = "{%- elif content.type == 'video' or 'video' in content %}"
_TEXT_BRANCH = "{%- elif 'text' in content %}"
_AUDIO_BRANCH = (
    "{%- elif content.type == 'audio' or 'audio' in content "
    "or 'audio_url' in content %}{{- '" + "".join(AUDIO_TOKENS) + "' }}"
)


def write_dspec_configs(tmp_path: Path) -> tuple[Path, Path]:
    """Create a small dense Cosmos4 target and an anchor-sampling DSpec export."""
    common = dict(
        vocab_size=256,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    target = tmp_path / "target"
    target.mkdir()
    target_config = dict(
        common,
        architectures=["Cosmos4ForCausalLM"],
        model_type="cosmos4_text",
        mlp_only_layers=[0, 1],
        full_attention_interval=1,
        use_attention_sinks=False,
    )
    (target / "config.json").write_text(json.dumps(target_config))
    draft = tmp_path / "draft"
    draft.mkdir()
    draft_config = dict(
        common,
        architectures=["Qwen3DSparkConvModel"],
        model_type="qwen3",
        num_target_layers=target_config["num_hidden_layers"],
        draft_vocab_size=target_config["vocab_size"],
        block_size=8,
        sample_from_anchor=True,
        markov_rank=16,
        markov_skip_first_slot=True,
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        dflash_config=dict(
            block_size=8,
            markov_rank=16,
            target_layer_ids=[0, 1],
            conv_kernel_size=2,
            conv_group_size=16,
            mask_token_id=255,
            markov_hidden_mlp=32,
        ),
    )
    (draft / "config.json").write_text(json.dumps(draft_config))
    return target, draft


def make_cosmos4_vlm_checkpoint(path: Path, *, audio: bool = True) -> Path:
    """Write the config, tokenizer and processor files of a tiny Cosmos4 VLM."""
    source = Path(
        hf_api().snapshot_download(
            repo_id=QWEN3_VL,
            allow_patterns=[
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "tokenizer*",
                "vocab.json",
                "merges.txt",
                "chat_template*",
            ],
        )
    )
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        (path / name).write_text((source / name).read_text())

    tokenizer = AutoTokenizer.from_pretrained(source)
    tokenizer.add_tokens(AUDIO_TOKENS, special_tokens=True)
    template = tokenizer.chat_template
    if template is None:
        template = json.loads((source / "chat_template.json").read_text())[
            "chat_template"
        ]
    # An audio part is written right after the video branch of each content loop.
    parts = template.split(_VIDEO_BRANCH)
    for index in range(1, len(parts)):
        parts[index] = parts[index].replace(
            _TEXT_BRANCH, _AUDIO_BRANCH + _TEXT_BRANCH, 1
        )
    tokenizer.chat_template = _VIDEO_BRANCH.join(parts)
    tokenizer.save_pretrained(path)

    config = {
        "architectures": ["Cosmos4ForConditionalGeneration"],
        "model_type": "cosmos4",
        "text_config": {
            "model_type": "cosmos4_text",
            "architectures": ["Cosmos4ForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "moe_intermediate_size": 64,
            "moe_latent_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_experts": 8,
            "num_experts_per_tok": 2,
        },
        "vision_config": {
            "model_type": "cosmos4_vision",
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 128,
            "out_hidden_size": HIDDEN_SIZE,
            "deepstack_visual_indexes": [],
        },
        "image_token_id": tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        "video_token_id": tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        "vision_start_token_id": tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        "vision_end_token_id": tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    }
    if audio:
        config["cosmos_audio"] = {
            "config": {
                "encoder_config": {
                    "num_mel_bins": 128,
                    "encoder_layers": 1,
                    "encoder_attention_heads": 4,
                    "encoder_ffn_dim": 160,
                    "d_model": AUDIO_D_MODEL,
                    "activation_function": "gelu",
                    "max_source_positions": 1500,
                    "n_window": 50,
                    "n_window_infer": 800,
                    "conv_chunksize": 500,
                    "output_dim": 64,
                    "downsample_hidden_size": 32,
                },
                "projection_hidden_size": AUDIO_PROJECTION,
                "out_hidden_size": HIDDEN_SIZE,
                "encoder_output_mode": "pre_projection",
            },
            "token_ids": tokenizer.convert_tokens_to_ids(AUDIO_TOKENS),
            "sampling_rate": 16000,
        }
    (path / "config.json").write_text(json.dumps(config, indent=1))
    return path


def write_dspec_weights(draft_dir: Path) -> dict[str, torch.Tensor]:
    """Write a seeded BF16 export with separate QKV and gate/up projections."""
    config = json.loads((draft_dir / "config.json").read_text())
    conv = config["dflash_config"]
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    head_dim = config["head_dim"]
    q = config["num_attention_heads"] * head_dim
    kv = config["num_key_value_heads"] * head_dim
    rank = config["markov_rank"]
    taps = conv["conv_kernel_size"]
    groups = hidden // conv["conv_group_size"]
    rng = torch.Generator().manual_seed(42)

    def weight(*shape: int) -> torch.Tensor:
        return (0.02 * torch.randn(*shape, generator=rng)).bfloat16()

    weights = {
        "fc.weight": weight(hidden, hidden * len(conv["target_layer_ids"])),
        "hidden_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "markov_head.markov_w1.weight": weight(config["vocab_size"], rank),
        "markov_head.markov_w2.weight": weight(config["vocab_size"], rank),
        "confidence_head.proj.weight": weight(1, hidden + rank).float(),
        "confidence_head.proj.bias": torch.zeros(1),
    }
    if width := conv.get("markov_hidden_mlp"):
        weights["markov_hidden_mlp.state.weight"] = weight(width, hidden)
        weights["markov_hidden_mlp.token.weight"] = weight(width, rank)
        weights["markov_hidden_mlp.out.weight"] = weight(rank, width)
    for i in range(config["num_hidden_layers"]):
        prefix = f"layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + name + ".weight"] = torch.ones(
                hidden, dtype=torch.bfloat16
            )
        for name in ("attention_conv", "mlp_conv"):
            base = weight(2, taps, hidden)
            base[:, 0] += 1
            weights[prefix + name + ".base_kernel"] = base
            weights[prefix + name + ".kernel_projection.weight"] = weight(
                2 * taps * groups, hidden
            )
        for name in ("q_norm", "k_norm"):
            weights[prefix + f"self_attn.{name}.weight"] = torch.ones(
                head_dim, dtype=torch.bfloat16
            )
        for name, size in (("q", q), ("k", kv), ("v", kv)):
            weights[prefix + f"self_attn.{name}_proj.weight"] = weight(size, hidden)
        weights[prefix + "self_attn.o_proj.weight"] = weight(hidden, q)
        for name in ("gate", "up"):
            weights[prefix + f"mlp.{name}_proj.weight"] = weight(intermediate, hidden)
        weights[prefix + "mlp.down_proj.weight"] = weight(hidden, intermediate)
    save_file(weights, draft_dir / "model.safetensors", metadata={"format": "pt"})
    return weights
