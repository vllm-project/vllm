# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A tiny Cosmos4 vision-language checkpoint directory for tests.

No Cosmos4 checkpoint is public yet, so the tests build a local one: a small
``cosmos4`` config with the vision tower and the audio branch, and the
tokenizer and processor settings of Qwen3-VL (which Cosmos4 uses) with the three
audio tokens and an audio branch in the chat template added. It holds no
weights: the tests need the configuration and the processor only, or initialize
the model themselves.
"""

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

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


def make_cosmos4_vlm_checkpoint(path: Path, *, audio: bool = True) -> Path:
    """Write the config, tokenizer and processor files of a tiny Cosmos4 VLM."""
    source = Path(
        snapshot_download(
            QWEN3_VL,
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
