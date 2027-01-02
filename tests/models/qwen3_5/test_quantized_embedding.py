# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A Qwen3.5 checkpoint whose `embed_tokens` is compressed-tensors INT8 (WNA16,
group 128) must load, with the MTP drafter, and match the same checkpoint with
the embedding stored dequantized."""

import json
import shutil
from pathlib import Path

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors.torch import load_file, save_file

from tests.models.utils import check_logprobs_close
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api

MODEL = "Qwen/Qwen3.5-0.8B"
NUM_LAYERS = 4
GROUP_SIZE = 128
LAYERS = "model.language_model.layers."
EMBED = "model.language_model.embed_tokens.weight"


def _write_checkpoint(src, dst, weights, quantization_config=None):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.safetensors*"))
    save_file(weights, dst / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((src / "config.json").read_text())
    text_config = config["text_config"]
    # Untie so the quantized embedding is only used for lookups.
    text_config.update(
        num_hidden_layers=NUM_LAYERS,
        layer_types=text_config["layer_types"][:NUM_LAYERS],
        tie_word_embeddings=False,
    )
    config["tie_word_embeddings"] = False
    if quantization_config is not None:
        config["quantization_config"] = quantization_config
    (dst / "config.json").write_text(json.dumps(config))


def _write_checkpoints(dst):
    src = Path(hf_api().snapshot_download(repo_id=MODEL))
    weights = {
        name: tensor
        for file in src.glob("*.safetensors")
        for name, tensor in load_file(file).items()
        if not (
            name.startswith(LAYERS)
            and int(name.removeprefix(LAYERS).split(".")[0]) >= NUM_LAYERS
        )
    }
    embed = weights.pop(EMBED)
    weights["lm_head.weight"] = embed

    vocab, hidden = embed.shape
    grouped = embed.float().view(vocab, hidden // GROUP_SIZE, GROUP_SIZE)
    scale = (grouped.abs().amax(-1) / 127).clamp(min=1e-8).to(embed.dtype)
    q = (grouped / scale.float().unsqueeze(-1)).round().clamp(-128, 127)
    dequantized = (q * scale.float().unsqueeze(-1)).view(vocab, hidden)

    _write_checkpoint(src, dst / "ref", weights | {EMBED: dequantized.to(embed.dtype)})
    prefix = EMBED.removesuffix("weight")
    _write_checkpoint(
        src,
        dst / "quant",
        weights
        | {
            prefix + "weight_packed": pack_to_int32(
                q.view(vocab, hidden).to(torch.int8), num_bits=8
            ),
            prefix + "weight_scale": scale,
            prefix + "weight_shape": torch.tensor([vocab, hidden]),
        },
        quantization_config={
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["re:.*embed_tokens$"],
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": GROUP_SIZE,
                        "dynamic": False,
                    },
                }
            },
            "ignore": [],
        },
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
def test_int8_quantized_embedding_matches_dequantized(vllm_runner, tmp_path):
    _write_checkpoints(tmp_path)
    prompts = ["The capital of France is", "def fibonacci(n):"]
    outputs = {}
    for name in ("ref", "quant"):
        with vllm_runner(
            str(tmp_path / name),
            max_model_len=256,
            enforce_eager=True,
            language_model_only=True,
            speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        ) as llm:
            outputs[name] = llm.generate_greedy_logprobs(prompts, 16, 5)

    check_logprobs_close(
        outputs_0_lst=outputs["ref"],
        outputs_1_lst=outputs["quant"],
        name_0="dequantized",
        name_1="int8_embedding",
    )
