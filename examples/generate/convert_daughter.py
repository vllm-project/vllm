# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare vgel/eim1-daughter for vLLM.

    python examples/generate/convert_daughter.py ./daughter
    vllm serve ./daughter --dtype float32 --enforce-eager

Use /v1/completions with a prompt like "~今夜的月". The combined prompt and
completion must fit in 128 characters. Unknown characters map to ＊.
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, decoders, models
from transformers import TokenizersBackend

from vllm.transformers_utils.configs.daughter import DaughterConfig


def convert(source: Path, output: Path):
    meta = json.loads((source / "daughter-meta.json").read_text())
    page, c = meta["page"], meta["c"]
    config = DaughterConfig(
        architectures=["DaughterForCausalLM"],
        vocab_size=c["vocab"],
        hidden_size=c["width"],
        head_dim=c["width"],
        num_hidden_layers=c["layers"],
        num_attention_heads=c["heads"],
        max_position_embeddings=c["period"],
        dtype=torch.float32,
    )
    vocab = {ch: i for i, ch in enumerate(page)}
    if len(vocab) != len(page) or len(page) != config.vocab_size:
        raise ValueError("Expected one unique character per vocabulary entry")
    tokenizer = Tokenizer(models.BPE(vocab, [], unk_token=page[1]))
    tokenizer.decoder = decoders.Fuse()
    fast = TokenizersBackend(
        tokenizer_object=tokenizer, unk_token=page[1], model_max_length=c["period"]
    )

    w = load_file(source / "daughter-step400.safetensors")
    weights = {"bias": w["bias"]}
    for name in ("input", "output"):
        table = w[f"{name}.word"] + w[f"{name}.meaning"] @ w["descriptors"]
        weights[f"{name}.weight"] = table.T.contiguous()

    heads = range(c["heads"])
    weights["position"] = torch.stack(
        [w[f"position.{i}"] for i in range(c["heads"] + 1)], dim=1
    )
    for i in range(c["layers"]):
        layer = f"layers.{i}"
        weights[f"{layer}.qkv.weight"] = torch.cat(
            [w[f"{layer}.heads.{h}.{p}"] for p in "qkv" for h in heads]
        )
        weights[f"{layer}.out.weight"] = torch.cat(
            [w[f"{layer}.heads.{h}.o"] for h in heads], dim=1
        )
        for name in ("first", "second"):
            weights[f"{layer}.{name}.weight"] = w[f"{layer}.{name}"]
    weights["pointer.weight"] = torch.cat([w["pointer.q"], w["pointer.k"]])

    output.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output)
    fast.save_pretrained(output)
    save_file(weights, output / "model.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    source = args.source or Path(
        snapshot_download(
            "vgel/eim1-daughter",
            allow_patterns=["daughter-meta.json", "daughter-step400.safetensors"],
        )
    )
    convert(source, args.output)
