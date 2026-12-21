# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local output heads for immutable, single-GPU Llama backbones."""

from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open

from vllm.config import ModelConfig
from vllm.preload.protocol import WeightCacheKey
from vllm.utils.hashing import safe_hash

HEAD = "lm_head.weight"


def private_head_key(key: WeightCacheKey, model: ModelConfig) -> WeightCacheKey:
    if (
        key.is_draft
        or key.model_arch != "LlamaForCausalLM"
        or key.quantization is not None
        or key.tp_size != 1
        or key.pp_size != 1
        or model.hf_config.tie_word_embeddings
    ):
        raise ValueError(
            "Private lm_head requires an untied, unquantized Llama target with TP=PP=1"
        )
    # Safetensors headers alone can match different weights. Require both
    # processes to see the same immutable local files, including their versions.
    root = Path(model.model).resolve()
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise ValueError("Private lm_head requires a local safetensors checkpoint")
    identity = safe_hash(str(root).encode(), usedforsecurity=False)
    identity.update(model.hf_config.to_json_string(use_diff=False).encode())
    for path in [*shards, *sorted(root.glob("*.json"))]:
        info = path.stat()
        identity.update(
            repr(
                (
                    path.name,
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
            ).encode()
        )
    return replace(key, private_lm_head_source=identity.hexdigest())


def exclude_lm_head(tensors: dict[str, torch.Tensor], aliases: dict[str, str]) -> None:
    """Exclude the head before packing VMM allocations or assigning handles."""
    if HEAD not in tensors or HEAD in aliases or HEAD in aliases.values():
        raise ValueError("Private lm_head must be a separate parameter")
    head = tensors[HEAD]
    for name, tensor in tensors.items():
        if (
            name != HEAD
            and head.device == tensor.device
            and head.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        ):
            raise ValueError(f"Private lm_head shares storage with {name}")
    del tensors[HEAD]


def load_lm_head(path: str, model: ModelConfig, device: torch.device) -> torch.Tensor:
    from vllm.model_executor.layers.vocab_parallel_embedding import pad_vocab_size

    rows, width = model.get_vocab_size(), model.get_hidden_size()
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        names = checkpoint.keys()
        if HEAD not in names:
            raise ValueError(f"Missing private {HEAD}")
        weight = checkpoint.get_tensor(HEAD)
        if weight.shape != (rows, width) or not weight.is_floating_point():
            raise ValueError(
                f"Expected a floating-point {HEAD} of shape {(rows, width)}"
            )
        result = torch.zeros(
            (pad_vocab_size(rows), width), dtype=model.dtype, device=device
        )
        result[:rows].copy_(weight)
        return result
