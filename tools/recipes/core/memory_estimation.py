# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Conservative model weight and standard-decoder KV-cache estimates."""

from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

import regex as re


def estimate_weight_bytes(config: dict[str, Any]) -> tuple[int, str]:
    """Read concrete safetensors file sizes without downloading model weights.

    Prefer the standard safetensors index when present. Only metadata and the
    index JSON are fetched, never the weights. File sizes reflect quantization
    rather than a guessed bytes/parameter ratio.
    """
    from vllm.transformers_utils.repo_utils import hf_api

    model = config.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("Model ID is missing")
    if config.get("load-format") not in (None, "auto", "safetensors"):
        raise ValueError("Unsupported load format for safetensors weight estimate")
    if config.get("model-loader-extra-config"):
        raise ValueError("Custom model loader configuration is not estimated")
    revision = config.get("revision")
    api = hf_api()
    info = api.model_info(model, revision=revision, files_metadata=True)
    siblings = {f.rfilename: f.size for f in info.siblings or []}
    index_name = "model.safetensors.index.json"
    files = [name for name in siblings if name.endswith(".safetensors")]
    # The standard index identifies the active weights, even when an alternate
    # checkpoint is present. Pin the index to the same revision as its metadata.
    selected: list[str] | set[str]
    if index_name in siblings:
        if config.get("load-format", "auto") in (None, "auto") and any(
            name.startswith("consolidated") for name in files
        ):
            raise ValueError("Cannot infer the active loader from alternate weights")
        index_path = api.hf_hub_download(
            repo_id=model, filename=index_name, revision=info.sha or revision
        )
        index = json.loads(Path(index_path).read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Invalid or empty safetensors weight_map")
        selected = set()
        for name in weight_map.values():
            if (
                not isinstance(name, str)
                or not name.endswith(".safetensors")
                or PurePosixPath(name).is_absolute()
                or ".." in PurePosixPath(name).parts
                or name not in siblings
            ):
                raise ValueError("Invalid or missing safetensors shard in index")
            selected.add(name)
    elif files == ["model.safetensors"]:
        selected = files
    else:
        indexed = [
            name
            for name in files
            if re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name)
        ]
        if len(indexed) != len(files) or not indexed:
            raise ValueError(
                "Cannot identify an unambiguous standard safetensors weight set"
            )
        counts = {int(re.search(r"-of-(\d{5})", name).group(1)) for name in indexed}
        if len(counts) != 1 or next(iter(counts)) != len(indexed):
            raise ValueError("Incomplete or ambiguous safetensors shards")
        selected = indexed
    sizes = [siblings[name] for name in selected]
    if any(not isinstance(n, int) or n <= 0 for n in sizes):
        raise ValueError(
            "Hub file metadata does not contain reliable safetensors sizes"
        )
    evidence = "Hugging Face safetensors file metadata"
    if index_name in siblings:
        evidence += " (indexed weight set)"
    return sum(sizes), evidence


def estimate_kv_bytes(config: dict[str, Any], tp: int) -> int:
    """Estimate at least one max-length request's uncompressed KV capacity."""
    from vllm.transformers_utils.config import get_config

    hf = get_config(
        config["model"],
        trust_remote_code=config.get("trust-remote-code", False),
        revision=config.get("revision"),
        code_revision=config.get("code-revision"),
        config_format=config.get("config-format", "auto"),
    )
    if getattr(hf, "vision_config", None) is not None:
        raise ValueError("Multimodal KV/runtime footprint is not currently estimated")
    text = hf.get_text_config()
    layers = getattr(text, "num_hidden_layers", None)
    heads = getattr(text, "num_attention_heads", None)
    kv_heads = getattr(text, "num_key_value_heads", heads)
    hidden = getattr(text, "hidden_size", None)
    maximum = config.get("max-model-len") or getattr(
        text, "max_position_embeddings", None
    )
    if not all(
        isinstance(x, int) and x > 0 for x in (layers, heads, kv_heads, maximum)
    ):
        raise ValueError("Model context limit and standard decoder dimensions required")
    head_dim = getattr(text, "head_dim", None)
    if head_dim is None:
        if not isinstance(hidden, int) or hidden <= 0 or hidden % heads:
            raise ValueError("Unsupported attention head dimension")
        head_dim = hidden // heads
    if not isinstance(head_dim, int) or head_dim <= 0:
        raise ValueError("Unsupported attention head dimension")
    if config.get("kv-cache-dtype", "auto") not in ("auto", "bfloat16", "float16"):
        raise ValueError("Unsupported KV-cache dtype for conservative fit estimate")
    # vLLM partitions KV heads unless they are fewer than TP, when replicated.
    local_kv_heads = math.ceil(kv_heads / tp) if kv_heads >= tp else 1
    # At least 2 bytes/element; include 25% padding for cache block allocation.
    return math.ceil(2 * layers * local_kv_heads * head_dim * maximum * 2 * 1.25)
