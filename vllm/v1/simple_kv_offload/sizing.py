# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared sizing helpers for SimpleCPUOffloadConnector."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import regex as re

from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from transformers import Qwen3Config

    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


def num_offload_blocks(
    kv_cache_config: KVCacheConfig, capacity_bytes: int, bytes_per_block: int
) -> int:
    """How many blocks of the pipeline stage with the largest blocks fit in
    `capacity_bytes`; without `pipeline_stages`, blocks of `bytes_per_block`."""
    largest = max(
        (stage.bytes_per_block for stage in kv_cache_config.pipeline_stages),
        default=bytes_per_block,
    )
    return max(1, capacity_bytes // largest)


def gpu_total_bytes(gpu_config: KVCacheConfig) -> int:
    assert len(gpu_config.kv_cache_tensors) > 0
    # Every KVCacheTensor describes placement within the same backing allocation,
    # so its size is the total GPU KV cache size.
    return gpu_config.kv_cache_tensors[0].size


def draft_window_layers(
    kv_cache_config: KVCacheConfig, vllm_config: VllmConfig
) -> tuple[set[str], int]:
    """Draft-model layers and the sliding window they all attend over.

    Context-KV drafters (DFlash, DSpark) number their layers after the
    target's. The window comes from the draft config: the full-attention
    fallback this key serves plans the draft layers as full attention, so the
    KV cache config no longer carries their `sliding_window`.
    """
    from vllm.model_executor.models.qwen3_dflash import _resolve_layer_attention

    layers: set[str] = set()
    windows: set[int | None] = set()
    spec_config = vllm_config.speculative_config
    if spec_config is not None and spec_config.speculator_config.projects_context_kv:
        assert spec_config.draft_model_config is not None
        draft_config = cast("Qwen3Config", spec_config.draft_model_config.hf_config)
        first = vllm_config.model_config.get_total_num_hidden_layers()
        for group in kv_cache_config.kv_cache_groups:
            for name in group.layer_names:
                match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
                idx = int(match.group(1)) - first if match else -1
                if 0 <= idx < draft_config.num_hidden_layers:
                    layers.add(name)
                    windows.add(_resolve_layer_attention(draft_config, idx)[0])
    if not layers or len(windows) != 1 or None in windows:
        raise ValueError(
            "draft_window_pool_windows needs a DFlash or DSpark drafter whose "
            "layers, named 'layers.<i>.' with i counted on from the target's, "
            f"all use one sliding window; found {len(layers)} draft layers, "
            f"windows {windows}"
        )
    window = windows.pop()
    assert window is not None
    return layers, window


def draft_block_bytes(
    kv_cache_config: KVCacheConfig, draft_layers: set[str]
) -> tuple[int, int]:
    """Bytes per block of the target layers and of the draft layers.

    A layer's bytes per block are its padded page: after measured sizing the
    engine lowers `num_blocks`, while the tensors' strides keep describing the
    reservation."""
    specs = {
        name: spec
        for group in kv_cache_config.kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
    }
    draft_bytes = target_bytes = 0
    for tensor in kv_cache_config.kv_cache_tensors:
        if tensor.layer_stride < kv_cache_config.num_blocks * tensor.block_stride:
            raise ValueError(
                "draft_window_pool_windows needs a layer-outermost KV cache layout"
            )
        for name in tensor.layers:
            spec = specs[name]
            layer_bytes = round_up(
                spec.page_size_bytes, spec.get_block_stride_alignment()
            )
            if name in draft_layers:
                draft_bytes += layer_bytes
            else:
                target_bytes += layer_bytes
    if not draft_bytes or not target_bytes:
        raise ValueError(
            "draft_window_pool_windows needs both target and draft layers in "
            f"the KV cache; found {target_bytes} and {draft_bytes} bytes per block"
        )
    return target_bytes, draft_bytes
