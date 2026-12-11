# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.utils import KVBlockZeroer

if TYPE_CHECKING:
    from vllm.v1.worker.utils import AttentionGroup


def free_before_shutdown(vllm_config: VllmConfig) -> None:
    from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT
    from vllm.v1.worker.workspace import reset_workspace_manager

    cache_config = vllm_config.cache_config
    cache_config.num_gpu_blocks = None

    compilation_config = vllm_config.compilation_config
    compilation_config.static_forward_context.clear()

    _ROPE_DICT.clear()
    reset_workspace_manager()


class CPUKVBlockZeroer(KVBlockZeroer):
    """Zero newly allocated logical KV blocks through their tensor views."""

    def __init__(
        self,
        device: torch.device,
        attn_groups_iter: Iterable["AttentionGroup"],
        static_forward_context: dict[str, Any],
        num_blocks: Sequence[int],
        runner_only_attn_layers: set[str] | None = None,
    ) -> None:
        self.device = device
        self.num_blocks = num_blocks
        self._cache_views: list[list[torch.Tensor]] = [[] for _ in num_blocks]

        if runner_only_attn_layers is None:
            runner_only_attn_layers = set()
        for group in attn_groups_iter:
            spec = group.kv_cache_spec
            if not isinstance(spec, AttentionSpec):
                continue
            if group.kv_cache_group_id >= len(num_blocks):
                continue
            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                kv_cache = static_forward_context[layer_name].kv_cache
                if not isinstance(kv_cache, torch.Tensor):
                    continue
                if kv_cache.device.type != self.device.type:
                    continue
                assert kv_cache.shape[0] == num_blocks[group.kv_cache_group_id]
                self._cache_views[group.kv_cache_group_id].append(kv_cache)

    def zero_block_ids(self, block_ids: Sequence[list[int]]) -> None:
        for ids, cache_views in zip(block_ids, self._cache_views, strict=True):
            if not ids or not cache_views:
                continue
            block_ids_tensor = torch.tensor(ids, dtype=torch.int64)
            for kv_cache in cache_views:
                kv_cache[block_ids_tensor] = 0
