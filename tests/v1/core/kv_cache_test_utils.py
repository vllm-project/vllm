# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared builders and comparisons for KV cache manager tests."""

from collections.abc import Callable
from dataclasses import replace
from math import lcm

import torch

from vllm.config import VllmConfig
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import BlockHashInfo, KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    MambaSpec,
)
from vllm.v1.request import Request

from .utils import mamba_layer, new_kv_cache_group, sliding_window_layer


def _make_manager(manager_cls, kv_cache_config: KVCacheConfig, **kwargs):
    """Use the LCM of group block sizes unless the test specifies alignment."""
    kwargs.setdefault(
        "scheduler_block_size",
        lcm(*(g.block_size for g in kv_cache_config.kv_cache_groups)),
    )
    if "retention_interval" in kwargs:
        kv_cache_config = replace(
            kv_cache_config,
            prefix_cache_retention_interval=kwargs.pop("retention_interval"),
        )
    return manager_cls(kv_cache_config, **kwargs)


def make_python_manager(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig | None = None,
    *,
    num_reprefillable_tokens: int | None = None,
    **kwargs,
) -> KVCacheManager:
    """Build a Python manager for implementation-specific tests and HiSparse."""
    manager = _make_manager(KVCacheManager, kv_cache_config, **kwargs)
    if manager.kv_cache_config.hisparse_host_num_blocks is not None:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
            HiSparseConnector,
        )
        from vllm.v1.hisparse.coordinator import get_hisparse_coordinator

        if vllm_config is not None:
            HiSparseConnector(
                vllm_config, KVConnectorRole.SCHEDULER, manager.kv_cache_config
            ).bind_kv_cache_manager(manager)
        else:
            get_hisparse_coordinator(
                manager, num_reprefillable_tokens=num_reprefillable_tokens
            )
    return manager


def normalized_hash_info(info: BlockHashInfo) -> BlockHashInfo:
    """Alias order is unspecified. Preserve the primary hash and multiplicities."""
    if len(info.secondary_hashes) < 2:
        return info
    return info._replace(secondary_hashes=tuple(sorted(info.secondary_hashes)))


def make_request(
    request_id: str,
    prompt_token_ids: list[int],
    block_size: int,
    hash_fn: Callable,
    mm_positions: list[PlaceholderRange] | None = None,
    mm_hashes: list[str] | None = None,
    prompt_logprobs: int | None = None,
    cache_salt: str | None = None,
    lora_request: LoRARequest | None = None,
    num_hash_lookahead_tokens: int = 0,
    session_id: str | None = None,
    sampling_params: SamplingParams | None = None,
):
    mm_features = []
    if mm_positions is not None:
        for j, position in enumerate(mm_positions):
            identifier = mm_hashes[j] if mm_hashes else f"hash_{j}"
            mm_feature = MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=position,
                identifier=identifier,
                modality="image",
            )
            mm_features.append(mm_feature)

    if sampling_params is None:
        sampling_params = SamplingParams(max_tokens=17, prompt_logprobs=prompt_logprobs)
    sampling_params.update_from_generation_config({}, eos_token_id=100)

    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=mm_features if mm_features else None,
        sampling_params=sampling_params,
        pooling_params=None,
        lora_request=lora_request,
        cache_salt=cache_salt,
        block_hasher=get_request_block_hasher(
            block_size, hash_fn, num_hash_lookahead_tokens
        ),
        session_id=session_id,
    )


def make_kv_cache_config(block_size: int, num_blocks: int) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )


def _swa_layer(sliding_window: int, **spec_kwargs) -> KVCacheLayerConfig:
    return sliding_window_layer(AttentionSpec(**spec_kwargs), sliding_window)


def _mamba_layer(
    enable_prefix_caching: bool = False, num_speculative_blocks: int = 0, **spec_kwargs
) -> KVCacheLayerConfig:
    return mamba_layer(
        MambaSpec(**spec_kwargs),
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_speculative_blocks,
    )


def _replace_group(
    config: KVCacheConfig, group_id: int, block_size: int | None = None, **changes
) -> None:
    """Rebuild a group with a new block size and manager config fields."""
    group = config.kv_cache_groups[group_id]
    block_size = group.block_size if block_size is None else block_size
    config.kv_cache_groups[group_id] = replace(
        group,
        kv_cache_specs={
            name: replace(spec, block_size=block_size)
            for name, spec in group.kv_cache_specs.items()
        },
        manager_config=group.manager_config.replace_params(**changes),
        block_size=block_size,
    )


def _make_hybrid_kv_cache_config(
    block_size: int, num_blocks: int, spec_types: list[str]
) -> KVCacheConfig:
    """Create a KVCacheConfig with the specified spec types.

    Args:
        block_size: The block size for KV cache.
        num_blocks: The number of blocks in the KV cache.
        spec_types: List of spec type strings. Supported types:
            - "full": full attention
            - "sliding_window": sliding window with window=2*block_size
            - "sliding_window_large": sliding window with window=4*block_size
            - "mamba": MambaSpec in prefix-caching ("align") mode

    """
    spec_map = {
        "full": lambda: AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
        "sliding_window": lambda: _swa_layer(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=2 * block_size,
        ),
        "sliding_window_large": lambda: _swa_layer(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=4 * block_size,
        ),
        "mamba": lambda: _mamba_layer(
            block_size=block_size,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        ),
    }

    kv_cache_groups = [
        new_kv_cache_group([f"layer{i}"], spec_map[spec_type]())
        for i, spec_type in enumerate(spec_types)
    ]

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=kv_cache_groups,
    )
