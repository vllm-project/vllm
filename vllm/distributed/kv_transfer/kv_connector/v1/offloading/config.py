# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate vLLM KV cache metadata for native offloading backends."""

from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_planning import kv_cache_groups_tp_replicas
from vllm.v1.core.kv_cache_utils import (
    is_mamba_group,
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroupRole,
    KVCacheSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingHostPoolConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
    get_bool_option,
)
from vllm.v1.kv_offload.factory import OffloadingSpecFactory

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup


_CONNECTOR_EXTRA_CONFIG_KEYS = frozenset(
    {"block_size", "blocks_per_chunk", "canonical_layout", "sync_load_budget_bytes"}
)


def validate_extra_config(config: OffloadingConfig) -> None:
    """Reject unknown top-level keys before constructing the selected spec."""
    spec_cls = OffloadingSpecFactory.get_spec_cls(config.extra_config)
    allowed_keys = (
        OffloadingSpecFactory.extra_config_keys
        | _CONNECTOR_EXTRA_CONFIG_KEYS
        | spec_cls.get_extra_config_keys(config.extra_config)
    )
    unexpected_keys = config.extra_config.keys() - allowed_keys
    if unexpected_keys:
        raise ValueError(
            f"Unexpected kv_connector_extra_config keys for "
            f"{spec_cls.__name__}: {', '.join(sorted(unexpected_keys))}"
        )


def get_offloading_group_ids(kv_cache_config: "KVCacheConfig") -> tuple[int, ...]:
    if kv_cache_config.hisparse_host_num_blocks is None:
        return kv_cache_config.prefix_cacheable_group_ids
    return tuple(
        group_id
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER
    )


def build_hisparse_host_pool_config(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
    extra_config: dict,
    blocks_per_chunk: int,
) -> OffloadingHostPoolConfig | None:
    """Describe the HiSparse host pool when offloading tiers manage it.

    Raises for setups where the scheduler cannot map the pool or a tier
    cannot move its layer-split blocks.
    """
    from vllm.v1.hisparse.layout import hisparse_host_kv_cache_tensors
    from vllm.v1.hisparse.runtime import (
        hisparse_host_pool_offloaded,
        hisparse_host_region_id,
    )

    num_blocks = kv_cache_config.hisparse_host_num_blocks
    if num_blocks is None or not hisparse_host_pool_offloaded(vllm_config):
        return None
    parallel = vllm_config.parallel_config
    if (
        not kv_cache_config.hisparse_shared_host_pool
        or parallel.local_world_size != parallel.world_size
    ):
        raise ValueError(
            "Offloading tiers can manage the HiSparse host pool only when the "
            "scheduler can map it: an MLA model on one node, pipeline and "
            "context parallel size 1, and every rank a local tensor-parallel "
            "rank of one engine (the 'mp' executor when tensor parallel "
            "size > 1)."
        )
    for tier_config in extra_config.get("secondary_tiers", []):
        if tier_config.get("type") != "p2p":
            raise ValueError(
                f"Secondary tier {tier_config.get('type')!r} cannot move the "
                "layer-split blocks of the HiSparse host pool; only 'p2p' "
                "tiers can be configured with it."
            )
    if blocks_per_chunk != 1:
        raise ValueError(
            "Offloading the HiSparse host pool requires blocks_per_chunk=1: "
            "each host block is one offloaded chunk."
        )
    assert kv_cache_config.hisparse_host_block_stride is not None
    (group_id,) = kv_cache_config.host_group_ids
    group = kv_cache_config.kv_cache_groups[group_id]
    # Block b's page of each layer, in address order, as the host KV cache
    # views lay them out (see allocate_hisparse_kv_caches).
    segments = sorted(
        (
            tensor.offset + i * tensor.layer_stride,
            tensor.block_stride,
            group.kv_cache_specs[layer].page_size_bytes,
        )
        for tensor in hisparse_host_kv_cache_tensors(group, num_blocks)
        for i, layer in enumerate(tensor.layers)
    )
    return OffloadingHostPoolConfig(
        region_id=hisparse_host_region_id(vllm_config, 0),
        group_id=group_id,
        tokens_per_block=group.block_size,
        num_blocks=num_blocks,
        total_bytes=num_blocks * kv_cache_config.hisparse_host_block_stride,
        segments=tuple(segments),
    )


def get_sliding_window_size_in_chunks(
    kv_cache_group: "KVCacheGroup", tokens_per_chunk: int
) -> int | None:
    config = kv_cache_group.manager_config
    if isinstance(config.params, SlidingWindowManager.Params):
        assert config.params.sliding_window > 0
        return max(1, cdiv(kv_cache_group.sliding_window_reach, tokens_per_chunk))

    if isinstance(config.params, ChunkedLocalAttentionManager.Params):
        # Attention never reaches back past one chunk
        assert config.params.attention_chunk_size > 0
        return cdiv(config.params.attention_chunk_size, tokens_per_chunk)

    if is_mamba_group(kv_cache_group):
        # Mamba depends on a single state
        return 1

    assert issubclass(kv_cache_group.manager_cls, FullAttentionManager)
    return None


def use_replicated_offload_layout(
    vllm_config: "VllmConfig", kv_tp_replicas: int
) -> bool:
    """Whether the TP ranks on a host can share one CPU copy of KV that is
    identical across `kv_tp_replicas` consecutive ranks."""
    parallel_config = vllm_config.parallel_config
    return (
        vllm_config.model_config.use_mla
        and kv_tp_replicas == parallel_config.tensor_parallel_size
        # The offloaded KV must be replicated across the entire TP group.
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.world_size == parallel_config.tensor_parallel_size
        and parallel_config.distributed_executor_backend == "mp"
        and parallel_config.local_world_size > 1
    )


def build_offloading_config(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
) -> OffloadingConfig:
    """Translate vLLM configuration into the native offloading boundary."""
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    extra_config = kv_transfer_config.kv_connector_extra_config
    assert kv_transfer_config.engine_id is not None
    engine_id = kv_transfer_config.engine_id

    parallel_config = vllm_config.parallel_config
    if (
        parallel_config.distributed_executor_backend == "external_launcher"
        and parallel_config.data_parallel_size > 1
    ):
        # Each external-launcher process owns one DP engine.  TP ranks within
        # that engine must share a region, while different DP engines need
        # separate regions even when they receive the same base engine_id.
        engine_id = f"{engine_id}_dp{parallel_config.data_parallel_index}"
    selected_groups = tuple(
        (group_id, kv_cache_config.kv_cache_groups[group_id])
        for group_id in get_offloading_group_ids(kv_cache_config)
    )
    if not selected_groups:
        raise ValueError("KV offloading found no eligible cache groups.")

    group_tokens_per_block = tuple(
        resolve_dcp_kv_block_size(group, parallel_config.decode_context_parallel_size)
        for _, group in selected_groups
    )
    _, tokens_per_hash = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    for tokens_per_block in group_tokens_per_block:
        assert tokens_per_block % tokens_per_hash == 0, (
            f"tokens_per_block={tokens_per_block} not divisible by "
            f"tokens_per_hash={tokens_per_hash}. "
            f"Hybrid models (e.g. Mamba+Attention) need "
            f"--enable-prefix-caching to align block sizes."
        )

    blocks_per_chunk = 1
    blocks_per_chunk_config = extra_config.get("blocks_per_chunk")
    tokens_per_chunk = extra_config.get("block_size")

    if blocks_per_chunk_config is not None and tokens_per_chunk is not None:
        raise ValueError(
            "Specify only one of 'block_size' or 'blocks_per_chunk' "
            "in kv_connector_extra_config."
        )

    if blocks_per_chunk_config is not None:
        blocks_per_chunk = int(blocks_per_chunk_config)

        if blocks_per_chunk <= 0:
            raise ValueError("'blocks_per_chunk' must be greater than 0.")

    elif tokens_per_chunk is not None:
        tokens_per_chunk_int = int(tokens_per_chunk)
        if tokens_per_chunk_int <= 0:
            raise ValueError(
                f"'block_size'={tokens_per_chunk_int} in kv_connector_extra_config "
                "must be greater than 0."
            )

        unique_tokens_per_block = set(group_tokens_per_block)

        assert len(unique_tokens_per_block) == 1, (
            "If 'block_size' is specified in kv_connector_extra_config, "
            "there must be at least one KV cache group, "
            "and all groups must have the same block size."
        )

        tokens_per_block = unique_tokens_per_block.pop()
        if tokens_per_chunk_int % tokens_per_block == 0:
            blocks_per_chunk = tokens_per_chunk_int // tokens_per_block
        else:
            raise ValueError(
                f"'block_size'={tokens_per_chunk_int} in kv_connector_extra_config "
                f"must be a multiple of the GPU KV cache block size "
                f"({tokens_per_block} tokens). Use "
                f"{round_up(tokens_per_chunk_int, tokens_per_block)} instead, or set "
                f"'blocks_per_chunk' to express the chunk size in blocks."
            )

    groups = tuple(
        OffloadingGroupConfig(
            group_id=group_id,
            tokens_per_block=tokens_per_block,
            layer_names=tuple(group.layer_names),
            sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(
                group, tokens_per_block * blocks_per_chunk
            ),
        )
        for (group_id, group), tokens_per_block in zip(
            selected_groups, group_tokens_per_block
        )
    )

    worker_kv_bytes_per_block = 0
    kv_tp_replicas = kv_cache_config.kv_tp_replicas
    if (
        kv_cache_config.hisparse_host_num_blocks is None
        and kv_cache_config.num_blocks > 0
    ):
        # Scratch filtering must preserve the scheduler/worker allocation stride.
        # The scheduler and every worker size CPU chunks by the pipeline stage
        # with the largest blocks, so their chunk counts and row layouts match.
        worker_kv_bytes_per_block = kv_cache_config.max_stage_bytes_per_block
    elif kv_cache_config.num_blocks > 0:
        worker_kv_bytes_per_block = sum(
            group.page_size_bytes for _, group in selected_groups
        )
        kv_tp_replicas = kv_cache_groups_tp_replicas(
            [group for _, group in selected_groups],
            parallel_config.tensor_parallel_size,
            parallel_config.decode_context_parallel_size,
        )
    replicated_layout = worker_kv_bytes_per_block > 0 and use_replicated_offload_layout(
        vllm_config, kv_tp_replicas
    )

    canonical_layout = get_bool_option(extra_config, "canonical_layout", False)

    # Only canonical pages can be parallelism-invariant: they are
    # topology-free, so every config whose mappings derive portable, group by
    # group, qualifies; certification happens per layer at registration and
    # create_worker fails closed on this flag.
    is_parallelism_agnostic = False
    if canonical_layout:
        tp_size = parallel_config.tensor_parallel_size
        total_kv_heads = vllm_config.model_config.get_total_num_kv_heads()

        def spec_certifiable(group: "KVCacheGroup", spec: KVCacheSpec) -> bool:
            """Conservative static mirror of _layer_mapping's per-layer checks."""
            if not isinstance(spec, AttentionSpec):
                return False
            if spec.kv_quant_mode.is_per_token_head:
                return False
            if type(spec) is MLAAttentionSpec and issubclass(
                group.manager_cls, FullAttentionManager
            ):
                return (
                    spec.tokens_per_state == 1
                    and spec.real_page_size_bytes % spec.block_size == 0
                )
            if isinstance(spec, MLAAttentionSpec):
                return False
            if not (
                issubclass(group.manager_cls, FullAttentionManager)
                or issubclass(group.manager_cls, SlidingWindowManager)
            ):
                return False
            return (
                total_kv_heads % tp_size == 0 or tp_size % total_kv_heads == 0
            ) and spec.num_kv_heads == max(1, total_kv_heads // tp_size)

        # Certify per layer, as the mapping derivation does.
        layer_specs = [
            (group, spec)
            for group in kv_cache_config.kv_cache_groups
            for spec in group.kv_cache_specs.values()
        ]
        is_parallelism_agnostic = (
            len(layer_specs) > 0
            and all(spec_certifiable(group, spec) for group, spec in layer_specs)
            and parallel_config.decode_context_parallel_size == 1
            and parallel_config.prefill_context_parallel_size == 1
            and parallel_config.world_size == tp_size
        )

    canonical_kv_replicas = 1
    if canonical_layout:
        total_kv_heads = vllm_config.model_config.get_total_num_kv_heads()
        if is_parallelism_agnostic and all(
            not isinstance(spec, MLAAttentionSpec)
            for _, group in selected_groups
            for spec in group.kv_cache_specs.values()
        ):
            canonical_kv_replicas = max(
                1, parallel_config.tensor_parallel_size // total_kv_heads
            )
        replicated_layout = (
            is_parallelism_agnostic
            and all(
                type(spec) is MLAAttentionSpec
                for _, group in selected_groups
                for spec in group.kv_cache_specs.values()
            )
            and parallel_config.nnodes_within_dp == 1
            and (
                parallel_config.world_size == 1
                or parallel_config.distributed_executor_backend == "mp"
            )
        )

    kv_events_config = vllm_config.kv_events_config
    # MLA workers normalize cache_config.cache_dtype in place (e.g. fp8 ->
    # fp8_ds_mla for sparse MLA) in the worker process, so with the mp executor
    # the scheduler never sees the rewrite and the namespace identity splits on
    # the executor choice. The KV cache specs travel from the workers and carry
    # the normalized string in both modes; derive the identity from them when
    # they agree, and keep the config knob otherwise.
    resolved_cache_dtype = (
        vllm_config.model_config.dtype
        if vllm_config.cache_config.cache_dtype == "auto"
        else vllm_config.cache_config.cache_dtype
    )
    # Normalize to the string shape the namespace identity uses, so a spec
    # carrying the literal "auto" and a spec carrying the resolved spelling
    # collapse into one identity instead of splitting on the keyword.
    resolved_dtype_str = str(resolved_cache_dtype).removeprefix("torch.")
    spec_cache_dtypes = {
        resolved_dtype_str if cache_dtype_str == "auto" else cache_dtype_str
        for group in kv_cache_config.kv_cache_groups
        for spec in group.kv_cache_specs.values()
        if (cache_dtype_str := getattr(spec, "cache_dtype_str", None))
    }
    cache_dtype = (
        spec_cache_dtypes.pop() if len(spec_cache_dtypes) == 1 else resolved_dtype_str
    )

    default_num_blocks = None
    hisparse_config = vllm_config.attention_config.hisparse_config
    if (
        kv_cache_config.hisparse_host_num_blocks is not None
        and hisparse_config is not None
        and hisparse_config.auto_total_host_mem_gib is not None
    ):
        # Hold as many tokens as the HiSparse host pool, whose budget it shares.
        (source_group,) = (
            g for g in kv_cache_config.kv_cache_groups if g.host_resident
        )
        default_num_blocks = cdiv(
            kv_cache_config.hisparse_host_num_blocks * source_group.block_size,
            max(group_tokens_per_block),
        )

    return OffloadingConfig(
        groups=groups,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        enable_kv_cache_events=(
            kv_events_config is not None and kv_events_config.enable_kv_cache_events
        ),
        extra_config=extra_config,
        engine_id=engine_id,
        model=OffloadingModelConfig(
            name=vllm_config.model_config.model,
            dtype=str(cache_dtype).removeprefix("torch."),
            max_model_len=vllm_config.model_config.max_model_len,
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_hash,
            blocks_per_chunk=blocks_per_chunk,
        ),
        parallel=OffloadingParallelConfig(
            rank=parallel_config.rank,
            world_size=parallel_config.world_size,
            local_world_size=parallel_config.local_world_size,
            tp_size=parallel_config.tensor_parallel_size,
            pp_size=parallel_config.pipeline_parallel_size,
            pcp_size=parallel_config.prefill_context_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
            data_parallel_index=parallel_config.data_parallel_index,
            data_parallel_size=parallel_config.data_parallel_size,
            data_parallel_rank_local=parallel_config.data_parallel_rank_local,
            is_parallelism_agnostic=is_parallelism_agnostic,
            per_rank_engine=(
                parallel_config.distributed_executor_backend == "external_launcher"
            ),
        ),
        replicated_layout=replicated_layout,
        canonical_layout=canonical_layout,
        canonical_kv_replicas=canonical_kv_replicas,
        kv_cache_layout=vllm_config.cache_config.kv_cache_layout,
        default_num_blocks=default_num_blocks,
        host_pool=build_hisparse_host_pool_config(
            vllm_config, kv_cache_config, extra_config, blocks_per_chunk
        ),
    )
