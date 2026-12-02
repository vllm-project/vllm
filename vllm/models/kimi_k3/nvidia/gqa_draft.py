# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GQA drafts (e.g. a Qwen3 sliding-window DSpark) on Kimi-K3: their KV cache grouping.

Dense MLA drafts keep their own MLA cache (`dense_draft.py`)."""

from dataclasses import replace

from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    MLAAttentionSpec,
)

# A multiple of K3.1's 64-token prefix-hash unit. Draft blocks also divide the
# target's block, so the scheduler block (their LCM) does not change.
_DRAFT_BLOCK_ALIGN = 64


def _fit_draft_page(spec: KVCacheSpec, page_size: int) -> KVCacheSpec:
    """Shrink a draft's block until its page fits under `page_size`."""
    for block_size in range(spec.block_size, 0, -_DRAFT_BLOCK_ALIGN):
        fitted = replace(spec, block_size=block_size)
        if spec.block_size % block_size == 0 and fitted.page_size_bytes <= page_size:
            return fitted
    raise ValueError(
        f"No draft block size fits the target's {page_size}-byte KV page: {spec}"
    )


def _flash_attn_key_tile(head_size: int) -> int:
    """Keys per tile of FlashAttention-2's paged (split-KV) forward
    (run_mha_fwd_splitkv_dispatch's kBlockN), its tiles aligned to it."""
    return 256 if head_size <= 64 else 128 if head_size <= 128 else 64


def _hit_unit_block(
    config: KVCacheLayerConfig, hit_unit: int | None
) -> KVCacheLayerConfig:
    """The draft's block at the prefix-cache hit granularity, when it divides the
    draft's block and a backend kernel takes it whole (packed blocks are never
    split into kernel blocks).

    A sliding window then keeps one more block below it when the attention
    kernel's key tile is wider than the block. FlashAttention (the draft's
    backend) loads whole tiles: a window starting in a tile's upper half loads
    the block below its first block too, masked, and a masked key still
    multiplies its V by 0. That block must hold finite bytes, so the KV cache
    manager keeps it (it frees blocks, and a hit restores them, by the window
    of the group's manager policy; the layers' attention window stays their
    own). Released, it may hold another group's bytes (packed slots share the
    target's rows: FP8 latents, FP32 KDA states).
    """
    spec = config.spec
    assert isinstance(spec, AttentionSpec)
    alignment = spec.block_stride_alignment
    if (
        not hit_unit
        or hit_unit >= spec.block_size
        or spec.block_size % hit_unit
        or (isinstance(alignment, MultipleOf) and hit_unit > alignment.base)
    ):
        return config
    blocked = replace(config, spec=replace(spec, block_size=hit_unit))
    sliding_window = getattr(config.manager_config.params, "sliding_window", None)
    if sliding_window is not None:
        tile = _flash_attn_key_tile(spec.head_size)
        if tile > hit_unit:
            # The tile holding the window start begins at most tile - hit_unit
            # tokens below the window's first block.
            blocked = replace(
                blocked,
                manager_config=config.manager_config.replace_params(
                    sliding_window=sliding_window + tile - hit_unit
                ),
            )
    return blocked


class GQADraftKVCacheGrouping(SupportsKVCacheGrouping):
    """Kimi-K3's KV cache grouping when a GQA draft is attached; otherwise the
    default grouping.

    Kimi-K3's own layers are KDA (Mamba) and MLA, so any other attention layer
    belongs to a draft. Grouping the draft on its own also keeps the target's
    groups: the default grouping sizes every group by the draft's few layers
    (20 groups instead of 4 + 1 for a 5-layer draft).

    Layer-outer layouts give all groups one page size and MLA pages cannot be
    padded, so the draft's page must fit under the target's: with all KV heads
    on one rank (attention TP1 under DP) it does not, and the draft gets the
    largest block that fits.

    Block-outermost layouts (K3.1's packed DSA rows) size every block by the
    widest group, the DSA row, which a draft block takes whole: 3-4 rows a
    request for a 2048-token window. With `CacheConfig.enable_kv_slot_packing`
    the draft's blocks are cut to the prefix-cache hit unit instead and packed
    as slots of the rows (`KVCacheGroup.blocks_per_pool_block`): a request's
    window takes a fraction of a row, and a window tail ends on every hit
    boundary, so the draft keeps the target's fine-grained prefix-cache hits.
    """

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        from vllm.v1.core.kv_cache_planning import (
            get_kv_cache_groups,
            unify_kv_cache_spec_page_size,
        )

        draft = {
            name: config
            for name, config in layer_configs.items()
            if isinstance(config.spec, AttentionSpec)
            and not isinstance(config.spec, MLAAttentionSpec)
        }
        target = {n: c for n, c in layer_configs.items() if n not in draft}
        if not draft or not target:
            return get_kv_cache_groups(vllm_config, layer_configs)
        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        if layout.is_block_outermost:
            if not vllm_config.cache_config.enable_kv_slot_packing:
                return get_kv_cache_groups(vllm_config, layer_configs)
            return cls._packed_draft_groups(vllm_config, target, draft)
        page_size = max(c.spec.page_size_bytes for c in target.values())
        draft = {
            n: replace(c, spec=_fit_draft_page(c.spec, page_size))
            for n, c in draft.items()
        }
        configs = unify_kv_cache_spec_page_size(target | draft)
        return get_kv_cache_groups(
            vllm_config, {n: configs[n] for n in target}
        ) + get_kv_cache_groups(vllm_config, {n: configs[n] for n in draft})

    @staticmethod
    def _packed_draft_groups(
        vllm_config: VllmConfig,
        target: dict[str, KVCacheLayerConfig],
        draft: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        """Draft blocks at the hit unit, packed as slots of the target's
        block-outermost rows."""
        from vllm.v1.core.kv_cache_planning import (
            _get_kv_cache_bytes_per_block,
            get_group_slot_alignment,
            get_group_slot_bytes,
            get_kv_cache_groups,
            get_slots_per_pool_block,
        )

        hit_unit = vllm_config.cache_config.prefix_match_unit
        draft = {n: _hit_unit_block(c, hit_unit) for n, c in draft.items()}
        # Like the target beside an MLA draft, whose pages made its DSA bucket
        # unbalanced: the KDA states take the fewest groups the row fits.
        layers = target | draft
        groups = get_kv_cache_groups(vllm_config, layers, fewest_state_groups=True)
        draft_ids = {id(g) for g in groups if draft.keys() >= set(g.layer_names)}
        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        pool_block_bytes = _get_kv_cache_bytes_per_block(
            [g for g in groups if id(g) not in draft_ids], layout
        )
        for group in groups:
            if id(group) in draft_ids:
                group.blocks_per_pool_block = get_slots_per_pool_block(
                    get_group_slot_bytes(group),
                    pool_block_bytes,
                    get_group_slot_alignment(group),
                )
        return groups
