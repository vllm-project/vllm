# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-outer ("packed", `BLHNC`) KV cache layout of SDSA + GDP models.

Each block is one row that holds every SDSA layer's core page, then every
indexer page; a GDP group's block holds several GDP states at their own size
in the same row. A GDP state thus fills a share of the whole row instead of
one core page, which leaves no indexer region unused (today's `LBHNC` layout,
where a GDP block only uses the core regions).

Block-outer is Nemotron Shortcut's default. `VLLM_KV_CACHE_LAYOUT` overrides
it, and `block_outer_kv_supported` falls back to `LBHNC` where block-outer
does not work.
"""

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.cache import _layout_from_name
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_layout import KVCacheLayout

logger = init_logger(__name__)

# Layer types (`layer_types` in the text config) by the cache they hold.
SDSA_LAYER_TYPES = ("full_attention", "shortcut_moe_attn")
GDP_LAYER_TYPES = ("linear_attention", "shortcut_moe_gdp")


def num_mtp_sdsa_layers(vllm_config: VllmConfig) -> int:
    """SDSA layers of a Nemotron Shortcut MTP draft head, which share the
    target's attention group: one block, or one per predict step."""
    spec_config = vllm_config.speculative_config
    draft = spec_config.draft_model_config if spec_config is not None else None
    if draft is None or draft.hf_config.model_type != "nemotron_shortcut_mtp":
        return 0
    config = draft.hf_text_config
    if getattr(config, "mtp_use_repeated_layer", False):
        return 1
    return getattr(config, "num_nextn_predict_layers", 1)


def num_sdsa_and_gdp_layers(vllm_config: VllmConfig) -> tuple[int, int]:
    """The whole model's SDSA and GDP layer counts, on every PP stage alike."""
    config = vllm_config.model_config.hf_text_config
    layer_types = list(getattr(config, "layer_types", None) or ())
    num_gdp = sum(t in GDP_LAYER_TYPES for t in layer_types)
    if getattr(config, "index_topk", None) is None:
        # Without SDSA, the attention layers are plain full attention.
        return 0, num_gdp
    num_sdsa = sum(t in SDSA_LAYER_TYPES for t in layer_types)
    return num_sdsa + num_mtp_sdsa_layers(vllm_config), num_gdp


def _fall_back(reason: str) -> bool:
    logger.warning_once(
        "Nemotron Shortcut uses the LBHNC KV cache layout instead of block-outer "
        "BLHNC: %s.",
        reason,
    )
    return False


def block_outer_kv_supported(vllm_config: VllmConfig) -> bool:
    """Whether the model's KV cache is block-outer (`BLHNC`).

    The single source of truth for the block size (`packed_sdsa_block_size`),
    the layouts the SDSA core declares (`sdsa_attention_backend`) and the
    grouping. It runs before the engine core resolves the layout, so it
    predicts that resolution, and gives the same answer for the target's and
    the draft's config (the draft's only differs in its overrides):
    - a resolved layout wins;
    - `VLLM_KV_CACHE_LAYOUT` overrides the default;
    - NVFP4 core K/V (the target's or the draft's) has two head slots (K and
      V), which the kernel-block view of a packed row cannot split
      (`map_kv_cache_to_kernel_blocks`);
    - PP: a stage's row holds only its own SDSA layers, which may not fit the
      GDP states the block is sized for;
    - DCP: the kernel-page slots come from global positions, which a DCP
      rank's local block table does not address;
    - HiSparse: it owns the grouping (and refuses SdsaKVCacheGrouping anyway);
    - a KV connector that asks for another layout gets it (NIXL and
      OffloadingConnector ask for `LBHNC`).
    Models without both SDSA and GDP layers have nothing to pack.
    """
    num_sdsa, num_gdp = num_sdsa_and_gdp_layers(vllm_config)
    if not (num_sdsa and num_gdp):
        return False
    cache_config = vllm_config.cache_config
    if cache_config.kv_cache_layout is not None:
        return cache_config.get_resolved_kv_cache_layout() == KVCacheLayout.BLHNC
    requested = envs.VLLM_KV_CACHE_LAYOUT
    if requested is not None and _layout_from_name(requested) != KVCacheLayout.BLHNC:
        return False
    spec_config = vllm_config.speculative_config
    draft_dtype = spec_config.kv_cache_dtype if spec_config is not None else None
    if "nvfp4" in (cache_config.cache_dtype, draft_dtype):
        return _fall_back("NVFP4 core K/V keeps K and V in two head slots")
    parallel_config = vllm_config.parallel_config
    if parallel_config.pipeline_parallel_size > 1:
        return _fall_back("a PP stage's row holds only some SDSA layers")
    if parallel_config.decode_context_parallel_size > 1:
        return _fall_back("DCP shards the positions its kernel-page slots need")
    if vllm_config.attention_config.hisparse_config is not None:
        return _fall_back("HiSparse lays out its own KV cache")
    if requested is not None:
        return True
    if vllm_config.kv_transfer_config is not None:
        from vllm.distributed.kv_transfer.kv_connector.utils import (
            get_kv_connector_cache_layout,
        )

        connector_layout = get_kv_connector_cache_layout(vllm_config)
        if (
            connector_layout is not None
            and _layout_from_name(connector_layout) != KVCacheLayout.BLHNC
        ):
            return _fall_back(f"the KV connector requires {connector_layout}")
    return True


def packed_block_size(
    num_sdsa: int,
    num_gdp: int,
    core_bytes_per_token: int,
    indexer_bytes_per_token: int,
    state_bytes: int,
    alignment: int,
) -> int:
    """The smallest block whose SDSA row holds a GDP group's states.

    As Kimi K3's `packed_dsa_block_size`, a row holds
    `cdiv(num_gdp, cdiv(num_gdp, num_sdsa))` states: the fewest GDP groups
    that SDSA rows can hold, with their layers spread evenly (8 states for 32
    GDP layers and 8 or 9 SDSA layers). The planner (`_get_packed_kv_cache_groups`)
    caps a GDP group at the states the unpadded row holds, so the unpadded row
    must hold them. The block is a multiple of `alignment`, which the
    platform makes whole kernel pages of every attention backend; the planner
    pads the row to whole core and indexer kernel pages (each spec's
    `block_stride_alignment`).
    """
    states_per_row = cdiv(num_gdp, cdiv(num_gdp, num_sdsa))
    row_bytes_per_token = num_sdsa * (core_bytes_per_token + indexer_bytes_per_token)
    return alignment * cdiv(
        states_per_row * state_bytes, alignment * row_bytes_per_token
    )


def indexer_bytes_per_token(vllm_config: VllmConfig) -> int:
    """Bytes per key the block is sized for: the smallest indexer format of
    the model, so the row holds its GDP states whatever each layer uses.

    The format follows `get_sdsa_config`, which needs the indexer's key
    projection for "auto", so it is read from this worker's SDSA layers. These
    may differ (e.g. an MTP head the quantization skips keeps BF16 keys), and
    the planner pads the row to every format's kernel page. Without any (no
    SDSA layer built in this process), it takes the config's explicit
    `sdsa_indexer_dtype`, else the smallest format SDSA has.
    """
    from vllm.config.vllm import get_layers_from_vllm_config
    from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaIndexerCache
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import INDEXER_FORMATS

    dtypes = {
        layer.sdsa_config.indexer_dtype
        for layer in get_layers_from_vllm_config(vllm_config, SdsaIndexerCache).values()
    }
    if not dtypes:
        config = vllm_config.model_config.hf_text_config
        dtypes = {getattr(config, "sdsa_indexer_dtype", "auto")}
    if "auto" in dtypes:
        dtypes = set(INDEXER_FORMATS)
    return min(sum(INDEXER_FORMATS[dtype][1:]) for dtype in dtypes)


def packed_sdsa_block_size(
    vllm_config: VllmConfig,
    core_bytes_per_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """`get_packed_hybrid_block_size` of Nemotron Shortcut, or None for its
    `LBHNC` layout, whose block size the platform sets from one core page.

    `state_bytes` is this TP rank's GDP state, so the block shrinks with TP:
    the SDSA caches (one replicated K/V head, and the indexer) do not shard.
    """
    if not block_outer_kv_supported(vllm_config):
        return None
    num_sdsa, num_gdp = num_sdsa_and_gdp_layers(vllm_config)
    return packed_block_size(
        num_sdsa,
        num_gdp,
        core_bytes_per_token,
        indexer_bytes_per_token(vllm_config),
        state_bytes,
        alignment,
    )
