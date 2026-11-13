# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An engine's KV compatibility identity.

Engines with equal identities that run the same vLLM and Transformers versions
compute the same KV bytes for the same token ids, up to floating-point rounding
order, so they can exchange KV cache blocks. The identity covers the target model
only: draft model KV is checked by the connectors that transfer it.
"""

from dataclasses import dataclass

from vllm.config import VllmConfig
from vllm.config.utils import hash_factors, normalize_value
from vllm.model_executor.model_loader.checkpoint_digest import path_checkpoint_digest

# Compile factors that do not change the KV bytes. Fields added to the configs
# later are part of the identity until listed here.
MODEL_FACTORS_OUTSIDE_KV = frozenset(
    {
        # The checkpoint is identified by its content, in the weights part.
        "model",
        "model_weights",
        "revision",
        "allow_deprecated_quantization",
        "max_logprobs",
        "enable_prompt_embeds",
        "enable_sleep_mode",
        "sleep_preserve_parameter_names",
        "sleep_mode_backend",
        "sleep_mode_offload_cudagraph",
        "enable_nccl_comm_suspend",
        "enable_cumem_allocator",
        "renderer_num_workers",
        # Multimodal KV consumers turn it on to accept embedding inputs.
        "mm_enable_mm_embeds",
    }
)
# Block size and layout place the KV bytes without changing them. NIXL checks
# both, and offloading keeps files apart by block size, direct pages by layout
# and canonical pages by format.
CACHE_FACTORS_OUTSIDE_KV = frozenset(
    {
        "block_size",
        "kv_cache_layout",
        "mamba_block_size",
        "replayssm_buffer_len",
        "kv_offloading_size",
        "kv_offloading_backend",
    }
)
# Kernel selection, tuning and work partitioning change only rounding order, and
# HiSparse only where the KV lives.
ATTENTION_FACTORS_OUTSIDE_KV = frozenset(
    {
        "backend",
        "backend_per_kind",
        "minimax_m3_msa_decode_backend",
        "flash_attn_version",
        "flash_attn_max_num_splits_for_cuda_graph",
        "tokenspeed_mla_min_split_kv",
        "tq_max_kv_splits_for_cuda_graph",
        "use_trtllm_attention",
        "mla_prefill_backend",
        "trtllm_ragged_backend",
        "indexer_decode_cp",
        "minimax_m3_indexer_cp",
        "sparse_mla_shard_q",
        "sparse_mla_shard_q_min_tokens",
        "sparse_mla_force_mqa",
        "sparse_mla_prefill_workspace_factor",
        "hisparse_config",
        "flex_attn_block_m",
        "flex_attn_block_n",
        "flex_attn_q_block_size",
        "flex_attn_kv_block_size",
    }
)


@dataclass(frozen=True)
class KVIdentity:
    digest: str
    components: dict[str, str]


def kv_config_factors(vllm_config: VllmConfig) -> dict[str, object]:
    model_config = vllm_config.model_config
    model_factors = model_config.compile_factors()
    cache_factors = vllm_config.cache_config.compile_factors()
    attention_factors = vllm_config.attention_config.compile_factors()
    model = {
        k: v for k, v in model_factors.items() if k not in MODEL_FACTORS_OUTSIDE_KV
    }
    # Every HF config value counts, defaults included, except the running
    # Transformers version and the path the config was loaded from.
    for key in ("hf_config", "hf_text_config"):
        values = getattr(model_config, key).to_dict()
        values.pop("transformers_version")
        values.pop("_name_or_path", None)
        model[key] = normalize_value(values)
    return {
        "model": model,
        "cache": {
            k: v for k, v in cache_factors.items() if k not in CACHE_FACTORS_OUTSIDE_KV
        },
        "attention": {
            k: v
            for k, v in attention_factors.items()
            if k not in ATTENTION_FACTORS_OUTSIDE_KV
        },
    }


def kv_config_digest(vllm_config: VllmConfig) -> str:
    """Digest the configuration before the model is loaded: memory auto-fit
    lowers `max_model_len` afterwards without changing the KV of the model."""
    return hash_factors(kv_config_factors(vllm_config))


def compute_kv_identity(
    vllm_config: VllmConfig,
    config_digest: str,
    checkpoint_digests: list[dict[str, str] | None],
) -> KVIdentity:
    """Compute the identity from the checkpoint digest workers report.

    Rank 0 reports it; without a report, the weights are identified by the
    model path and resolved revision.
    """
    weights = next(
        (digest for digest in checkpoint_digests if digest is not None), None
    ) or path_checkpoint_digest(vllm_config.model_config, vllm_config.load_config)

    components = {
        "weights": weights["weights"],
        "config": config_digest,
        # TODO: add a digest of the vLLM and Transformers code that computes the KV.
    }
    digest_factors: dict[str, object] = dict(components)
    digest = hash_factors(digest_factors)
    # Informational only: a Hub-cached checkpoint and a hashed local copy of
    # the same files have equal identities.
    components["weights_source"] = weights["weights_source"]
    return KVIdentity(digest=digest, components=components)
