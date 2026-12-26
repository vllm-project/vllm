# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A non-MLA drafter must not inherit an MLA-only KV cache dtype."""

import pytest
from transformers import DeepseekV3Config, LlamaConfig

from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils

pytestmark = pytest.mark.cpu_test


def _llama_config() -> LlamaConfig:
    return LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        is_causal=True,
    )


def _vllm_config(tmp_path, cache_dtype, *, draft_dtype=None, use_mla=False):
    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    _llama_config().save_pretrained(target_dir)
    if use_mla:
        DeepseekV3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_shared_experts=1,
            n_routed_experts=4,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            num_mtp_layers=1,
            kv_lora_rank=16,
            q_lora_rank=None,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
        ).save_pretrained(draft_dir)
    else:
        _llama_config().save_pretrained(draft_dir)

    target_config = ModelConfig(model=str(target_dir), skip_tokenizer_init=True)
    speculative_config = SpeculativeConfig(
        target_model_config=target_config,
        target_parallel_config=ParallelConfig(),
        model=str(draft_dir),
        method="eagle",
        num_speculative_tokens=1,
        kv_cache_dtype=draft_dtype,
    )
    config = VllmConfig(
        model_config=target_config,
        cache_config=CacheConfig(cache_dtype=cache_dtype),
        parallel_config=ParallelConfig(),
    )
    config.speculative_config = speculative_config
    return config


def test_explicit_draft_dtype_wins(tmp_path):
    config = _vllm_config(tmp_path, "fp8_ds_mla", draft_dtype="bfloat16")
    assert dflash_utils._draft_cache_config(config).cache_dtype == "bfloat16"


@pytest.mark.parametrize("dtype", ["fp8_ds_mla", "nvfp4_ds_mla"])
def test_non_mla_drafter_drops_inherited_mla_only_dtype(tmp_path, dtype):
    config = _vllm_config(tmp_path, dtype)
    assert not config.speculative_config.draft_model_config.use_mla
    assert dflash_utils._draft_cache_config(config).cache_dtype == "auto"


@pytest.mark.parametrize("dtype", ["fp8_ds_mla", "nvfp4_ds_mla"])
def test_mla_drafter_keeps_inherited_dtype(tmp_path, dtype):
    config = _vllm_config(tmp_path, dtype, use_mla=True)
    assert config.speculative_config.draft_model_config.use_mla
    assert dflash_utils._draft_cache_config(config).cache_dtype == dtype


@pytest.mark.parametrize("dtype", ["auto", "fp8", "bfloat16"])
def test_non_mla_drafter_keeps_shareable_dtype(tmp_path, dtype):
    config = _vllm_config(tmp_path, dtype)
    assert dflash_utils._draft_cache_config(config).cache_dtype == dtype
