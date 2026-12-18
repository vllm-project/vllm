# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 DSpark requires a BF16 target KV cache: a non-BF16 target cache
must be rejected at config parse, before any weights load. These tests drive
the real EngineArgs.create_engine_config against a config-only checkpoint
(no weights, tokenizer, or network).
"""

import json

import pytest

from vllm.engine.arg_utils import EngineArgs
from vllm.models.inkling2.speculator_config import (
    Inkling2DSparkSpeculatorConfig,
)

# A minimal Inkling2 checkpoint (config.json only, no weights or tokenizer).
# num_layer_visits = 4 + (2 - 1) * 2 = 6, so target_layer_ids ends at 6.
_INKLING2_CONFIG = {
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "dtype": "bfloat16",
    "text_config": {
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "vocab_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "local_layer_ids": [0, 3],
        "sliding_window_size": 128,
        "loop_config": {
            "core_start": 1,
            "core_end": 3,
            "num_passes": 2,
            "gate_rank": 8,
            "is_varloop": False,
        },
    },
    "mtp_config": {
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "max_position_embeddings": 4096,
        "q_bias": False,
        "o_bias": False,
        "block_size": 8,
        "markov_rank": 8,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [0, 6],
    },
}

_DSPARK = {
    "method": "dspark",
    "num_speculative_tokens": 7,
    "draft_sample_method": "probabilistic",
}


def _create_engine_config(
    tmp_path, kv_cache_dtype, speculative_config, quantization_config=None
):
    checkpoint = dict(_INKLING2_CONFIG)
    if quantization_config is not None:
        checkpoint["quantization_config"] = quantization_config
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    return EngineArgs(
        model=str(tmp_path),
        kv_cache_dtype=kv_cache_dtype,
        max_model_len=512,
        skip_tokenizer_init=True,
        speculative_config=speculative_config,
    ).create_engine_config()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "kv_cache_dtype", ["fp8", "fp8_e4m3", "fp8_e5m2", "fp8_inc", "float16"]
)
def test_dspark_rejects_non_bf16_target_cache(tmp_path, kv_cache_dtype):
    """A non-BF16 target KV cache must fail at config parse, not serve."""
    with pytest.raises(ValueError, match="Inkling2 DSpark requires a BF16 KV cache"):
        _create_engine_config(tmp_path, kv_cache_dtype, _DSPARK)


@pytest.mark.cpu_test
def test_dspark_rejects_checkpoint_derived_fp8(tmp_path):
    """`auto` resolves to the checkpoint's kv_cache_quant_algo, so a
    checkpoint-derived fp8 target cache is rejected without any CLI flag."""
    with pytest.raises(ValueError, match="Inkling2 DSpark requires a BF16 KV cache"):
        _create_engine_config(
            tmp_path,
            "auto",
            _DSPARK,
            quantization_config={
                "quant_method": "modelopt",
                "quantization": {"quant_algo": "FP8", "kv_cache_quant_algo": "fp8"},
            },
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("kv_cache_dtype", ["bfloat16", "auto"])
def test_dspark_bf16_target_cache_assembles(tmp_path, kv_cache_dtype):
    """The legal combos assemble, routed to the Inkling2 speculator, with
    the draft cache still defaulting to BF16."""
    cfg = _create_engine_config(tmp_path, kv_cache_dtype, _DSPARK)
    spec = cfg.speculative_config
    assert isinstance(spec.speculator_config, Inkling2DSparkSpeculatorConfig)
    assert spec.kv_cache_dtype == "auto"


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "speculative_config",
    [None, {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 4}],
    ids=["no-speculative", "ngram"],
)
def test_fp8_target_cache_without_dspark_assembles(tmp_path, speculative_config):
    """fp8 target KV is legal for Inkling2 without the DSpark speculator;
    the guard must not reject it (no false positive)."""
    cfg = _create_engine_config(tmp_path, "fp8", speculative_config)
    assert cfg.cache_config.cache_dtype == "fp8"


@pytest.mark.cpu_test
def test_explicit_draft_fp8_cache_still_rejected(tmp_path):
    """The existing draft-dtype guard in apply_options is unchanged: a
    non-BF16 draft override passed via speculative_config stays rejected."""
    with pytest.raises(ValueError, match="requires BF16 draft KV"):
        _create_engine_config(tmp_path, "auto", {**_DSPARK, "kv_cache_dtype": "fp8"})
