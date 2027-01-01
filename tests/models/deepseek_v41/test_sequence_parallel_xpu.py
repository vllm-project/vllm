# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-GPU XPU tests for DeepSeek-V4.1 HC sequence parallelism."""

import json

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Requires Intel XPU"
)


# Engram builds its compressed vocab from the real tokenizer.
_TOKENIZER = "deepseek-ai/DeepSeek-V4.1-Flash"


def _save_tiny_deepseek_v41_config(tmp_path) -> None:
    # 5 layers with compress_ratios=[0, 0, 2, 1, 0] exercise:
    # - SWA-only layers (fused AgGemm on fused_wqa_wkv + GemmRs on wo_b)
    # - the KV-source layer with compressor+indexer (one sp_all_gather)
    # - an Engram layer (full-token Engram between sharded layers)
    # - decoder replay layers after the last KV source
    text_config = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "candidate_block_size": 8,
        "candidate_source_layer_id": -1,
        "candidate_topk_blocks": 0,
        "compress_ratios": [0, 0, 2, 1, 0],
        "compress_rope_theta": 160000,
        "engram_compressed_vocab_size": 99092,
        "engram_head_dim": 64,
        "engram_layer_ids": [1],
        "engram_max_ngram_size": 3,
        "engram_n_heads": 2,
        "engram_num_embeddings": [4099],
        "engram_pad_token_id": 2,
        "engram_vocab_size": 256,
        "hc_eps": 1e-6,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "head_dim": 512,
        "hidden_act": "silu",
        "hidden_size": 512,
        "index_head_dim": 128,
        "index_n_heads": 8,
        "index_source_layer_ids": [2],
        "index_topk": 32,
        "initializer_range": 0.02,
        "kv_source_layer_ids": [2, 3],
        "max_position_embeddings": 512,
        "model_type": "deepseek_v41_text",
        "moe_intermediate_size": 256,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 16,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 5,
        "num_key_value_heads": 1,
        "num_nextn_predict_layers": 0,
        "o_groups": 4,
        "o_lora_rank": 256,
        "q_lora_rank": 256,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 10000,
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 65536,
        },
        "routed_scaling_factor": 1.5,
        "scoring_func": "sqrtsoftplus",
        "sliding_window": 128,
        "swiglu_limit": 10.0,
        "tie_word_embeddings": False,
        "topk_method": "noaux_tc",
        "use_cache": True,
        "vocab_size": 129280,
    }
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": text_config,
        "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 0},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))


def _extract_logprob_outputs(request_outputs):
    results = []
    for req_out in request_outputs:
        completion = req_out.outputs[0]
        token_ids = list(completion.token_ids)
        logprobs = [
            {tok_id: lp.logprob for tok_id, lp in step_lps.items()}
            for step_lps in (completion.logprobs or [])
        ]
        results.append((token_ids, "", logprobs))
    return results


def _sp_and_replay(model):
    return model.model.use_hc_sequence_parallel, model.decoder_replay_layers is not None


@multi_gpu_test(num_gpus=2)
def test_xpu_v41_hc_sp_matches_tp_generation(tmp_path, vllm_runner, monkeypatch):
    """TP=2 + HC-SP matches plain TP across SP-active chunks (even and odd
    lengths with padding) and dynamic small-batch fallback."""
    from vllm import SamplingParams

    _save_tiny_deepseek_v41_config(tmp_path)
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "64")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    # After the first chunk, 67 + 171 + 17 rows need both padding and replay.
    prompts = [
        {"prompt_token_ids": [2 + (i % 200) for i in range(n)]} for n in (323, 171, 17)
    ]
    params = SamplingParams(
        temperature=0,
        max_tokens=4,
        logprobs=5,
        ignore_eos=True,
        detokenize=False,
    )

    outputs_by_mode = {}
    for enable_hc_sp in (False, True):
        with vllm_runner(
            str(tmp_path),
            tokenizer_name=_TOKENIZER,
            load_format="dummy",
            dtype="bfloat16",
            skip_tokenizer_init=True,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            enable_hc_sp=enable_hc_sp,
            block_size=128,
            max_model_len=512,
            max_num_seqs=4,
            max_num_batched_tokens=256,
            kv_cache_memory_bytes=128 * 1024**2,
            seed=0,
        ) as runner:
            assert runner.apply_model(_sp_and_replay) == [(enable_hc_sp, True)] * 2
            outputs_by_mode[enable_hc_sp] = _extract_logprob_outputs(
                runner.llm.generate(prompts, params)
            )

    check_logprobs_close(
        outputs_0_lst=outputs_by_mode[False],
        outputs_1_lst=outputs_by_mode[True],
        name_0="tp",
        name_1="tp_hc_sp",
        always_check_logprobs=True,
    )
