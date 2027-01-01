# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-GPU XPU tests for DeepSeek-V4 HC and MoE sequence parallelism."""

import json

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Requires Intel XPU"
)


def _save_tiny_deepseek_v4_config(tmp_path) -> None:
    # 3 layers with compress_ratios=[0, 4, 0] and num_hash_layers=1 exercise:
    # - SWA-only layers (fused AgGemm on fused_wqa_wkv + GemmRs on wo_b)
    # - compressor+indexer layer (single sp_all_gather + GemmRs on wo_b)
    # - hash MoE (full input_ids in TP-only SP)
    cfg = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "expert_dtype": "fp4",
        "hc_eps": 1e-6,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "head_dim": 512,
        "hidden_act": "silu",
        "hidden_size": 512,
        "index_head_dim": 128,
        "index_n_heads": 8,
        "index_topk": 32,
        "initializer_range": 0.02,
        "max_position_embeddings": 512,
        "model_type": "deepseek_v4",
        "moe_intermediate_size": 256,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 16,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 3,
        "num_hash_layers": 1,
        "num_key_value_heads": 1,
        "num_nextn_predict_layers": 0,
        "o_groups": 4,
        "o_lora_rank": 256,
        "q_lora_rank": 256,
        "qk_rope_head_dim": 64,
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        },
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "rope_theta": 10000,
            "rope_type": "yarn",
        },
        "routed_scaling_factor": 1.5,
        "scoring_func": "sqrtsoftplus",
        "sliding_window": 128,
        "swiglu_limit": 10.0,
        "tie_word_embeddings": False,
        "topk_method": "noaux_tc",
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "vocab_size": 256,
        "compress_rope_theta": 160000,
        "compress_ratios": [0, 4, 0],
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


def _hc_sp_enabled(model) -> bool:
    return model.model.use_hc_sequence_parallel


@multi_gpu_test(num_gpus=2)
def test_xpu_hc_sp_matches_tp_generation(tmp_path, vllm_runner, monkeypatch):
    """TP=2 + HC-SP matches plain TP across SP-active chunks (even and odd
    lengths with padding) and dynamic small-batch fallback."""
    from vllm import SamplingParams

    _save_tiny_deepseek_v4_config(tmp_path)
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "64")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    prompts = [
        {"prompt_token_ids": [2 + (i % 200) for i in range(n)]} for n in (195, 17)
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
            load_format="dummy",
            dtype="bfloat16",
            skip_tokenizer_init=True,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            enable_hc_sp=enable_hc_sp,
            block_size=256,
            max_model_len=512,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            kv_cache_memory_bytes=128 * 1024**2,
            seed=0,
        ) as runner:
            assert runner.apply_model(_hc_sp_enabled) == [enable_hc_sp] * 2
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
