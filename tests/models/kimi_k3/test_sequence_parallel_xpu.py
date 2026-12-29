# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-GPU XPU test for Kimi-K3 residual sequence parallelism."""

import json

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Requires Intel XPU"
)


def _save_tiny_kimi_k3_config(tmp_path) -> None:
    # 6 layers: dense MLP + KDA (0, 1-3), MLA (4), KDA (5). attn-res blocks of
    # 2 layers exercise block writes; the MoE has a latent output transform.
    text_config = {
        "model_type": "kimi_linear",
        "architectures": ["KimiLinearForCausalLM"],
        "vocab_size": 163840,
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 6,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_act": "situ",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 4096,
        "attn_res_block_size": 2,
        "q_lora_rank": 512,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "linear_attn_config": {
            "full_attn_layers": [4],
            "kda_layers": [1, 2, 3, 5],
            "num_heads": 8,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "use_full_rank_gate": True,
        },
        "num_experts": 16,
        "num_experts_per_token": 4,
        "top_k": 4,
        "num_shared_experts": 2,
        "moe_intermediate_size": 512,
        "routed_expert_hidden_size": 512,
        "latent_moe_use_norm": True,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "moe_renormalize": True,
        "moe_router_activation_func": "sigmoid",
        "routed_scaling_factor": 1.0,
        "use_grouped_topk": True,
        "num_expert_group": 1,
        "topk_group": 1,
        "num_nextn_predict_layers": 0,
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "pad_token_id": 163839,
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
    }
    vision_config = {
        "model_type": "kimi_k3_vision",
        "vt_num_hidden_layers": 1,
        "vt_hidden_size": 1024,
        "vt_intermediate_size": 4096,
        "vt_num_attention_heads": 12,
        "mm_hidden_size": 1024,
        "text_hidden_size": 1024,
        "patch_size": 14,
        "merge_kernel_size": [2, 2],
    }
    cfg = {
        "architectures": ["KimiK3ForConditionalGeneration"],
        "model_type": "kimi_k3",
        "dtype": "bfloat16",
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "pad_token_id": 163839,
        "tie_word_embeddings": False,
        "text_config": text_config,
        "vision_config": vision_config,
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


@multi_gpu_test(num_gpus=2)
def test_xpu_kimi_k3_sp_matches_tp_generation(tmp_path, vllm_runner, monkeypatch):
    """TP=2 + HC-SP matches plain TP across SP-active chunks (even and
    odd lengths with padding) and the small-batch fallback."""
    from vllm import SamplingParams

    _save_tiny_kimi_k3_config(tmp_path)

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
    # 64 shards the chunks of the long prompt only.
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "64")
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
            enable_hc_sp=enable_hc_sp,
            distributed_executor_backend="mp",
            max_model_len=512,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            kv_cache_memory_bytes=256 * 1024**2,
            seed=0,
        ) as runner:
            outputs_by_mode[enable_hc_sp] = _extract_logprob_outputs(
                runner.llm.generate(prompts, params)
            )

    check_logprobs_close(
        outputs_0_lst=outputs_by_mode[False],
        outputs_1_lst=outputs_by_mode[True],
        name_0="tp",
        name_1="tp_sp",
        always_check_logprobs=True,
    )
