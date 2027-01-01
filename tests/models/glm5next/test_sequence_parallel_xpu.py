# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-GPU XPU test for GLM 5.3 Flash Next residual sequence parallelism."""

import pytest
from transformers import Glm5NextTextConfig

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform
from vllm.utils.import_utils import mayiuse_deepklox

pytestmark = pytest.mark.skipif(
    not (current_platform.is_xpu() and mayiuse_deepklox()),
    reason="Requires an Xe3P XPU with DeepKLOX",
)


def _save_tiny_config(tmp_path) -> None:
    # Dense MLP + KDA (0), KDA + MoE (1, 2), sparse MLA + MoE (3).
    config = Glm5NextTextConfig(
        hidden_size=1024,
        intermediate_size=2048,
        moe_intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=16,
        linear_num_heads=16,
        n_routed_experts=16,
        num_experts_per_tok=4,
        index_topk=128,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        layer_types=["linear_attention"] * 3 + ["indexed_attention"],
        indexer_types=["full"] * 4,
        max_position_embeddings=4096,
        mhc=True,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        mla_use_nope=True,
        indexer_rope_interleave=False,
        num_nextn_predict_layers=0,
        architectures=["Glm5NextForCausalLM"],
        dtype="bfloat16",
    )
    config.save_pretrained(tmp_path)


def _extract_logprob_outputs(request_outputs):
    results = []
    for req_out in request_outputs:
        completion = req_out.outputs[0]
        logprobs = [
            {tok_id: lp.logprob for tok_id, lp in step_lps.items()}
            for step_lps in (completion.logprobs or [])
        ]
        results.append((list(completion.token_ids), "", logprobs))
    return results


@multi_gpu_test(num_gpus=2)
def test_xpu_glm5next_sp_matches_tp_generation(tmp_path, vllm_runner, monkeypatch):
    """TP=2 + HC-SP matches plain TP across SP-active chunks (even and
    odd lengths with padding) and the small-batch fallback."""
    from vllm import SamplingParams

    _save_tiny_config(tmp_path)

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
