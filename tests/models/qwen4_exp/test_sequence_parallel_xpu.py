# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-GPU XPU tests for Qwen4Exp HC sequence parallelism."""

import pytest
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Requires Intel XPU"
)


def _save_tiny_qwen4_config(tmp_path, *, mtp_layers: int = 0) -> None:
    text_config = Qwen4ExpTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=32,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        output_gate_type="silu",
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        eos_token_id=1,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[2],
        ple_embed_dim=256,
        ngram_vocab_size_base=101,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=32,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        mtp_num_hidden_layers=mtp_layers,
        mtp={"hybrid": True},
        max_position_embeddings=512,
    )
    Qwen4ExpConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=text_config.to_dict(),
    ).save_pretrained(tmp_path)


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
def test_xpu_hc_sp_matches_tp_generation(tmp_path, vllm_runner, monkeypatch):
    """TP=2 + HC-SP matches plain TP across SP-active chunks (even and odd
    lengths with padding) and dynamic small-batch fallback (short prompt and
    decode steps)."""
    from vllm import SamplingParams

    _save_tiny_qwen4_config(tmp_path)
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "64")

    # 195 tokens splits under max_num_batched_tokens=128 into a 128-token
    # chunk (SP active) + a 67-token odd-length chunk (SP active with padding)
    # + decode steps (SP fallback). 17 tokens stays below the SP threshold.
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
            language_model_only=True,
            skip_tokenizer_init=True,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
            enable_hc_sp=enable_hc_sp,
            max_model_len=512,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            kv_cache_memory_bytes=128 * 1024**2,
            seed=0,
        ) as runner:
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


@multi_gpu_test(num_gpus=2)
def test_xpu_hc_sp_mtp_smoke(tmp_path, vllm_runner, monkeypatch):
    """TP=2 + HC-SP + MTP runs prefill (SP active) and drafting cleanly."""
    from vllm import SamplingParams
    from vllm.v1.metrics.reader import Counter

    _save_tiny_qwen4_config(tmp_path, mtp_layers=1)
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "64")

    prompts = [{"prompt_token_ids": [2 + (i % 200) for i in range(n)]} for n in (97, 9)]
    params = SamplingParams(
        temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
    )

    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        dtype="bfloat16",
        language_model_only=True,
        skip_tokenizer_init=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_hc_sp=True,
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        kv_cache_memory_bytes=128 * 1024**2,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        disable_log_stats=False,
        seed=0,
    ) as runner:
        first = runner.llm.generate(prompts, params)
        second = runner.llm.generate(prompts, params)
        first_ids = [r.outputs[0].token_ids for r in first]
        second_ids = [r.outputs[0].token_ids for r in second]
        assert all(len(ids) == 4 for ids in first_ids)
        assert second_ids == first_ids
        metrics = {m.name: m for m in runner.llm.get_metrics()}
        num_drafts = metrics["vllm:spec_decode_num_drafts"]
        assert isinstance(num_drafts, Counter)
        assert num_drafts.value > 0
