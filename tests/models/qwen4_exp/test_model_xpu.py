# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from tests.utils import multi_gpu_test
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Requires Intel XPU"
)


def _save_config(path, num_speculative_tokens: int) -> None:
    """Save a four-layer Qwen4 MoE config, with an MTP layer if drafting."""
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
        mtp_num_hidden_layers=1 if num_speculative_tokens else 0,
        mtp={"hybrid": True},
        max_position_embeddings=256,
    )
    Qwen4ExpConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=text_config.to_dict(),
    ).save_pretrained(path)


@pytest.mark.parametrize(
    ("kv_cache_dtype", "enforce_eager", "num_speculative_tokens"),
    [
        ("auto", True, 0),
        ("bfloat16", False, 0),
        ("nvfp4", False, 2),
    ],
    ids=["bf16-eager", "bf16-graphs", "nvfp4-graphs-mtp-smoke"],
)
def test_xpu_dummy_prefill_decode_preserves_request_state(
    tmp_path,
    vllm_runner,
    enable_pickle,
    kv_cache_dtype: str,
    enforce_eager: bool,
    num_speculative_tokens: int,
):
    """Exercise GDN, PLE and QSA across repeated batched prefill/decode requests
    on the XPU model, with BF16 and NVFP4 KV caches, with and without graphs.
    The MTP case is a drafting smoke test: dummy weights accept nothing, so it
    checks that the XPU MTP path drafts and keeps the request state."""
    from vllm import SamplingParams
    from vllm.v1.metrics.reader import Counter

    _save_config(tmp_path, num_speculative_tokens)
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        dtype="bfloat16",
        language_model_only=True,
        skip_tokenizer_init=True,
        kv_cache_dtype=kv_cache_dtype,
        enforce_eager=enforce_eager,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_model_len=256,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        kv_cache_memory_bytes=128 * 1024**2,
        speculative_config=(
            {"method": "mtp", "num_speculative_tokens": num_speculative_tokens}
            if num_speculative_tokens
            else None
        ),
        disable_log_stats=False,
        seed=0,
    ) as runner:
        modules = runner.llm.apply_model(lambda model: type(model).__module__)
        assert all(m.startswith("vllm.models.qwen4_exp.xpu.") for m in modules)
        prompts = [{"prompt_token_ids": list(range(2, n + 2))} for n in (5, 37)]
        params = SamplingParams(
            temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
        )
        first = runner.llm.generate(prompts, params)
        second = runner.llm.generate(prompts, params)
        first_ids = [result.outputs[0].token_ids for result in first]
        second_ids = [result.outputs[0].token_ids for result in second]
        assert all(len(ids) == 4 for ids in first_ids)
        assert second_ids == first_ids
        if num_speculative_tokens:
            metrics = {m.name: m for m in runner.llm.get_metrics()}
            num_drafts = metrics["vllm:spec_decode_num_drafts"]
            assert isinstance(num_drafts, Counter)
            assert num_drafts.value > 0


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("num_speculative_tokens", [0, 2], ids=["base", "mtp"])
def test_xpu_batch_sharded_sampling(tmp_path, vllm_runner, num_speculative_tokens: int):
    """Batch-sharded sampling reads the target logits through the served model's
    `compute_logits_local` and generates the tokens of the all-gather path."""
    from vllm import SamplingParams

    _save_config(tmp_path, num_speculative_tokens)
    # Three requests on two ranks, so the ranks exchange uneven row counts.
    prompts = [{"prompt_token_ids": list(range(2, n + 2))} for n in (5, 37, 11)]
    params = SamplingParams(
        temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
    )
    outputs = []
    for sharded in (False, True):
        with vllm_runner(
            str(tmp_path),
            load_format="dummy",
            dtype="bfloat16",
            language_model_only=True,
            skip_tokenizer_init=True,
            tensor_parallel_size=2,
            enable_batch_sharded_sampling=sharded,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            max_model_len=256,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            kv_cache_memory_bytes=128 * 1024**2,
            speculative_config=(
                {"method": "mtp", "num_speculative_tokens": num_speculative_tokens}
                if num_speculative_tokens
                else None
            ),
            seed=0,
        ) as runner:
            results = runner.llm.generate(prompts, params)
            outputs.append([result.outputs[0].token_ids for result in results])
    assert all(len(ids) == 4 for ids in outputs[0])
    assert outputs[1] == outputs[0]
