# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

from ...utils import (
    init_test_distributed_environment,
    spawn_new_process_for_each_test,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Requires Intel XPU"
)


@spawn_new_process_for_each_test
def test_xpu_ple_loads_rows_across_pinned_host_chunks() -> None:
    from vllm.models.qwen4_exp.xpu.pinned_host_embedding import (
        Qwen4ExpPLEChunkedEmbeddingMethod,
        Qwen4ExpPLEChunkedPinnedHostEmbedding,
    )

    init_test_distributed_environment(1, 1, 0, str(get_open_port()), local_rank=0)
    with pytest.MonkeyPatch.context() as monkeypatch, torch.device("xpu:0"):
        monkeypatch.setattr(
            Qwen4ExpPLEChunkedPinnedHostEmbedding, "MAX_CHUNK_BYTES", 32
        )
        table = Qwen4ExpPLEChunkedPinnedHostEmbedding(
            9,
            4,
            params_dtype=torch.bfloat16,
            padding_size=1,
            prefix="test.ple_embedding",
            embedding_method=Qwen4ExpPLEChunkedEmbeddingMethod(),
        )
    weight = torch.arange(36, dtype=torch.bfloat16).reshape(9, 4)
    table.weight_loader(table.weight, weight[5:], checkpoint_start=5)
    table.weight_loader(table.weight, weight[:5], checkpoint_start=0)
    table.embedding_method.process_weights_after_loading(table)
    ids = torch.tensor([[3, 4, 8, -1, 9]], device="xpu")
    expected = torch.cat((weight[[3, 4, 8]], weight.new_zeros(2, 4)))
    torch.testing.assert_close(
        table.sync_lookup(ids)[0].cpu(), expected, rtol=0, atol=0
    )


def test_xpu_dummy_prefill_decode_preserves_request_state(tmp_path, vllm_runner):
    """Exercise GDN, PLE and QSA across repeated batched prefill/decode requests."""
    from vllm import SamplingParams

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
        mtp_num_hidden_layers=0,
        mtp={"hybrid": True},
        max_position_embeddings=256,
    )
    Qwen4ExpConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=text_config.to_dict(),
    ).save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        dtype="bfloat16",
        language_model_only=True,
        skip_tokenizer_init=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_model_len=256,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        kv_cache_memory_bytes=128 * 1024**2,
        seed=0,
    ) as runner:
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
