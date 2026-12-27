# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math

import pytest

from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.dots3_note import Dots3NoteConfig


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA model")
def test_generates_past_the_sliding_window(vllm_runner, tmp_path):
    """Full and sliding-window layers run a chunked prefill and decode."""
    Dots3NoteConfig(
        architectures=["Dots3NoteForCausalLM"],
        vocab_size=256,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=3,
        layer_types=["full_attention", "sliding_attention", "full_attention"],
        first_k_dense_replace=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=64,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=128,
        attention_gate_type="headwise",
        apply_mla_qkv_lora_rescale=True,
        sliding_window_size=33,
        swa_num_attention_heads=4,
        swa_q_lora_rank=64,
        swa_kv_lora_rank=1024,
        swa_qk_nope_head_dim=192,
        swa_qk_rope_head_dim=64,
        swa_v_head_dim=128,
        swa_rope_theta=50000.0,
        swa_attention_gate_type="headwise",
        max_position_embeddings=512,
    ).save_pretrained(tmp_path)
    (tmp_path / "added_tokens.json").write_text(json.dumps({"<|imgpad|>": 255}))

    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        max_num_batched_tokens=128,
        enable_chunked_prefill=True,
        block_size=64,
        max_num_seqs=2,
        limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
        gpu_memory_utilization=0.3,
    ) as llm:
        [output] = llm.llm.generate(
            {"prompt_token_ids": list(range(200))},
            SamplingParams(max_tokens=8, ignore_eos=True, prompt_logprobs=0),
        )
    assert len(output.outputs[0].token_ids) == 8
    logprobs = [next(iter(p.values())).logprob for p in output.prompt_logprobs[1:]]
    assert len(logprobs) == 199 and all(map(math.isfinite, logprobs))
