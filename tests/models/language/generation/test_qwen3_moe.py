# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM


@pytest.mark.core_model
@pytest.mark.parametrize("bias_case", ["disabled", "present", "missing"])
def test_qwen3_moe_attention_output_bias(
    tmp_path, vllm_runner, bias_case, monkeypatch, request
):
    config = Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=128,
        attention_bias=bias_case != "disabled",
    )
    model = Qwen3MoeForCausalLM(config)
    # The residual selects token 2. Only o_proj.bias can flip it to token 3.
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.model.embed_tokens.weight[1, 0] = 1
        model.model.norm.weight.fill_(1)
        model.lm_head.weight[2, 0] = 1
        model.lm_head.weight[3, 1] = 1
        if bias_case == "present":
            model.model.layers[0].self_attn.o_proj.bias[1] = 2
        elif bias_case == "missing":
            model.model.layers[0].self_attn.o_proj.bias = None
    model.save_pretrained(tmp_path)

    if bias_case == "missing":
        # Fill uninitialized memory with NaNs even if the allocator returns zeros.
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        monkeypatch.setattr(
            torch.utils.deterministic, "fill_uninitialized_memory", True
        )
        mode = torch.get_deterministic_debug_mode()
        request.addfinalizer(lambda: torch.set_deterministic_debug_mode(mode))
        torch.set_deterministic_debug_mode("warn")

    with vllm_runner(
        str(tmp_path),
        model_impl="vllm",
        skip_tokenizer_init=True,
        enforce_eager=True,
        kernel_config={"moe_backend": "triton", "enable_jit_warmup": False},
        max_model_len=16,
        max_num_seqs=1,
        kv_cache_memory_bytes=16 << 20,
    ) as runner:
        tokens, _ = runner.generate_greedy([[1]], max_tokens=1)[0]
    assert tokens[-1] == (3 if bias_case == "present" else 2)
