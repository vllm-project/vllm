# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from tests.conftest import VllmRunner
from tests.utils import create_new_process_for_each_test
from vllm import SamplingParams, TokensPrompt
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig


def _make_tiny_checkpoint(model_dir: Path) -> None:
    config = KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_experts=4,
        num_experts_per_token=2,
        num_shared_experts=1,
        moe_intermediate_size=256,
        first_k_dense_replace=1,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        mla_use_nope=True,
        linear_attn_config={
            "kda_layers": [1],
            "full_attn_layers": [2],
            "num_heads": 4,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
        },
        max_position_embeddings=256,
    )
    config.save_pretrained(model_dir)
    weight_shapes = {
        "model.embed_tokens.weight": (256, 256),
        "lm_head.weight": (256, 256),
        "model.layers.0.self_attn.q_proj.weight": (512, 256),
        "model.layers.0.self_attn.k_proj.weight": (512, 256),
        "model.layers.0.self_attn.v_proj.weight": (512, 256),
        "model.layers.0.self_attn.b_proj.weight": (4, 256),
        "model.layers.0.self_attn.f_a_proj.weight": (128, 256),
        "model.layers.0.self_attn.f_b_proj.weight": (512, 128),
        "model.layers.0.self_attn.g_a_proj.weight": (128, 256),
        "model.layers.0.self_attn.g_b_proj.weight": (512, 128),
        "model.layers.0.self_attn.o_proj.weight": (256, 512),
        "model.layers.0.self_attn.q_conv1d.weight": (512, 1, 4),
        "model.layers.0.self_attn.k_conv1d.weight": (512, 1, 4),
        "model.layers.0.self_attn.v_conv1d.weight": (512, 1, 4),
        "model.layers.0.mlp.gate_proj.weight": (512, 256),
        "model.layers.0.mlp.up_proj.weight": (512, 256),
        "model.layers.0.mlp.down_proj.weight": (256, 512),
        "model.layers.1.self_attn.q_proj.weight": (1536, 256),
        "model.layers.1.self_attn.kv_a_proj_with_mqa.weight": (576, 256),
        "model.layers.1.self_attn.kv_b_proj.weight": (2048, 512),
        "model.layers.1.self_attn.o_proj.weight": (256, 1024),
        "model.layers.1.block_sparse_moe.gate.weight": (4, 256),
    }
    mlp_prefix = "model.layers.1.block_sparse_moe"
    weight_shapes.update(
        {
            f"{mlp_prefix}.{expert}.{projection}.weight": (256, 256)
            for expert in ["shared_experts", *(f"experts.{i}" for i in range(4))]
            for projection in (
                ("gate_proj", "up_proj", "down_proj")
                if expert == "shared_experts"
                else ("w1", "w2", "w3")
            )
        }
    )
    generator = torch.Generator().manual_seed(0)
    weights = {
        name: (torch.randn(shape, generator=generator) * 0.02).to(torch.bfloat16)
        for name, shape in weight_shapes.items()
    }
    norm_shapes = {
        "model.norm.weight": 256,
        "model.layers.0.self_attn.o_norm.weight": 128,
        "model.layers.1.self_attn.kv_a_layernorm.weight": 512,
        **{
            f"model.layers.{layer}.{norm}.weight": 256
            for layer in range(2)
            for norm in ("input_layernorm", "post_attention_layernorm")
        },
    }
    weights.update(
        {
            name: torch.ones(size, dtype=torch.bfloat16)
            for name, size in norm_shapes.items()
        }
    )
    weights.update(
        {
            "model.layers.0.self_attn.A_log": torch.zeros(4),
            "model.layers.0.self_attn.dt_bias": torch.zeros(512),
            f"{mlp_prefix}.gate.e_score_correction_bias": torch.zeros(4),
        }
    )
    save_file(weights, model_dir / "model.safetensors", metadata={"format": "pt"})


@create_new_process_for_each_test("spawn")
def test_kimi_linear_moe_generation(
    vllm_runner: type[VllmRunner], tmp_path: Path
) -> None:
    """Load MoE checkpoint weights and run KDA/MLA prefill and graph decode."""
    _make_tiny_checkpoint(tmp_path)
    prompts = [
        TokensPrompt(prompt_token_ids=[10, 20, 30]),
        TokensPrompt(prompt_token_ids=[40, 50, 60, 70, 80]),
    ]
    max_tokens = 4
    with vllm_runner(
        str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        max_num_seqs=2,
        max_num_batched_tokens=256,
        block_size=128,
        gpu_memory_utilization=0.15,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2],
        },
        kernel_config={"moe_backend": "triton"},
    ) as runner:
        outputs = runner.llm.generate(
            prompts,
            SamplingParams(
                temperature=0,
                max_tokens=max_tokens,
                ignore_eos=True,
                detokenize=False,
                logprobs=5,
            ),
            use_tqdm=False,
        )

    assert len(outputs) == len(prompts)
    for output in outputs:
        assert output.finished
        completion = output.outputs[0]
        assert completion.finish_reason == "length"
        assert len(completion.token_ids) == max_tokens
        assert all(0 <= token < 256 for token in completion.token_ids)
        assert completion.logprobs is not None
        assert len(completion.logprobs) == max_tokens
        for token_id, step in zip(completion.token_ids, completion.logprobs):
            assert token_id in step
            assert all(math.isfinite(logprob.logprob) for logprob in step.values())
