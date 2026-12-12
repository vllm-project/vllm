# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end multi-GPU correctness tests for multi-module MTP with PCP/DCP."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tests.utils import create_new_process_for_each_test, multi_gpu_test
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.platforms import current_platform


def _build_tiny_deepseek_mtp3(out_dir: Path, *, sparse: bool) -> None:
    """Create a tiny deterministic DeepseekV3/V32 checkpoint with 3 MTP layers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg: dict = {
        "architectures": [
            "DeepseekV32ForCausalLM" if sparse else "DeepseekV3ForCausalLM"
        ],
        "model_type": "deepseek_v32" if sparse else "deepseek_v3",
        "vocab_size": 256,
        "hidden_size": 256,
        "intermediate_size": 512,
        "moe_intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 3,
        "num_attention_heads": 64 if sparse else 16,
        "num_key_value_heads": 64 if sparse else 16,
        "kv_lora_rank": 512,
        "q_lora_rank": 256,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "first_k_dense_replace": 1,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    if sparse:
        cfg.update({"index_n_heads": 64, "index_head_dim": 128, "index_topk": 512})
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    g = torch.Generator().manual_seed(42)

    def rand(shape: tuple[int, ...], scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(
            torch.bfloat16
        )

    v_size, h_size = cfg["vocab_size"], cfg["hidden_size"]
    inter, moe_inter = cfg["intermediate_size"], cfg["moe_intermediate_size"]
    n_heads, q_lora, kv_lora = (
        cfg["num_attention_heads"],
        cfg["q_lora_rank"],
        cfg["kv_lora_rank"],
    )
    qk_nope, qk_rope, v_dim = (
        cfg["qk_nope_head_dim"],
        cfg["qk_rope_head_dim"],
        cfg["v_head_dim"],
    )
    n_experts = cfg["n_routed_experts"]
    n_layers, n_mtp = cfg["num_hidden_layers"], cfg["num_nextn_predict_layers"]

    # Structured embeddings + lm_head so target predicts deterministic tokens
    # while MTP layers achieve real partial acceptance (mixed rejection counts).
    emb = torch.nn.functional.normalize(
        torch.randn((v_size, h_size), generator=g, dtype=torch.float32), dim=-1
    )
    lm_head = (
        torch.roll(emb, shifts=-1, dims=0) * 1.2
        + torch.randn((v_size, h_size), generator=g, dtype=torch.float32) * 0.12
    )
    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": emb.to(torch.bfloat16),
        "model.norm.weight": torch.ones(h_size, dtype=torch.bfloat16),
        "lm_head.weight": lm_head.to(torch.bfloat16),
    }

    def add_layer(layer_idx: int, is_dense: bool, resid_scale: float) -> None:
        p = f"model.layers.{layer_idx}"
        sd[f"{p}.input_layernorm.weight"] = torch.ones(h_size, dtype=torch.bfloat16)
        sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(
            h_size, dtype=torch.bfloat16
        )
        attn = f"{p}.self_attn"
        sd[f"{attn}.q_a_proj.weight"] = rand((q_lora, h_size), resid_scale)
        sd[f"{attn}.q_a_layernorm.weight"] = torch.ones(q_lora, dtype=torch.bfloat16)
        sd[f"{attn}.q_b_proj.weight"] = rand(
            (n_heads * (qk_nope + qk_rope), q_lora), resid_scale
        )
        sd[f"{attn}.kv_a_proj_with_mqa.weight"] = rand(
            (kv_lora + qk_rope, h_size), resid_scale
        )
        sd[f"{attn}.kv_a_layernorm.weight"] = torch.ones(kv_lora, dtype=torch.bfloat16)
        sd[f"{attn}.kv_b_proj.weight"] = rand(
            (n_heads * (qk_nope + v_dim), kv_lora), resid_scale
        )
        sd[f"{attn}.o_proj.weight"] = rand((h_size, n_heads * v_dim), resid_scale)
        if sparse:
            idx_h, idx_d = cfg["index_n_heads"], cfg["index_head_dim"]
            sd[f"{attn}.indexer.wq_b.weight"] = rand((idx_h * idx_d, q_lora), 0.02)
            sd[f"{attn}.indexer.wk.weight"] = rand((idx_d, h_size), 0.02)
            sd[f"{attn}.indexer.weights_proj.weight"] = rand((idx_h, h_size), 0.02)
            sd[f"{attn}.indexer.k_norm.weight"] = torch.ones(idx_d, dtype=torch.float32)
            sd[f"{attn}.indexer.k_norm.bias"] = torch.zeros(idx_d, dtype=torch.float32)
        if is_dense:
            sd[f"{p}.mlp.gate_proj.weight"] = rand((inter, h_size), resid_scale)
            sd[f"{p}.mlp.up_proj.weight"] = rand((inter, h_size), resid_scale)
            sd[f"{p}.mlp.down_proj.weight"] = rand((h_size, inter), resid_scale)
        else:
            sd[f"{p}.mlp.gate.weight"] = rand((n_experts, h_size), 0.05)
            sd[f"{p}.mlp.gate.e_score_correction_bias"] = torch.zeros(
                n_experts, dtype=torch.float32
            )
            sd[f"{p}.mlp.shared_experts.gate_proj.weight"] = rand(
                (moe_inter, h_size), resid_scale
            )
            sd[f"{p}.mlp.shared_experts.up_proj.weight"] = rand(
                (moe_inter, h_size), resid_scale
            )
            sd[f"{p}.mlp.shared_experts.down_proj.weight"] = rand(
                (h_size, moe_inter), resid_scale
            )
            for e in range(n_experts):
                ep = f"{p}.mlp.experts.{e}"
                sd[f"{ep}.gate_proj.weight"] = rand((moe_inter, h_size), resid_scale)
                sd[f"{ep}.up_proj.weight"] = rand((moe_inter, h_size), resid_scale)
                sd[f"{ep}.down_proj.weight"] = rand((h_size, moe_inter), resid_scale)

    for i in range(n_layers):
        add_layer(i, is_dense=(i < cfg["first_k_dense_replace"]), resid_scale=0.004)

    eye = torch.eye(h_size, dtype=torch.float32)
    for k in range(n_mtp):
        idx = n_layers + k
        p = f"model.layers.{idx}"
        sd[f"{p}.enorm.weight"] = torch.ones(h_size, dtype=torch.bfloat16)
        sd[f"{p}.hnorm.weight"] = torch.ones(h_size, dtype=torch.bfloat16)
        eh = torch.zeros((h_size, 2 * h_size), dtype=torch.float32)
        eh[:, :h_size] = eye * (0.95 - 0.12 * k)
        eh[:, h_size:] = rand((h_size, h_size), 0.05 + 0.04 * k).float()
        sd[f"{p}.eh_proj.weight"] = eh.to(torch.bfloat16)
        sd[f"{p}.shared_head.norm.weight"] = torch.ones(h_size, dtype=torch.bfloat16)
        sd[f"{p}.shared_head.head.weight"] = lm_head.to(torch.bfloat16)
        add_layer(idx, is_dense=False, resid_scale=0.005 + 0.005 * k)

    save_file(sd, str(out_dir / "model.safetensors"))


def _read_spec_accepted(llm: LLM) -> tuple[int, list[int]]:
    accepted = 0
    per_pos: list[int] = []
    for metric in llm.get_metrics():
        if metric.name == "vllm:spec_decode_num_accepted_tokens":
            accepted = int(metric.value)
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            per_pos = [int(v) for v in metric.values]
    return accepted, per_pos


_SUPPORTS_SPARSE_MLA = current_platform.is_device_capability_family(
    90
) or current_platform.is_device_capability_family(100)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    ("dcp_size", "sparse"),
    [
        pytest.param(1, False, id="pcp2_dcp1_dense_mla"),
        pytest.param(
            2,
            True,
            id="pcp2_dcp2_sparse_mla",
            marks=pytest.mark.skipif(
                not _SUPPORTS_SPARSE_MLA,
                reason="MRV2 PCP+DCP sparse MLA requires Hopper/Blackwell (SM90+).",
            ),
        ),
    ],
)
@create_new_process_for_each_test()
def test_pcp_multi_module_mtp_parity_and_prefix_cache(
    tmp_path: Path, dcp_size: int, sparse: bool
) -> None:
    """Multi-module MTP under PCP (and PCP+DCP) with prefix caching enabled
    must match MTP=0 greedy tokens exactly with nonzero draft acceptance."""
    ckpt = tmp_path / ("tiny_dsv32_mtp3" if sparse else "tiny_dsv3_mtp3")
    _build_tiny_deepseek_mtp3(ckpt, sparse=sparse)

    shared_prefix = [((i * 7 + 3) % 250) + 1 for i in range(64)]
    round1_prompts = [
        TokensPrompt(prompt_token_ids=shared_prefix + [10, 20, 30, 40]),
        TokensPrompt(prompt_token_ids=[((i * 5 + 1) % 250) + 1 for i in range(96)]),
    ]
    # Round 2 reuses shared_prefix to exercise continued prefill (cache hit).
    round2_prompts = [
        TokensPrompt(
            prompt_token_ids=shared_prefix
            + [((i * 3 + 11) % 250) + 1 for i in range(48)]
        ),
        TokensPrompt(prompt_token_ids=shared_prefix + [99, 100, 101, 102]),
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=20, ignore_eos=True, seed=0)

    def run_arm(num_spec: int) -> tuple[list[list[int]], int, list[int]]:
        kwargs: dict = dict(
            model=str(ckpt),
            dtype="bfloat16",
            tensor_parallel_size=1,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=dcp_size,
            max_model_len=1024,
            gpu_memory_utilization=0.35,
            enable_prefix_caching=True,
            disable_log_stats=False,
            skip_tokenizer_init=True,
            seed=0,
            compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        )
        if sparse:
            kwargs["kv_cache_dtype"] = "fp8_ds_mla"
        if num_spec > 0:
            spec_cfg: dict = {"method": "mtp", "num_speculative_tokens": num_spec}
            if sparse:
                spec_cfg["index_share_for_mtp_iteration"] = False
            kwargs["speculative_config"] = spec_cfg
        llm = LLM(**kwargs)
        try:
            if num_spec > 0:
                sc = llm.llm_engine.vllm_config.speculative_config
                assert sc is not None and sc.use_multi_module_mtp()
                assert sc.num_mtp_modules() == num_spec
            outs1 = llm.generate(round1_prompts, sp, use_tqdm=False)
            outs2 = llm.generate(round2_prompts, sp, use_tqdm=False)
            tokens = [list(o.outputs[0].token_ids) for o in (outs1 + outs2)]
            accepted, per_pos = _read_spec_accepted(llm) if num_spec > 0 else (0, [])
            return tokens, accepted, per_pos
        finally:
            del llm
            cleanup_dist_env_and_memory()

    ref_tokens, _, _ = run_arm(num_spec=0)
    mtp_tokens, accepted, per_pos = run_arm(num_spec=3)

    assert mtp_tokens == ref_tokens
    assert accepted > 0
    assert len(per_pos) == 3 and per_pos[0] > 0
