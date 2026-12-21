# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import CohereConfig, CohereForCausalLM

from vllm import SamplingParams

_WARNINGS = (
    "Column-parallel checkpoint weight: expected 128 rows, got 130",
    "Column-parallel checkpoint weight: expected 256 rows, got 258",
)


@pytest.mark.core_model
@pytest.mark.parametrize("extra_rows", [0, 2])
def test_cohere_stacked_checkpoint_size_warning(
    tmp_path, vllm_runner, capfd, extra_rows
):
    config = CohereConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        CohereForCausalLM(config).half().save_pretrained(tmp_path)

    path = tmp_path / "model.safetensors"
    weights = load_file(path)
    prefix = "model.layers.0."
    for fused_name, shard_names in {
        "self_attn.qkv_proj.weight": (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
        ),
        "mlp.gate_up_proj.weight": (
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
        ),
    }.items():
        weight = torch.cat([weights.pop(prefix + name) for name in shard_names])
        if extra_rows:
            weight = torch.cat((weight, torch.zeros_like(weight[:extra_rows])))
        weights[prefix + fused_name] = weight
    save_file(weights, path, metadata={"format": "pt"})

    with vllm_runner(
        str(tmp_path),
        dtype="float16",
        max_model_len=64,
        enforce_eager=True,
        skip_tokenizer_init=True,
        max_num_seqs=1,
        max_num_batched_tokens=64,
        kv_cache_memory_bytes=16 << 20,
    ) as runner:
        results = runner.get_llm().generate(
            [{"prompt_token_ids": [1, 36, 19, 27]}],
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True),
            use_tqdm=False,
        )
        assert len(results[0].outputs[0].token_ids) == 1

    capture = capfd.readouterr()
    output = capture.out + capture.err
    for warning in _WARNINGS:
        assert (warning in output) == bool(extra_rows)
