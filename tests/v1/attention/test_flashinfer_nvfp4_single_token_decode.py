# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-token decode from an NVFP4 KV cache must agree with the prefill path."""

import gc
import json
import os
import random

import pytest
import torch
from safetensors.torch import save_file

from vllm import LLM, SamplingParams

pytest.importorskip("flashinfer")

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("requires SM100/SM103", allow_module_level=True)


def _random(rows, cols, scale):
    return (torch.randn(rows, cols) * scale).to(torch.bfloat16).contiguous()


def _make_model(d, heads, kv):
    os.makedirs(d, exist_ok=True)
    h, ff, v, layers = heads * 64, 2048, 4096, 2
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": h,
        "intermediate_size": ff,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "head_dim": 64,
        "vocab_size": v,
        "max_position_embeddings": 4096,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
    }
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(config, f)

    torch.manual_seed(0)
    norm = torch.ones(h, dtype=torch.bfloat16)
    w = {
        "model.embed_tokens.weight": _random(v, h, 1.0),
        "model.norm.weight": norm,
        "lm_head.weight": _random(v, h, 2.0 / h**0.5),
    }
    for i in range(layers):
        p = f"model.layers.{i}."
        w[p + "input_layernorm.weight"] = norm.clone()
        w[p + "post_attention_layernorm.weight"] = norm.clone()
        w[p + "self_attn.q_proj.weight"] = _random(heads * 64, h, 3.0 / h**0.5)
        w[p + "self_attn.k_proj.weight"] = _random(kv * 64, h, 3.0 / h**0.5)
        w[p + "self_attn.v_proj.weight"] = _random(kv * 64, h, 1.0 / h**0.5)
        w[p + "self_attn.o_proj.weight"] = _random(h, heads * 64, 2.0 / h**0.5)
        w[p + "mlp.gate_proj.weight"] = _random(ff, h, 0.5 / h**0.5)
        w[p + "mlp.up_proj.weight"] = _random(ff, h, 0.5 / h**0.5)
        w[p + "mlp.down_proj.weight"] = _random(h, ff, 0.5 / ff**0.5)
    save_file(w, os.path.join(d, "model.safetensors"))


@pytest.mark.parametrize(("heads", "kv_heads"), [(16, 1), (64, 1), (40, 1)])
def test_nvfp4_single_token_decode_matches_prefill(tmp_path, heads, kv_heads):
    model = str(tmp_path)
    _make_model(model, heads, kv_heads)
    llm = LLM(
        model,
        skip_tokenizer_init=True,
        kv_cache_dtype="nvfp4",
        attention_backend="FLASHINFER",
        gpu_memory_utilization=0.3,
        enable_prefix_caching=False,
        max_model_len=4096,
    )
    rng = random.Random(1)
    prompts = [[rng.randrange(10, 4000) for _ in range(300)] for _ in range(4)]
    params = SamplingParams(
        temperature=0, max_tokens=32, logprobs=1, detokenize=False, ignore_eos=True
    )
    outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
    # Score the generated tokens again as part of the prompt.
    scored = llm.generate(
        [
            {"prompt_token_ids": p + list(o.outputs[0].token_ids)}
            for p, o in zip(prompts, outputs)
        ],
        SamplingParams(max_tokens=1, prompt_logprobs=1, detokenize=False),
    )

    diffs = []
    for prompt, output, rescored in zip(prompts, outputs, scored):
        completion = output.outputs[0]
        assert completion.logprobs is not None
        assert rescored.prompt_logprobs is not None
        for i, token in enumerate(completion.token_ids[1:], start=1):
            decode = completion.logprobs[i][token].logprob
            position = rescored.prompt_logprobs[len(prompt) + i]
            assert position is not None
            prefill = position[token].logprob
            diffs.append(abs(decode - prefill))
    llm.llm_engine.engine_core.shutdown()
    del llm
    gc.collect()
    torch.accelerator.empty_cache()
    assert sorted(diffs)[len(diffs) // 2] < 0.5
