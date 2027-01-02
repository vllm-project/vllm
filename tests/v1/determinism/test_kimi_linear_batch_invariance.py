# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch invariance of the Kimi Linear (KDA + MLA hybrid) layers."""

import contextlib
import json
import random

import pytest
import torch
from safetensors.torch import save_file

from vllm import LLM, SamplingParams
from vllm.platforms import current_platform
from vllm.v1.attention.backends.fa_utils import flash_attn_supports_mla

# A small Kimi Linear: three KDA layers and one MLA layer.
CONFIG = {
    "architectures": ["KimiLinearForCausalLM"],
    "model_type": "kimi_linear",
    "vocab_size": 4096,
    "hidden_size": 512,
    "head_dim": 64,
    "intermediate_size": 1024,
    "moe_intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "first_k_dense_replace": 1,
    "num_experts": 16,
    "num_experts_per_token": 4,
    "num_shared_experts": 1,
    "kv_lora_rank": 512,
    "q_lora_rank": None,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "mla_use_nope": True,
    "max_position_embeddings": 8192,
    "linear_attn_config": {
        "full_attn_layers": [4],
        "kda_layers": [1, 2, 3],
        "head_dim": 64,
        "num_heads": 8,
        "short_conv_kernel_size": 4,
    },
}


def save_random_weights(path):
    """Random weights on a trained model's scale. Dummy weights are so small that
    rounding differences vanish in the residual stream."""
    moe = {f"experts.{i}.w{j}": (128, 512) for i in range(16) for j in (1, 3)}
    moe |= {f"experts.{i}.w2": (512, 128) for i in range(16)}
    moe |= {"gate": (16, 512), "shared_experts.down_proj": (512, 128)}
    moe |= {f"shared_experts.{n}_proj": (128, 512) for n in ("gate", "up")}
    kda: dict[str, tuple[int, ...]] = {
        f"{n}_proj": (512, 512) for n in ("q", "k", "v", "o")
    }
    kda |= {f"{n}_conv1d": (512, 1, 4) for n in ("q", "k", "v")}
    kda |= {f"{n}_a_proj": (64, 512) for n in ("f", "g")}
    kda |= {f"{n}_b_proj": (512, 64) for n in ("f", "g")}
    kda |= {"b_proj": (8, 512)}
    mla = {"q_proj": (1536, 512), "o_proj": (512, 1024)}
    mla |= {"kv_a_proj_with_mqa": (576, 512), "kv_b_proj": (2048, 512)}

    shapes: dict[str, tuple[int, ...]]
    shapes = {"model.embed_tokens": (4096, 512), "lm_head": (4096, 512)}
    ones = {"model.norm": 512}
    zeros = {}
    for i in range(4):
        layer = f"model.layers.{i}"
        ones |= {f"{layer}.input_layernorm": 512}
        ones |= {f"{layer}.post_attention_layernorm": 512}
        if i == 0:
            shapes |= {f"{layer}.mlp.{n}_proj": (1024, 512) for n in ("gate", "up")}
            shapes[f"{layer}.mlp.down_proj"] = (512, 1024)
        else:
            shapes |= {f"{layer}.block_sparse_moe.{n}": s for n, s in moe.items()}
            zeros[f"{layer}.block_sparse_moe.gate.e_score_correction_bias"] = (16,)
        if i < 3:
            shapes |= {f"{layer}.self_attn.{n}": s for n, s in kda.items()}
            ones[f"{layer}.self_attn.o_norm"] = 64
            zeros[f"{layer}.self_attn.A_log"] = (1, 1, 8, 1)
            zeros[f"{layer}.self_attn.dt_bias"] = (512,)
        else:
            shapes |= {f"{layer}.self_attn.{n}": s for n, s in mla.items()}
            ones[f"{layer}.self_attn.kv_a_layernorm"] = 512

    generator = torch.Generator().manual_seed(0)
    weights = {
        f"{name}.weight": (torch.randn(shape, generator=generator) * 0.05).bfloat16()
        for name, shape in shapes.items()
    }
    weights |= {f"{n}.weight": torch.ones(d).bfloat16() for n, d in ones.items()}
    weights |= {name: torch.zeros(shape) for name, shape in zeros.items()}
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
def test_kimi_linear_batch_invariance(
    tmp_path, monkeypatch: pytest.MonkeyPatch, request
):
    """A request returns the same logprobs alone and next to other requests'
    prefill chunks and decodes. Prefix caching is turned off."""
    if not flash_attn_supports_mla():
        # The MLA layers use TRITON_MLA.
        reason = "https://github.com/vllm-project/vllm/issues/60007"
        request.applymarker(
            pytest.mark.xfail(reason=reason, raises=AssertionError, strict=True)
        )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    save_random_weights(tmp_path)
    llm = LLM(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=8192,
        # Small enough that prefills are split, and that MLA keeps one kernel
        # for every chunk size (#72489).
        max_num_batched_tokens=512,
        max_num_seqs=16,
        gpu_memory_utilization=0.4,
        enable_prefix_caching=True,
    )
    try:
        rng = random.Random(0)

        def prompt(num_tokens: int) -> dict:
            ids = [rng.randrange(100, 4000) for _ in range(num_tokens)]
            return {"prompt_token_ids": ids}

        # 513 is one token past the step budget, which is also a block boundary.
        probes = [prompt(n) for n in (300, 513, 1500, 2100)]
        others = [prompt(rng.randint(5, 600)) for _ in range(12)]
        # Prompt logprobs see every prefill position.
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=32,
            logprobs=1,
            prompt_logprobs=1,
            ignore_eos=True,
            detokenize=False,
        )

        def generate(prompts: list[dict]) -> list:
            return llm.generate(prompts, sampling_params, use_tqdm=False)

        def steps(output) -> list[tuple[int, float]]:
            completion = output.outputs[0]
            positions = [
                *zip(output.prompt_token_ids[1:], output.prompt_logprobs[1:]),
                *zip(completion.token_ids, completion.logprobs),
            ]
            return [(token, logprobs[token].logprob) for token, logprobs in positions]

        # A repeated prompt reuses nothing. Prompt logprobs would skip the cache.
        plain = SamplingParams(max_tokens=1, detokenize=False)
        for _ in range(2):
            [repeated] = llm.generate(probes[:1], plain, use_tqdm=False)
        assert not repeated.num_cached_tokens

        alone = [steps(generate([p])[0]) for p in probes]
        # The probes' prefills run next to the other requests' decodes.
        mixed = generate(others[:6] + probes + others[6:])[6:10]
        assert [steps(o) for o in mixed] == alone
    finally:
        # Free the GPU memory before the next engine starts.
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()
