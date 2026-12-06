# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor-parallel output parity on the CPU backend.

Each architecture runs at TP=1 and TP=2 on the same tiny random checkpoint and
the two runs must agree to fp32 reduction-order noise. The checkpoint is
written once with `save_pretrained`, so both runs load identical weights:
`load_format="dummy"` cannot be used here because it initialises each rank's
shard independently. A sharding bug (a wrong split, a missing or duplicated
all-reduce, replicated KV heads taking the wrong shard) moves the logprobs by
orders of magnitude more than the bounds below, even when it leaves the greedy
tokens unchanged.
"""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from vllm import SamplingParams
from vllm.platforms import current_platform

from ..models.utils import check_logprobs_shift

pytestmark = pytest.mark.cpu_test

if not current_platform.is_cpu():
    pytest.skip("CPU-only test", allow_module_level=True)

_COMMON = dict(
    num_hidden_layers=2,
    num_attention_heads=4,
    hidden_size=128,
    # Not a multiple of 64, so the vocab-parallel padding is exercised.
    vocab_size=1000,
    # Some default pad ids fall outside the tiny vocab.
    pad_token_id=0,
)
_DENSE = dict(_COMMON, intermediate_size=256, max_position_embeddings=256)
_MOE = dict(
    _COMMON,
    intermediate_size=64,
    head_dim=32,
    num_local_experts=4,
    num_experts_per_tok=2,
)


# id -> (HF model_type, config overrides). Each entry covers a different way
# weights or activations are split across ranks; one KV head at TP=2 takes the
# replicated-KV-head path. The registry decides whether an entry runs on vLLM's
# own implementation or on the Transformers modeling backend.
MODELS: dict[str, tuple[str, dict]] = {
    "llama": ("llama", dict(_DENSE, num_key_value_heads=2)),
    "llama-mqa": ("llama", dict(_DENSE, num_key_value_heads=1)),
    # QKV bias, tied LM head
    "qwen2-tied": (
        "qwen2",
        dict(_DENSE, num_key_value_heads=2, tie_word_embeddings=True),
    ),
    # q/k norms over the full, sharded projection width
    "olmo2": ("olmo2", dict(_DENSE, num_key_value_heads=2)),
    # packed qkv_proj / gate_up_proj checkpoint tensors
    "phi3": ("phi3", dict(_DENSE, num_key_value_heads=2)),
    # per-head interleaved packed QKV, row-parallel biases, partial rotary
    "gpt_neox": ("gpt_neox", dict(_DENSE, rotary_pct=0.25)),
    # per-head q/k norms
    "qwen3": ("qwen3", dict(_DENSE, num_key_value_heads=2, head_dim=32)),
    # transposed Conv1D weights, packed c_attn, row-parallel biases
    "gpt2": ("gpt2", dict(_COMMON, n_inner=256, n_positions=256)),
    # per-rank ALiBi slopes
    "bloom": ("bloom", dict(_COMMON)),
    # packed multi-query QKV
    "falcon-mqa": (
        "falcon",
        dict(_COMMON, multi_query=True, new_decoder_architecture=False),
    ),
    "mixtral": ("mixtral", dict(_MOE, num_key_value_heads=2)),
    # per-rank k_norm weight with replicated KV heads
    "minimax_m2": (
        "minimax_m2",
        dict(
            _MOE,
            num_key_value_heads=1,
            rotary_dim=16,
            scoring_func="sigmoid",
            use_routing_bias=True,
        ),
    ),
    # expert biases (the row-parallel down bias belongs to one rank only),
    # attention sinks, sliding window
    "gpt_oss": (
        "gpt_oss",
        dict(
            _MOE,
            num_key_value_heads=2,
            sliding_window=16,
            layer_types=["sliding_attention", "full_attention"],
        ),
    ),
}

NUM_LOGPROBS = 5
SAMPLING_PARAMS = SamplingParams(
    temperature=0.0,
    max_tokens=8,
    # The default configs' EOS ids can fall inside the tiny vocab.
    ignore_eos=True,
    logprobs=NUM_LOGPROBS,
    prompt_logprobs=NUM_LOGPROBS,
    detokenize=False,
)


def _save_tiny_checkpoint(model_type: str, overrides: dict, path) -> None:
    config = AutoConfig.for_model(model_type, **overrides)
    torch.manual_seed(0)
    hf_model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    # The default init (small weights, zero biases, unit norms) gives
    # near-uniform logits and leaves bias and norm sharding untested, so give
    # every tensor distinct values.
    with torch.no_grad():
        for param in hf_model.parameters():
            if param.dim() > 1:
                param.normal_(0.0, 0.08)
            else:
                param.add_(torch.randn_like(param), alpha=0.1)
    hf_model.save_pretrained(path)


@pytest.mark.parametrize("model_id", MODELS)
def test_tp_parity(vllm_runner, monkeypatch, tmp_path, model_id: str):
    # Lets both ranks bind to one NUMA node; CPU CI sets it too.
    monkeypatch.setenv("VLLM_CPU_SIM_MULTI_NUMA", "1")
    # The legacy CPU setting would override `kv_cache_memory_bytes` below.
    monkeypatch.delenv("VLLM_CPU_KVCACHE_SPACE", raising=False)

    _save_tiny_checkpoint(*MODELS[model_id], tmp_path)

    generator = torch.Generator().manual_seed(1)
    prompts = [
        torch.randint(1, _COMMON["vocab_size"], (n,), generator=generator).tolist()
        for n in (7, 20, 41)
    ]

    outputs = {}
    for tp_size in (1, 2):
        with vllm_runner(
            str(tmp_path),
            dtype="float32",
            tensor_parallel_size=tp_size,
            enforce_eager=True,
            skip_tokenizer_init=True,
            max_model_len=128,
            kv_cache_memory_bytes=32 << 20,
        ) as llm:
            outputs[tp_size] = llm.generate_w_logprobs(prompts, SAMPLING_PARAMS)

    # Correct TP=2 runs differ from TP=1 by under 5e-6 here; the sharding bugs
    # this was checked against shift the logprobs by more than 0.1.
    check_logprobs_shift(
        outputs_0_lst=outputs[1],
        outputs_1_lst=outputs[2],
        name_0="tp=1",
        name_1="tp=2",
        num_logprobs=NUM_LOGPROBS,
        max_mean_shift=1e-5,
        max_shift=1e-4,
    )
