# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 against its reference implementation, on a tiny random checkpoint.

The published checkpoint is 5 TB, so the reference code from its repository
writes a small one in the same format. Logprobs are compared position by
position with the reference run in fp32 on the tokens vLLM produced.
"""

import copy
import json
import sys

import pytest
import torch
from safetensors.torch import save_file
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from vllm import SamplingParams
from vllm.models.river1.attention import River1RotaryEmbedding, ssmax_scale
from vllm.transformers_utils.configs.river1 import River1Config

REFERENCE_REPO = "riverai-org/River-1-Base"
REFERENCE_REVISION = "89ec1a28776df17cd27a4289a83b4ff00e93e298"
VOCAB_SIZE = 256
WINDOW = 16
# Mean logprob error allowed at any position. The reference's own bf16 run is up
# to 0.04 from its fp32 one; a sliding window off by one token gives 0.5.
MAX_MEAN_ERROR = 0.1


def _engram_spec(layers: tuple[int, ...], heads: int = 2, max_ngram: int = 4) -> dict:
    primes = [p for p in range(101, 200) if all(p % q for q in range(2, 15))]
    lookups = (max_ngram - 1) * heads
    entries = []
    for i, layer in enumerate(layers):
        sizes = primes[i * lookups : (i + 1) * lookups]
        entries.append(
            {
                "layer": layer,
                "multipliers": [(1 << 45) + 2 * (7 * i + j) + 1 for j in range(4)],
                "primes": sizes,
                "offsets": [sum(sizes[:j]) for j in range(lookups)],
                "rows": sum(sizes),
            }
        )
    return {
        "hash_algorithm": "splitmix64-multiplicative-xor-v1",
        "heads": heads,
        "layers": entries,
        "max_ngram": max_ngram,
        "pad_compressed_id": VOCAB_SIZE - 1,
        "token_map": [token % (VOCAB_SIZE - 16) for token in range(VOCAB_SIZE)],
    }


def _init_weights(model: torch.nn.Module) -> None:
    generator = torch.Generator().manual_seed(0)
    for name, param in model.named_parameters():
        values = torch.randn(param.shape, generator=generator)
        if name.endswith("router_bias"):
            # Far enough apart to fix the top-k: bf16 noise would otherwise flip
            # experts. Routing is still wrong if the bias enters the weights.
            values = 10.0 * torch.randperm(len(param), generator=generator)
        elif name.endswith("norm.weight"):
            values = 1 + 0.2 * values
        elif param.ndim == 1 or "mhc" in name:
            values *= 0.5 if param.ndim == 1 else param.shape[-1] ** -0.5
        elif "engram.table" not in name and name != "token_embed":
            values *= 1.5 * param.shape[-2] ** -0.5
        param.data.copy_(values)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """The tiny checkpoint's path and the fp32 reference model."""
    config_cls, model_cls = (
        get_class_from_dynamic_module(name, REFERENCE_REPO, revision=REFERENCE_REVISION)
        for name in (
            "configuration_river1.River1Config",
            "modeling_river1.River1ForCausalLM",
        )
    )
    spec = _engram_spec(layers=(0, 2))
    config = config_cls(
        vocab_size=VOCAB_SIZE,
        hidden_size=128,
        num_hidden_layers=5,
        num_attention_heads=4,
        head_dim=32,
        local_kv_heads=2,
        global_kv_heads=2,
        sliding_window=WINDOW,
        global_every=2,
        global_mla_latent_dim=16,
        global_mla_kv_heads=2,
        global_mla_head_dim=32,
        rotary_dim=16,
        gated_norm_rank=8,
        num_experts=8,
        num_experts_per_token=3,
        expert_intermediate_size=32,
        latent_dim=64,
        shared_expert_intermediate_size=64,
        max_position_embeddings=1024,
        engram_config={
            "dim": 8,
            "heads": spec["heads"],
            "max_ngram": spec["max_ngram"],
            "layers": [entry["layer"] for entry in spec["layers"]],
            "table_rows": {str(e["layer"]): e["rows"] for e in spec["layers"]},
        },
        numerical_contract={"fp8_gemms": "off", "engram_gate_smooth": True},
    )
    model = model_cls(config).eval()
    _init_weights(model)
    model.attach_engram_asset(spec)

    path = tmp_path_factory.mktemp("river1")
    save_file(
        {name: param.contiguous() for name, param in model.state_dict().items()},
        path / "model.safetensors",
        metadata={"format": "pt"},
    )
    (path / "config.json").write_text(
        json.dumps({**config.to_dict(), "architectures": ["River1ForCausalLM"]})
    )
    (path / "engram.json").write_text(json.dumps(spec))
    return str(path), copy.deepcopy(model).float()


def test_position_functions_match_reference_at_1m_tokens(
    reference, default_vllm_config
):
    """The tiny prompts never reach positions where SSMax or fp32 angles matter."""
    _, model = reference
    module = sys.modules[type(model).__module__]
    positions = torch.tensor([0, 4095, 4096, 300_000, 1_048_575])
    ones = torch.ones(len(positions), 1, model.config.head_dim)
    torch.testing.assert_close(
        ssmax_scale(positions)[:, None, None] * ones,
        module.apply_ssmax(ones, positions),
    )

    config = River1Config(**model.config.to_dict())
    rotary = River1RotaryEmbedding(config, max_position=1_048_576)
    cos, sin = rotary.cos_sin_cache[positions].repeat_interleave(2, -1).chunk(2, -1)
    dim = config.rotary_dim
    x = torch.randn(ones.shape, generator=torch.Generator().manual_seed(0))
    rotated = torch.stack((-x[..., 1:dim:2], x[..., 0:dim:2]), -1).flatten(-2)
    torch.testing.assert_close(
        x[..., :dim] * cos[:, None] + rotated * sin[:, None],
        module.apply_partial_adjacent_rope(x, positions, dim, config.rope_theta)[
            ..., :dim
        ],
    )


def _assert_matches(model: torch.nn.Module, prompt: list[int], output) -> None:
    completion = output.outputs[0]
    with torch.inference_mode():
        logits = model(torch.tensor([prompt + list(completion.token_ids)])).logits[0]
    expected = logits.float().log_softmax(-1)
    rows = [*(output.prompt_logprobs or [])[1:], *completion.logprobs]
    first = len(prompt) - 1 if output.prompt_logprobs is None else 0
    actual = torch.tensor([[row[t].logprob for t in range(VOCAB_SIZE)] for row in rows])
    errors = (actual - expected[first : first + len(rows)]).abs().mean(-1)
    assert errors.max() < MAX_MEAN_ERROR, errors


def _prompts(*lengths: int) -> list[list[int]]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(3, 256, (n,), generator=generator).tolist() for n in lengths]


def test_logprobs_match_reference(vllm_runner, reference):
    """Prefill and decode, from one token to several windows."""
    path, model = reference
    prompts = _prompts(1, 3, WINDOW + 5, 6 * WINDOW + 1)
    params = SamplingParams(
        temperature=0, max_tokens=8, logprobs=-1, prompt_logprobs=-1, ignore_eos=True
    )
    with vllm_runner(
        path,
        dtype="bfloat16",
        max_model_len=256,
        max_logprobs=-1,
        skip_tokenizer_init=True,
    ) as runner:
        llm = runner.get_llm()
        inputs = [{"prompt_token_ids": prompt} for prompt in prompts]
        for prompt, output in zip(prompts, llm.generate(inputs, params)):
            _assert_matches(model, prompt, output)


def test_cached_prefix_restores_conv_and_ngram_state(vllm_runner, reference):
    """Chunks and prefix hits resume from cached conv inputs and tokens."""
    path, model = reference
    shared, *tails = _prompts(5 * WINDOW, 7, 20, 33)
    params = SamplingParams(temperature=0, max_tokens=8, logprobs=-1, ignore_eos=True)
    with vllm_runner(
        path,
        dtype="bfloat16",
        max_model_len=256,
        block_size=16,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=24,
        max_num_seqs=4,
        max_logprobs=-1,
        skip_tokenizer_init=True,
    ) as runner:
        llm = runner.get_llm()
        llm.generate([{"prompt_token_ids": shared + [5]}], params)
        prompts = [shared + tail for tail in tails]
        inputs = [{"prompt_token_ids": prompt} for prompt in prompts]
        for prompt, output in zip(prompts, llm.generate(inputs, params)):
            assert output.num_cached_tokens >= len(shared) - 16
            _assert_matches(model, prompt, output)
