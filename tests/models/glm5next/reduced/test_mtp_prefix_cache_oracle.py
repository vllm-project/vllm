# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy GLM-5.3-Flash output with MTP must not change on a prefix-cache hit.

Dummy weights are re-initialized so the model is confident (the LM head is a
permuted embedding and KDA decays slowly), which makes a wrong restored KDA,
indexer or MLA state show up as a confident divergence. Cold and warm runs may
still flip a near-tie token, so only a divergence with a clear top-1 margin or
a logprob drift before the divergence counts.
"""

import random

import pytest

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform

from ....utils import create_new_process_for_each_test, multi_gpu_marks
from .utils import GLM5_FLASH, reduced_hf_overrides, reduced_llm_kwargs

pytestmark = [
    pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only"),
    pytest.mark.optional,
]

PROMPT_LEN = 6000
LONG_PREFILL = 4096
MAX_TOKENS = 48
# Clean runs stay under 0.2 for both; corrupted restored state goes past 0.9.
MAX_MARGIN_AT_DIVERGENCE = 0.4
MAX_LOGPROB_DRIFT = 0.3


def _structured_init(worker) -> None:
    import torch
    import torch.nn as nn

    from vllm.distributed import get_tensor_model_parallel_rank

    model = worker.model_runner.model
    modules = [model]
    speculator = getattr(worker.model_runner, "speculator", None)
    if speculator is not None:
        for name in dir(speculator):
            value = getattr(speculator, name, None)
            if isinstance(value, nn.Module) and value is not model:
                modules.append(value)

    params: dict[int, tuple[str, torch.nn.Parameter]] = {}
    for module in modules:
        for name, param in module.named_parameters():
            params.setdefault(id(param), (name, param))
    kda_names = {name for name, _ in params.values() if name.endswith("A_log")}

    vocab_size = worker.model_config.get_vocab_size()
    gen = torch.Generator(device="cuda").manual_seed(1234)
    embed = None
    heads = []
    for name, param in params.values():
        data = param.data
        if not data.is_floating_point() or data.element_size() < 2:
            continue
        if name.endswith("embed_tokens.weight"):
            if embed is None:
                embed = data.normal_(0, 1, generator=gen)
            else:
                data.copy_(embed)
        elif name.endswith("head.weight") and data.shape[0] >= vocab_size // 2:
            heads.append(data)
        elif "dt_bias" in name:
            # Slow KDA decay, so the recurrent state carries the prefix.
            data.fill_(-11.0)
        elif "hc_" in name or "A_log" in name or "ape" in name:
            continue
        elif data.dim() == 1:
            if "norm" in name and name.endswith("weight"):
                data.fill_(1.0)
            else:
                data.zero_()
        elif "conv1d" in name:
            data.uniform_(-0.5, 0.5, generator=gen)
        elif "eh_proj" in name:
            hidden = data.shape[0]
            data.zero_()
            data[:, :hidden] = torch.eye(hidden, dtype=data.dtype, device=data.device)
        else:
            fan_in = data.shape[-2] if name.endswith("W_UV") else data.shape[-1]
            bound = (3.0 / fan_in) ** 0.5
            if name.replace("o_proj.weight", "A_log") in kda_names:
                bound *= 14.0
            elif any(k in name for k in ("o_proj", "down_proj", "w2_weight", "W_UV")):
                bound *= 0.05
            data.uniform_(-bound, bound, generator=gen)

    # Next token ~ perm[current token]. Every rank draws the same vocab shard,
    # so damp ranks > 0 to keep the argmax unique.
    assert embed is not None and heads
    perm = torch.randperm(
        embed.shape[0],
        generator=torch.Generator(device="cuda").manual_seed(4321),
        device=embed.device,
    )
    scale = 200.0 / embed.shape[1]
    if get_tensor_model_parallel_rank() > 0:
        scale *= 0.5
    full = torch.empty_like(embed)
    full[perm] = embed * scale
    for head in heads:
        head.copy_(full[: head.shape[0]])


@create_new_process_for_each_test("spawn")
def _run_oracle(tensor_parallel_size: int) -> None:
    hf_overrides = reduced_hf_overrides(GLM5_FLASH) | {"quantization_config": None}
    llm = LLM(
        **reduced_llm_kwargs(
            GLM5_FLASH,
            hf_overrides=hf_overrides,
            tensor_parallel_size=tensor_parallel_size,
            enable_chunked_prefill=True,
            max_num_seqs=16,
            max_num_batched_tokens=16384,
            long_prefill_token_threshold=LONG_PREFILL,
            max_model_len=65536,
            speculative_config={"method": "mtp", "num_speculative_tokens": 5},
        )
    )
    llm.collective_rpc(_structured_init)
    cache_config = llm.llm_engine.vllm_config.cache_config
    block = cache_config.block_size
    mamba_block = cache_config.mamba_block_size or block

    rng = random.Random(0)
    sampling = SamplingParams(
        temperature=0.0, max_tokens=MAX_TOKENS, logprobs=2, ignore_eos=True
    )

    def tokens(n: int) -> list[int]:
        return [rng.randrange(1000, 150000) for _ in range(n)]

    def generate(prompts: list[list[int]]) -> list[dict]:
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts],
            sampling,
            use_tqdm=False,
        )
        results = []
        for output in outputs:
            completion = output.outputs[0]
            logprobs = []
            assert completion.logprobs is not None
            for token_id, top in zip(completion.token_ids, completion.logprobs):
                assert top is not None
                ranked = sorted((lp.logprob for lp in top.values()), reverse=True)
                logprobs.append((top[token_id].logprob, ranked[1]))
            results.append(dict(tokens=list(completion.token_ids), logprobs=logprobs))
        return results

    failures = []

    def compare(name: str, cold: dict, warm: dict) -> None:
        pairs = list(zip(cold["tokens"], warm["tokens"]))
        div = next((i for i, (c, w) in enumerate(pairs) if c != w), None)
        upto = len(pairs) if div is None else div
        drift = max(
            (
                abs(c[0] - w[0])
                for c, w in zip(cold["logprobs"][:upto], warm["logprobs"][:upto])
            ),
            default=0.0,
        )
        margin = None
        if div is not None:
            top1, top2 = cold["logprobs"][div]
            margin = top1 - top2
        if drift > MAX_LOGPROB_DRIFT or (
            margin is not None and margin > MAX_MARGIN_AT_DIVERGENCE
        ):
            failures.append(
                f"{name}: diverged at {div}, margin {margin}, drift {drift}"
            )

    base = tokens(PROMPT_LEN)

    # Same prompt cold, then warm, at lengths that end at different offsets
    # into chunks and blocks.
    for n in sorted(
        {
            PROMPT_LEN,
            block + 100,
            2 * block + 1,
            2 * block + 300,
            LONG_PREFILL + block // 2,
            3 * LONG_PREFILL + 7,
            2 * block + LONG_PREFILL,
        }
    ):
        prompt = tokens(n)
        llm.reset_prefix_cache()
        cold = generate([prompt])[0]
        compare(f"same_prompt_{n}", cold, generate([prompt])[0])
        compare(f"same_prompt_{n}_again", cold, generate([prompt])[0])

    # Partial prefix shared with a cached prompt at block-aligned offsets.
    shares = {
        block - 1,
        block,
        block + 1,
        2 * block - 1,
        2 * block,
        2 * block + 1,
        mamba_block - 1,
        mamba_block,
        mamba_block + 1,
        3 * mamba_block,
        5 * mamba_block + 7,
        block + mamba_block,
        block + mamba_block + 1,
        PROMPT_LEN - 1,
        PROMPT_LEN - 64,
        PROMPT_LEN - mamba_block,
        PROMPT_LEN - block,
    }
    for share in sorted(s for s in shares if 0 < s < PROMPT_LEN):
        prompt = base[:share] + tokens(rng.randrange(37, 700))
        llm.reset_prefix_cache()
        generate([base])
        warm = generate([prompt])[0]
        llm.reset_prefix_cache()
        compare(f"share_{share}", generate([prompt])[0], warm)

    # Follow-up turns whose prefix holds blocks written during MTP decode.
    turn_sampling = SamplingParams(
        temperature=0.0, max_tokens=max(block, 2 * mamba_block) + 200, ignore_eos=True
    )
    for extra in [1, 17, mamba_block - 3, block - 5, block + 3]:
        llm.reset_prefix_cache()
        first = tokens(PROMPT_LEN + rng.randrange(0, block))
        (output,) = llm.generate(
            [TokensPrompt(prompt_token_ids=first)], turn_sampling, use_tqdm=False
        )
        follow_up = first + list(output.outputs[0].token_ids) + tokens(extra)
        warm = generate([follow_up])[0]
        llm.reset_prefix_cache()
        compare(f"multiturn_{extra}", generate([follow_up])[0], warm)

    # Batched siblings of a cached prompt next to a long unrelated prefill.
    llm.reset_prefix_cache()
    generate([base])
    siblings = [base + tokens(rng.randrange(5, 300)) for _ in range(6)]
    warm_all = generate(siblings + [tokens(2 * PROMPT_LEN)])
    llm.reset_prefix_cache()
    for i, sibling in enumerate(siblings):
        compare(f"sibling_{i}", generate([sibling])[0], warm_all[i])

    # A resume that starts mid-block and runs past a block end that is also a
    # retained shared-prefix junction, then a probe that hits that block end.
    for owner_len, junction_extra, resume_len in [
        (block + block // 3, 40, 2 * block + block // 4),
        (block // 2 + 64 * 3 + 5, 17, block + block // 2),
        (2 * block + 100, 40, 3 * block + 200),
    ]:
        prompt = tokens(resume_len + 200)
        block_end = (owner_len // block + 1) * block
        llm.reset_prefix_cache()
        generate([prompt[: block_end + junction_extra] + tokens(40)])
        generate([prompt[:owner_len]])
        generate([prompt[:resume_len]])
        probe = prompt[:block_end] + tokens(64 + rng.randrange(0, 300))
        warm = generate([probe])[0]
        llm.reset_prefix_cache()
        compare(f"junction_{owner_len}_{resume_len}", generate([probe])[0], warm)

    assert not failures, "\n".join(failures)


@pytest.mark.parametrize(
    "tensor_parallel_size",
    [
        pytest.param(1, id="tp1"),
        pytest.param(2, id="tp2", marks=multi_gpu_marks(num_gpus=2)),
    ],
)
def test_mtp_prefix_cache_oracle(
    monkeypatch: pytest.MonkeyPatch, tensor_parallel_size: int
):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    _run_oracle(tensor_parallel_size)
