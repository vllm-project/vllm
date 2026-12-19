# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint on XPU at model level: the configurations XPU rejects, and a tiny
random-weight engine covering Flint's layer types (dense + full/NoPE, MoE +
sliding/RoPE, MoE + full/NoPE) through the paged KV cache."""

import pytest
import torch

from tests.models.flint.xpu.utils import (
    DEVICE,
    TINY_CONFIG,
    random_checkpoint,
    ref_prompt_logprobs,
    requires_xpu,
    write_config,
)
from tests.models.utils import check_logprobs_close
from vllm import SamplingParams

pytestmark = requires_xpu


def _engine_kwargs(**kwargs):
    return {
        "skip_tokenizer_init": True,
        "dtype": "bfloat16",
        "max_model_len": 1024,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 256,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "gpu_memory_utilization": 0.1,
        **kwargs,
    }


@pytest.mark.parametrize(
    "model_kwargs,cache,backend,gguf,batch_invariant,error,match",
    [
        pytest.param(
            {"dtype": "float16"}, {}, None, False, False, ValueError, "--dtype",
            id="fp16",
        ),
        pytest.param(
            {}, {"cache_dtype": "fp8"}, None, False, False, ValueError, "KV cache",
            id="fp8-kv",
        ),
        pytest.param(
            {"quantization": "fp8"}, {}, None, False, False, NotImplementedError,
            "quantization", id="quantized",
        ),
        pytest.param(
            {}, {}, None, True, False, NotImplementedError, "GGUF", id="gguf",
        ),
        pytest.param(
            {}, {}, "TRITON_ATTN", False, False, NotImplementedError, "FLASH_ATTN",
            id="triton-attn",
        ),
        pytest.param(
            {}, {}, "FLASH_ATTN", False, True, NotImplementedError,
            "VLLM_BATCH_INVARIANT", id="batch-invariant",
        ),
    ],
)  # fmt: skip
def test_unsupported_configs_fail_loudly(
    dist_init,
    tmp_path,
    monkeypatch,
    model_kwargs,
    cache,
    backend,
    gguf,
    batch_invariant,
    error,
    match,
):
    """Configurations the BF16-only model or its fused cache write cannot
    serve are rejected with the reason when the model is built."""
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.models.flint.xpu.model import FlintForCausalLM
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    if batch_invariant:
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with pytest.raises(error, match=match):
        config = VllmConfig(
            model_config=ModelConfig(
                model=write_config(tmp_path, TINY_CONFIG),
                skip_tokenizer_init=True,
                max_model_len=1024,
                **{"dtype": "bfloat16", **model_kwargs},
            ),
            cache_config=CacheConfig(**cache),
            attention_config=AttentionConfig(
                backend=None if backend is None else AttentionBackendEnum[backend]
            ),
        )
        if gguf:  # a local NVFP4 GGUF checkpoint directory
            (tmp_path / "flint-nvfp4.gguf").write_bytes(b"")
        with (
            set_current_vllm_config(config),
            set_default_torch_dtype(torch.bfloat16),
            torch.device(DEVICE),
        ):
            FlintForCausalLM(vllm_config=config)


def _dispatch(model) -> tuple[str, list[str]]:
    """Module of the model class, and the experts class of each MoE layer."""
    methods = [getattr(m, "quant_method", None) for m in model.modules()]
    kernels = [getattr(q, "moe_kernel", None) for q in methods]
    experts = [type(k.fused_experts).__name__ for k in kernels if k is not None]
    return type(model).__module__, experts


def _decode_vs_prefill(llm) -> None:
    """Greedy decode steps read the KV the fused kernel wrote at earlier decode
    steps: a short prompt and 48 steps (past the 33-token window), so most of
    the context is decoded. One prefill over the same sequence ranks the same
    tokens first (within top-5 near ties) and gives each decoded token the
    same logprob."""
    prompt = list(range(2, 22))
    k = 5
    params = dict(temperature=0, ignore_eos=True)
    decoded = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(max_tokens=48, logprobs=k, **params),
    )[0].outputs[0]
    full = llm.generate(
        [{"prompt_token_ids": prompt + list(decoded.token_ids)}],
        SamplingParams(max_tokens=1, prompt_logprobs=k, **params),
    )[0]
    full_lps = full.prompt_logprobs[len(prompt) :]
    prefill_lps = [{t: lp for t, lp in lps.items() if lp.rank <= k} for lps in full_lps]
    prefill_ids = [
        next(t for t, lp in lps.items() if lp.rank == 1) for lps in prefill_lps
    ]
    check_logprobs_close(
        outputs_0_lst=[(list(decoded.token_ids), "", decoded.logprobs)],
        outputs_1_lst=[(prefill_ids, "", prefill_lps)],
        name_0="decode",
        name_1="prefill",
    )
    diff = max(
        abs(decoded.logprobs[i][t].logprob - full_lps[i][t].logprob)
        for i, t in enumerate(decoded.token_ids)
    )
    assert diff < 0.2, diff


def _matches_reference(llm, path) -> None:
    """A short prompt batched with prompts longer than the sliding window, one
    of them chunked: vLLM's prompt logprobs match an fp32 torch reference
    written from the architecture. The bound covers bf16 activations
    (rounded residual stream, projections) vs fp32 through six layers."""
    vocab = TINY_CONFIG["vocab_size"]
    prompts = [
        [(7 * t + 3) % vocab for t in range(100)],
        list(range(2, 300)),  # 298 tokens: chunked by max_num_batched_tokens
        [5, 5, 5],
    ]
    outs = llm.generate(
        [{"prompt_token_ids": p} for p in prompts],
        SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0),
    )
    err = torch.cat(
        [
            (
                torch.tensor(
                    [o.prompt_logprobs[t][p[t]].logprob for t in range(1, len(p))]
                )
                - ref_prompt_logprobs(path, TINY_CONFIG, p)
            ).abs()
            for o, p in zip(outs, prompts)
        ]
    )
    stats = float(err.mean()), float(err.max())
    assert stats[0] < 0.05 and stats[1] < 0.25, stats


@pytest.mark.usefixtures("enable_pickle")
def test_tiny_model(vllm_runner, tmp_path):
    """Seeded random weights (a distinct learned sink per head), every layer
    type: the XPU model and XPUExperts serve it, its prompt logprobs match the
    torch reference, and decode matches prefill."""
    model = random_checkpoint(tmp_path, TINY_CONFIG)
    with vllm_runner(model, **_engine_kwargs()) as vllm:
        num_moe = TINY_CONFIG["num_hidden_layers"] - len(TINY_CONFIG["mlp_only_layers"])
        assert vllm.llm.apply_model(_dispatch) == [
            ("vllm.models.flint.xpu.model", ["XPUExperts"] * num_moe)
        ]
        _matches_reference(vllm.llm, tmp_path)
        _decode_vs_prefill(vllm.llm)
