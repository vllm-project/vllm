# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint on XPU at model level: the platform dispatch and its import
isolation, the configurations XPU rejects at model initialization, and a
tiny random-weight engine covering every layer type (dense/MoE x
full-NoPE/sliding-RoPE) through the paged KV cache."""

import json
import subprocess
import sys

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

_ISOLATION_PROBE = """
import json, sys
import vllm.models.flint.xpu.model
from vllm.models import flint

cls = flint.FlintForCausalLM
print("PROBE=" + json.dumps({"module": cls.__module__, "modules": sorted(sys.modules)}))
"""
# The only Flint modules the XPU model may load.
_ALLOWED_FLINT_MODULES = ("vllm.models.flint", "vllm.models.flint.configs")


def _forbidden(name: str) -> bool:
    if name.startswith("vllm.models.flint."):
        return name not in _ALLOWED_FLINT_MODULES and not (
            name == "vllm.models.flint.xpu" or name.startswith("vllm.models.flint.xpu.")
        )
    backend = "vllm.v1.attention.backends.flashinfer"
    return name == backend or name.startswith(backend + ".")


def test_xpu_dispatch_imports_no_cuda_code():
    """On XPU the package export resolves to `xpu/model.py`, and importing it
    (in a fresh interpreter) loads no other Flint module than the shared
    config, and not vLLM's FlashInfer backend."""
    result = subprocess.run(
        [sys.executable, "-c", _ISOLATION_PROBE],
        capture_output=True,
        text=True,
        check=True,
    )
    line = next(x for x in result.stdout.splitlines() if x.startswith("PROBE="))
    probe = json.loads(line.removeprefix("PROBE="))
    assert probe["module"] == "vllm.models.flint.xpu.model"
    loaded = [name for name in probe["modules"] if _forbidden(name)]
    assert not loaded, loaded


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
    "model_kwargs,cache,backend,gguf,error,match",
    [
        ({"dtype": "float16"}, {}, None, False, ValueError, "--dtype bfloat16"),
        ({}, {"cache_dtype": "fp8"}, None, False, ValueError, "bfloat16 KV cache"),
        ({"quantization": "fp8"}, {}, None, False, NotImplementedError, "quantization"),
        ({}, {}, None, True, NotImplementedError, "GGUF"),
        ({}, {}, "TRITON_ATTN", False, NotImplementedError, "FLASH_ATTN"),
    ],
)
def test_unsupported_configs_fail_loudly(
    dist_init, tmp_path, model_kwargs, cache, backend, gguf, error, match
):
    """Configurations the BF16-only model or its fused cache write cannot
    serve are rejected when the model is built, with the reason."""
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
        pytest.raises(error, match=match),
    ):
        FlintForCausalLM(vllm_config=config)


def test_tiny_model_decode_matches_prefill(vllm_runner, tmp_path):
    """Greedy decode steps read the KV the fused kernel wrote at earlier decode
    steps: a short prompt and 48 steps (past the 33-token window), so most of
    the context is decoded. One prefill over the same sequence ranks the same
    tokens first (within top-5 near ties) and gives each decoded token the
    same logprob: max difference 0.045 measured on B70, 2.45 when decode steps
    skip their KV write."""
    prompt = list(range(2, 22))
    k = 5
    params = dict(temperature=0, ignore_eos=True)
    model = random_checkpoint(tmp_path, TINY_CONFIG)
    with vllm_runner(model, **_engine_kwargs()) as vllm:
        decoded = vllm.llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(max_tokens=48, logprobs=k, **params),
        )[0].outputs[0]
        full = vllm.llm.generate(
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


def _ref_errors(path, config, prompts, got) -> torch.Tensor:
    return torch.cat(
        [(g - ref_prompt_logprobs(path, config, p)).abs() for p, g in zip(prompts, got)]
    )


def _within_bound(mean: float, max_: float) -> bool:
    return mean < 0.05 and max_ < 0.25


def test_tiny_model_matches_torch_reference(vllm_runner, tmp_path):
    """Seeded random weights (a distinct learned sink per head), every layer
    type, a short prompt batched with prompts longer than the sliding window,
    one of them chunked: vLLM's prompt logprobs match an fp32 torch reference
    written from the architecture.

    bf16 activations (rounded residual stream, projections) vs fp32 through
    six layers: mean 0.027, max 0.20 measured on B70. References with the
    sliding window one key too wide (mean 0.055, max 0.38) or with the NoPE
    layer index 5 replaced by 4 (mean 0.13, max 0.63) fall outside the bound,
    as do sinks read with the wrong dtype (each head getting another head's
    sink: mean 0.31) and a disabled KV-cache write (mean 0.79)."""
    vocab = TINY_CONFIG["vocab_size"]
    prompts = [
        [(7 * t + 3) % vocab for t in range(100)],
        list(range(2, 300)),  # 298 tokens: chunked by max_num_batched_tokens
        [5, 5, 5],
    ]
    model = random_checkpoint(tmp_path, TINY_CONFIG)
    with vllm_runner(model, **_engine_kwargs()) as vllm:
        outs = vllm.llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0),
        )
    got = [
        torch.tensor([o.prompt_logprobs[t][p[t]].logprob for t in range(1, len(p))])
        for o, p in zip(outs, prompts)
    ]
    err = _ref_errors(tmp_path, TINY_CONFIG, prompts, got)
    stats = float(err.mean()), float(err.max())
    assert _within_bound(*stats), stats
    for wrong in (
        {"sliding_window": TINY_CONFIG["sliding_window"] + 1},
        {"no_rope_layer_indices": [0, 1, 4]},
    ):
        bad = _ref_errors(tmp_path, dict(TINY_CONFIG, **wrong), prompts, got)
        stats = float(bad.mean()), float(bad.max())
        assert not _within_bound(*stats), (wrong, stats)
