# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The AMD Qwen3.5 model (eager + breakable CUDA graphs, fused norms) matches
HF greedy logprobs: at TP1 on the Triton GDN path, at TP2 on the AITER GDN
path with the AITER all-reduce fused into the norms, and on ROCM_AITER_FA with
the fused QK-norm + RoPE + KV-cache prologue (plain and shuffle KV layouts)."""

import pytest
from transformers import AutoModelForImageTextToText

from tests.models.utils import check_logprobs_close
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="AMD Qwen3.5 path requires ROCm"
)

MODEL = "Qwen/Qwen3.5-0.8B"


@pytest.mark.parametrize("tp_size,use_aiter", [(1, "0"), (2, "1")])
def test_models(
    hf_runner,
    vllm_runner,
    example_prompts,
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    use_aiter: str,
) -> None:
    if current_platform.device_count() < tp_size:
        pytest.skip(f"Need >= {tp_size} GPUs")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", use_aiter)
    max_tokens, num_logprobs = 32, 5

    with hf_runner(MODEL, auto_cls=AutoModelForImageTextToText) as hf_model:
        hf_outputs = hf_model.generate_greedy_logprobs_limit(
            example_prompts, max_tokens, num_logprobs
        )

    with vllm_runner(
        MODEL,
        tensor_parallel_size=tp_size,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.3,
        language_model_only=True,
    ) as vllm_model:
        config = vllm_model.llm.llm_engine.vllm_config.compilation_config
        assert config.use_breakable_cudagraph
        vllm_outputs = vllm_model.generate_greedy_logprobs(
            example_prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=hf_outputs,
        outputs_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
    )


def _num_fused_prologue_layers(model) -> int:
    return sum(getattr(m, "fuse_kv_insert", False) for m in model.modules())


@pytest.mark.parametrize("shuffle_kv_cache", [False, True], ids=["plain", "shuffle"])
def test_fused_qk_norm_rope_kvcache(
    hf_runner,
    vllm_runner,
    example_prompts,
    monkeypatch: pytest.MonkeyPatch,
    shuffle_kv_cache: bool,
) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_triton_qk_norm_mrope_cache_supported():
        pytest.skip("AITER lacks the gated QK-norm + MRoPE + KV-cache kernel")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT", str(int(shuffle_kv_cache)))
    # apply_model ships a function to the engine process.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    max_tokens, num_logprobs = 32, 5

    with hf_runner(MODEL, auto_cls=AutoModelForImageTextToText) as hf_model:
        hf_outputs = hf_model.generate_greedy_logprobs_limit(
            example_prompts, max_tokens, num_logprobs
        )

    with vllm_runner(
        MODEL,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.3,
        language_model_only=True,
        attention_backend="ROCM_AITER_FA",
    ) as vllm_model:
        assert all(n > 0 for n in vllm_model.apply_model(_num_fused_prologue_layers))
        vllm_outputs = vllm_model.generate_greedy_logprobs(
            example_prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=hf_outputs,
        outputs_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
    )
