# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import shutil

import pytest

from tests.utils import create_new_process_for_each_test
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="FlashInfer Gemma RMSNorm requires SM80+",
)
@pytest.mark.parametrize("compiler", ["old", "missing"])
@create_new_process_for_each_test("spawn")
def test_qwen35_generates_without_usable_nvcc(
    vllm_runner, monkeypatch, tmp_path, compiler
):
    """Generate with Triton RMSNorm when FlashInfer cannot build CUDA norm."""
    from flashinfer import norm
    from flashinfer.jit import env as jit_env

    assert shutil.which("ninja") is not None
    nvcc = tmp_path / "nvcc"
    if compiler == "old":
        nvcc.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ]; then\n'
            '    echo "Cuda compilation tools, release 11.8, V11.8.89"\n'
            "    exit 0\n"
            "fi\n"
            "echo \"nvcc fatal: Unknown option '--compress-mode=size'\" >&2\n"
            "exit 1\n"
        )
        nvcc.chmod(0o755)
    monkeypatch.setenv("FLASHINFER_NVCC", str(nvcc))
    monkeypatch.setenv("VLLM_HAS_FLASHINFER_CUBIN", "1")
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(norm, "_USE_CUDA_NORM", True)
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_DIR", tmp_path / "aot")
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", ())
    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")

    with vllm_runner(
        "Qwen/Qwen3.5-0.8B",
        dtype="bfloat16",
        enforce_eager=True,
        language_model_only=True,
        attention_backend="TRITON_ATTN",
        additional_config={"gdn_prefill_backend": "triton"},
        max_model_len=128,
        gpu_memory_utilization=0.2,
        kv_cache_memory_bytes=256 * 1024**2,
    ) as llm:
        [(token_ids, _, logprobs)] = llm.generate_greedy_logprobs(
            ["The capital of France is"], max_tokens=4, num_logprobs=1
        )

    assert len(token_ids) == 4
    assert all(
        math.isfinite(step[token_id].logprob)
        for token_id, step in zip(token_ids, logprobs, strict=True)
    )
