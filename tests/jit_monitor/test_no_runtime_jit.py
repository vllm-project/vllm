# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Catch runtime (post-warmup) JIT compilations for JIT-heavy backends running
e2e tests on popular models, for which we only load a few blocks for performance.

NOTE(NickLucche) With cuda graphs on, kernels fully covered by graphs captured during
warmup do not re-trigger the Python JIT hooks. The targeted paths (prefill
MoE/MLA/SSM and the sampler) run mixed, so they are unaffected.
"""

from dataclasses import dataclass
from pathlib import Path

import pytest

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from ..models.utils import dummy_hf_overrides
from ..utils import create_new_process_for_each_test

# Warmup coverage is still incomplete for MoE/MLA/Mamba/spec-decode backends,
# so the monitor fires during inference. Tracked in
# https://github.com/vllm-project/vllm/issues/49349; drop per-model skips as
# warmup contract migrations land.
_INCOMPLETE_WARMUP = pytest.mark.skip(
    reason="Kernel warmup coverage is still incomplete (#49349)"
)


@dataclass(frozen=True, slots=True)
class JitModel:
    model: str
    draft: str | None = None
    moe_backend: str = "auto"
    prefill_len: int | None = None
    """Run one greedy prefill of this length instead of the shape battery."""


JIT_MONITOR_MODELS = [
    JitModel("Qwen/Qwen3-0.6B"),
    # 36 tokens on 2 experts: neither `num_valid_tokens` (72) nor `EM` (134) of
    # `fused_moe_kernel` is a multiple of 16.
    JitModel("TitanML/tiny-mixtral", moe_backend="triton", prefill_len=36),
    pytest.param(
        JitModel("deepseek-ai/DeepSeek-V2-Lite-Chat"),
        marks=_INCOMPLETE_WARMUP,
    ),
    pytest.param(
        JitModel("deepseek-ai/DeepSeek-V3"),
        marks=_INCOMPLETE_WARMUP,
    ),
    pytest.param(
        JitModel("ibm-granite/granite-4.0-tiny-preview"),
        marks=_INCOMPLETE_WARMUP,
    ),
    pytest.param(
        JitModel(
            "vllm/deepseek_mtp_main_random",
            draft="vllm/deepseek_mtp_draft_random",
        ),
        marks=_INCOMPLETE_WARMUP,
    ),
    pytest.param(
        JitModel(
            "vllm/deepseek-v3-random",
            draft="vllm/eagle-deepseek-v3-random",
        ),
        marks=_INCOMPLETE_WARMUP,
    ),
]


def _run_shape_battery(llm: LLM) -> None:
    """Exercise diverse compile keys so missing warmup keys surface.

    Token-id prompts keep shapes exact and avoid depending on a tokenizer.
    Outputs are meaningless under dummy weights; we assert only that no JIT
    fired.
    """
    short = TokensPrompt(prompt_token_ids=[1, 2, 3, 4])
    medium = TokensPrompt(prompt_token_ids=list(range(1, 33)))
    long = TokensPrompt(prompt_token_ids=list(range(1, 129)))

    # Greedy single-sequence multi-step decode: prefill + autoregressive decode
    # + greedy sampler.
    llm.generate(medium, SamplingParams(temperature=0.0, max_tokens=16))

    # Batched prefill with mixed lengths: varlen prefill + padded decode.
    llm.generate([short, medium, long], SamplingParams(temperature=0.0, max_tokens=8))

    # Triton sampler kernels: top_k / top_p / min_p each specialize.
    for sampling_params in (
        SamplingParams(temperature=0.8, top_k=20, max_tokens=8, seed=0),
        SamplingParams(temperature=0.8, top_p=0.9, max_tokens=8, seed=0),
        SamplingParams(temperature=0.8, min_p=0.1, max_tokens=8, seed=0),
        SamplingParams(
            temperature=0.8, top_k=20, top_p=0.9, min_p=0.1, max_tokens=8, seed=0
        ),
    ):
        llm.generate(medium, sampling_params)

    # Heterogeneous SamplingParams in one step, where missing sampler warmup
    # keys most often hide.
    llm.generate(
        [medium] * 4,
        [
            SamplingParams(temperature=0.0, max_tokens=8),
            SamplingParams(temperature=0.8, top_k=20, max_tokens=8, seed=0),
            SamplingParams(temperature=0.8, top_p=0.9, max_tokens=8, seed=0),
            SamplingParams(temperature=0.8, min_p=0.1, max_tokens=8, seed=0),
        ],
    )


@create_new_process_for_each_test("spawn")
def can_run_without_jit(spec: JitModel):
    """Boot `spec` with the monitor armed and run the shape battery.

    A subprocess per model is required: the monitor's hooks are process-global
    and, once armed in `error` mode, stay armed. It must be spawned rather
    than forked, since forking a pytest process that already initialized CUDA
    poisons the child.
    """
    llm = LLM(
        spec.model,
        max_model_len=2048,
        max_num_seqs=8,
        gpu_memory_utilization=0.80,
        load_format="dummy",
        hf_overrides=dummy_hf_overrides,
        # cuda graphs cover captured decode shapes, run eager.
        enforce_eager=False,
        jit_monitor_mode="error",
        moe_backend=spec.moe_backend,
        speculative_config={
            "model": spec.draft,
            "num_speculative_tokens": 2,
        }
        if spec.draft
        else None,
    )

    try:
        if spec.prefill_len is None:
            _run_shape_battery(llm)
        else:
            prompt = TokensPrompt(prompt_token_ids=[1] * spec.prefill_len)
            llm.generate(prompt, SamplingParams(temperature=0.0, max_tokens=1))
    except Exception as e:
        # The monitor's message contains "during inference"; distinguish a real
        # JIT miss from an unrelated crash.
        if "during inference" in str(e):
            pytest.fail(
                f"{spec.model}: post-warmup JIT compilation detected - a warmup "
                f"key is missing for a shape in the battery.\n{e}"
            )
        raise
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


@pytest.mark.parametrize("spec", JIT_MONITOR_MODELS, ids=lambda s: s.model)
def test_no_runtime_jit(
    spec: JitModel,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Assert JIT-heavy backends do not JIT-compile during inference."""
    # Set here rather than in the child so the spawned process inherits it:
    # the engine core must not be forked once the test process has CUDA up.
    # Isolate compiler caches so prior runs cannot hide a missing warmup key.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    can_run_without_jit(spec)
