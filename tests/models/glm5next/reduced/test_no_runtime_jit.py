# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No Triton compiles after warmup for GLM-5.3 and GLM-5.3-Flash on ROCm, apart
from the kernels whose warmup is still missing.

The monitor runs in warn mode and a recorder collects the compiled kernel
names, so a compile outside the known gaps fails the test with the full list.
Fresh caches and a child process keep earlier runs from hiding a compile.
"""

import random

import pytest

from vllm import LLM, SamplingParams
from vllm.platforms import current_platform

from ....utils import create_new_process_for_each_test
from .utils import GLM5, GLM5_FLASH, random_prompt, reduced_llm_kwargs

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")

# Kernels without warmup coverage yet; remove entries as their warmup lands.
KNOWN_RUNTIME_COMPILES = {
    "_gemm_a8w8_blockscale_kernel",
    "_fused_q_kernel",
    "_per_token_group_quant_fp8",
    "_resample_kernel",
    "_sparse_attn_prefill_kernel",
}
KNOWN_RUNTIME_COMPILES_FLASH = KNOWN_RUNTIME_COMPILES | {
    "_sparse_attn_decode_ragged_bf16_partial_kernel",
    "_sparse_attn_decode_reduce_kernel",
}

BATCH_SIZES = [1, 2, 3, 5, 7, 8, 13, 16, 17, 31, 33, 47, 64]
PROMPT_LENS = [1, 2, 7, 15, 16, 17, 33, 100, 255, 513, 1000, 2049, 4097, 9000, 20000]


def _record_compiles(worker) -> None:
    from triton import knobs

    from vllm.utils import jit_monitor

    assert jit_monitor.is_active()
    monitor_hook = knobs.runtime.jit_post_compile_hook
    worker.runtime_compiles = []

    def hook(**kwargs):
        worker.runtime_compiles.append(getattr(kwargs.get("fn"), "name", "?"))
        return monitor_hook(**kwargs)

    knobs.runtime.jit_post_compile_hook = hook


def _runtime_compiles(worker) -> list[str]:
    return worker.runtime_compiles


@create_new_process_for_each_test("spawn")
def _run_battery(model: str, num_rounds: int, allowed: set[str]) -> None:
    max_model_len = 32768
    llm = LLM(
        **reduced_llm_kwargs(
            model,
            max_model_len=max_model_len,
            max_num_batched_tokens=8192,
            max_num_seqs=64,
            jit_monitor_mode="warn",
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        )
    )
    llm.collective_rpc(_record_compiles)

    rng = random.Random(0)
    shared = random_prompt(rng, 3000)["prompt_token_ids"]

    def prompt(n: int):
        prefix = shared[: n // 2] if rng.random() < 0.5 else None
        return random_prompt(rng, n, prefix)

    for seed in range(num_rounds):
        for batch_size in BATCH_SIZES:
            llm.generate(
                [prompt(rng.choice(PROMPT_LENS)) for _ in range(batch_size)],
                SamplingParams(
                    temperature=rng.choice([0.0, 0.8]),
                    max_tokens=rng.choice([1, 3, 17, 40]),
                    ignore_eos=True,
                    seed=seed,
                ),
                use_tqdm=False,
            )
        # Many short decodes over shared-prefix hits.
        llm.generate(
            [prompt(rng.choice([300, 2500, 5000])) for _ in range(40)],
            SamplingParams(max_tokens=64, ignore_eos=True),
            use_tqdm=False,
        )

    for compiles in llm.collective_rpc(_runtime_compiles):
        assert set(compiles) <= allowed, (
            f"Triton compiles after warmup: {sorted(set(compiles) - allowed)}"
            f" (all: {compiles})"
        )


@pytest.mark.parametrize(
    "model, num_rounds, allowed",
    [
        pytest.param(GLM5, 1, KNOWN_RUNTIME_COMPILES, id="glm5"),
        pytest.param(
            GLM5_FLASH,
            2,
            KNOWN_RUNTIME_COMPILES_FLASH,
            id="glm5-flash",
            marks=pytest.mark.optional,
        ),
    ],
)
def test_no_runtime_jit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    model: str,
    num_rounds: int,
    allowed: set[str],
):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    _run_battery(model, num_rounds, allowed)
