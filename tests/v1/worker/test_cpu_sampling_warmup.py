# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU startup must build the sampling kernels that profile_run leaves out."""

import math
from types import SimpleNamespace

import pytest

from tests.utils import create_new_process_for_each_test
from vllm import SamplingParams
from vllm.config import CompilationMode
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.gpu import warmup


def _fail(*args, **kwargs):
    raise AssertionError("worker callback must not run")


@pytest.mark.skipif(not current_platform.is_cpu(), reason="CPU worker only")
def test_cpu_worker_drives_jit_warmup_registry(monkeypatch):
    """CPUWorker skips kernel_warmup(), so it must run the registry itself."""
    from vllm.v1.worker import cpu_worker

    calls: list[str] = []
    monkeypatch.setattr(
        cpu_worker.current_platform,
        "uses_standalone_cpu_model_runner",
        lambda: False,
    )
    monkeypatch.setattr(
        warmup,
        "warmup_kernels",
        lambda runner, execute, sample: calls.append("kernels"),
    )
    monkeypatch.setattr(cpu_worker, "set_random_seed", lambda seed, dp_index: None)
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            kv_caches=[object()],
            jit_warmup_registry=SimpleNamespace(
                warmup=lambda: calls.append("registry")
            ),
        ),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(enable_jit_warmup=True)
        ),
        use_v2_model_runner=True,
        execute_model=_fail,
        sample_tokens=_fail,
        model_config=SimpleNamespace(seed=0),
        parallel_config=SimpleNamespace(data_parallel_index=0),
        compilation_config=SimpleNamespace(
            compilation_time=0.0, encoder_compilation_time=0.0
        ),
    )

    cpu_worker.CPUWorker.compile_or_warm_up_model(worker)

    assert calls == ["registry", "kernels"]


@pytest.mark.skipif(
    not (current_platform.is_cpu() and HAS_TRITON), reason="requires Triton CPU"
)
@create_new_process_for_each_test("spawn")
def test_cpu_prompt_logprobs_warmup_uses_small_rank_block(
    vllm_runner, monkeypatch, tmp_path
):
    from triton import knobs

    rank_compiles = []

    def check_rank_compile(*, fn, compile, **kwargs):
        if fn.name == "_ranks_kernel":
            block_arg = fn.jit_function.arg_names.index("BLOCK_SIZE")
            block_size = compile["constants"][(block_arg,)]
            assert block_size == 1024, f"Unexpected CPU rank block size {block_size}"
            rank_compiles.append(block_size)

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setattr(knobs.runtime, "jit_cache_hook", check_rank_compile)
    with vllm_runner(
        "Qwen/Qwen2.5-0.5B-Instruct",
        dtype="bfloat16",
        compilation_config={"mode": CompilationMode.NONE},
        max_model_len=128,
        max_num_seqs=1,
        kv_cache_memory_bytes=64 << 20,
        kernel_config={"enable_jit_warmup": True},
    ) as model:
        assert rank_compiles
        (result,) = model.llm.generate(
            ["The answer is"],
            SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1),
            use_tqdm=False,
        )

    assert result.prompt_token_ids is not None
    assert result.prompt_logprobs is not None
    assert result.prompt_logprobs[0] is None
    for token_id, scores in zip(
        result.prompt_token_ids[1:], result.prompt_logprobs[1:], strict=True
    ):
        assert scores is not None
        assert math.isfinite(scores[token_id].logprob)


@pytest.mark.skipif(not current_platform.is_cpu(), reason="CPU worker only")
def test_async_tensor_h2d_does_not_alias_numpy():
    """A numpy view carries its own alignment, which Triton specializes on."""
    import numpy as np
    import torch

    from vllm.v1.worker.cpu import shm

    unaligned = np.arange(64, dtype=np.int32)[1:]
    out = shm.async_tensor_h2d(unaligned)

    assert out.data_ptr() != torch.from_numpy(unaligned).data_ptr()
    assert out.data_ptr() % 16 == 0
    assert torch.equal(out, torch.from_numpy(unaligned))
