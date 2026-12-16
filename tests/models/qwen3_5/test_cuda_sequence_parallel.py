# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for dense Qwen3.5 sequence parallelism (`VLLM_RESIDUAL_SP_MIN_TOKENS`)."""

from operator import attrgetter

import pytest
import torch

from tests.models.registry import _HfExamplesInfo
from tests.models.utils import check_logprobs_close
from tests.utils import create_new_process_for_each_test, multi_gpu_only
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.platforms import current_platform

MODEL_ID = "vllm/Qwen3.5-0.8B-text-only"


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="CUDA Qwen3.5 SP requires NVIDIA.",
)
@pytest.mark.parametrize("quantization", [None, "fp8_per_tensor"])
@create_new_process_for_each_test()
def test_cuda_tp_sp_generation(
    vllm_runner, monkeypatch, num_gpus_available, enable_pickle, quantization
):
    """TP and SP match with decode CUDA graphs and long eager prefills."""
    if num_gpus_available < 2:
        pytest.skip("Need at least 2 GPUs")
    model_info = _HfExamplesInfo(MODEL_ID)
    model_info.check_transformers_version(on_fail="skip")
    model_info.check_available_online(on_fail="skip")

    fp8 = quantization is not None
    if fp8:
        monkeypatch.setenv("VLLM_ALLREDUCE_USE_SYMM_MEM", "1")
    # Cross the FP8 token threshold with a narrow model that keeps plain SP.
    repeats = 480 if fp8 else 260
    max_tokens = 6144 if fp8 else 4096
    prompts = [
        "Hello, my name is Alice",
        "Summarize: " + "The quick brown fox jumps over the lazy dog. " * repeats,
    ]
    outputs = []
    for min_tokens in ("0", "1"):
        monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", min_tokens)
        with vllm_runner(
            MODEL_ID,
            dtype="bfloat16",
            quantization=quantization,
            max_model_len=max_tokens,
            max_num_batched_tokens=max_tokens,
            max_num_seqs=8,
            gpu_memory_utilization=0.5,
            enforce_eager=False,
            enable_prefix_caching=False,
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE,
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_capture_sizes=[1, 2, 4, 8],
            ),
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
        ) as llm:
            enabled = llm.apply_model(
                attrgetter("model.use_residual_sequence_parallel")
            )
            expect_sp = min_tokens == "1" and (
                not fp8 or current_platform.is_device_capability(90)
            )
            assert enabled == [expect_sp] * 2
            # With one output token, this request ends on its prefill forward.
            llm.generate_greedy_logprobs([prompts[1]], max_tokens=1, num_logprobs=1)
            prefill_tokens = llm.apply_model(attrgetter("model.residual_sp_num_tokens"))
            assert [n is not None for n in prefill_tokens] == [expect_sp] * 2
            outputs.append(
                llm.generate_greedy_logprobs(prompts, max_tokens=8, num_logprobs=5)
            )
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="tp",
        name_1="tp+sp",
    )


def _check_fp8_projections(rank: int, rendezvous: str) -> None:
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.config.quantization import resolve_quantization_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.qwen3_5.nvidia.fp8_sequence_parallel import (
        fp8_ag_gemm,
        fp8_gemm_rs,
    )
    from vllm.models.qwen3_5.nvidia.sequence_parallel import ag_gemm, gemm_rs

    torch.accelerator.set_device_index(rank)
    torch.manual_seed(321 + rank)
    config = VllmConfig(
        model_config=ModelConfig(model=MODEL_ID, dtype="bfloat16", enforce_eager=True)
    )
    with set_current_vllm_config(config), torch.inference_mode():
        init_distributed_environment(
            2, rank, distributed_init_method=rendezvous, local_rank=rank
        )
        initialize_model_parallel(2)
        torch.set_default_dtype(torch.bfloat16)
        try:
            # Odd lengths exercise padding after GEMM and the final trim.
            rows = 8191
            outputs = []
            for mode in ("fp8_per_tensor", "fp8_per_channel", "fp8_per_block"):
                quant = OnlineQuantizationConfig(
                    resolve_quantization_config(mode, None)
                )
                for column, bias in ((True, False), (False, False), (False, True)):
                    cls = ColumnParallelLinear if column else RowParallelLinear
                    shape = (2048, 4096) if column else (4096, 2048)
                    with torch.device("cuda"):
                        layer = cls(*shape, bias=bias, quant_config=quant)
                        if bias:
                            layer.bias.fill_(0.1875)
                        layer.weight = torch.nn.Parameter(
                            torch.randn(2048, 2048) * 0.02, requires_grad=False
                        )
                        layer.quant_method.process_weights_after_loading(layer)
                        x = torch.randn(4096 if column else rows, 2048)
                    if column:
                        want = ag_gemm(layer, x, rows, False)
                        got = fp8_ag_gemm(layer, x, rows)
                    else:
                        want = gemm_rs(layer, x, False)
                        got = fp8_gemm_rs(layer, x)
                        if mode == "fp8_per_block":
                            assert got is None
                            got = gemm_rs(layer, x, True)
                    outputs.append((got, want, column))

            # Finish all collectives before checking rank-specific padding.
            torch.accelerator.synchronize()
            for got, want, column in outputs:
                assert got is not None
                if not column and rank == 1:
                    # Unfused SP pads after the projection, so this row stays zero.
                    assert torch.count_nonzero(got[-1]) == 0
                torch.testing.assert_close(got, want, rtol=0.016, atol=0.02)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.is_device_capability(90),
    reason="FP8 symmetric-memory projections require Hopper.",
)
@multi_gpu_only(num_gpus=2)
def test_fp8_sp_projections(monkeypatch, tmp_path):
    """Large local projections must run the overlap path and match unfused SP."""
    monkeypatch.setenv("VLLM_ALLREDUCE_USE_SYMM_MEM", "1")
    torch.multiprocessing.spawn(
        _check_fp8_projections, args=((tmp_path / "store").as_uri(),), nprocs=2
    )
