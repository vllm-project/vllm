# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for dense Qwen3.5 sequence parallelism (`VLLM_RESIDUAL_SP_MIN_TOKENS`)."""

import pytest

from tests.models.registry import _HfExamplesInfo
from tests.models.utils import check_logprobs_close
from tests.utils import create_new_process_for_each_test
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.platforms import current_platform

MODEL_ID = "vllm/Qwen3.5-0.8B-text-only"


def _observe_prefill(worker):
    from vllm.distributed import get_tp_group
    from vllm.models.common.ops.sequence_parallel import _has_fused_all_gather_matmul
    from vllm.models.qwen3_5.nvidia.sequence_parallel import (
        _has_fused_matmul_reduce_scatter,
    )

    model = worker.get_model().model

    def record_rows(layer, args, kwargs):
        worker.prefill_rows = (
            kwargs["hidden_states"].shape[0],
            kwargs["positions"].shape[-1],
        )
        handle.remove()

    handle = model.layers[0].register_forward_pre_hook(record_rows, with_kwargs=True)
    comm = getattr(get_tp_group().device_communicator, "symm_mem_comm", None)
    return (
        comm is not None
        and not comm.disabled
        and _has_fused_all_gather_matmul()
        and _has_fused_matmul_reduce_scatter()
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="CUDA Qwen3.5 SP requires NVIDIA.",
)
@create_new_process_for_each_test()
def test_cuda_tp_sp_generation(
    vllm_runner, monkeypatch, num_gpus_available, enable_pickle
):
    """TP and SP match with decode CUDA graphs and long eager prefills."""
    if num_gpus_available < 2:
        pytest.skip("Need at least 2 GPUs")
    model_info = _HfExamplesInfo(MODEL_ID)
    model_info.check_transformers_version(on_fail="skip")
    model_info.check_available_online(on_fail="skip")

    prompts = [
        "Hello, my name is Alice",
        "Summarize: " + "The quick brown fox jumps over the lazy dog. " * 260,
    ]
    capture_sizes = [1, 2, 4, 8]
    outputs = []
    for min_tokens in ("0", "1"):
        monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", min_tokens)
        with vllm_runner(
            MODEL_ID,
            dtype="bfloat16",
            max_model_len=4096,
            max_num_batched_tokens=4096,
            max_num_seqs=8,
            enforce_eager=False,
            enable_prefix_caching=False,
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE,
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_capture_sizes=capture_sizes,
            ),
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
        ) as llm:
            # On TP2, padding 2047 tokens gives the first 1024-token shards.
            for num_tokens in (2046, 2047):
                supported = all(llm.collective_rpc(_observe_prefill))
                llm.generate_greedy([[123] * num_tokens], max_tokens=1)
                rows = llm.collective_rpc(lambda worker: worker.prefill_rows)
                expected_local = (
                    1024
                    if min_tokens == "1" and supported and num_tokens == 2047
                    else num_tokens
                )
                assert rows == [(expected_local, num_tokens)] * 2
            outputs.append(
                llm.generate_greedy_logprobs(prompts, max_tokens=8, num_logprobs=5)
            )
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="tp",
        name_1="tp+sp",
    )
