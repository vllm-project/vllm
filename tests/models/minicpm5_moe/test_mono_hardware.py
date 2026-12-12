# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in MiniCPM5 integration test using a local checkpoint on BMG XPUs."""

import os
from pathlib import Path

import pytest
import torch

from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.platforms import current_platform

MODEL = os.environ.get("VLLM_TEST_MINICPM5_CHECKPOINT")
pytestmark = pytest.mark.skipif(
    not MODEL, reason="Set VLLM_TEST_MINICPM5_CHECKPOINT to a local checkpoint"
)


def _native_epochs(worker) -> tuple[int, ...]:
    decode = worker.model_runner.model_state.decode
    assert decode is not None and decode.layers
    assert len(decode.layers) == 28
    health_offset = decode.ops.health_offset()
    epochs = []
    for layer in decode.layers.values():
        epoch, health = layer.control[health_offset - 1 : health_offset + 1].tolist()
        assert health == 0
        epochs.append(epoch)
    return tuple(epochs)


@pytest.mark.parametrize("tp", [1, 2])
def test_mono_matches_ordinary_greedy_tokens(vllm_runner, enable_pickle, tp):
    assert MODEL is not None and Path(MODEL).is_dir()
    if not current_platform.is_xpu() or torch.xpu.device_count() < tp:
        pytest.skip(f"Requires {tp} BMG XPUs")
    if not all(torch.ops._xpu_C.is_bmg(index) for index in range(tp)):
        pytest.skip(f"Requires {tp} BMG XPUs")
    native = pytest.importorskip("vllm_xpu_kernels.minicpm5_mono", exc_type=ImportError)
    try:
        native.load()
    except ImportError as error:
        pytest.skip(str(error))

    prompt = "Complete the sequence: two, four, six,"
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    outputs = {}
    for mono in (False, True):
        with vllm_runner(
            MODEL,
            dtype="bfloat16",
            quantization="fp8_per_tensor",
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            max_model_len=256,
            max_num_batched_tokens=128,
            max_num_seqs=4,
            kv_cache_memory_bytes=512 * 1024**2,
            tensor_parallel_size=tp,
            distributed_executor_backend="mp",
            monokernel=mono,
            compilation_config=CompilationConfig(
                mode=0,
                cudagraph_mode="FULL_DECODE_ONLY",
                cudagraph_capture_sizes=[1, 2, 4],
            ),
        ) as runner:
            if mono:
                before = runner.collective_rpc(_native_epochs)
            result = runner.llm.generate([prompt], params)[0]
            outputs[mono] = result.outputs[0].token_ids
            if mono:
                after = runner.collective_rpc(_native_epochs)
                assert len(before) == len(after) == tp
                for old, new in zip(before, after, strict=True):
                    assert all(a < b for a, b in zip(old, new, strict=True))

    assert len(outputs[False]) == params.max_tokens
    assert outputs[True] == outputs[False]
