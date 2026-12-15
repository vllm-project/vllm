# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("mode", ["decode_tuple", "decode_concat", "prefill"])
def test_mla_benchmark_allocates_only_consumed_inputs(monkeypatch, mode):
    bench_dir = Path(__file__).resolve().parents[2] / "benchmarks/attention_benchmarks"
    monkeypatch.syspath_prepend(str(bench_dir))
    from common import setup_mla_dims
    from mla_runner import _create_decode_inputs, _create_prefill_inputs

    dims = setup_mla_dims("deepseek-v3")
    tokens = 8
    device = torch.device("cpu")
    dtype = torch.bfloat16
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profiler:
        if mode == "prefill":
            inputs = _create_prefill_inputs(tokens, dims, device, dtype)
            tensors = list(inputs.values())
        else:
            query_format = mode.removeprefix("decode_")
            query = _create_decode_inputs(tokens, dims, query_format, device, dtype)
            tensors = list(query) if isinstance(query, tuple) else [query]

    if mode == "prefill":
        assert inputs["q"].shape == (tokens, 128, 192)
        assert inputs["k_c_normed"].shape == (tokens, 512)
        assert inputs["k_pe"].shape == (tokens, 1, 64)
        assert inputs["k_scale"].dtype == torch.float32
        assert inputs["k_scale"].item() == 1.0
        assert inputs["output"].shape == (tokens, 128 * 128)
        assert torch.count_nonzero(inputs["output"]).item() == 0
    elif mode == "decode_tuple":
        assert [t.shape for t in tensors] == [(tokens, 128, 512), (tokens, 128, 64)]
    else:
        assert [t.shape for t in tensors] == [(tokens, 128, 576)]
    assert all(t.is_contiguous() for t in tensors)
    assert all(t.dtype == dtype for t in tensors if t.numel() != 1)

    allocated = sum(max(0, e.self_cpu_memory_usage) for e in profiler.events())
    assert allocated == sum(t.nbytes for t in tensors)
