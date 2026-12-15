# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="The fused collective benchmark imports CUDA custom operators",
)
@pytest.mark.parametrize(
    ("standard_op", "compiled_op", "compiled_time", "fused_op", "other_mode_op"),
    [
        (
            "standard_allreduce__custom_rms_norm",
            "standard_allreduce_rmsnorm_native_compiled",
            0.008,
            "flashinfer_trtllm_fused_allreduce_rmsnorm_twoshot",
            "standard_allreduce__native_rms_norm_fp4_quant",
        ),
        (
            "standard_allreduce_custom_rms_norm_custom_quant_fp8",
            "standard_allreduce_rmsnorm_fp8_quant_native_compiled",
            float("inf"),
            "flashinfer_trtllm_fused_allreduce_rmsnorm_fp8_quant_twoshot",
            "standard_allreduce__native_rms_norm",
        ),
        (
            "standard_allreduce__native_rms_norm_fp4_quant",
            "standard_allreduce_rmsnorm_fp4_quant_native_compiled",
            0.008,
            "flashinfer_trtllm_fused_allreduce_rmsnorm_fp4_quant_twoshot",
            "standard_allreduce__native_rms_norm",
        ),
    ],
    ids=["unquantized", "fp8", "fp4"],
)
def test_fused_collective_uses_fastest_same_mode_baseline(
    standard_op, compiled_op, compiled_time, fused_op, other_mode_op
):
    from benchmarks.kernels.benchmark_fused_collective import (
        prepare_results_with_speedups,
    )

    rows = prepare_results_with_speedups(
        {
            other_mode_op: 0.001,
            standard_op: 0.004,
            compiled_op: compiled_time,
            fused_op: 0.003,
        }
    )
    speedups = {row["operation"]: row["speedup_str"] for row in rows}

    assert speedups[fused_op] == "1.33x"
    assert speedups[standard_op] == "baseline"
