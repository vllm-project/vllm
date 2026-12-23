# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The untuned GEMM summary must parse AITER's tuned-config miss lines."""

import logging

import pytest

from vllm import _aiter_ops

CSV = "/tmp/aiter_configs/{}_tuned_gemm.csv"
A16W16 = (
    "shape is M:{m}, N:7168, K:2048 dtype=torch.bfloat16 otype=torch.bfloat16 "
    "bias=False, scaleAB=False, bpreshuffle=False, not found tuned config{on} in "
    + CSV.format("bf16")
    + ", will use default config! using {lib} solution:0"
)
# The per-shape miss lines of AITER v0.1.29.post1, for M=1 and M=8.
LINES_V0_1_29 = [
    line
    for m in (1, 8)
    for line in (
        # aiter/ops/gemm_op_a8w8.py get_CKGEMM_config
        (
            f"shape is M:{m}, N:24576, K:6144, not found tuned config in "
            f"{CSV.format('a8w8_blockscale')}, will use default config!"
        ),
        # aiter/ops/gemm_op_a8w8.py get_GEMM_config_with_quant_type
        (
            f"shape is M:{m}, N:4096, K:6144, q_dtype_w:torch.float8_e4m3fnuz, not "
            f"found tuned config in {CSV.format('a8w8_bpreshuffle')}, will use "
            "default config!"
        ),
        # aiter/ops/gemm_op_a8w8.py get_mxfp8_gemm_config
        (
            f"shape is M:{m}, N:512, K:6144, b_intype:torch.float8_e4m3fn, "
            "a_preshuffle:False, not found usable exact/padded-M config in "
            f"{CSV.format('a8w8_mxfp8')}, will use default config!"
        ),
        # aiter/ops/batched_gemm_op_bf16.py
        (
            f"shape is B:16, M:{m}, N:512, K:128 dtype is bf16, not found tuned "
            "config in CKGEMM, will use default config!"
        ),
        # aiter/tuned_gemm.py get_GEMM_A16W16_config
        A16W16.format(m=m, on="", lib="skinny" if m == 1 else "torch"),
    )
]
# ROCm/aiter#8822 logs the first miss per N/K (and fallback) with a suffix, and
# adds the GPU to the a16w16 line.
SUFFIX = (
    " (Not repeated for other M while this N/K/default key stays cached. "
    "Set AITER_LOG_TUNED_CONFIG=1 to log every miss.)"
)
LINES_AITER_8822 = [
    line + SUFFIX
    for line in LINES_V0_1_29[:4]
    + [
        A16W16.format(m=1, on=" on gfx942 cu_num = 304", lib="skinny"),
        A16W16.format(m=8, on=" on gfx942 cu_num = 304", lib="torch"),
    ]
]
# aiter/ops/gemm_op_a8w8.py get_CKGEMM_config, with AITER_LOG_TUNED_CONFIG=1
TUNED_HIT = (
    "shape is M:16, N:24576, K:6144, found padded_M: 16, N:24576, K:6144 is "
    f"tuned on cu_num = 304 in {CSV.format('a8w8_blockscale')} , kernel name is "
    "a8w8_blockscale_1x128x128_256x16x128x256!"
)


def _feed(lines: list[str]) -> _aiter_ops._AiterUntunedGemmShapes:
    tracker = _aiter_ops._AiterUntunedGemmShapes()
    for msg in [*lines, TUNED_HIT]:
        record = logging.LogRecord("aiter", logging.INFO, "", 0, msg, None, None)
        assert tracker.filter(record)
    return tracker


@pytest.mark.parametrize(
    "lines", [LINES_V0_1_29, LINES_AITER_8822], ids=["v0.1.29", "aiter8822"]
)
def test_counts_each_untuned_shape_once(lines, caplog_vllm):
    tracker = _feed(lines)
    assert {cfg: len(shapes) for cfg, shapes in tracker.shapes.items()} == {
        CSV.format("a8w8_blockscale"): 1,
        CSV.format("a8w8_bpreshuffle"): 1,
        CSV.format("a8w8_mxfp8"): 1,
        "CKGEMM": 1,
        CSV.format("bf16"): 1,
    }

    tracker.log_summary()
    assert "AITER has no tuned config for 5 GEMM shapes (N, K)" in caplog_vllm.text


def test_no_summary_without_misses(caplog_vllm):
    _feed([]).log_summary()
    assert "AITER has no tuned config" not in caplog_vllm.text
