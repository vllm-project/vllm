# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the XPU sequence-parallel GEMM+RS wrappers."""

import pytest
import torch
import torch.multiprocessing as mp

from tests.models.common.ops.xpu.sp_utils import build_linear, init_rank
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deepsymm
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="GEMM+RS is XPU-only."
)

# (backend, linear kind). There is no Torch symm GEMM+RS.
CASES = [
    ("deepsymm", "bf16"),
    ("deepsymm", "fp8"),
    ("deepsymm", "fp8_e8m0"),
    ("deepsymm", "mxfp8_xpu"),
    ("unfused", "bf16"),
    ("unfused", "fp8"),
]


def _check_gemm_rs(
    rank: int, tp_size: int, distributed_init_port: str, backend: str, kind: str
) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.common.ops.sequence_parallel import sp_shard
    from vllm.models.common.ops.xpu import gemm_rs as rs

    device = init_rank(rank, tp_size, distributed_init_port)
    linear = build_linear(device, rank, kind, row=True)

    if backend == "unfused":
        cls = rs.GemmRs
    else:
        cls = rs.DeepSymmBF16GemmRs if kind == "bf16" else rs.DeepSymmQuantGemmRs
    ok, reason = cls.can_implement(linear)
    assert ok, reason
    gemm_rs = cls(linear)

    # Below the fused threshold, above it, and ragged (never fused).
    for num_tokens in (100, 101, 1022):
        x = torch.randn(num_tokens, linear.input_size_per_partition, device=device)
        x = x.bfloat16()
        assert gemm_rs._can_fuse(x) == (
            backend == "deepsymm" and num_tokens // tp_size >= 128
        )
        expected, _ = linear(x)
        actual = gemm_rs(x)
        atol = 2e-2 if kind == "bf16" else 0.1
        torch.testing.assert_close(actual, sp_shard(expected), rtol=2**-6, atol=atol)
    torch.distributed.barrier(get_tp_group().device_group)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("backend,kind", CASES, ids=[f"{b}-{k}" for b, k in CASES])
def test_gemm_rs_matches_linear(backend: str, kind: str):
    """Each GEMM+RS class, fused and unfused, matches the shard of the plain
    row-parallel linear's all-reduced output, including the bias."""
    if backend == "deepsymm" and not has_deepsymm():
        pytest.skip("deep_symm is not installed")
    mp.spawn(_check_gemm_rs, args=(2, str(get_open_port()), backend, kind), nprocs=2)


def _check_get_gemm_rs(rank: int, tp_size: int, distributed_init_port: str) -> None:
    from vllm.models.common.ops.xpu import gemm_rs as rs

    device = init_rank(rank, tp_size, distributed_init_port)
    deep = has_deepsymm()
    cases = [
        ("bf16", True, rs.DeepSymmBF16GemmRs if deep else rs.GemmRs),
        ("fp8", True, rs.DeepSymmQuantGemmRs if deep else rs.GemmRs),
        ("mxfp8_xpu", True, rs.DeepSymmQuantGemmRs if deep else rs.GemmRs),
        # DeepSymm does not support weight-only block FP8.
        ("fp8", False, rs.GemmRs),
    ]
    for kind, strict, expected_cls in cases:
        linear = build_linear(device, rank, kind, row=True, strict=strict)
        assert type(rs.get_gemm_rs(linear)) is expected_cls, (kind, strict)


@multi_gpu_test(num_gpus=2)
def test_get_gemm_rs_selects_backend():
    """`get_gemm_rs` prefers DeepSymm when installed and falls back to the
    unfused GEMM+RS for layers DeepSymm cannot fuse."""
    mp.spawn(_check_get_gemm_rs, args=(2, str(get_open_port())), nprocs=2)
