# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the XPU sequence-parallel AG+GEMM wrappers."""

import pytest
import torch
import torch.multiprocessing as mp

from tests.models.common.ops.xpu.sp_utils import HIDDEN_SIZE, build_linear, init_rank
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deepsymm
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="AG+GEMM is XPU-only."
)

# (backend, linear kind, strict W8A8). Weight-only FP8 only exists for Torch symm.
CASES = [
    ("deepsymm", "bf16", True),
    ("torchsymm", "bf16", True),
    ("deepsymm", "fp8", True),
    ("deepsymm", "fp8_e8m0", True),
    ("deepsymm", "fp8_online", True),
    ("torchsymm", "fp8", False),
    ("torchsymm", "fp8", True),
    ("torchsymm", "fp8_online", False),
    ("torchsymm", "fp8_online", True),
    ("deepsymm", "mxfp8_xpu", True),
    ("deepsymm", "mxfp8_online", True),
    ("deepsymm", "mxfp8_inc", True),
    ("torchsymm", "mxfp8_xpu", True),
    ("torchsymm", "mxfp8_torch", True),
    ("torchsymm", "mxfp8_online", True),
    ("torchsymm", "mxfp8_inc", True),
]


def _check_ag_gemm(
    rank: int,
    tp_size: int,
    distributed_init_port: str,
    backend: str,
    kind: str,
    strict: bool,
) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.common.ops.sequence_parallel import sp_all_gather
    from vllm.models.common.ops.xpu import ag_gemm as ag

    device = init_rank(rank, tp_size, distributed_init_port)
    linear = build_linear(device, rank, kind, strict=strict)

    quant = kind.partition("_")[0]
    cls = {
        ("deepsymm", "bf16"): ag.DeepSymmBF16AgGemm,
        ("deepsymm", "fp8"): ag.DeepSymmQuantAgGemm,
        ("deepsymm", "mxfp8"): ag.DeepSymmQuantAgGemm,
        ("torchsymm", "bf16"): ag.TorchSymmBF16AgGemm,
        ("torchsymm", "fp8"): ag.TorchSymmFp8BlockAgGemm,
        ("torchsymm", "mxfp8"): ag.TorchSymmMxfp8AgGemm,
    }[backend, quant]
    ok, reason = cls.can_implement(linear)
    assert ok, reason
    ag_gemm = cls(linear)

    min_fuse_tokens = 128 if backend == "deepsymm" else 512
    # DeepSymm FP8 adds the bias in its epilogue, so it can differ by one bf16
    # ulp from the plain linear.
    exact = strict and quant != "bf16" and (backend == "torchsymm" or quant == "mxfp8")
    # Below both fused thresholds, between them, and above both, with a ragged
    # token count.
    for tokens_per_rank in (64, 256, 640, 1024):
        x = torch.randn(tokens_per_rank, HIDDEN_SIZE, device=device).bfloat16()
        num_tokens = tokens_per_rank * tp_size - 3
        assert ag_gemm._can_fuse(x, num_tokens) == (tokens_per_rank >= min_fuse_tokens)
        expected, _ = linear(sp_all_gather(x)[:num_tokens])
        actual = ag_gemm(x, num_tokens)
        if exact:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif quant == "bf16" or backend == "deepsymm":
            torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2e-2)
        else:
            torch.testing.assert_close(actual, expected, rtol=2**-7, atol=1e-3)
    torch.distributed.barrier(get_tp_group().device_group)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    "backend,kind,strict", CASES, ids=[f"{b}-{k}-strict{int(s)}" for b, k, s in CASES]
)
def test_ag_gemm_matches_linear(backend: str, kind: str, strict: bool):
    """Each AG+GEMM class, fused and unfused, matches the plain linear on the
    gathered input, for BF16, block-FP8 and MXFP8 weights from checkpoints,
    online quantization and INC."""
    if backend == "deepsymm" and not has_deepsymm():
        pytest.skip("deep_symm is not installed")
    mp.spawn(
        _check_ag_gemm,
        args=(2, str(get_open_port()), backend, kind, strict),
        nprocs=2,
    )


def _check_get_ag_gemm(rank: int, tp_size: int, distributed_init_port: str) -> None:
    from vllm.models.common.ops.xpu import ag_gemm as ag

    device = init_rank(rank, tp_size, distributed_init_port)
    deep = has_deepsymm()
    cases = [
        ("bf16", True, ag.DeepSymmBF16AgGemm if deep else ag.TorchSymmBF16AgGemm),
        ("fp8", True, ag.DeepSymmQuantAgGemm if deep else ag.TorchSymmFp8BlockAgGemm),
        # Weight-only block FP8 and the Torch MXFP8 kernel are not supported by
        # DeepSymm.
        ("fp8", False, ag.TorchSymmFp8BlockAgGemm),
        (
            "mxfp8_xpu",
            True,
            ag.DeepSymmQuantAgGemm if deep else ag.TorchSymmMxfp8AgGemm,
        ),
        ("mxfp8_torch", True, ag.TorchSymmMxfp8AgGemm),
    ]
    for kind, strict, expected_cls in cases:
        linear = build_linear(device, rank, kind, strict=strict)
        assert type(ag.get_ag_gemm(linear)) is expected_cls, (kind, strict)


@multi_gpu_test(num_gpus=2)
def test_get_ag_gemm_selects_backend():
    """`get_ag_gemm` prefers DeepSymm when installed and falls back to Torch
    symm for the layers DeepSymm cannot fuse."""
    mp.spawn(_check_get_ag_gemm, args=(2, str(get_open_port())), nprocs=2)
