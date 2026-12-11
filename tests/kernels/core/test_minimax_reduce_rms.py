# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MiniMax QK RMS-norm fused all-reduce kernels and fallbacks."""

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.multiprocessing import spawn

from tests.kernels.utils import opcheck
from tests.utils import ensure_current_vllm_config, init_test_distributed_environment
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.model_executor.layers.minimax_rms_norm import (
    MiniMaxText01RMSNormTP,
    rms_norm_tp,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_random_seed


@ensure_current_vllm_config()
def _worker_forward_qk(
    local_rank,
    world_size,
    port,
    num_tokens,
    hidden_q_full,
    hidden_k_full,
    dtype,
    seed,
    eps,
):
    """Per-rank worker: compare NCCL allreduce path vs Lamport fused kernel."""
    if not hasattr(torch.ops._C, "minimax_allreduce_rms_qk"):
        cleanup_dist_env_and_memory()
        return
    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(
        world_size, 1, local_rank, port, local_rank=local_rank
    )

    hq = hidden_q_full // world_size
    hk = hidden_k_full // world_size

    q_norm = MiniMaxText01RMSNormTP(hidden_q_full, eps=eps).cuda()
    k_norm = MiniMaxText01RMSNormTP(hidden_k_full, eps=eps).cuda()

    set_random_seed(seed)
    qw = torch.randn(hidden_q_full, dtype=dtype, device="cuda")
    kw = torch.randn(hidden_k_full, dtype=dtype, device="cuda")
    q_norm.weight = nn.Parameter(qw[local_rank * hq : (local_rank + 1) * hq])
    k_norm.weight = nn.Parameter(kw[local_rank * hk : (local_rank + 1) * hk])

    torch.manual_seed(seed + 1000 + local_rank)
    qkv = torch.randn(num_tokens, hq + hk + hk, dtype=dtype, device="cuda")

    # Reference: eager all-reduce path. ``forward_qk`` no longer all-reduces
    # the variance (it is the tp==1 / already-reduced building block), so the
    # multi-rank reference must use the eager path that performs the global
    # variance all-reduce, matching the fused kernel below.
    ref_q, ref_k = rms_norm_tp._minimax_qk_norm_tp_eager(
        qkv.clone(),
        q_norm.weight,
        k_norm.weight,
        hq,
        hk,
        world_size,
        eps,
    )

    # Set up Lamport workspace.
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.layers.minimax_rms_norm.lamport_workspace import (
        get_allreduce_workspace,
    )

    workspace = get_allreduce_workspace(
        rank=local_rank,
        world_size=world_size,
        max_tokens=num_tokens,
        process_group=get_tp_group().cpu_group,
    )

    opcheck(
        torch.ops._C.minimax_allreduce_rms_qk,
        (
            qkv.clone(),
            q_norm.weight,
            k_norm.weight,
            workspace,
            hq,
            hk,
            local_rank,
            world_size,
            eps,
        ),
    )
    fused_q, fused_k = torch.ops._C.minimax_allreduce_rms_qk(
        qkv.clone(),
        q_norm.weight,
        k_norm.weight,
        workspace,
        hq,
        hk,
        local_rank,
        world_size,
        eps,
    )
    _, _, fused_v = qkv.split([hq, hk, hk], dim=-1)
    torch.accelerator.synchronize()

    torch.testing.assert_close(
        fused_q,
        ref_q,
        atol=3e-2,
        rtol=3e-2,
    )
    torch.testing.assert_close(fused_k, ref_k, atol=3e-2, rtol=3e-2)

    cleanup_dist_env_and_memory()


@ensure_current_vllm_config()
def _worker_forward_qk_rocm_aiter(
    local_rank: int,
    world_size: int,
    port: str,
    hidden_q_full: int,
    hidden_k_full: int,
    seed: int,
    eps: float,
) -> None:
    """Compare the ROCm AITER fusion with the eager TP implementation."""
    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(
        world_size, 1, local_rank, port, local_rank=local_rank
    )

    try:
        aiter_ar = rocm_aiter_ops.get_aiter_allreduce()
        assert aiter_ar is not None, "AITER custom all-reduce was not initialized"
        assert not aiter_ar.disabled, "AITER custom all-reduce is disabled"
        assert hasattr(aiter_ar.aiter_ca, "custom_fused_qknorm_ar")

        hq = hidden_q_full // world_size
        hk = hidden_k_full // world_size
        test_cases = (
            (1, torch.bfloat16),
            (128, torch.bfloat16),
            (333, torch.bfloat16),
            (1, torch.float16),
            (128, torch.float16),
            (333, torch.float16),
        )

        for num_tokens, dtype in test_cases:
            q_norm = MiniMaxText01RMSNormTP(hidden_q_full, eps=eps).cuda()
            k_norm = MiniMaxText01RMSNormTP(hidden_k_full, eps=eps).cuda()

            set_random_seed(seed)
            q_weight = torch.randn(hidden_q_full, dtype=dtype, device="cuda")
            k_weight = torch.randn(hidden_k_full, dtype=dtype, device="cuda")
            q_norm.weight = nn.Parameter(
                q_weight[local_rank * hq : (local_rank + 1) * hq]
            )
            k_norm.weight = nn.Parameter(
                k_weight[local_rank * hk : (local_rank + 1) * hk]
            )

            torch.manual_seed(seed + num_tokens + local_rank)
            qkv = torch.randn(num_tokens, hq + hk + hk, dtype=dtype, device="cuda")

            ref_q, ref_k = rms_norm_tp._minimax_qk_norm_tp_eager(
                qkv.clone(),
                q_norm.weight,
                k_norm.weight,
                hq,
                hk,
                world_size,
                eps,
            )

            with (
                patch.object(rms_norm_tp, "_MINIMAX_FUSED_AR_RMS_QK", None),
                patch.object(
                    rms_norm_tp,
                    "_minimax_qk_norm_tp_fallback",
                    side_effect=AssertionError(
                        "ROCm AITER test unexpectedly used the fallback"
                    ),
                ),
            ):
                fused_q, fused_k, fused_v = MiniMaxText01RMSNormTP.forward_qkv(
                    q_norm, k_norm, qkv.clone(), hq, hk
                )

            torch.accelerator.synchronize()
            torch.testing.assert_close(fused_q, ref_q, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(fused_k, ref_k, atol=3e-2, rtol=3e-2)
            assert torch.equal(fused_v, qkv[:, hq + hk :])
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="ROCm required",
)
def test_minimax_reduce_rms_qk_rocm_aiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MiniMax TP QK path dispatches to AITER and matches eager RMSNorm."""
    assert is_aiter_found_and_supported(), "AITER requires ROCm CDNA3 or newer"

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_CUSTOM_AR", "1")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")

    world_size = 2
    if current_platform.device_count() < world_size:
        pytest.skip("Need at least two GPUs")

    spawn(
        _worker_forward_qk_rocm_aiter,
        args=(world_size, str(get_open_port()), 6144, 1024, 42, 1e-6),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="CUDA required",
)
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("num_tokens", [1, 128, 333])
@pytest.mark.parametrize(
    "hidden_dims",
    [(6144, 1024)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("eps", [1e-6])
@pytest.mark.parametrize("seed", [42])
def test_minimax_reduce_rms_qk(
    world_size,
    num_tokens,
    hidden_dims,
    dtype,
    eps,
    seed,
):
    num_gpus = current_platform.device_count()
    if num_gpus < world_size:
        pytest.skip(f"Need >= {world_size} GPUs, have {num_gpus}")
    hidden_q_full, hidden_k_full = hidden_dims
    port = str(get_open_port())
    spawn(
        _worker_forward_qk,
        args=(
            world_size,
            port,
            num_tokens,
            hidden_q_full,
            hidden_k_full,
            dtype,
            seed,
            eps,
        ),
        nprocs=world_size,
        join=True,
    )


@ensure_current_vllm_config()
def _worker_scalar_lamport_clear_and_reuse(
    local_rank: int,
    world_size: int,
    port: str,
    seed: int,
    eps: float,
) -> None:
    """Verify scalar Lamport clear sizing, wrap-around, and cross-dtype reuse."""
    assert hasattr(torch.ops._C, "minimax_allreduce_rms_qk")
    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(
        world_size, 1, local_rank, port, local_rank=local_rank
    )
    try:
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.model_executor.layers.minimax_rms_norm.lamport_workspace import (
            get_allreduce_workspace,
        )

        q_size = 3072
        hidden_q_full = q_size * world_size
        workspace = get_allreduce_workspace(
            rank=local_rank,
            world_size=world_size,
            max_tokens=2048,
            process_group=get_tp_group().cpu_group,
        )

        # kv_size=0 routes through the scalar minimax_reduce_rms_kernel_lamport
        # path. Repeated calls wrap the 3-slot Lamport triple buffer, exercise
        # shrink/odd token counts (ceil(bytes / 16)), multi-token grid-stride
        # reductions, and cross-dtype (bf16 <-> fp32) workspace reuse.
        scalar_cases = (
            (1024, torch.bfloat16, 3e-2),
            (1024, torch.bfloat16, 3e-2),
            (1, torch.bfloat16, 3e-2),
            (3, torch.bfloat16, 3e-2),
            (7, torch.bfloat16, 3e-2),
            (2048, torch.bfloat16, 3e-2),
            (128, torch.float32, 1e-4),
            (128, torch.bfloat16, 3e-2),
        )
        q_norm = MiniMaxText01RMSNormTP(hidden_q_full, eps=eps).cuda()
        for call_idx, (num_tokens, dtype, tol) in enumerate(scalar_cases):
            set_random_seed(seed + call_idx)
            qw = torch.randn(hidden_q_full, dtype=dtype, device="cuda")
            q_norm.weight = nn.Parameter(
                qw[local_rank * q_size : (local_rank + 1) * q_size]
            )
            empty_kw = torch.empty(0, dtype=dtype, device="cuda")

            torch.manual_seed(seed + 1000 + call_idx * 10 + local_rank)
            q_in = torch.randn(num_tokens, q_size, dtype=dtype, device="cuda")
            ref_q = q_norm(q_in.clone())

            fused_q, fused_k = torch.ops._C.minimax_allreduce_rms_qk(
                q_in.clone(),
                q_norm.weight,
                empty_kw,
                workspace,
                q_size,
                0,
                local_rank,
                world_size,
                eps,
            )
            torch.accelerator.synchronize()
            assert fused_k.shape == (num_tokens, 0)
            torch.testing.assert_close(fused_q, ref_q, atol=tol, rtol=tol)

        # Verify byte-unit clear_size across dtype changes on the sibling
        # float4 QK kernel sharing the same cached Lamport workspace, wrapping
        # all 3 slots so a post-FP32 BF16 clear is actually read back and checked.
        hq = 6144 // world_size
        hk = 1024 // world_size
        for call_idx, (num_tokens, dtype, tol) in enumerate(
            (
                (333, torch.bfloat16, 3e-2),
                (128, torch.float32, 1e-4),
                (333, torch.bfloat16, 3e-2),
                (333, torch.float32, 1e-4),
                (128, torch.bfloat16, 3e-2),
            )
        ):
            set_random_seed(seed + 200 + call_idx)
            qw_full = torch.randn(6144, dtype=dtype, device="cuda")
            kw_full = torch.randn(1024, dtype=dtype, device="cuda")
            qw_shard = qw_full[local_rank * hq : (local_rank + 1) * hq]
            kw_shard = kw_full[local_rank * hk : (local_rank + 1) * hk]

            torch.manual_seed(seed + 3000 + call_idx * 10 + local_rank)
            qkv = torch.randn(num_tokens, hq + 2 * hk, dtype=dtype, device="cuda")
            ref_q, ref_k = rms_norm_tp._minimax_qk_norm_tp_eager(
                qkv.clone(), qw_shard, kw_shard, hq, hk, world_size, eps
            )
            fused_q, fused_k = torch.ops._C.minimax_allreduce_rms_qk(
                qkv.clone(),
                qw_shard,
                kw_shard,
                workspace,
                hq,
                hk,
                local_rank,
                world_size,
                eps,
            )
            torch.accelerator.synchronize()
            torch.testing.assert_close(fused_q, ref_q, atol=tol, rtol=tol)
            torch.testing.assert_close(fused_k, ref_k, atol=tol, rtol=tol)
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="CUDA required",
)
def test_minimax_reduce_rms_scalar_lamport_clear():
    """Regression test for scalar Lamport clear sizing and workspace reuse."""
    import uuid

    world_size = 2
    num_gpus = current_platform.device_count()
    if num_gpus < world_size:
        pytest.skip(f"Need >= {world_size} GPUs, have {num_gpus}")
    if not (
        torch.cuda.can_device_access_peer(0, 1)
        and torch.cuda.can_device_access_peer(1, 0)
    ):
        pytest.skip("Bidirectional CUDA P2P access required for Lamport IPC")
    spawn(
        _worker_scalar_lamport_clear_and_reuse,
        args=(world_size, uuid.uuid4().hex, 42, 1e-6),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu())
    or not HAS_TRITON,
    reason="CUDA, ROCm or XPU and Triton required",
)
@pytest.mark.parametrize("num_tokens", [1, 7, 128, 333, 2049])
@pytest.mark.parametrize("hidden_dims", [(3072, 512), (768, 256), (3000, 500)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tp_world", [1, 4, 8])
@pytest.mark.parametrize("eps", [1e-6])
@pytest.mark.parametrize("seed", [42])
def test_minimax_qk_norm_triton_fallback(
    monkeypatch, num_tokens, hidden_dims, dtype, tp_world, eps, seed
):
    """Single-GPU check: Triton fallback kernels vs the pure-torch reference.

    The all-reduce is a TP communication barrier, so it is monkeypatched to
    identity here; both the Triton path and the reference see the same
    (patched) reduction. This validates the kernel math and the folded
    `/ tp_world` scaling without needing multiple ranks -- `hidden_dims`
    are the per-rank q/k segment widths.
    """
    monkeypatch.setattr(rms_norm_tp, "_all_reduce_variance", lambda v: v)

    q_size, kv_size = hidden_dims
    device = current_platform.device_type
    torch.manual_seed(seed)
    qkv = torch.randn(num_tokens, q_size + 2 * kv_size, dtype=dtype, device=device)
    q_weight = torch.randn(q_size, dtype=dtype, device=device)
    k_weight = torch.randn(kv_size, dtype=dtype, device=device)

    q_triton, k_triton = rms_norm_tp._minimax_qk_norm_tp_fallback(
        qkv, q_weight, k_weight, q_size, kv_size, 0, tp_world, eps
    )
    q_ref, k_ref = rms_norm_tp._minimax_qk_norm_tp_eager(
        qkv, q_weight, k_weight, q_size, kv_size, tp_world, eps
    )

    torch.testing.assert_close(q_triton, q_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_triton, k_ref, atol=3e-2, rtol=3e-2)
