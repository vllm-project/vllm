# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify KDA intra_sub_intra autotune candidates produce bit-identical KKT outputs."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, triton
from vllm.utils.math_utils import next_power_of_2

if not (current_platform.is_cuda_alike() and HAS_TRITON):
    pytest.skip("Requires CUDA or ROCm with Triton", allow_module_level=True)

from vllm.models.glm5next.amd.ops.third_party.kda import kernels as glm_amd_kda
from vllm.models.glm5next.nvidia.ops.third_party.kda import kernels as glm_nv_kda
from vllm.third_party.flash_linear_attention.ops import kda as fla_kda

pytestmark = pytest.mark.skip_global_cleanup


def _autotuner_of(jit_fn: Any) -> Any:
    seen = jit_fn
    while not hasattr(jit_fn, "configs"):
        jit_fn = getattr(jit_fn, "fn", None)
        if jit_fn is None:
            raise AssertionError(f"no triton.Autotuner under {seen!r}")
    return jit_fn


def _pin_single_config(monkeypatch: pytest.MonkeyPatch, tuner: Any, cfg: Any) -> None:
    monkeypatch.setattr(tuner, "configs", [cfg])
    monkeypatch.setattr(tuner, "cache", {})
    monkeypatch.setattr(
        tuner, "best_config", getattr(tuner, "best_config", None), raising=False
    )


def test_glm5next_shares_fla_kda_kkt_and_prunes_wave32_wave64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GLM5Next reuses FLA KDA KKT and prunes wave32/wave64 tiles cleanly."""
    assert (
        glm_amd_kda.chunk_kda_scaled_dot_kkt_fwd is fla_kda.chunk_kda_scaled_dot_kkt_fwd
    )
    assert (
        glm_nv_kda.chunk_kda_scaled_dot_kkt_fwd is fla_kda.chunk_kda_scaled_dot_kkt_fwd
    )

    configs = [triton.Config({}, num_warps=w) for w in (1, 2, 4, 8)]
    bf16 = torch.empty(1, dtype=torch.bfloat16)
    fp32 = torch.empty(1, dtype=torch.float32)

    def pruned_warps(is_gfx9: bool, q: torch.Tensor, k: torch.Tensor, bc: int, bk: int):
        monkeypatch.setattr(fla_kda, "is_gfx9", is_gfx9)
        kept = fla_kda._prune_intra_sub_intra_configs(
            configs, {"q": q, "k": k}, BC=bc, BK=bk
        )
        return [c.num_warps for c in kept]

    # Wave64 (gfx9): 256-thread ceiling and vector-8 tile budget.
    assert pruned_warps(True, bf16, bf16, 16, 32) == [1]
    assert pruned_warps(True, bf16, bf16, 16, 64) == [1, 2]
    assert pruned_warps(True, bf16, bf16, 16, 128) == [1, 2, 4]
    assert pruned_warps(True, bf16, bf16, 8, 128) == [1, 2]
    assert pruned_warps(True, bf16, bf16, 16, 256) == [1, 2, 4]
    assert pruned_warps(True, bf16, fp32, 16, 64) == [1, 2]

    # Wave32 (CUDA / RDNA / gfx1250): vector-8 tile budget + FP32 BK=256 min_threads=64.
    assert pruned_warps(False, bf16, bf16, 16, 32) == [1, 2]
    assert pruned_warps(False, bf16, bf16, 16, 64) == [1, 2, 4]
    assert pruned_warps(False, bf16, bf16, 16, 128) == [1, 2, 4, 8]
    assert pruned_warps(False, bf16, bf16, 8, 128) == [1, 2, 4]
    assert pruned_warps(False, fp32, fp32, 16, 256) == [2, 4, 8]
    assert pruned_warps(False, bf16, fp32, 16, 64) == [1, 2, 4]


@pytest.mark.parametrize("dim", [64, 128, 256], ids=["k64", "k128", "k256"])
@pytest.mark.parametrize("varlen", [False, True], ids=["padded", "varlen"])
@torch.inference_mode()
def test_kda_intra_sub_intra_candidates_are_bit_identical(
    monkeypatch: pytest.MonkeyPatch,
    dim: int,
    varlen: bool,
) -> None:
    """Cancelling ±1.0 and 2^-24 across 4/8/half-row boundaries guards tl.sum order."""
    device = torch.device("cuda")
    warp_size = torch.cuda.get_device_properties(device).warp_size
    num_seqs = 2 if varlen else 1
    seq_len = 16
    total_tokens = num_seqs * seq_len
    half = dim // 2

    q = torch.zeros((1, total_tokens, 1, dim), device=device, dtype=torch.bfloat16)
    k = torch.ones_like(q)
    gk = torch.zeros((1, total_tokens, 1, dim), device=device, dtype=torch.float32)
    for seq_idx in range(num_seqs):
        base = seq_idx * seq_len
        q[0, base + 0, 0, 0] = 1.0
        q[0, base + 0, 0, 1] = -1.0
        q[0, base + 0, 0, 4] = 2**-24
        q[0, base + 1, 0, 0] = 1.0
        q[0, base + 1, 0, 4] = 2**-24
        q[0, base + 1, 0, 5] = -1.0
        q[0, base + 2, 0, 0] = 1.0
        q[0, base + 2, 0, 8] = 2**-24
        q[0, base + 2, 0, 9] = -1.0
        q[0, base + 3, 0, 0] = 1.0
        q[0, base + 3, 0, half] = 2**-24
        q[0, base + 3, 0, half + 1] = -1.0
        for row in (1, 2, 3):
            k[0, base + row, 0] = q[0, base + row, 0]
        if varlen:
            gk[0, base + 1, 0, :] = -1.0

    beta = torch.full((1, total_tokens, 1), 0.5, device=device, dtype=torch.float32)
    cu_seqlens = (
        torch.tensor([0, 16, 32], dtype=torch.int32, device=device) if varlen else None
    )

    inter_tuner = _autotuner_of(
        fla_kda.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter
    )
    _pin_single_config(monkeypatch, inter_tuner, inter_tuner.configs[0])

    intra_tuner = _autotuner_of(
        fla_kda.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra
    )
    bk = max(next_power_of_2(dim), 16)
    candidates = intra_tuner.early_config_prune(
        intra_tuner.configs, {"q": q, "k": k}, BC=16, BK=bk
    )
    max_threads = min(max((16 * bk) // 8, warp_size), 256)
    assert [c.num_warps for c in candidates] == [
        w for w in (1, 2, 4, 8) if w * warp_size <= max_threads
    ]

    expected: tuple[torch.Tensor, torch.Tensor] | None = None
    for cfg in candidates:
        with monkeypatch.context() as mp:
            _pin_single_config(mp, intra_tuner, cfg)
            a_out, aqk_out = fla_kda.chunk_kda_scaled_dot_kkt_fwd(
                q=q,
                k=k,
                gk=gk,
                beta=beta,
                scale=dim**-0.5,
                cu_seqlens=cu_seqlens,
            )
        if expected is None:
            expected = (a_out.clone(), aqk_out.clone())
        else:
            assert torch.equal(a_out, expected[0]), f"A differed under {cfg}"
            assert torch.equal(aqk_out, expected[1]), f"Aqk differed under {cfg}"


@torch.inference_mode()
def test_kda_intra_sub_intra_bc_cache_key_and_fp32_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BC is in the autotune cache key at fixed BT and FP32 BK=256 matches."""
    device = torch.device("cuda")
    inter_tuner = _autotuner_of(
        fla_kda.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter
    )
    _pin_single_config(monkeypatch, inter_tuner, inter_tuner.configs[0])
    intra_tuner = _autotuner_of(
        fla_kda.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra
    )

    # Launch the kernel directly with fixed BT=64, BK=128 and BC in (16, 8) so
    # only BC varies in key=["BC", "BK", "BT"].
    q_bf16 = torch.zeros((1, 16, 1, 128), device=device, dtype=torch.bfloat16)
    k_bf16 = torch.ones_like(q_bf16)
    gk_bf16 = torch.zeros((1, 16, 1, 128), device=device, dtype=torch.float32)
    beta = torch.full((1, 16, 1), 0.5, device=device, dtype=torch.float32)
    a_buf = torch.zeros((1, 16, 1, 64), device=device, dtype=torch.float32)
    aqk_buf = torch.zeros_like(a_buf)
    with monkeypatch.context() as mp:
        mp.setattr(intra_tuner, "cache", {})
        for bc in (16, 8):
            fla_kda.chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra[
                (1, 64 // bc, 1)
            ](
                q=q_bf16,
                k=k_bf16,
                g=gk_bf16,
                beta=beta,
                A=a_buf,
                Aqk=aqk_buf,
                scale=128**-0.5,
                cu_seqlens=None,
                chunk_indices=None,
                T=16,
                H=1,
                K=128,
                BT=64,
                BC=bc,
                BK=128,
            )
        assert len(intra_tuner.cache) == 2

    q_f32 = torch.zeros((1, 16, 1, 256), device=device, dtype=torch.float32)
    k_f32 = torch.ones_like(q_f32)
    q_f32[0, 0, 0, 0] = 1.0
    q_f32[0, 0, 0, 4] = -1.0
    q_f32[0, 0, 0, 128] = 2**-24
    fp32_candidates = intra_tuner.early_config_prune(
        intra_tuner.configs, {"q": q_f32, "k": k_f32}, BC=16, BK=256
    )
    ref_a: torch.Tensor | None = None
    for cfg in fp32_candidates:
        with monkeypatch.context() as mp:
            _pin_single_config(mp, intra_tuner, cfg)
            a_out, _ = fla_kda.chunk_kda_scaled_dot_kkt_fwd(
                q=q_f32,
                k=k_f32,
                gk=torch.zeros_like(q_f32),
                beta=beta,
                scale=256**-0.5,
            )
        if ref_a is None:
            ref_a = a_out.clone()
        else:
            assert torch.equal(a_out, ref_a), f"FP32 A differed under {cfg}"
