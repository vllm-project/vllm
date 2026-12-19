# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the replicated-embedding fused gather/norm kernels
(`vllm.model_executor.layers.fused_embed_norm`).

The guarantee: enabling `VLLM_REPLICATE_EMBED` (replicated table + fused
kernels) must not change model outputs. The gathered residual is bit-exact and
the fused norms match the unfused reference.
"""

import pytest
import torch

from vllm.model_executor.layers.fused_embed_norm import (
    fused_embed_eh_norm,
    fused_embed_norm,
)

# The (untouched) eh-norm the replicate path must match.
from vllm.models.common.ops.fused_eh_norm import fused_eh_norm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DEVICE = current_platform.device_type
DTYPE = torch.bfloat16
VOCAB, HIDDEN, NUM_TOKENS, EPS = 8192, 4096, 129, 1e-6

requires_gpu = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="fused embed/norm Triton kernels require a CUDA/ROCm/XPU device",
)


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    # Full-precision (fp32) reference RMSNorm.
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return x.float() * torch.rsqrt(var + eps) * w.float()


@requires_gpu
@torch.inference_mode()
def test_fused_embed_norm_matches_reference():
    """Main-model fusion: the residual is the exact gather and the second output
    is a correct RMSNorm. The norm matches a full-precision reference to ~2 bf16
    ulp (rtol 1e-2) -- that gap is bf16 rounding, not the kernel."""
    set_random_seed(13)
    table = torch.randn(VOCAB, HIDDEN, dtype=DTYPE, device=DEVICE)
    ids = torch.randint(0, VOCAB, (NUM_TOKENS,), dtype=torch.int32, device=DEVICE)
    weight = torch.empty(HIDDEN, dtype=DTYPE, device=DEVICE).normal_(1.0, 0.1)

    residual, normed = fused_embed_norm(ids, table, chain_weight=weight, eps=EPS)

    embeds = table[ids.long()]
    torch.testing.assert_close(residual, embeds, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        normed.float(), _rmsnorm(embeds, weight, EPS), atol=1e-3, rtol=1e-2
    )


@requires_gpu
@torch.inference_mode()
def test_fused_embed_eh_norm_matches_reference():
    """MTP fusion (folded gather) is bit-exact vs gathering the embeds and
    feeding the untouched `fused_eh_norm`."""
    set_random_seed(13)
    table = torch.randn(VOCAB, HIDDEN, dtype=DTYPE, device=DEVICE)
    ids = torch.randint(0, VOCAB, (NUM_TOKENS,), dtype=torch.int32, device=DEVICE)
    prev = torch.randn(NUM_TOKENS, HIDDEN, dtype=DTYPE, device=DEVICE)
    enorm_w = torch.randn(HIDDEN, dtype=DTYPE, device=DEVICE)
    hnorm_w = torch.randn(HIDDEN, dtype=DTYPE, device=DEVICE)
    positions = torch.arange(NUM_TOKENS, device=DEVICE)  # includes pos 0

    fused = fused_embed_eh_norm(positions, ids, table, prev, enorm_w, hnorm_w, EPS)
    ref = fused_eh_norm(positions, table[ids.long()], prev, enorm_w, hnorm_w, EPS)

    torch.testing.assert_close(fused, ref, atol=0.0, rtol=0.0)


@requires_gpu
@torch.inference_mode()
def test_fused_eh_norm_int64_token_offsets():
    """Output `[N, 2*H]` crosses INT32_MAX element offset at row 131072 when H=8192."""
    free_bytes, _ = torch.accelerator.get_memory_info()
    if free_bytes < 10 * (1024**3):
        pytest.skip("Requires at least 10 GiB free GPU memory")

    n, h = 131073, 8192  # row 131072 * (2 * 8192) = 2^31 > INT32_MAX
    table = torch.ones((4, h), dtype=DTYPE, device=DEVICE)
    ids = torch.zeros(n, dtype=torch.int32, device=DEVICE)
    prev = torch.ones((n, h), dtype=DTYPE, device=DEVICE)
    enorm_w = torch.ones(h, dtype=DTYPE, device=DEVICE)
    hnorm_w = torch.ones(h, dtype=DTYPE, device=DEVICE)
    positions = torch.ones(n, dtype=torch.int32, device=DEVICE)

    out_embed = fused_embed_eh_norm(positions, ids, table, prev, enorm_w, hnorm_w, EPS)
    torch.testing.assert_close(
        out_embed[0],
        torch.ones(2 * h, dtype=DTYPE, device=DEVICE),
        atol=1e-2,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        out_embed[-1],
        torch.ones(2 * h, dtype=DTYPE, device=DEVICE),
        atol=1e-2,
        rtol=1e-2,
    )
    del out_embed
    torch.accelerator.empty_cache()

    embeds = torch.ones((n, h), dtype=DTYPE, device=DEVICE)
    out_eh = fused_eh_norm(positions, embeds, prev, enorm_w, hnorm_w, EPS)
    torch.testing.assert_close(
        out_eh[0], torch.ones(2 * h, dtype=DTYPE, device=DEVICE), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        out_eh[-1], torch.ones(2 * h, dtype=DTYPE, device=DEVICE), atol=1e-2, rtol=1e-2
    )
