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

# The model-local (untouched) eh-norm the replicate path must match.
from vllm.models.deepseek_v32.common.kernels import fused_eh_norm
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
    feeding the untouched model-local `fused_eh_norm`."""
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
def test_fused_embed_norm_strided_and_non_contiguous_inputs():
    """Strided 1D and non-contiguous 2D input_ids/positions must match contiguous."""
    set_random_seed(17)
    hidden = 192  # non-power-of-two hidden dim
    table = torch.randn(512, hidden, dtype=DTYPE, device=DEVICE)
    weight = torch.empty(hidden, dtype=DTYPE, device=DEVICE).normal_(1.0, 0.1)

    # Strided 1D slice input_ids[::2] + padded embed_table (row stride > hidden)
    table_padded = torch.randn(512, hidden + 32, dtype=DTYPE, device=DEVICE)[:, :hidden]
    ids_backing = torch.randint(0, 512, (32,), dtype=torch.int32, device=DEVICE)
    ids_strided = ids_backing[::2]
    res_s, norm_s = fused_embed_norm(
        ids_strided, table_padded, chain_weight=weight, eps=EPS
    )
    res_c, norm_c = fused_embed_norm(
        ids_strided.contiguous(),
        table_padded.contiguous(),
        chain_weight=weight,
        eps=EPS,
    )
    torch.testing.assert_close(res_s, res_c, atol=0.0, rtol=0.0)
    torch.testing.assert_close(norm_s, norm_c, atol=0.0, rtol=0.0)

    # Non-contiguous 2D slice input_ids[:, :2]
    ids_2d = torch.randint(0, 512, (6, 4), dtype=torch.int32, device=DEVICE)[:, :2]
    res_2d = fused_embed_norm(ids_2d, table)
    torch.testing.assert_close(
        res_2d, table[ids_2d.reshape(-1).long()], atol=0.0, rtol=0.0
    )

    # Strided 1D positions & input_ids and padded table/prev in fused_embed_eh_norm
    pos_backing = torch.tensor(
        [0, 5, 1, 0, 2, 0, 3, 7, 0, 9, 4, 0], dtype=torch.int64, device=DEVICE
    )
    pos_strided = pos_backing[::2]  # [0, 1, 2, 3, 0, 4]
    ids_eh = ids_backing[:12:2]
    prev_backing = torch.randn(6, hidden + 32, dtype=DTYPE, device=DEVICE)
    prev_strided = prev_backing[:, :hidden]
    enorm_w = torch.randn(hidden, dtype=DTYPE, device=DEVICE)
    hnorm_w = torch.randn(hidden, dtype=DTYPE, device=DEVICE)

    out_s = fused_embed_eh_norm(
        pos_strided, ids_eh, table_padded, prev_strided, enorm_w, hnorm_w, EPS
    )
    out_c = fused_embed_eh_norm(
        pos_strided.contiguous(),
        ids_eh.contiguous(),
        table_padded.contiguous(),
        prev_strided.contiguous(),
        enorm_w,
        hnorm_w,
        EPS,
    )
    torch.testing.assert_close(out_s, out_c, atol=0.0, rtol=0.0)

    # Singleton hidden width (H == 1) allows non-unit inner strides
    table_h1 = torch.randn(16, 4, dtype=DTYPE, device=DEVICE)[:, ::4]
    prev_h1 = torch.randn(4, 4, dtype=DTYPE, device=DEVICE)[:, ::4]
    w_h1 = torch.ones(4, dtype=DTYPE, device=DEVICE)[::4]
    ids_h1 = torch.tensor([0, 3, 7, 2], dtype=torch.int32, device=DEVICE)
    pos_h1 = torch.tensor([0, 1, 2, 0], dtype=torch.int64, device=DEVICE)
    r_h1, n_h1 = fused_embed_norm(ids_h1, table_h1, chain_weight=w_h1, eps=EPS)
    r_h1_c, n_h1_c = fused_embed_norm(
        ids_h1, table_h1.contiguous(), chain_weight=w_h1.contiguous(), eps=EPS
    )
    torch.testing.assert_close(r_h1, r_h1_c, atol=0.0, rtol=0.0)
    torch.testing.assert_close(n_h1, n_h1_c, atol=0.0, rtol=0.0)
    eh_h1 = fused_embed_eh_norm(pos_h1, ids_h1, table_h1, prev_h1, w_h1, w_h1, EPS)
    eh_h1_c = fused_embed_eh_norm(
        pos_h1,
        ids_h1,
        table_h1.contiguous(),
        prev_h1.contiguous(),
        w_h1.contiguous(),
        w_h1.contiguous(),
        EPS,
    )
    torch.testing.assert_close(eh_h1, eh_h1_c, atol=0.0, rtol=0.0)

    # Non-contiguous 2D input_ids in fused_embed_eh_norm
    pos_12 = torch.arange(12, device=DEVICE)
    prev_12 = torch.randn(12, hidden, dtype=DTYPE, device=DEVICE)
    out_2d = fused_embed_eh_norm(pos_12, ids_2d, table, prev_12, enorm_w, hnorm_w, EPS)
    out_2d_ref = fused_embed_eh_norm(
        pos_12, ids_2d.reshape(-1).contiguous(), table, prev_12, enorm_w, hnorm_w, EPS
    )
    torch.testing.assert_close(out_2d, out_2d_ref, atol=0.0, rtol=0.0)


@requires_gpu
@torch.inference_mode()
def test_fused_embed_norm_empty_and_invalid_strides():
    """Empty batches/widths return cleanly and non-unit inner strides are rejected."""
    table = torch.randn(16, 64, dtype=DTYPE, device=DEVICE)
    w = torch.ones(64, dtype=DTYPE, device=DEVICE)

    # Empty token count
    empty_ids = torch.empty((0,), dtype=torch.int32, device=DEVICE)
    empty_pos = torch.empty((0,), dtype=torch.int64, device=DEVICE)
    empty_prev = torch.empty((0, 64), dtype=DTYPE, device=DEVICE)
    res, normed = fused_embed_norm(empty_ids, table, chain_weight=w, eps=EPS)
    assert res.shape == (0, 64) and normed.shape == (0, 64)
    eh_empty = fused_embed_eh_norm(empty_pos, empty_ids, table, empty_prev, w, w, EPS)
    assert eh_empty.shape == (0, 128)

    # Zero hidden width
    table_0 = torch.empty((16, 0), dtype=DTYPE, device=DEVICE)
    w_0 = torch.empty((0,), dtype=DTYPE, device=DEVICE)
    ids_2 = torch.zeros((2,), dtype=torch.int32, device=DEVICE)
    pos_2 = torch.arange(2, device=DEVICE)
    prev_0 = torch.empty((2, 0), dtype=DTYPE, device=DEVICE)
    res0, norm0 = fused_embed_norm(ids_2, table_0, chain_weight=w_0, eps=EPS)
    assert res0.shape == (2, 0) and norm0.shape == (2, 0)
    eh0 = fused_embed_eh_norm(pos_2, ids_2, table_0, prev_0, w_0, w_0, EPS)
    assert eh0.shape == (2, 0)

    # Non-unit inner strides rejected
    bad_table = torch.randn(16, 128, dtype=DTYPE, device=DEVICE)[:, ::2]
    bad_w = torch.ones(128, dtype=DTYPE, device=DEVICE)[::2]
    bad_prev = torch.randn(2, 128, dtype=DTYPE, device=DEVICE)[:, ::2]
    with pytest.raises(AssertionError, match="embed_table"):
        fused_embed_norm(ids_2, bad_table)
    with pytest.raises(AssertionError, match="embed_table"):
        fused_embed_eh_norm(
            pos_2,
            ids_2,
            bad_table,
            torch.randn(2, 64, dtype=DTYPE, device=DEVICE),
            w,
            w,
            EPS,
        )
    with pytest.raises(AssertionError, match="chain_weight"):
        fused_embed_norm(ids_2, table, chain_weight=bad_w, eps=EPS)
    with pytest.raises(AssertionError, match="previous_hidden"):
        fused_embed_eh_norm(pos_2, ids_2, table, bad_prev, w, w, EPS)
    with pytest.raises(AssertionError, match="enorm_w"):
        fused_embed_eh_norm(
            pos_2,
            ids_2,
            table,
            torch.randn(2, 64, dtype=DTYPE, device=DEVICE),
            bad_w,
            w,
            EPS,
        )
    with pytest.raises(AssertionError, match="hnorm_w"):
        fused_embed_eh_norm(
            pos_2,
            ids_2,
            table,
            torch.randn(2, 64, dtype=DTYPE, device=DEVICE),
            w,
            bad_w,
            EPS,
        )
