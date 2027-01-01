# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the fused dual-GemmaRMSNorm kernels used by MTP drafters.

The kernels must match the eager Gemma-style RMSNorm reference (scale by
`1 + weight`, fp32 accumulation): `fused_pre_fc_norms` concatenates two
same-width norms for the Qwen3.5 drafter's single FC, and
`fused_pre_fc_norms_split` normalizes two different widths into separate
outputs for the Qwen4Exp drafter's two FC GEMMs.
"""

import pytest
import torch

from vllm.kernels.triton.fused_pre_fc_norms import (
    fused_pre_fc_norms,
    fused_pre_fc_norms_split,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

EPS = 1e-6
DTYPES = [torch.bfloat16, torch.float16, torch.float32]
NUM_TOKENS = [1, 129]
HIDDEN_SIZES = [2048, 4096]
# (rtol, atol) per dtype; the kernel accumulates in fp32 like the reference,
# so the gap is output rounding and reduction order only.
TOLS = {
    torch.bfloat16: (1e-2, 1e-3),
    torch.float16: (1e-3, 1e-4),
    torch.float32: (1e-5, 1e-5),
}

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="fused pre-fc norms Triton kernel requires a CUDA device",
)


def _gemma_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return (x * torch.rsqrt(var + eps) * (w.float() + 1.0)).to(dtype)


@requires_cuda
@torch.inference_mode()
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_pre_fc_norms_correctness(
    num_tokens: int, hidden_size: int, dtype: torch.dtype
):
    """Fused kernel == cat([norm_e(embeds), norm_h(hidden)]) for Gemma-style
    (1 + w) norms with non-zero weights."""
    set_random_seed(0)
    embeds = torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda")
    hidden = torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda")
    emb_w = torch.randn(hidden_size, dtype=dtype, device="cuda") * 0.2
    hid_w = torch.randn(hidden_size, dtype=dtype, device="cuda") * 0.2

    fused = fused_pre_fc_norms(embeds, hidden, emb_w, hid_w, EPS)
    ref = torch.cat(
        [_gemma_rmsnorm(embeds, emb_w, EPS), _gemma_rmsnorm(hidden, hid_w, EPS)],
        dim=-1,
    )

    assert fused.shape == (num_tokens, 2 * hidden_size)
    rtol, atol = TOLS[dtype]
    torch.testing.assert_close(fused.float(), ref.float(), rtol=rtol, atol=atol)


@requires_cuda
@torch.inference_mode()
@pytest.mark.parametrize("hidden_size", [256, 300])
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_pre_fc_norms_strided_inputs(dtype: torch.dtype, hidden_size: int):
    """Regression for #70758: column-strided, transposed, row-strided, and
    strided-weight inputs must match the contiguous kernel bit-for-bit without
    extra copies."""
    set_random_seed(0)
    num_tokens = 8
    embeds = torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda")
    hidden = torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda")
    emb_w = torch.randn(hidden_size, dtype=dtype, device="cuda") * 0.2
    hid_w = torch.randn(hidden_size, dtype=dtype, device="cuda") * 0.2

    ref = fused_pre_fc_norms(embeds, hidden, emb_w, hid_w, EPS)

    # Column-strided view (inner stride = 4)
    big_e = torch.randn(num_tokens, hidden_size * 4, dtype=dtype, device="cuda")
    col_strided_e = big_e[..., ::4]
    col_strided_e.copy_(embeds)
    out = fused_pre_fc_norms(col_strided_e, hidden, emb_w, hid_w, EPS)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    # Transposed view (inner stride != 1)
    transposed_h = hidden.T.contiguous().T
    out = fused_pre_fc_norms(embeds, transposed_h, emb_w, hid_w, EPS)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    # Row-strided view (outer stride != H, inner stride == 1)
    big_row = torch.randn(num_tokens * 2, hidden_size, dtype=dtype, device="cuda")
    row_strided_h = big_row[::2]
    row_strided_h.copy_(hidden)
    out = fused_pre_fc_norms(embeds, row_strided_h, emb_w, hid_w, EPS)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    # Non-contiguous 1D weights combined with strided 2D inputs
    strided_ew = torch.randn(hidden_size * 2, dtype=dtype, device="cuda")[::2]
    strided_ew.copy_(emb_w)
    strided_hw = torch.randn(hidden_size * 2, dtype=dtype, device="cuda")[::2]
    strided_hw.copy_(hid_w)
    out = fused_pre_fc_norms(col_strided_e, transposed_h, strided_ew, strided_hw, EPS)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    # Empty batch returns empty (0, 2H) tensor without launching a 0-block grid
    empty_out = fused_pre_fc_norms(
        col_strided_e[:0], transposed_h[:0], strided_ew, strided_hw, EPS
    )
    assert empty_out.shape == (0, 2 * hidden_size)
    assert empty_out.dtype == dtype


@requires_cuda
@torch.inference_mode()
@pytest.mark.parametrize("strided_hidden", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_pre_fc_norms_split_correctness(
    num_tokens: int, dtype: torch.dtype, strided_hidden: bool
):
    """Two-width variant (Qwen4Exp MTP: H and hc_count*H feed separate FC
    GEMMs) matches the eager GemmaRMSNorm reference and returns contiguous
    outputs, also for a strided hidden-stream view."""
    set_random_seed(0)
    h_emb, h_hid = 2560, 4 * 2560
    embeds = torch.randn(num_tokens, h_emb, dtype=dtype, device="cuda")
    hidden = torch.randn(
        num_tokens * 2 if strided_hidden else num_tokens,
        h_hid,
        dtype=dtype,
        device="cuda",
    )
    if strided_hidden:
        hidden = hidden[::2]
    emb_w = torch.randn(h_emb, dtype=dtype, device="cuda") * 0.2
    hid_w = torch.randn(h_hid, dtype=dtype, device="cuda") * 0.2

    emb_out, hid_out = fused_pre_fc_norms_split(embeds, hidden, emb_w, hid_w, EPS)

    assert emb_out.is_contiguous() and hid_out.is_contiguous()
    rtol, atol = TOLS[dtype]
    torch.testing.assert_close(
        emb_out.float(),
        _gemma_rmsnorm(embeds, emb_w, EPS).float(),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        hid_out.float(),
        _gemma_rmsnorm(hidden, hid_w, EPS).float(),
        rtol=rtol,
        atol=atol,
    )
