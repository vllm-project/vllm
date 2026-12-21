# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA or XPU required for Model Runner V2 min-p tests",
        allow_module_level=True,
    )

from vllm.v1.worker.gpu.sample.min_p import apply_min_p

DEVICE = torch.device(current_platform.device_type)
NUM_TOKENS = 4
VOCAB_SIZE = 1024
MIN_P_VALUES = (0.2, 0.5)


def _inputs():
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(
        NUM_TOKENS, VOCAB_SIZE, generator=gen, dtype=torch.float32
    ).to(DEVICE)
    expanded_idx_mapping = torch.tensor(
        [0, 0, 1, 1], dtype=torch.int64, device=DEVICE
    )
    min_p = torch.tensor(MIN_P_VALUES, dtype=torch.float32, device=DEVICE)
    return logits, expanded_idx_mapping, min_p


def _expected(logits, expanded_idx_mapping, min_p):
    out = logits.clone()
    apply_min_p(out, expanded_idx_mapping, min_p)
    return out


def test_apply_min_p_filters_contiguous_inputs():
    """Contiguous inputs drop logits below max + log(min_p)."""
    logits = torch.arange(
        VOCAB_SIZE, dtype=torch.float32, device=DEVICE
    ).repeat(NUM_TOKENS, 1)
    before = logits.clone()
    expanded_idx_mapping = torch.tensor(
        [0, 0, 1, 1], dtype=torch.int64, device=DEVICE
    )
    min_p = torch.tensor(MIN_P_VALUES, dtype=torch.float32, device=DEVICE)

    apply_min_p(logits, expanded_idx_mapping, min_p)

    threshold = before.max(dim=-1).values + torch.log(
        min_p[expanded_idx_mapping]
    )
    keep = before >= threshold[:, None]
    assert torch.equal(torch.isneginf(logits), ~keep)
    assert torch.equal(logits[keep], before[keep])
    assert torch.isfinite(logits[0]).sum() > torch.isfinite(logits[2]).sum()


def test_apply_min_p_strided_min_p():
    """A strided min_p view must read its logical values."""
    logits, expanded_idx_mapping, min_p = _inputs()
    expected = _expected(logits, expanded_idx_mapping, min_p)
    storage = torch.full(
        (2 * min_p.numel(),), -9.0, dtype=torch.float32, device=DEVICE
    )
    storage[::2] = min_p
    strided_min_p = storage[::2]
    assert torch.equal(strided_min_p, min_p)
    assert not strided_min_p.is_contiguous()

    apply_min_p(logits, expanded_idx_mapping, strided_min_p)

    assert torch.equal(logits, expected)


def test_apply_min_p_strided_expanded_idx_mapping():
    """A strided expanded_idx_mapping view must gather the mapped rows."""
    logits, expanded_idx_mapping, min_p = _inputs()
    expected = _expected(logits, expanded_idx_mapping, min_p)
    storage = torch.tensor(
        [0, 1, 0, 1, 1, 0, 1, 0], dtype=torch.int64, device=DEVICE
    )
    strided_mapping = storage[::2]
    assert torch.equal(strided_mapping, expanded_idx_mapping)
    assert not strided_mapping.is_contiguous()

    apply_min_p(logits, strided_mapping, min_p)

    assert torch.equal(logits, expected)


def test_apply_min_p_non_contiguous_logits():
    """Non-unit inner-stride logits must be filtered in place via the view."""
    logits, expanded_idx_mapping, min_p = _inputs()
    expected = _expected(logits, expanded_idx_mapping, min_p)
    storage = logits.t().contiguous()
    strided_logits = storage.t()
    assert torch.equal(strided_logits, logits)
    assert strided_logits.stride(1) != 1

    apply_min_p(strided_logits, expanded_idx_mapping, min_p)

    assert torch.equal(strided_logits, expected)
