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
PADDING = 16
MIN_P_VALUES = (0.2, 0.5, 0.3, 0.4)


def _storage_min_p(padding_value):
    storage = torch.full(
        (PADDING,), padding_value, dtype=torch.float32, device=DEVICE
    )
    storage[: len(MIN_P_VALUES)] = torch.tensor(
        MIN_P_VALUES, dtype=torch.float32, device=DEVICE
    )
    return storage[: len(MIN_P_VALUES)]


def _logits():
    gen = torch.Generator().manual_seed(0)
    return torch.randn(
        NUM_TOKENS, VOCAB_SIZE, generator=gen, dtype=torch.float32
    ).to(DEVICE)


def _filtered_control(logits, expanded_idx_mapping, min_p):
    out = logits.clone()
    apply_min_p(out, expanded_idx_mapping, min_p)
    return out


def test_apply_min_p_in_range_mapping():
    """In-range mapping values filter rows with their own thresholds."""
    logits = torch.arange(
        VOCAB_SIZE, dtype=torch.float32, device=DEVICE
    ).repeat(NUM_TOKENS, 1)
    before = logits.clone()
    mapping = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=DEVICE)
    min_p = _storage_min_p(-9.0)

    apply_min_p(logits, mapping, min_p)

    threshold = before.max(dim=-1).values + torch.log(min_p[mapping])
    keep = before >= threshold[:, None]
    assert torch.equal(torch.isneginf(logits), ~keep)
    assert torch.equal(logits[keep], before[keep])


def test_apply_min_p_out_of_range_mapping_is_skipped():
    """Mapping values at or past min_p.shape[0] must not gather a threshold."""
    before = _logits()
    control_mapping = torch.tensor(
        [0, 1, 2, 3], dtype=torch.int64, device=DEVICE
    )
    control = _filtered_control(
        before.clone(), control_mapping, _storage_min_p(0.99)
    )
    for oob_index in (len(MIN_P_VALUES), 9):
        logits = before.clone()
        mapping = torch.tensor(
            [0, 1, 2, oob_index], dtype=torch.int64, device=DEVICE
        )

        apply_min_p(logits, mapping, _storage_min_p(0.99))

        assert torch.equal(logits[:3], control[:3])
        assert torch.equal(logits[3], before[3])
        assert torch.isfinite(logits[3]).all()


def test_apply_min_p_out_of_range_mapping_ignores_backing_storage():
    """Output must not depend on values stored past min_p.shape[0]."""
    mapping = torch.tensor([0, 1, 2, 9], dtype=torch.int64, device=DEVICE)
    control_mapping = torch.tensor(
        [0, 1, 2, 3], dtype=torch.int64, device=DEVICE
    )
    before = _logits()
    outputs = []
    for padding_value in (0.01, 9.0):
        logits = before.clone()
        min_p = _storage_min_p(padding_value)
        control = _filtered_control(logits.clone(), control_mapping, min_p)

        apply_min_p(logits, mapping, min_p)

        assert torch.equal(logits[:3], control[:3])
        assert torch.equal(logits[3], before[3])
        outputs.append(logits)
    assert torch.equal(outputs[0], outputs[1])


def test_apply_min_p_negative_mapping_is_skipped():
    """Negative mapping values must not read before min_p."""
    before = _logits()
    control_mapping = torch.tensor(
        [0, 1, 2, 3], dtype=torch.int64, device=DEVICE
    )
    negative_mapping = torch.tensor(
        [0, 1, 2, -1], dtype=torch.int64, device=DEVICE
    )
    control = _filtered_control(
        before.clone(), control_mapping, _storage_min_p(-9.0)
    )
    logits = before.clone()

    apply_min_p(logits, negative_mapping, _storage_min_p(-9.0))

    assert torch.equal(logits[:3], control[:3])
    assert torch.equal(logits[3], before[3])
