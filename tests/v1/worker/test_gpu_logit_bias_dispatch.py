# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")


def _test_device():
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        return torch.device(current_platform.device_type)
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return None


_DEVICE = _test_device()
pytestmark = pytest.mark.skipif(
    _DEVICE is None,
    reason="requires CUDA, ROCm, XPU, or TRITON_INTERPRET=1",
)

from vllm.v1.worker.gpu.sample.logit_bias import apply_logit_bias  # noqa: E402

NUM_TOKENS = 4
VOCAB_SIZE = 64
NUM_REQS = 2
WIDTH = 8


def _inputs():
    """One valid dispatch: rows [0, 0, 1, 1] bias token 3 / 7 by +1.0."""
    logits = torch.arange(
        NUM_TOKENS * VOCAB_SIZE, dtype=torch.float32, device=_DEVICE
    ).view(NUM_TOKENS, VOCAB_SIZE)
    expanded_idx_mapping = torch.tensor(
        [0, 0, 1, 1], dtype=torch.int64, device=_DEVICE
    )
    pos = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=_DEVICE)
    num_allowed_token_ids = torch.zeros(NUM_REQS, dtype=torch.int32, device=_DEVICE)
    allowed_token_ids = torch.zeros(
        (NUM_REQS, WIDTH), dtype=torch.int32, device=_DEVICE
    )
    num_logit_bias = torch.ones(NUM_REQS, dtype=torch.int32, device=_DEVICE)
    logit_bias_token_ids = torch.zeros(
        (NUM_REQS, WIDTH), dtype=torch.int32, device=_DEVICE
    )
    logit_bias = torch.ones((NUM_REQS, WIDTH), dtype=torch.float32, device=_DEVICE)
    min_lens = torch.zeros(NUM_REQS, dtype=torch.int32, device=_DEVICE)
    num_stop_token_ids = torch.zeros(NUM_REQS, dtype=torch.int32, device=_DEVICE)
    restore_when_all_masked = torch.zeros(
        NUM_REQS, dtype=torch.int32, device=_DEVICE
    )
    stop_token_ids = torch.zeros((NUM_REQS, WIDTH), dtype=torch.int32, device=_DEVICE)
    logit_bias_token_ids[0, 0] = 3
    logit_bias_token_ids[1, 0] = 7
    args = [
        logits,
        expanded_idx_mapping,
        pos,
        num_allowed_token_ids,
        allowed_token_ids,
        num_logit_bias,
        logit_bias_token_ids,
        logit_bias,
        min_lens,
        num_stop_token_ids,
        restore_when_all_masked,
        stop_token_ids,
    ]
    return args, logits


def _column_strided(tensor):
    backing = torch.zeros(
        *tensor.shape[:-1], 2 * tensor.shape[-1], dtype=tensor.dtype,
        device=tensor.device,
    )
    view = backing[..., ::2]
    view.copy_(tensor)
    assert torch.equal(view, tensor) and not view.is_contiguous()
    return view


def _row_strided(tensor):
    backing = torch.zeros(2 * tensor.numel(), dtype=tensor.dtype, device=tensor.device)
    view = backing[::2]
    view.copy_(tensor)
    assert torch.equal(view, tensor) and not view.is_contiguous()
    return view


def test_strided_inputs_are_read_as_logical_views():
    args, logits = _inputs()
    apply_logit_bias(*args)
    expected = logits.clone()

    strided, strided_logits = _inputs()
    strided_logits = _column_strided(strided_logits)
    strided[0] = strided_logits
    for idx in (1, 2, 3, 5, 8, 9, 10):
        strided[idx] = _row_strided(strided[idx])
    for idx in (4, 6, 7, 11):
        strided[idx] = _column_strided(strided[idx])
    apply_logit_bias(*strided)
    assert torch.equal(strided_logits, expected)


@pytest.mark.parametrize("idx", [4, 6, 7, 11])
def test_rejects_short_metadata_rows(idx):
    args, _ = _inputs()
    args[idx] = args[idx][:1].contiguous()
    with pytest.raises(ValueError, match="rows"):
        apply_logit_bias(*args)


def test_rejects_mismatched_bias_table_shapes():
    args, _ = _inputs()
    args[6] = args[6][:, :4].contiguous()
    with pytest.raises(ValueError, match="same shape"):
        apply_logit_bias(*args)


@pytest.mark.parametrize("idx", [3, 5, 8, 9, 10])
def test_rejects_short_count_vectors(idx):
    args, _ = _inputs()
    args[idx] = args[idx][:1].contiguous()
    with pytest.raises(ValueError, match="entries"):
        apply_logit_bias(*args)


@pytest.mark.parametrize("idx", [1, 2])
def test_rejects_short_row_mapping(idx):
    args, _ = _inputs()
    args[idx] = args[idx][: NUM_TOKENS - 1].contiguous()
    with pytest.raises(ValueError, match="entries"):
        apply_logit_bias(*args)


def test_logit_bias_count_beyond_table_width_is_clamped():
    args, logits = _inputs()
    before = logits.clone()
    args[5] = torch.tensor([WIDTH + 2, 0], dtype=torch.int32, device=_DEVICE)
    ids = torch.zeros((NUM_REQS, WIDTH), dtype=torch.int32, device=_DEVICE)
    vals = torch.zeros((NUM_REQS, WIDTH), dtype=torch.float32, device=_DEVICE)
    ids[0] = torch.arange(WIDTH, dtype=torch.int32, device=_DEVICE)
    vals[0] = 1.0
    ids[1, :2] = 20
    vals[1, :2] = 100.0
    args[6] = ids
    args[7] = vals
    # Widen another table so BLOCK_SIZE exceeds logit_bias's column count.
    args[11] = torch.zeros((NUM_REQS, 2 * WIDTH), dtype=torch.int32, device=_DEVICE)

    apply_logit_bias(*args)

    assert torch.equal(logits[0, :WIDTH], before[0, :WIDTH] + 1.0)
    assert torch.equal(logits[0, WIDTH:], before[0, WIDTH:])
    assert torch.equal(logits[2:], before[2:])


def test_allowed_count_beyond_table_width_is_clamped():
    args, logits = _inputs()
    before = logits.clone()
    args[3] = torch.tensor([WIDTH + 2, 0], dtype=torch.int32, device=_DEVICE)
    ids = torch.zeros((NUM_REQS, WIDTH), dtype=torch.int32, device=_DEVICE)
    ids[0] = torch.arange(WIDTH, dtype=torch.int32, device=_DEVICE)
    ids[1, :2] = 20
    args[4] = ids
    args[11] = torch.zeros((NUM_REQS, 2 * WIDTH), dtype=torch.int32, device=_DEVICE)

    apply_logit_bias(*args)

    assert torch.isfinite(logits[0, :WIDTH]).all()
    assert torch.isneginf(logits[0, WIDTH:]).all()
    assert torch.isfinite(logits[2, 20]) and torch.isfinite(logits[2, 21])


def test_stop_count_beyond_table_width_is_clamped():
    args, logits = _inputs()
    before = logits.clone()
    args[5] = torch.zeros(NUM_REQS, dtype=torch.int32, device=_DEVICE)
    args[8] = torch.full((NUM_REQS,), 10, dtype=torch.int32, device=_DEVICE)
    args[9] = torch.tensor([WIDTH + 2, 0], dtype=torch.int32, device=_DEVICE)
    ids = torch.zeros((NUM_REQS, WIDTH), dtype=torch.int32, device=_DEVICE)
    ids[0] = torch.arange(WIDTH, dtype=torch.int32, device=_DEVICE)
    ids[1, :2] = 20
    args[11] = ids
    # Widen the bias tables so BLOCK_SIZE exceeds stop_token_ids's width.
    args[6] = torch.zeros((NUM_REQS, 2 * WIDTH), dtype=torch.int32, device=_DEVICE)
    args[7] = torch.zeros((NUM_REQS, 2 * WIDTH), dtype=torch.float32, device=_DEVICE)

    apply_logit_bias(*args)

    assert torch.isneginf(logits[0, :WIDTH]).all()
    assert torch.isneginf(logits[1, :WIDTH]).all()
    assert torch.equal(logits[0, WIDTH:], before[0, WIDTH:])
    assert torch.equal(logits[1, WIDTH:], before[1, WIDTH:])
    assert logits[0, 20] == before[0, 20]
