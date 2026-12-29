# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

pytest.importorskip("cutlass")

from vllm.model_executor.layers.attention.sparse_mla_attention import (
    _build_topk_mask,
    _topk_mask_shape,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_build_topk_mask_single_request_matches_generic_path() -> None:
    topk = torch.tensor(
        [[0, 31, 32, 63, -1], [1, 64, 127, -1, -1]],
        dtype=torch.int32,
        device="cuda",
    )

    num_words = (128 + 31) // 32
    single_out = torch.zeros(1, 2, num_words, dtype=torch.int32, device="cuda")
    generic_out = torch.zeros(2, 1, num_words, dtype=torch.int32, device="cuda")
    single_req = _build_topk_mask([topk], [2], 2, 128, single_out)
    generic = _build_topk_mask([topk[:1], topk[1:]], [1, 1], 1, 128, generic_out)

    torch.testing.assert_close(single_req[0, 0], generic[0, 0])
    torch.testing.assert_close(single_req[0, 1], generic[1, 0])


def test_topk_mask_rows_are_aligned_for_vectorized_loads() -> None:
    assert _topk_mask_shape(2, 129, 129) == (2, 256, 8)
    assert _topk_mask_shape(2, 129, 129, reserve_key_starts_word=True) == (
        2,
        256,
        8,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_build_topk_mask_preserves_aligned_row_storage() -> None:
    shape = _topk_mask_shape(1, 1, 129)
    out = torch.zeros(shape, dtype=torch.int32, device="cuda")
    topk = torch.tensor([[0, 128]], dtype=torch.int32, device="cuda")

    mask = _build_topk_mask([topk], [1], 1, 129, out)

    assert mask.shape == (1, 1, 8)
    assert mask[0, 0].tolist() == [1, 0, 0, 0, 1, 0, 0, 0]


def _skip_if_low_memory(required_bytes: int) -> None:
    torch.accelerator.empty_cache()
    free_bytes, _ = torch.accelerator.get_memory_info()
    if free_bytes < required_bytes + (1 << 30):
        pytest.skip(
            f"requires ~{required_bytes / (1 << 30):.1f} GiB free VRAM, "
            f"only {free_bytes / (1 << 30):.1f} GiB available"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_build_topk_mask_single_req_int64_offsets() -> None:
    """Single-request scatter must use int64 offsets past 2^31 elements."""
    num_words = 4096
    max_seq_len = num_words * 32
    max_q_len = (2**31 // num_words) + 1  # 524,289; last row offset == 2^31
    num_topk = 4
    _skip_if_low_memory((max_q_len * num_words + max_q_len * num_topk) * 4)

    out = torch.empty((1, max_q_len, num_words), dtype=torch.int32, device="cuda")
    topk = torch.full((max_q_len, num_topk), -1, dtype=torch.int32, device="cuda")
    topk[0] = torch.tensor([0, 31, 64, -1], dtype=torch.int32, device="cuda")
    topk[-1] = torch.tensor(
        [1, 33, max_seq_len - 1, -1], dtype=torch.int32, device="cuda"
    )

    mask = _build_topk_mask([topk], [max_q_len], max_q_len, max_seq_len, out)
    torch.accelerator.synchronize()

    assert mask[0, 0, 0].item() == (1 | (1 << 31)) - (1 << 32)
    assert mask[0, 0, 2].item() == 1
    assert mask[0, -1, 0].item() == 2
    assert mask[0, -1, 1].item() == 2
    assert mask[0, -1, -1].item() == -(1 << 31)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_build_topk_mask_multi_req_int64_offsets() -> None:
    """Multi-request scatter must use int64 mask offsets past 2^31 elements."""
    num_words = 4096
    max_seq_len = num_words * 32
    max_q_len = (2**31 // (2 * num_words)) + 1  # 262,145; total rows == 524,290
    num_topk = 4
    total_rows = 2 * max_q_len
    _skip_if_low_memory((total_rows * num_words + 2 * total_rows * num_topk) * 4)

    out = torch.empty((2, max_q_len, num_words), dtype=torch.int32, device="cuda")
    topk0 = torch.full((max_q_len, num_topk), -1, dtype=torch.int32, device="cuda")
    topk1 = torch.full((max_q_len, num_topk), -1, dtype=torch.int32, device="cuda")
    topk0[0] = torch.tensor([0, 32, -1, -1], dtype=torch.int32, device="cuda")
    topk1[-2] = torch.tensor([2, 65, -1, -1], dtype=torch.int32, device="cuda")
    topk1[-1] = torch.tensor(
        [3, max_seq_len - 2, -1, -1], dtype=torch.int32, device="cuda"
    )

    mask = _build_topk_mask(
        [topk0, topk1], [max_q_len, max_q_len], max_q_len, max_seq_len, out
    )
    torch.accelerator.synchronize()

    assert mask[0, 0, 0].item() == 1
    assert mask[0, 0, 1].item() == 1
    assert mask[1, -2, 0].item() == 4
    assert mask[1, -2, 2].item() == 2
    assert mask[1, -1, 0].item() == 8
    assert mask[1, -1, -1].item() == (1 << 30)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_build_topk_mask_multi_req_topk_src_row_int64_offsets() -> None:
    """Multi-request scatter must use int64 src_row * topk_stride past 2^31."""
    num_words = 1
    max_seq_len = 32
    num_topk = 2048
    q0 = 2**31 // (2 * num_topk)  # 524,288
    q1 = q0 + 1  # 524,289; src_row == 1,048,576 -> 1,048,576 * 2048 == 2^31
    total_q = q0 + q1
    # topk0 + topk1 (8 GiB) + torch.cat inside _build_topk_mask (8 GiB)
    _skip_if_low_memory((2 * total_q * num_topk + 2 * q1 * num_words) * 4)

    out = torch.empty((2, q1, num_words), dtype=torch.int32, device="cuda")
    topk0 = torch.full((q0, num_topk), -1, dtype=torch.int32, device="cuda")
    topk1 = torch.full((q1, num_topk), -1, dtype=torch.int32, device="cuda")
    topk0[0, 0] = 0
    topk1[-1, 0] = 7

    mask = _build_topk_mask([topk0, topk1], [q0, q1], q1, max_seq_len, out)
    torch.accelerator.synchronize()

    assert mask[0, 0, 0].item() == 1
    assert mask[1, -1, 0].item() == (1 << 7)
