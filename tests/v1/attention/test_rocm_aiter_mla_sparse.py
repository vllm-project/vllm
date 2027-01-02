# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm._aiter_ops import is_aiter_found_and_supported
from vllm.platforms import current_platform

if not current_platform.is_rocm() or not is_aiter_found_and_supported():
    pytest.skip(
        "ROCm AITER sparse indexer test requires ROCm with AITER.",
        allow_module_level=True,
    )

from vllm._aiter_ops import rocm_aiter_ops
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as sparse_mod


def test_rocm_fp8_mqa_logits_disables_clean_logits(monkeypatch):
    captured = {}
    expected = torch.empty((1, 1))

    def fake_fp8_mqa_logits(*args, clean_logits):
        captured["clean_logits"] = clean_logits
        return expected

    monkeypatch.setattr(sparse_mod, "_ON_GFX942", False)
    monkeypatch.setattr(sparse_mod, "get_cdna_version", lambda: 0)
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(
        sparse_mod,
        "mqa_logits_module",
        lambda: SimpleNamespace(fp8_mqa_logits=fake_fp8_mqa_logits),
    )

    q = torch.empty((1, 1, 1))
    k_fp8 = torch.empty((1, 1))
    scale = torch.empty((1,))
    weights = torch.empty((1, 1))
    cu_seqlen_ks = torch.zeros((1,), dtype=torch.int32)
    cu_seqlen_ke = torch.ones((1,), dtype=torch.int32)

    result = sparse_mod.rocm_fp8_mqa_logits(
        q,
        (k_fp8, scale),
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
    )

    assert result is expected
    assert captured["clean_logits"] is False


def test_build_ragged_indices_from_dense_normalizes_col_stride(monkeypatch):
    seen: list[torch.Tensor] = []

    def _simulate_count(
        indices,
        lengths,
        counts,
        indptr,
        stride0,
        num_rows_limit,
        num_queries,
        row_width,
        **kwargs,
    ):
        seen.append(indices)
        base_storage = indices.untyped_storage()
        base_offset = indices.storage_offset()
        raw = torch.empty(0, dtype=indices.dtype).set_(
            base_storage,
            base_offset,
            ((num_queries - 1) * stride0 + row_width,),
        )
        indptr[0] = 0
        for row in range(num_queries):
            row_len = int(lengths[row].item())
            vals = raw[row * stride0 : row * stride0 + row_width]
            keep = (torch.arange(row_width) < row_len) & (vals >= 0)
            if num_rows_limit >= 0:
                keep = keep & (vals < num_rows_limit)
            counts[row] = int(keep.sum().item())

    def _simulate_compact(
        indices,
        lengths,
        indptr,
        out,
        stride0,
        num_rows_limit,
        row_width,
        **kwargs,
    ):
        seen.append(indices)
        base_storage = indices.untyped_storage()
        base_offset = indices.storage_offset()
        raw = torch.empty(0, dtype=indices.dtype).set_(
            base_storage,
            base_offset,
            ((indices.shape[0] - 1) * stride0 + row_width,),
        )
        for row in range(indices.shape[0]):
            row_len = int(lengths[row].item())
            vals = raw[row * stride0 : row * stride0 + row_width]
            keep = (torch.arange(row_width) < row_len) & (vals >= 0)
            if num_rows_limit >= 0:
                keep = keep & (vals < num_rows_limit)
            valid = vals[keep]
            start = int(indptr[row].item())
            out[start : start + valid.numel()] = valid

    class _FakeKernel:
        def __init__(self, fn):
            self._fn = fn

        def __getitem__(self, grid):
            return self._fn

    monkeypatch.setattr(
        sparse_mod, "_count_valid_row_entries_kernel", _FakeKernel(_simulate_count)
    )
    monkeypatch.setattr(
        sparse_mod,
        "_compact_dense_row_to_ragged_kernel",
        _FakeKernel(_simulate_compact),
    )

    R, W = 4, 8
    dense = torch.full((R, W), -1, dtype=torch.int32)
    dense[0, :3] = torch.tensor([10, 11, 12], dtype=torch.int32)
    dense[1, :] = torch.arange(20, 28, dtype=torch.int32)
    dense[3, :5] = torch.tensor([40, 41, -1, 42, 43], dtype=torch.int32)
    lengths = torch.full((R,), W, dtype=torch.int32)

    flat_c, ip_c = sparse_mod.build_ragged_indices_from_dense(dense, lengths)
    expected_ip = torch.tensor([0, 3, 11, 11, 15], dtype=torch.int32)
    expected_flat = torch.tensor(
        [10, 11, 12, 20, 21, 22, 23, 24, 25, 26, 27, 40, 41, 42, 43],
        dtype=torch.int32,
    )
    assert torch.equal(ip_c, expected_ip)
    assert torch.equal(flat_c[: expected_flat.numel()], expected_flat)

    # Column-strided view (stride=(16, 2)) must preserve all logical entries.
    seen.clear()
    wide = torch.full((R, 2 * W), -1, dtype=torch.int32)
    wide[..., ::2] = dense
    col_strided = wide[..., ::2]
    assert col_strided.stride(1) == 2
    flat_s, ip_s = sparse_mod.build_ragged_indices_from_dense(col_strided, lengths)
    assert all(t.stride(1) == 1 for t in seen)
    assert torch.equal(ip_s, expected_ip)
    assert torch.equal(flat_s[: expected_flat.numel()], expected_flat)

    # Broadcast column view (stride(1) == 0) must also be normalized.
    seen.clear()
    bcast = torch.tensor([[7], [-1], [3], [9]], dtype=torch.int32).expand(R, W)
    assert bcast.stride(1) == 0
    flat_b, ip_b = sparse_mod.build_ragged_indices_from_dense(bcast, lengths)
    assert all(t.stride(1) == 1 for t in seen)
    assert torch.equal(ip_b, torch.tensor([0, 8, 8, 16, 24], dtype=torch.int32))
    assert torch.equal(
        flat_b[:24],
        torch.tensor([7] * 8 + [3] * 8 + [9] * 8, dtype=torch.int32),
    )

    # Row-strided view (stride(0) > W, stride(1) == 1) must not trigger a copy.
    seen.clear()
    row_strided = wide[:, :W]
    row_strided.copy_(dense)
    assert row_strided.stride(0) == 2 * W and row_strided.stride(1) == 1
    flat_r, ip_r = sparse_mod.build_ragged_indices_from_dense(row_strided, lengths)
    assert all(t.data_ptr() == row_strided.data_ptr() for t in seen)
    assert torch.equal(ip_r, expected_ip)
    assert torch.equal(flat_r[: expected_flat.numel()], expected_flat)
