# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_K31_NIXL_REG_CHUNK_GB: NIXL KV registration pieces and strided desc
splitting (CPU only)."""

import numpy as np
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import k31_reg_chunk as R

GiB = 1 << 30
MiB = 1 << 20


def _flat(descs):
    out = []
    for a, ln, dev, st, n in np.asarray(descs, dtype=np.int64).tolist():
        out.extend((a + k * st, ln, dev) for k in range(max(n, 1)))
    return out


def _block_outer(num_blocks=40, page=200 * MiB, regions=3, base=1 << 36):
    stride = page * regions
    bases = [base + r * page for r in range(regions)]
    return base, stride, bases, [page] * regions, [stride] * regions


def test_pieces_bounded_and_page_aligned():
    base, stride, bases, lens, strides = _block_outer()
    total = 40 * stride
    pieces = R.chunk_registration(
        [(base, total, 0, "")], bases, lens, strides, [40] * 3, chunk=2 * GiB
    )
    assert sum(p[1] for p in pieces) == total
    assert max(p[1] for p in pieces) <= 2 * GiB
    starts = {b + k * s for b, s in zip(bases, strides) for k in range(40)}
    assert all(p[0] in starts or p[0] == base for p in pieces)
    assert not any(R.alias_risk(p[0], p[1]) for p in pieces)


def test_split_keeps_flattened_order():
    base, stride, bases, lens, strides = _block_outer()
    pieces = R.chunk_registration(
        [(base, 40 * stride, 0, "")], bases, lens, strides, [40] * 3, chunk=2 * GiB
    )
    cuts = R.merge_cuts(None, pieces)
    descs = np.array(
        [[b, ln, 0, st, 40] for b, ln, st in zip(bases, lens, strides)],
        dtype=np.uint64,
    )
    split = R.split_strided(descs, cuts)
    assert len(split) > len(descs)
    assert _flat(split) == _flat(descs)
    # Every split row lies in one piece.
    c = np.asarray(sorted(cuts))
    for a, ln, _, st, n in np.asarray(split, dtype=np.int64).tolist():
        first = np.searchsorted(c, a, side="right")
        last = np.searchsorted(c, a + (n - 1) * st + ln - 1, side="right")
        assert first == last


def test_single_piece_unchanged():
    descs = np.array([[4096, 64, 0, 128, 10]], dtype=np.uint64)
    assert R.split_strided(descs, None) is descs
    assert R.split_strided(descs, [4096]) is descs


def test_straddling_element_raises():
    with pytest.raises(RuntimeError):
        R.split_strided(np.array([[100, 50, 0, 0, 1]], dtype=np.uint64), [0, 120])


def test_alias_predictor():
    assert R.alias_risk(1 << 36, 70 * GiB) == 36
    assert R.alias_risk(1 << 32, 4 * GiB) == 0
    assert R.alias_risk((1 << 36) + 4096, 70 * GiB) == 0


@pytest.mark.parametrize("size", [63, 64, 65, 2742])
def test_padded_rows_with_interspersed_long_descriptors(size):
    base = 1 << 44
    stride = 7028736
    cuts = list(range(base, base + size * stride, 30 * stride))
    rows = [(base + i * stride, 811008, 0, 811008, 8) for i in range(size)]
    rows[0] = rows[-1] = (base, 92160, 0, stride, size)
    rows[1] = (base, 92160, 0, 0, 1)
    rows[2] = (base, 0, 0, 1, 0)
    descs = np.array(rows, dtype=np.uint64)
    expected = np.concatenate([R.split_strided(row[None], cuts) for row in descs])
    actual = R.split_strided(descs, cuts)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert _flat(actual) == _flat(descs)


def test_bulk_split_rejects_straddling_element():
    descs = np.tile(np.array([[100, 10, 0, 10, 8]], dtype=np.uint64), (128, 1))
    descs[77, 1] = 11
    with pytest.raises(RuntimeError):
        R.split_strided(descs, [0, 140])


@pytest.mark.parametrize("crossings", [0, 1, 15, 16, 64])
def test_bulk_split_matches_individual_rows(crossings):
    rows = np.tile(np.array([[128, 64, 0, 64, 2]], dtype=np.uint64), (64, 1))
    rows[:crossings, 0] = 192
    cuts = [256, 0]
    expected = np.concatenate([R.split_strided(row[None], cuts) for row in rows])
    actual = R.split_strided(rows, cuts)
    np.testing.assert_array_equal(actual, expected)
    assert not np.shares_memory(actual, rows)
