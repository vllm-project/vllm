# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GLM-5.4 vision encoder runs the groups of an item in slices."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.glm5next.common.multimodal import Glm5NextVisionTransformer

T = 2  # temporal_patch_size: two frames share one row of patch rows


def _rows(unit):
    """The patch rows one unit (temporal groups, h, w) takes."""
    groups, h, w = unit
    return h * w * groups


class _Tower:
    """What ``_forward_in_slices`` reads from the tower."""

    def __init__(self):
        self.patch_embed = SimpleNamespace(temporal_patch_size=T)
        self.calls = []

    def _forward_frames(self, x, grid_thw, encoder_metadata=None):
        self.calls.append((x.clone(), [tuple(g) for g in grid_thw]))
        # One output row a temporal group. Its value is the first patch row of its
        # unit: x holds the number of every patch row, so the value tells which rows
        # the call was given.
        values = []
        at = 0
        for unit in grid_thw:
            values += [float(x[at, 0])] * unit[0]
            at += _rows(unit)
        return torch.tensor(values, dtype=x.dtype).view(-1, 1)


def _expected_output(slices):
    """One row a temporal group, holding the first patch row of its unit."""
    values = []
    at = 0
    for slice_ in slices:
        for unit in slice_:
            values += [at] * unit[0]
            at += _rows(unit)
    return torch.tensor(values, dtype=torch.float32).view(-1, 1)


@pytest.mark.parametrize(
    "grid,limit,expected_slices",
    [
        # Two items of two groups, one patch row each: at limit 1 every group
        # runs alone.
        (
            [(T, 1, 1), (T, 1, 1)],
            1,
            [[(1, 1, 1)], [(1, 1, 1)], [(1, 1, 1)], [(1, 1, 1)]],
        ),
        # At limit 2 every item is one slice, at limit 4 both items share one.
        ([(T, 1, 1), (T, 1, 1)], 2, [[(T, 1, 1)], [(T, 1, 1)]]),
        ([(T, 1, 1), (T, 1, 1)], 4, [[(T, 1, 1), (T, 1, 1)]]),
        # A temporal group as large as the limit fills a slice of its own and is
        # not joined with its neighbour.
        ([(T, 2, 2)], 4, [[(1, 2, 2)], [(1, 2, 2)]]),
        # Groups fill a slice up to the limit.
        ([(4, 100, 100)], 20000, [[(2, 100, 100)], [(2, 100, 100)]]),
        ([(3, 100, 100)], 20000, [[(2, 100, 100)], [(1, 100, 100)]]),
        # 960,000 patch rows in one item are cut into groups of 240,000 rows at
        # the default limit.
        (
            [(4, 400, 600)],
            32768,
            [[(1, 400, 600)], [(1, 400, 600)], [(1, 400, 600)], [(1, 400, 600)]],
        ),
    ],
)
def test_slices_end_at_temporal_groups_and_keep_the_order(grid, limit, expected_slices):
    tower = _Tower()
    total = sum(h * w * t for t, h, w in grid)
    x = torch.arange(total, dtype=torch.float32).view(-1, 1)
    out = Glm5NextVisionTransformer._forward_in_slices(tower, x, grid, limit)

    assert [slice_ for _, slice_ in tower.calls] == expected_slices
    # Each call gets exactly the patch rows of its units.
    at = 0
    for (rows, slice_), _ in zip(tower.calls, expected_slices):
        assert torch.equal(rows, x[at : at + sum(_rows(unit) for unit in slice_)])
        at += rows.shape[0]
    assert at == total
    # The outputs follow the order of the temporal groups.
    assert torch.equal(out, _expected_output(expected_slices))
