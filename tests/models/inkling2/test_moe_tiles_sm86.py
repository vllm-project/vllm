# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The rewrite of Humming's tuning ranges for the SM86 expert tiles at few
rows. It is plain Python, so it runs on any CUDA GPU."""

import copy

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import vllm.models.inkling2.nvidia.ops.moe_sm90 as moe_sm90  # noqa: E402


def _heuristic_like_tuning() -> list:
    def config(block_n, block_k, warp_k, ctas):
        return {
            "block_shape": [8, block_n, block_k],
            "warp_shape": [8, 64, warp_k],
            "num_stages": 3,
            "num_ctas_per_sm": ctas,
            "use_stream_k": False,
        }

    return [
        [0, 4, config(256, 64, 32, 1)],
        [4, 16, config(256, 32, 32, 2)],
        [16, 448, config(256, 128, 64, 1)],
        [448, 912, config(256, 128, 64, 1)],
    ]


def test_sm86_narrow_tiles_keep_ranges_and_row_blocks():
    """The override covers the same row ranges with the same row block (the
    alignment block size) and block_k, splits the range across its limit and
    leaves the ranges above it, and configs without an entry, as they were;
    the 2-4 token config only gets more CTAs per SM."""
    tuning = _heuristic_like_tuning()
    narrow = moe_sm90._sm86_narrow_tiles(copy.deepcopy(tuning))
    assert [(lo, hi) for lo, hi, _ in narrow] == [
        (0, 4),
        (4, 16),
        (16, 64),
        (64, 448),
        (448, 912),
    ]
    for (lo, _, config), block_n in zip(narrow, (64, 256, 64, 256, 256)):
        assert config["block_shape"][:2] == [8, block_n]
        assert config["block_shape"][2] == (32 if lo == 4 else 64 if lo == 0 else 128)
    assert narrow[1][2] == dict(tuning[1][2], num_ctas_per_sm=4)
    assert narrow[3][2] == tuning[2][2] and narrow[4][2] == tuning[3][2]
    other = [[0, 4, dict(tuning[0][2], block_shape=[8, 256, 256])]]
    assert moe_sm90._sm86_narrow_tiles(copy.deepcopy(other)) == other
