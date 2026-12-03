# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM86 Humming expert tiles at few rows against the heuristic's. The
check of the rewrite runs on any CUDA GPU; the bitwise comparison needs SM86,
the only GPU the override applies to."""

import copy

import pytest
import torch

from vllm.platforms import current_platform

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import vllm.models.inkling2.nvidia.ops.moe_sm90 as moe_sm90  # noqa: E402
from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts  # noqa: E402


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


@pytest.mark.skipif(
    not current_platform.is_device_capability(86), reason="SM86 tuning override"
)
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_humming_narrow_tiles_match_heuristic_bitwise(monkeypatch, fmt: str):
    """With Inkling 2 Mini's TP2 expert shapes, the narrow-tile configs give
    bitwise the rows of Humming's heuristic configs on both ranks' share of
    random top-8 routings of 1-16 tokens over 128 experts, one token with
    1-8 local experts, 8 tokens on the same 4 experts, and above the limit."""
    torch.manual_seed(0)
    nvfp4 = fmt == "nvfp4"
    hidden, inter, num_local, num_global = 2304, 1152, 64, 128

    def random_q(*shape):
        if nvfp4:
            values = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2))
            scales = torch.rand(*shape[:-1], shape[-1] // 16, device="cuda") + 0.5
            return values.to(torch.uint8).cuda(), scales.to(torch.float8_e4m3fn)
        values = torch.randn(shape, device="cuda").to(torch.float8_e4m3fn)
        scales = torch.randint(120, 128, (*shape[:-1], shape[-1] // 32))
        return values, scales.to(torch.uint8).cuda()

    global_scale = torch.full((num_local,), 1 / 64, device="cuda") if nvfp4 else None
    weights = {
        "w13": (*random_q(num_local, 2 * inter, hidden), global_scale),
        "w2": (*random_q(num_local, hidden, inter), global_scale),
    }

    def clone(w):
        return {
            k: tuple(t if t is None else t.clone() for t in v) for k, v in w.items()
        }

    shapes = ((2 * inter, hidden), (hidden, inter))
    narrow = HummingExperts(clone(weights), shapes, nvfp4)
    monkeypatch.setattr(moe_sm90, "_SM86_NARROW_TILES", {})
    monkeypatch.setattr(moe_sm90, "_SM86_MORE_CTAS", {})
    heuristic = HummingExperts(clone(weights), shapes, nvfp4)
    assert narrow.tunings != heuristic.tunings

    routings = []
    for tokens in (1, 2, 3, 4, 6, 8, 12, 16):
        for _ in range(2):
            top8 = torch.stack([torch.randperm(num_global)[:8] for _ in range(tokens)])
            for lo in (0, num_local):
                local = (top8 >= lo) & (top8 < lo + num_local)
                routings.append(torch.where(local, top8 - lo, -1))
    for count in range(1, 9):
        ids = torch.full((1, 8), -1, dtype=torch.long)
        ids[0, torch.randperm(8)[:count]] = torch.randperm(num_local)[:count]
        routings.append(ids)
    same = torch.full((8, 8), -1, dtype=torch.long)
    same[:, :4] = torch.tensor([3, 17, 40, 63])
    routings.append(same)
    routings.append(torch.stack([torch.randperm(num_local)[:8] for _ in range(32)]))

    for ids in routings:
        tokens = ids.shape[0]
        ids = ids.int().cuda()
        rows = torch.arange(tokens * 8, device="cuda", dtype=torch.int32)
        src2dst = torch.where(ids.flatten() >= 0, rows, -1)
        gammas = torch.rand(tokens * 8, device="cuda")
        x = torch.randn(tokens, hidden, device="cuda").bfloat16()
        valid = src2dst >= 0
        args = (x, ids, gammas, src2dst, num_global, 4.0, 25.0)
        torch.testing.assert_close(
            narrow(*args)[valid], heuristic(*args)[valid], atol=0, rtol=0
        )
