# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TOPK-IMA tail pad of fused_mqa_topk's per-key scales (host logic + GPU).

The KV producer of the kernel (csrc/fused_mqa_topk/persistent_epoch_v2.inc)
prefetches the sample scales of tile t + 1 after staging tile t, also after
the last sample tile; that dead prefetch evaluates sample pass `passes` and
reads `scales[g * stride + c]` for the window's first group tile with
c = ((passes + 1) * stride) // (2 * passes) and g < sample_groups. The
transcription below (launch_config in fused_mqa_topk.cu) gives the largest
index any prefetch can read; fused_mqa_topk_scales_pad must cover it.
"""

import pytest

from vllm.model_executor.kernels.attention.dsa import fused_mqa_topk as F

TILE = 256


def grid(keys: int, sample_tiles: int) -> tuple[int, int]:
    """(sample_stride, sample_groups) as launch_config computes them."""
    stride = max(1, -(-keys // (TILE * sample_tiles)))
    groups = (keys - stride // 2 + stride - 1) // stride
    return stride, groups


def max_read_index(keys: int, sample_tiles: int, passes: int) -> int:
    """Largest scales index any prefetch can read: the last group at the dead
    prefetch's centre (pass = passes), or at the largest in-range centre."""
    stride, groups = grid(keys, sample_tiles)
    c_dead = ((passes + 1) * stride) // (2 * passes)
    c_live = (passes * stride) // (2 * passes)
    return (groups - 1) * stride + max(c_dead, c_live)


@pytest.mark.parametrize("passes", [1, 2, 3, 8])
def test_pad_covers_dead_prefetch(passes):
    worst = 0
    for keys in list(range(2049, 20000, 7)) + list(range(20000, 1 << 21, 997)) + [
        96000,
        262144,
        (1 << 24) - 1,
    ]:
        for sample_tiles in (1, 2, 3, 8, 16, 32):
            over = max_read_index(keys, sample_tiles, passes) - (keys - 1)
            pad = F.fused_mqa_topk_scales_pad(keys)
            assert pad % 4 == 0
            assert over <= pad, (keys, sample_tiles, passes, over, pad)
            worst = max(worst, over)
    assert worst > 0  # the dead prefetch does read past the end (the bug)


def test_core_state():
    # The 19:42 PT core: sample_stride 47, samples 1, passes 1, window tile 7.
    stride, groups = grid(96000, 8)
    assert (stride, groups) == (47, 2043)
    assert max_read_index(96000, 8, 1) == 96021  # 22 fp32 past scales[95999]


@pytest.mark.skipif(
    not F.fused_mqa_topk_available() if hasattr(F, "fused_mqa_topk_available") else True,
    reason="needs the fused_mqa_topk op",
)
def test_key_scales_padded_and_bitwise():
    import torch

    keys = 96000
    e = torch.randint(100, 140, (keys,), dtype=torch.int32, device="cuda")
    raw = (e * 0x01010101).view(torch.uint8).view(keys, 4)
    ref = ((raw.view(torch.int32).squeeze(-1) & 0xFF) << 23).view(torch.float32)
    got = F.fused_mqa_topk_key_scales(raw)
    assert got.shape == (keys,) and got.is_contiguous() and got.dtype == torch.float32
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
    assert F._scales_have_tail(got, keys)
    # an exact-size tensor gets a padded copy with the same values
    exact = ref.clone()
    assert not F._scales_have_tail(exact, keys)
    cp = F.fused_mqa_topk_padded_scales(exact)
    assert cp.data_ptr() != exact.data_ptr() and F._scales_have_tail(cp, keys)
    assert torch.equal(cp.view(torch.int32), exact.view(torch.int32))
    # a view into a larger buffer passes through untouched
    big = torch.zeros(keys + 4096, dtype=torch.float32, device="cuda")
    assert F.fused_mqa_topk_padded_scales(big[:keys]).data_ptr() == big.data_ptr()
