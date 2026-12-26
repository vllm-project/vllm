# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TOPK-RACE split guard of fused_mqa_topk (host logic only, no GPU).

The kernel's IDXPF_SPLITK tail can claim key-range parts with zero scan tiles;
their emitter warps then race the previous block's finalize (lost or stale
rows). fused_mqa_topk_launch_ctas must return a CTA count at which the kernel
either does not split, or every part of every non-all-short block has at least
one scan tile. The unit mapping below is a transcription of the claimer in
csrc/fused_mqa_topk/persistent_epoch_v2.inc and of the tail split in
fused_mqa_topk.cu, independent of the guard's closed form.
"""

import pytest

from vllm.model_executor.kernels.attention.dsa import fused_mqa_topk as F

TILE = 256


def host_split(blocks: int, ctas: int) -> tuple[int, int]:
    """(tail_r, tail_p) as fused_mqa_topk.cu picks them."""
    r = blocks if blocks < ctas else blocks % ctas
    p = min(16, ctas // r) if r > 0 else 1
    return (r, p) if p >= 2 else (0, 1)


def empty_parts(s: int, parts: int) -> list[int]:
    """Parts of a block of s scan tiles that the claimer gives zero tiles
    (per_part = ceil(s / parts), p_lo = min(s, part * per_part))."""
    per = -(-s // parts)
    return [p for p in range(parts) if min(s, p * per) >= s]


def claimed_units(blocks: int, ctas: int) -> list[tuple[int, int, int]]:
    """(vblock, part, parts) of every unit the claimer hands out."""
    tail_r, tail_p = host_split(blocks, ctas)
    n_full = blocks - tail_r
    out = []
    for b in range(n_full + tail_r * tail_p):
        if b < n_full:
            out.append((blocks - 1 - b, 0, 1))
        else:
            u = b - n_full
            # b = nblocks - 1 - (tail_r - 1 - u / P), vblock = nblocks - 1 - b
            out.append((tail_r - 1 - u // tail_p, u % tail_p, tail_p))
    return out


@pytest.mark.parametrize("parts", range(2, 17))
def test_empty_part_needs_few_tiles(parts):
    for s in range(1, 600):
        if empty_parts(s, parts):
            assert s <= (parts - 1) ** 2, (s, parts)


def test_tail_parts_mirror():
    for ctas in (148, 152, 160):
        for blocks in range(1, 3 * ctas):
            r, p = host_split(blocks, ctas)
            assert F._tail_parts(blocks, ctas) == (p if r else 1)


@pytest.mark.parametrize("sms", [148, 152, 160])
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.parametrize(
    "min_vis", [None, 0, 1, 2049, 2304, 2305, 12544, 12545, 57600, 57601, 65536]
)
def test_guard_never_launches_an_empty_part(sms, topk, min_vis):
    s_floor = -(-max(min_vis or 0, topk + 1) // TILE)
    for blocks in range(1, 2049):
        rows = blocks * 8 - (blocks % 3)  # partial last blocks too
        ctas, guarded = F.fused_mqa_topk_launch_ctas(rows, topk, sms, min_vis)
        assert 1 <= ctas <= sms
        if not guarded:
            assert ctas == sms
        elif blocks > sms:  # never more rounds than the best unsplit launch
            unsplit = min(
                F._launch_cost(blocks, c)
                for c in range(1, sms + 1)
                if F._tail_parts(blocks, c) < 2
            )
            assert F._launch_cost(blocks, ctas) <= unsplit + 1e-9, (blocks, ctas)
        tail_r, tail_p = host_split(blocks, ctas)
        if tail_p == 1:
            continue
        # Every tail block that is not all-short spans >= s_floor tiles, and
        # every block of a launched split has no empty part.
        for s in range(s_floor, max(s_floor, (tail_p - 1) ** 2) + 2):
            assert not empty_parts(s, tail_p), (blocks, ctas, s, tail_p, min_vis)


def test_guard_modes(monkeypatch):
    # 8192 rows on 152 SMs: 1024 blocks, last wave 112 > 76: no split.
    assert F.fused_mqa_topk_launch_ctas(8192, 2048, 152, 0) == (152, False)
    # 9900 rows: 1238 blocks, last wave 22 -> 6 parts; short rows guarded:
    # the launch keeps a split of <= 3 parts (9 tiles > 2^2) or none.
    assert F._tail_parts(1238, 152) == 6
    ctas, guarded = F.fused_mqa_topk_launch_ctas(9900, 2048, 152, 0)
    assert guarded and F._tail_parts(1238, ctas) <= 3
    # Long rows keep the split: 6 parts need > 25 tiles.
    assert F.fused_mqa_topk_launch_ctas(9900, 2048, 152, 65536) == (152, False)
    monkeypatch.setattr(F, "_GUARD", "0")
    assert F.fused_mqa_topk_launch_ctas(9900, 2048, 152, 0) == (152, False)
    monkeypatch.setattr(F, "_GUARD", "all")
    ctas, guarded = F.fused_mqa_topk_launch_ctas(9900, 2048, 152, 65536)
    assert guarded and F._tail_parts(1238, ctas) == 1


def test_units_cover_every_block_once():
    for ctas in (152,):
        for blocks in range(1, 400):
            got = {}
            for v, part, parts in claimed_units(blocks, ctas):
                got.setdefault(v, set()).add((part, parts))
            assert sorted(got) == list(range(blocks))
            for v, ps in got.items():
                n = next(iter(ps))[1]
                assert ps == {(p, n) for p in range(n)}
