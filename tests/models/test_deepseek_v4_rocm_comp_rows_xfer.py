# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The compressor shard's row exchange kernel, 8 ranks simulated on one GPU:
pack, all-gather and scatter must copy every owned row byte for byte."""

import random

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

WS = 8


def _mods():
    from vllm.models.deepseek_v4.amd import seq_parallel_seam as seam
    from vllm.triton_utils import triton

    return seam, triton


def _cache(nblk, bs, d_bytes, s_bytes, g):
    # block row: bs * d_bytes token data, then bs * s_bytes scales, plus some padding
    per_tok = d_bytes + s_bytes
    t = torch.randint(0, 256, (nblk, bs, per_tok + 16), dtype=torch.uint8, generator=g)
    return t.cuda()


def _row_bytes(c, slot, bs, d, s):
    blk, pos = divmod(slot, bs)
    flat = c[blk].reshape(-1)
    return flat[pos * d : (pos + 1) * d], flat[
        bs * d + pos * s : bs * d + (pos + 1) * s
    ]


@pytest.mark.parametrize("has_i", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_exchange_roundtrip(has_i, seed):
    seam, triton = _mods()
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    m, nblk, bs = 900, 40, 64
    dm, sm = 576, 8  # main: 584 B per compressed row
    di, si = 128, 4  # indexer: 132 B
    # slot maps over all tokens (some tokens have no cache slot: -1)
    slots_m = np.array(rng.sample(range(nblk * bs), m))
    slots_i = np.array(rng.sample(range(nblk * bs), m))
    slots_m[rng.sample(range(m), 40)] = -1
    slots_i[rng.sample(range(m), 40)] = -1
    owned = rng.sample(range(m), 300)
    cuts = sorted(rng.sample(range(1, 300), WS - 1))
    per = np.split(np.array(owned), cuts)
    nmax = max(1, max(len(p) for p in per))
    tab = np.full((WS, nmax), -1, dtype=np.int64)
    for j, p in enumerate(per):
        tab[j, : len(p)] = p
    tok_tab = torch.from_numpy(tab.reshape(-1)).cuda()
    sm_t = torch.from_numpy(slots_m).cuda()
    si_t = torch.from_numpy(slots_i).cuda()

    src = [
        (_cache(nblk, bs, dm, sm, g), _cache(nblk, bs, di, si, g)) for _ in range(WS)
    ]
    rows_m = [seam.CacheRows(c[0], dm, sm) for c in src]
    rows_i = [seam.CacheRows(c[1], di, si) for c in src]
    row_w = rows_m[0].d + rows_m[0].s + ((rows_i[0].d + rows_i[0].s) if has_i else 0)
    row_w = (row_w + 3) // 4 * 4
    blk = triton.next_power_of_2(max(rows_m[0].d, rows_i[0].d if has_i else 1))
    kw = dict(
        ROW_W=row_w,
        DM=rows_m[0].d,
        SM=rows_m[0].s,
        DI=rows_i[0].d if has_i else 0,
        SI=rows_i[0].s if has_i else 0,
        HAS_I=has_i,
        BLK=blk,
        num_warps=4,
    )

    def args(cm, ci, rank):
        return (
            tok_tab,
            nmax,
            rank,
            sm_t,
            cm.words(),
            cm.bs,
            cm.sw,
            si_t,
            ci.words(),
            ci.bs,
            ci.sw,
        )

    gat = torch.empty(WS * nmax, row_w, dtype=torch.int32, device="cuda")
    for j in range(WS):
        buf = torch.empty(nmax, row_w, dtype=torch.int32, device="cuda")
        seam._comp_rows_xfer[(nmax,)](
            buf, *args(rows_m[j], rows_i[j], j), PACK=True, **kw
        )
        gat[j * nmax : (j + 1) * nmax] = buf
    for r in range(WS):
        dst_m = _cache(nblk, bs, dm, sm, g)
        dst_i = _cache(nblk, bs, di, si, g)
        base_m, base_i = dst_m.clone(), dst_i.clone()
        cm, ci = seam.CacheRows(dst_m, dm, sm), seam.CacheRows(dst_i, di, si)
        seam._comp_rows_xfer[(WS * nmax,)](gat, *args(cm, ci, r), PACK=False, **kw)
        torch.accelerator.synchronize()
        exp_m, exp_i = base_m.clone(), base_i.clone()
        for j in range(WS):
            if j == r:
                continue
            for t in per[j]:
                if slots_m[t] >= 0:
                    a, b = _row_bytes(exp_m, int(slots_m[t]), bs, dm, sm)
                    sa, sb = _row_bytes(src[j][0], int(slots_m[t]), bs, dm, sm)
                    a.copy_(sa)
                    b.copy_(sb)
                if has_i and slots_i[t] >= 0:
                    a, b = _row_bytes(exp_i, int(slots_i[t]), bs, di, si)
                    sa, sb = _row_bytes(src[j][1], int(slots_i[t]), bs, di, si)
                    a.copy_(sa)
                    b.copy_(sb)
        assert torch.equal(dst_m, exp_m), f"rank {r}: main cache bytes differ"
        assert torch.equal(dst_i, exp_i), f"rank {r}: indexer cache bytes differ"


def test_cache_rows_rejects_misaligned():
    seam, _ = _mods()
    with pytest.raises(ValueError):
        seam.CacheRows(
            torch.zeros(4, 3, 7, dtype=torch.uint8, device="cuda"), 8, 4
        )  # block stride 21 B
    with pytest.raises(ValueError):
        seam.CacheRows(torch.zeros(4, 8, 16, dtype=torch.uint8, device="cuda"), 6, 4)
