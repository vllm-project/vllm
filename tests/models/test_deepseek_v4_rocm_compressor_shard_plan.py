# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CompressorShardPlan over random step layouts: every compressed row and saved
state must be produced exactly once, so all ranks' caches stay identical."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.models.deepseek_v4.amd.seq_parallel_seam import CompressorShardPlan

WS = 8
MAX_DEC_Q = 7  # 1 + DSpark's 6 draft tokens


def _layout(rng: random.Random, align: int):
    """A mixed step: decode requests (start unknown), then prefill chunks."""
    reqs = []  # (len, start or None)
    for _ in range(rng.randint(0, 40)):
        reqs.append((rng.randint(1, MAX_DEC_Q), None))
    for _ in range(rng.randint(1, 6)):
        ln = rng.choice(
            [rng.randint(8, 300), rng.randint(300, 5000), rng.randint(5000, 14000)]
        )
        mode = rng.random()
        if mode < 0.3:
            start = 0
        elif mode < 0.6:
            start = rng.randint(0, 200) * align  # block-aligned prefix-cache hit
        else:
            start = rng.randint(0, 200000)  # continuing chunk at any offset
        reqs.append((ln, start))
    qsl, ub = [0], []
    for ln, start in reqs:
        qsl.append(qsl[-1] + ln)
        if start is None:
            ub.append(rng.randint(ln, 120000) + rng.randint(0, 6))  # upper bound
        else:
            ub.append(start + ln)
    return np.array(qsl, dtype=np.int32), np.array(ub, dtype=np.int32), reqs


def _sp(rank: int, m: int):
    mp = (m + 15) // 16 * 16
    return SimpleNamespace(comm=SimpleNamespace(rank=rank), m=m, mp=mp, s=mp // WS)


def _check(qsl, ub, reqs, m, ratio, align, sp_aligned):
    coff = 2 if ratio == 4 else 1
    w = coff * ratio - 1
    plans = [
        CompressorShardPlan(
            _sp(r, m), ratio, qsl, ub, m, MAX_DEC_Q, align, "cpu", sp_aligned
        )
        for r in range(WS)
    ]
    s = _sp(0, m).s
    exp_bnd, seg_of = [], {}
    must_rep: set[int] = set()
    short: set[int] = set()
    for i, (ln, _start) in enumerate(reqs):
        t0, t1 = int(qsl[i]), min(int(qsl[i + 1]), m)
        if t1 <= t0:
            continue
        if ln <= MAX_DEC_Q:
            must_rep.update(range(t0, t1))
            short.update(range(t0, t1))
            continue
        st = int(ub[i]) - ln
        pos = np.arange(st, st + (t1 - t0))
        b = np.nonzero((pos + 1) % ratio == 0)[0]
        lb = int(pos[b[-1]]) if len(b) else st - 1
        for k, p in enumerate(pos):
            if p > lb - (coff - 1) * ratio or (
                coff == 2 and (p % align) >= align - (coff - 1) * ratio
            ):
                must_rep.add(t0 + k)
        for k in b:
            exp_bnd.append(t0 + int(k))
            seg_of[t0 + int(k)] = t0
    exp_bnd.sort()
    owner: dict[int, int] = {}
    tab0 = plans[0].tok_tab.numpy().reshape(WS, plans[0].nmax)
    for r, pl in enumerate(plans):
        r_idx = set(pl.r_idx.tolist())
        c_idx = set(pl.c_idx.tolist())
        tab = pl.tok_tab.numpy().reshape(WS, pl.nmax)
        assert np.array_equal(tab, tab0), "ranks disagree on the boundary table"
        own = [int(t) for t in tab[r] if t >= 0]
        for t in own:
            assert t not in owner, f"P1: boundary {t} owned twice"
            owner[t] = r
        assert c_idx & set(exp_bnd) == set(own), f"P1: rank {r} foreign boundaries"
        assert must_rep <= r_idx, f"P3/P4: rank {r} misses replicated rows"
        assert short <= c_idx, f"P4: rank {r} misses decode rows"
        assert pl.s_lo % 2 == 0, "P5"
        saved = set(range(pl.s_lo, pl.s_hi)) | r_idx
        for t in own:
            need = set(range(max(seg_of[t], t - w), t + 1))
            assert need <= saved, f"P2: rank {r} boundary {t} window not saved"
            if sp_aligned:
                assert r * s <= t < (r + 1) * s, f"P6: rank {r} owns {t}"
    assert sorted(owner) == exp_bnd, "P1: boundaries without an owner"
    if sp_aligned:
        kmax = plans[0].kmax
        gat = np.full(WS * kmax, -1, dtype=np.int64)  # global row id sent
        for j, pl in enumerate(plans):
            assert pl.kmax == kmax
            send = pl.send_idx.numpy() + j * s
            assert ((send >= j * s) & (send < min((j + 1) * s, m))).all()
            gat[j * kmax : j * kmax + len(send)] = send
        for r, pl in enumerate(plans):
            src, dst = pl.recv_src.numpy(), pl.recv_dst.numpy()
            assert np.array_equal(gat[src], dst), f"P6: rank {r} rows misplaced"
            have = set(range(r * s, min((r + 1) * s, m))) | set(dst.tolist())
            reads = set(pl.r_idx.tolist()) | set(range(pl.s_lo, pl.s_hi))
            assert reads <= have, f"P6: rank {r} reads rows it never receives"


@pytest.mark.parametrize("sp_aligned", [False, True])
@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("seed", range(40))
def test_plan_invariants(sp_aligned: bool, ratio: int, seed: int):
    rng = random.Random(seed * 1009 + ratio + 7919 * sp_aligned)
    align = rng.choice([128, 256])
    qsl, ub, reqs = _layout(rng, align)
    m = int(qsl[-1])
    if m < 1024:
        pytest.skip("sequence-parallel steps have >= 1024 rows")
    _check(qsl, ub, reqs, m, ratio, align, sp_aligned)


@pytest.mark.parametrize("sp_aligned", [False, True])
def test_plan_padded_rows_past_last_request(sp_aligned: bool):
    """Rows past the last request of a padded step are inert."""
    qsl = np.array([0, 3, 2003], dtype=np.int32)
    ub = np.array([50000, 6000], dtype=np.int32)
    _check(qsl, ub, [(3, None), (2000, 4000)], 2016, 4, 256, sp_aligned)


def test_plan_rows_on_device():
    """Plans built for a GPU step hold their row lists on that device."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    qsl = np.array([0, 3, 2003], dtype=np.int32)
    ub = np.array([50000, 6000], dtype=np.int32)
    pl = CompressorShardPlan(_sp(0, 2016), 4, qsl, ub, 2016, MAX_DEC_Q, 256, "cuda")
    assert pl.r_idx.is_cuda and pl.tok_tab.is_cuda
