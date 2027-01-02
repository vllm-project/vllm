# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 Octave sparse attention Triton ops against the PyTorch reference
in vllm/v1/attention/ops/rocm_octave.py."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="MiniMax-M3 Octave sparse ops are ROCm-only"
)

D, HKV, G, PAGE, TOPK = 128, 1, 8, 128, 4
DEV = "cuda"


def _setup(dtype: str):
    from vllm.models.minimax_m3.amd.ops import octave_sparse as os_
    from vllm.v1.attention.ops import rocm_octave as ro

    torch.manual_seed(0)
    fmt = ro.OctaveFormat.from_cache_dtype(dtype, D, 64)
    nblk = 12
    cache = torch.zeros(nblk, HKV, PAGE, fmt.slot_bytes, dtype=torch.uint8, device=DEV)
    lens = [700, 760]
    perm = torch.randperm(nblk).tolist()
    bt = torch.full((2, 8), -1, dtype=torch.int32, device=DEV)
    bt[0, :6] = torch.tensor(perm[:6], dtype=torch.int32)
    bt[1, :6] = torch.tensor(perm[6:12], dtype=torch.int32)
    k = {
        r: torch.randn(lens[r], HKV, D, device=DEV, dtype=torch.bfloat16) * 3
        for r in (0, 1)
    }
    v = {
        r: torch.randn(lens[r], HKV, D, device=DEV, dtype=torch.bfloat16)
        for r in (0, 1)
    }
    keys = torch.cat([k[0], k[1]])
    vals = torch.cat([v[0], v[1]])
    slots = []
    for r in (0, 1):
        pos = torch.arange(lens[r], device=DEV)
        slots.append(bt[r, pos // PAGE].long() * PAGE + pos % PAGE)
    slot_mapping = torch.cat(slots)
    # Padded tokens (slot -1) must be skipped by the store.
    pad = 5
    sm_pad = torch.cat(
        [slot_mapping, torch.full((pad,), -1, device=DEV, dtype=torch.long)]
    )
    keys_pad = torch.cat([keys, torch.zeros(pad, HKV, D, device=DEV, dtype=keys.dtype)])
    vals_pad = torch.cat([vals, torch.zeros(pad, HKV, D, device=DEV, dtype=vals.dtype)])
    os_.octave_store(keys_pad, vals_pad, cache, sm_pad, fmt)
    return os_, ro, fmt, cache, bt, lens, keys, vals, slot_mapping


def _ref_attn(q, kd, vd, qpos, sel):
    rows = [
        torch.arange(b * PAGE, min((b + 1) * PAGE, qpos + 1), device=DEV)
        for b in sel
        if b >= 0 and b * PAGE <= qpos
    ]
    idx = torch.cat(rows)
    s = q.float() @ kd[idx, 0].t() * D**-0.5
    return torch.softmax(s, -1) @ vd[idx, 0]


def _select(nb: int) -> list[int]:
    # Local (last) block plus random earlier blocks, like the MSA indexer output.
    return sorted([nb - 1] + torch.randperm(nb - 1)[: TOPK - 1].tolist())


@pytest.mark.parametrize("dtype", ["octave_k3v3", "octave_k3v4"])
def test_store_matches_reference(dtype):
    _, ro, fmt, cache, _, _, keys, vals, slot_mapping = _setup(dtype)
    ref = ro.reference_quantize(keys.float(), vals.float(), fmt)
    got = cache.view(-1, HKV, fmt.slot_bytes)[slot_mapping]
    payload = fmt.off_scales
    assert (got[..., :payload] != ref[..., :payload]).float().mean().item() < 2e-3
    sl = slice(payload, payload + 2 * fmt.num_scales)
    sc_g = got[..., sl].contiguous().view(torch.float16).float()
    sc_r = ref[..., sl].contiguous().view(torch.float16).float()
    assert ((sc_g - sc_r).abs() / sc_r.abs().clamp_min(1e-6)).max().item() < 2e-3
    kd, _ = ro.reference_dequantize(got, fmt)
    cos_k = torch.nn.functional.cosine_similarity(
        kd.flatten(), keys.float().flatten(), 0
    )
    assert cos_k.item() > 0.97


@pytest.mark.parametrize("dtype", ["octave_k3v3", "octave_k3v4"])
def test_sparse_decode(dtype):
    os_, ro, fmt, cache, bt, lens, _, _, slot_mapping = _setup(dtype)
    kd, vd = ro.reference_dequantize(
        cache.view(-1, HKV, fmt.slot_bytes)[slot_mapping], fmt
    )
    kd_r, vd_r = (
        {0: kd[: lens[0]], 1: kd[lens[0] :]},
        {0: vd[: lens[0]], 1: vd[lens[0] :]},
    )
    q = torch.randn(2, HKV * G, D, device=DEV, dtype=torch.bfloat16)
    tk = torch.full((HKV, 2, TOPK), -1, dtype=torch.int32, device=DEV)
    sels = []
    for r in (0, 1):
        s = _select((lens[r] + PAGE - 1) // PAGE)
        sels.append(s)
        tk[0, r, : len(s)] = torch.tensor(s, dtype=torch.int32)
    out = torch.empty_like(q)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=DEV)
    os_.octave_sparse_decode(q, cache, tk, bt, seq_lens, HKV, D**-0.5, out, 1, fmt)
    for r in (0, 1):
        ref_o = _ref_attn(q[r], kd_r[r], vd_r[r], lens[r] - 1, sels[r])
        assert ((out[r].float() - ref_o).abs().max() / ref_o.abs().max()).item() < 3e-2


@pytest.mark.parametrize("use_exact", [False, True])
@pytest.mark.parametrize("dtype", ["octave_k3v3", "octave_k3v4"])
def test_sparse_prefill(dtype, use_exact):
    pytest.importorskip("aiter")
    os_, ro, fmt, cache, bt, lens, keys, vals, slot_mapping = _setup(dtype)
    # The prefill attends over fp8 copies of the rotated K/V with an fp8 query
    # (AITER sparse PA); the reference rounds the same way.
    fp8 = current_platform.fp8_dtype()
    sg = ro.signs(D, DEV)
    kr, vr = ro.reference_dequantize(
        cache.view(-1, HKV, fmt.slot_bytes)[slot_mapping], fmt, rotated=True
    )
    ql = 200
    exact = None
    if use_exact:
        # The step's own rows come from their exact rotated K/V, as the store
        # returns them, instead of from the packed cache.
        own = torch.cat(
            [
                torch.arange(n - ql, n, device=DEV) + (0 if r == 0 else lens[0])
                for r, n in enumerate(lens)
            ]
        )
        exact = os_.octave_store(
            keys[own], vals[own], cache.clone(), slot_mapping[own], fmt
        )
        kr, vr = kr.clone(), vr.clone()
        kr[own] = exact[0].to(kr.dtype)
        vr[own] = exact[1].to(vr.dtype)
    kd = ro.unrotate(kr.to(fp8).float(), sg, fmt.k_rotation_block)
    vd = ro.unrotate(vr.to(fp8).float(), sg, ro.v_block(D))
    kd_r, vd_r = (
        {0: kd[: lens[0]], 1: kd[lens[0] :]},
        {0: vd[: lens[0]], 1: vd[lens[0] :]},
    )
    qp = torch.randn(2 * ql, HKV * G, D, device=DEV, dtype=torch.bfloat16)
    tkp = torch.full((HKV, 2 * ql, TOPK), -1, dtype=torch.int32, device=DEV)
    psel = []
    for r in (0, 1):
        for i in range(ql):
            s = _select((lens[r] - ql + i) // PAGE + 1)
            psel.append(s)
            tkp[0, r * ql + i, : len(s)] = torch.tensor(s, dtype=torch.int32)
    q_req = torch.arange(2, dtype=torch.int32, device=DEV).repeat_interleave(ql)
    q_pos = torch.cat(
        [torch.arange(n - ql, n, dtype=torch.int32, device=DEV) for n in lens]
    )
    outp = torch.empty_like(qp)
    os_.octave_sparse_prefill(
        qp, cache, tkp, bt, q_req, q_pos, max(lens), HKV, D**-0.5, outp, fmt, exact
    )
    for r in (0, 1):
        for i in range(0, ql, 13):
            j = r * ql + i
            q8 = ro.rotate(qp[j].float(), sg, fmt.k_rotation_block)
            q8 = ro.unrotate(
                q8.to(torch.bfloat16).to(fp8).float(), sg, fmt.k_rotation_block
            )
            ref_o = _ref_attn(q8, kd_r[r], vd_r[r], lens[r] - ql + i, psel[j])
            assert (
                (outp[j].float() - ref_o).abs().max() / ref_o.abs().max()
            ).item() < 5e-2
