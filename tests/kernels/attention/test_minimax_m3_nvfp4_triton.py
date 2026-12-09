# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 NVFP4 K/V and index pages on gfx1250 (Triton): the inserts are
bit-exact against the torch reference, the dequant-once prefill pages equal
the reference dequantization, and the attends / index scorers over NVFP4 pages
match the same kernels over the dequantized cache (e2m1 x e4m3 is exact in
bf16)."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm (gfx1250) Triton NVFP4 kernels", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1250  # noqa: E402

if not on_gfx1250():
    pytest.skip("gfx1250 NVFP4 Triton path", allow_module_level=True)

from tests.kernels.attention import minimax_m3_nvfp4_ref as ref  # noqa: E402
from vllm.models.minimax_m3.amd.ops import index_topk as amd_it  # noqa: E402
from vllm.models.minimax_m3.amd.ops.nvfp4_triton import (  # noqa: E402
    minimax_m3_nvfp4_index_dequant_pages,
    minimax_m3_nvfp4_index_insert,
    minimax_m3_nvfp4_kv_dequant_layout,
    minimax_m3_nvfp4_kv_dequant_pages,
    minimax_m3_nvfp4_kv_insert,
)
from vllm.models.minimax_m3.common.ops.index_topk import (  # noqa: E402
    minimax_m3_index_decode_score,
    minimax_m3_index_score,
)
from vllm.models.minimax_m3.common.ops.sparse_attn import (  # noqa: E402
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
)

DEV = "cuda"
HKV, H, D, BLK = 2, 32, 128, 128
NB = 24
TOPK = 16
SM_SCALE = D**-0.5
IPAGE = BLK * 72


def _kv_cache(fill_random: bool = False, stride_pad: int = 256) -> torch.Tensor:
    """NVFP4 K/V pages with padded (non-contiguous) page strides."""
    page = 2 * HKV * BLK * 72
    raw = torch.zeros(NB * (page + stride_pad), dtype=torch.uint8, device=DEV)
    if fill_random:
        raw.random_(0, 256)
    return raw.as_strided((NB, 2 * HKV, BLK, 72), (page + stride_pad, BLK * 72, 72, 1))


def _index_cache() -> torch.Tensor:
    raw = torch.randint(0, 256, (NB * (IPAGE + 128),), dtype=torch.uint8, device=DEV)
    return raw.as_strided((NB, BLK, 72), (IPAGE + 128, 72, 1))


def _clone(cache: torch.Tensor) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device=DEV).set_(
        cache.untyped_storage().clone(), 0, cache.shape, cache.stride()
    )


def _bf16_kv(cache: torch.Tensor) -> torch.Tensor:
    kd, ksc, vd, vsc = ref.nvfp4_kv_cache_token_major(cache)
    k = ref.dequant(kd, ksc)  # [NB, HKV, 128, 128]
    v = ref.dequant(vd, vsc)
    return torch.cat([k, v], -1).bfloat16().contiguous()  # [NB, HKV, 128, 256]


def _scaled(bf: torch.Tensor, scale: tuple[float, float] | None) -> torch.Tensor:
    if scale is None:
        return bf
    out = bf.float().clone()
    out[..., :D] *= scale[0]
    out[..., D:] *= scale[1]
    return out.bfloat16()


def _scale_args(scale):
    if scale is None:
        return None, None
    return (
        torch.tensor([scale[0]], device=DEV),
        torch.tensor([scale[1]], device=DEV),
    )


@pytest.fixture(scope="module")
def kv():
    """A filled NVFP4 K/V cache, its bf16 dequantization, and decode / prefill
    batches over permuted block tables."""
    torch.manual_seed(0)
    cache = _kv_cache()
    n_all = NB * BLK
    k = (torch.randn(n_all, HKV, D, device=DEV) * 2).bfloat16()
    v = torch.randn(n_all, HKV, D, device=DEV).bfloat16()
    one = torch.ones(1, device=DEV)
    slots = torch.arange(n_all, device=DEV).long()
    minimax_m3_nvfp4_kv_insert(k, v, cache, slots, one, one)
    perm = torch.randperm(NB, device=DEV)

    # decode: 3 requests x 4 query rows
    reqs, ql = 3, 4
    seq_lens = torch.tensor([1000, 2900, 130], device=DEV, dtype=torch.int32)
    bt = torch.stack([perm, perm.roll(3), perm.roll(7)]).int()
    tk = torch.randint(0, 23, (HKV, reqs * ql, TOPK), device=DEV, dtype=torch.int32)
    tk[:, :, -2:] = -1
    tk[:, :, 0] = 0  # every row sees a visible block (empty rows are NaN)

    # prefill: 2 requests with prefixes
    qlens = torch.tensor([200, 333], device=DEV)
    prefix = torch.tensor([100, 1500], device=DEV, dtype=torch.int32)
    cu = torch.cat(
        [torch.zeros(1, device=DEV, dtype=torch.int32), qlens.cumsum(0).int()]
    )
    sl = (prefix + qlens).int()
    abs_pos = torch.cat(
        [
            torch.arange(p, p + n, device=DEV)
            for p, n in zip(prefix.tolist(), qlens.tolist())
        ]
    )
    tkp = (
        torch.rand(HKV, int(qlens.sum()), TOPK, device=DEV)
        * ((abs_pos // BLK + 1)[None, :, None])
    ).int()
    btp = torch.stack([perm, perm.roll(5)]).int()
    return dict(
        cache=cache,
        bf=_bf16_kv(cache),
        reqs=reqs,
        ql=ql,
        seq_lens=seq_lens,
        bt=bt,
        tk=tk,
        qlens=qlens,
        prefix=prefix,
        cu=cu,
        sl=sl,
        abs_pos=abs_pos,
        tkp=tkp,
        btp=btp,
    )


@pytest.fixture(scope="module")
def index(kv):
    """A filled NVFP4 index cache and its bf16 dequantization."""
    icache = _index_cache()
    n_all = NB * BLK
    ik = (torch.randn(n_all, D, device=DEV) * 2).bfloat16()
    minimax_m3_nvfp4_index_insert(ik, icache, torch.arange(n_all, device=DEV).long())
    pages = icache.as_strided((NB, IPAGE), (icache.stride(0), 1))
    ibf = ref.dequant(
        pages[:, : BLK * 64].reshape(NB, BLK, 64),
        pages[:, BLK * 64 :].reshape(NB, BLK, 8),
    ).bfloat16()
    return dict(icache=icache, ibf=ibf)


@pytest.mark.parametrize("prefilled", [False, True])
@pytest.mark.parametrize("gs", [(1.0, 1.0), (0.5, 2.0), (0.002, 3.0)])
def test_kv_insert_matches_reference(gs, prefilled):
    torch.manual_seed(1)
    n = 700
    k = (torch.randn(n, HKV, D, device=DEV) * 3).bfloat16()
    v = (torch.randn(n, HKV, D, device=DEV) * 3).bfloat16()
    k[5, 0, :16] = 0  # all-zero group
    k[6, 1, 16:32] = 1e4  # saturating group
    v[7, 0, 3] = -0.0
    # contiguous runs + scattered + skipped slots
    slots = torch.cat(
        [
            torch.arange(3 * BLK + 5, 3 * BLK + 5 + 300),
            torch.randperm(NB * BLK)[: n - 300],
        ]
    ).to(DEV)
    slots = torch.unique(slots)[:n]
    n = slots.numel()
    k, v = k[:n], v[:n]
    slots[::37] = -1
    slots = slots[torch.randperm(n, device=DEV)].long()
    got = _kv_cache(fill_random=prefilled)
    want = _clone(got)
    ks, vs = _scale_args(gs)
    minimax_m3_nvfp4_kv_insert(k, v, got, slots, ks, vs)
    ref.insert_nvfp4_kv(k, v, want, slots, *gs)
    assert torch.equal(ref._flat(got), ref._flat(want))


def test_index_insert_matches_reference():
    torch.manual_seed(2)
    got = _index_cache()
    want = _clone(got)
    keys = (torch.randn(NB * BLK, D, device=DEV) * 2).bfloat16()
    slots = torch.randperm(NB * BLK, device=DEV).long()
    slots[::29] = -1
    minimax_m3_nvfp4_index_insert(keys, got, slots)
    ref.insert_nvfp4_index(want, keys, slots)
    assert torch.equal(ref._flat(got), ref._flat(want))


def test_fused_kv_index_insert():
    """One launch for K/V + index keys == the two separate inserts."""
    torch.manual_seed(3)
    n = 700
    k = (torch.randn(n, HKV, D, device=DEV) * 3).bfloat16()
    v = (torch.randn(n, HKV, D, device=DEV) * 3).bfloat16()
    keys = (torch.randn(n, D, device=DEV) * 2).bfloat16()
    slots = torch.randperm(NB * BLK, device=DEV)[:n].long()
    slots[::31] = -1
    islots = torch.randperm(NB * BLK, device=DEV)[:n].long()
    islots[::23] = -1
    half = torch.tensor([0.5], device=DEV)
    kv_a, idx_a = _kv_cache(fill_random=True), _index_cache()
    kv_b, idx_b = _clone(kv_a), _clone(idx_a)
    minimax_m3_nvfp4_kv_insert(k, v, kv_a, slots, half, half, keys, idx_a, islots)
    minimax_m3_nvfp4_kv_insert(k, v, kv_b, slots, half, half)
    minimax_m3_nvfp4_index_insert(keys, idx_b, islots)
    assert torch.equal(ref._flat(kv_a), ref._flat(kv_b))
    assert torch.equal(ref._flat(idx_a), ref._flat(idx_b))


@pytest.mark.parametrize("scale", [None, (0.5, 2.0)])
def test_sparse_decode_matches_bf16(kv, scale):
    q = torch.randn(kv["reqs"] * kv["ql"], H, D, device=DEV).bfloat16()
    ks, vs = _scale_args(scale)
    kw = {} if scale is None else dict(k_scale=ks, v_scale=vs)
    got = torch.empty_like(q)
    want = torch.empty_like(q)
    args = (kv["tk"], kv["bt"], kv["seq_lens"], HKV, SM_SCALE)
    minimax_m3_sparse_attn_decode(q, kv["cache"], *args, got, kv["ql"], **kw)
    minimax_m3_sparse_attn_decode(q, _scaled(kv["bf"], scale), *args, want, kv["ql"])
    torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=0)


def _prefill_q(kv):
    return torch.randn(int(kv["qlens"].sum()), H, D, device=DEV).bfloat16()


def _prefill_args(kv, block_table):
    return (
        kv["tkp"],
        block_table,
        kv["cu"],
        kv["sl"],
        kv["prefix"],
        int(kv["qlens"].max()),
        HKV,
        SM_SCALE,
    )


def test_sparse_prefill_matches_bf16(kv):
    q = _prefill_q(kv)
    one = torch.ones(1, device=DEV)
    got = torch.empty_like(q)
    want = torch.empty_like(q)
    minimax_m3_sparse_attn(
        q, kv["cache"], *_prefill_args(kv, kv["btp"]), got, k_scale=one, v_scale=one
    )
    minimax_m3_sparse_attn(q, kv["bf"], *_prefill_args(kv, kv["btp"]), want)
    torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=0)


@pytest.mark.parametrize("scale", [None, (0.5, 2.0)])
def test_kv_dequant_pages(kv, scale):
    """Compact bf16 copy of each request's pages == the reference; the bf16
    attend over it equals the attend over the full bf16 cache."""
    sl, btp = kv["sl"], kv["btp"]
    page_start, table = minimax_m3_nvfp4_kv_dequant_layout(sl, int(sl.max()))
    nblk = ((sl + BLK - 1) // BLK).tolist()
    ks, vs = _scale_args(scale)
    pages = minimax_m3_nvfp4_kv_dequant_pages(
        kv["cache"],
        btp,
        sl,
        page_start,
        table.shape[1],
        sum(nblk),
        ks,
        vs,
        torch.bfloat16,
    )
    assert pages.shape[0] == sum(nblk)
    want = _scaled(kv["bf"], scale)
    for b, n in enumerate(nblk):
        assert torch.equal(pages[table[b, :n].long()], want[btp[b, :n].long()])
    if scale is None:
        q = _prefill_q(kv)
        got = torch.empty_like(q)
        ref_out = torch.empty_like(q)
        minimax_m3_sparse_attn(q, pages, *_prefill_args(kv, table), got)
        minimax_m3_sparse_attn(q, kv["bf"], *_prefill_args(kv, btp), ref_out)
        torch.testing.assert_close(got, ref_out, atol=0, rtol=0)


def _prefill_visible(kv, scores):
    vis = (
        torch.arange(scores.shape[-1], device=DEV)[None, None, :]
        <= (kv["abs_pos"] // BLK)[None, :, None]
    )
    return vis & torch.isfinite(scores) & (scores.abs() < 1e28)


def _score_args(kv, block_table):
    sl = kv["sl"]
    return (
        block_table,
        kv["cu"],
        sl,
        kv["prefix"],
        int(kv["qlens"].max()),
        int(sl.max()),
        1,
    )


@pytest.mark.parametrize("scorer", ["common", "rocm"])
def test_index_prefill_score(kv, index, scorer):
    score = (
        minimax_m3_index_score if scorer == "common" else amd_it.minimax_m3_index_score
    )
    q = torch.randn(int(kv["qlens"].sum()), 1, D, device=DEV).bfloat16()
    got = score(q, index["icache"], *_score_args(kv, kv["btp"]))
    want = score(q, index["ibf"], *_score_args(kv, kv["btp"]))
    fin = _prefill_visible(kv, want)
    torch.testing.assert_close(got[fin], want[fin], atol=5e-2, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_index_dequant_pages(kv, index, dtype):
    """bf16 pages are the exact keys; FP8 pages are
    e4m3_rn_satfinite(e2m1 * scale). The ROCm scorer over the compact pages
    equals the scorer over the reference keys."""
    sl, btp = kv["sl"], kv["btp"]
    page_start, table = minimax_m3_nvfp4_kv_dequant_layout(sl, int(sl.max()))
    nblk = ((sl + BLK - 1) // BLK).tolist()
    pages = minimax_m3_nvfp4_index_dequant_pages(
        index["icache"], btp, sl, page_start, table.shape[1], sum(nblk), dtype
    )
    want = index["ibf"]
    if dtype == torch.float8_e4m3fn:
        want = want.float().clamp(-448, 448).to(dtype)
    for b, n in enumerate(nblk):
        got_b = pages[table[b, :n].long()].view(torch.uint8)
        assert torch.equal(got_b, want[btp[b, :n].long()].view(torch.uint8))
    q = torch.randn(int(kv["qlens"].sum()), 1, D, device=DEV).bfloat16()
    if dtype == torch.float8_e4m3fn:
        q = q.float().clamp(-448, 448).to(dtype)
    got = amd_it.minimax_m3_index_score(q, pages, *_score_args(kv, table))
    ref_s = amd_it.minimax_m3_index_score(q, want, *_score_args(kv, btp))
    fin = _prefill_visible(kv, ref_s)
    torch.testing.assert_close(got[fin], ref_s[fin], atol=1e-3, rtol=0)


def test_index_decode_score(kv, index):
    reqs, ql, seq_lens = kv["reqs"], kv["ql"], kv["seq_lens"]
    q = torch.randn(reqs * ql, 1, D, device=DEV).bfloat16()
    args = (kv["bt"], seq_lens, int(seq_lens.max()), 0, 1, 1, ql, ql)
    got = minimax_m3_index_decode_score(q, index["icache"], *args)
    want = minimax_m3_index_decode_score(q, index["ibf"], *args)
    w = min(got.shape[-1], want.shape[-1])
    got, want = got[..., :w], want[..., :w]
    rows = torch.arange(reqs * ql, device=DEV)
    pos = seq_lens.long()[rows // ql] - ql + rows % ql
    vis = torch.arange(w, device=DEV)[None, None, :] <= (pos // BLK)[None, :, None]
    fin = vis & torch.isfinite(want) & (want.abs() < 1e28)
    torch.testing.assert_close(got[fin], want[fin], atol=5e-2, rtol=0)


@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_index_decode_topk(kv, index, q_dtype):
    reqs, ql, seq_lens = kv["reqs"], kv["ql"], kv["seq_lens"]
    q = torch.randn(reqs * ql, 1, D, device=DEV).bfloat16()
    q = q.clamp(-448, 448).to(q_dtype)
    args = (kv["bt"], seq_lens, int(seq_lens.max()), TOPK, 0, 1, 1, ql, ql)
    got = amd_it.minimax_m3_index_decode(q, index["icache"], *args)
    want = amd_it.minimax_m3_index_decode(q.to(torch.bfloat16), index["ibf"], *args)
    same = (torch.sort(got, -1).values == torch.sort(want, -1).values).float().mean()
    assert same.item() > 0.99
