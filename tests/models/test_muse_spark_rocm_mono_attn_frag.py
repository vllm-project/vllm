# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Muse Spark monokernel's fused verify-attention fragment
(`mono/kernels/attn_frag.py`), launched alone on all CTAs, against a float32
reference over the same paged KV cache; the gated build (K3's) against a torch
o-norm x sigmoid(gate) of the ungated output."""

import functools

import pytest
import torch

from vllm.platforms import current_platform


def _supported() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return False
    props = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
    return props.multi_processor_count == 256


pytestmark = pytest.mark.skipif(
    not _supported(),
    reason="the fragment's CTAs must all be resident (gfx950, 256 CUs)",
)

SCALE = 0.125
LAYER = 3
# launches a case: an intra-launch race shows as launches that disagree
REPEATS = 10


@functools.cache
def _launcher(nr: int, swa: bool, kv_fp8: bool, bal: bool = False, gate: bool = False):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int32, Int64

    from vllm.models.muse_spark.amd.mono.kernels import attn_frag, dev, k3

    # gated: K3's build; the balanced split as K3 builds it (no P_IF flags, merge items
    # on the last CTAs)
    kw = dict(if_flag=False, merge_top=True) if bal else {}
    if gate:
        kw = k3.attn_options(8 * nr, "swa" if swa else "full")
    frag = attn_frag.make(nr, swa, kv_fp8=kv_fp8, **(kw | dict(bal=bal)))
    key = frag.key + "_test"

    @flyc.kernel(
        name=f"attn_frag_test_nr{nr}{'_bal' if bal else ''}{'_g' if gate else ''}",
        known_block_size=[dev.THREADS, 1, 1],
    )
    def kern(
        dptr: Int64, epoch: Int64, health: Int64, layer: Int32, g: Int64, gs: Int32
    ):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(frag.Lds).peek()
        kw = {}
        if fx.const_expr(frag.rec):
            kw["entry"] = frag.entry_loads(dptr, layer, tid, fx.block_idx.x)
        ep = dev.uniform(dev.ld_i32(epoch, 0, dev.CM_DEV))
        tag = (ep & 0x1FFFFFF) * 64 + layer + 1
        args = (dptr, tag, health, tid, fx.block_idx.x, tid % 64, tid // 64, lds)
        if fx.const_expr(frag.rec):
            kw["epoch"] = ep
        if fx.const_expr(gate):
            frag.run(*args, gate=(g, gs), **kw)
        else:
            frag.run(*args)

    @flyc.jit
    def launch(
        dptr: Int64,
        epoch: Int64,
        health: Int64,
        layer: Int32,
        g: Int64,
        gs: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = key
        kern(dptr, epoch, health, layer, g, gs).launch(
            grid=(dev.BLOCKS,), block=(dev.THREADS,), stream=stream
        )

    return launch


def _case(af, ctxs, kv_fp8, gen, device):
    """A paged cache holding the requests' keys on shuffled blocks; every
    other slot (the tails of the last blocks, unused blocks) is NaN."""
    seq = [c + af.NQ for c in ctxs]
    nblk = [-(-s // af.BS) for s in seq]
    pool = sum(nblk) + 8
    perm = torch.randperm(pool, generator=gen)
    table = torch.zeros(len(ctxs), max(nblk) + 4, dtype=torch.int32)
    kv = torch.full((pool, af.HKV, af.BS, 2 * af.HD), float("nan"))
    o = 0
    for r, s in enumerate(seq):
        ids = perm[o : o + nblk[r]]
        o += nblk[r]
        table[r, : nblk[r]] = ids.to(torch.int32)
        vals = torch.randn(nblk[r] * af.BS, af.HKV, 2 * af.HD, generator=gen)
        vals[s:] = float("nan")
        kv[ids] = vals.view(nblk[r], af.BS, af.HKV, 2 * af.HD).transpose(1, 2)
    k_scale = torch.tensor([0.7])
    v_scale = torch.tensor([1.3])
    if kv_fp8:
        q8 = kv.clone()
        q8[..., : af.HD] /= k_scale
        q8[..., af.HD :] /= v_scale
        cache = q8.to(torch.float8_e4m3fn).view(torch.uint8)
        ref_kv = cache.view(torch.float8_e4m3fn).float()
        ref_kv[..., : af.HD] *= k_scale
        ref_kv[..., af.HD :] *= v_scale
    else:
        cache = kv.to(torch.bfloat16)
        ref_kv = cache.float()
    q = torch.randn(len(ctxs) * af.NQ, af.NH, af.HD, generator=gen).to(torch.bfloat16)
    return dict(
        cache=cache.to(device),
        ref_kv=ref_kv,
        table=table,
        seq=seq,
        q=q,
        k_scale=k_scale.to(device),
        v_scale=v_scale.to(device),
    )


def _reference(af, case, ctxs, swa):
    out = torch.zeros(len(ctxs) * af.NQ, af.NH * af.HD)
    for r, ctx in enumerate(ctxs):
        blocks = case["table"][r, : -(-case["seq"][r] // af.BS)].long()
        kv = case["ref_kv"][blocks].transpose(1, 2).reshape(-1, af.HKV, 2 * af.HD)
        for t in range(af.NQ):
            pos = ctx + t
            lo = max(pos - af.WIN_SWA + 1, 0) if swa else 0
            for h in range(af.HKV):
                q = case["q"][r * af.NQ + t, h * af.QPK : (h + 1) * af.QPK].float()
                k = kv[lo : pos + 1, h, : af.HD]
                v = kv[lo : pos + 1, h, af.HD :]
                p = torch.softmax(q @ k.T * SCALE, dim=-1)
                out[r * af.NQ + t, h * af.QPK * af.HD : (h + 1) * af.QPK * af.HD] = (
                    p @ v
                ).flatten()
    return out


def _gate_reference(af, o, g, eps):
    """o-norm (rms over each head's 64 values) x sigmoid(g), float32."""
    x = o.view(o.shape[0], af.NH, af.HD)
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return (x * rstd).view_as(o) * torch.sigmoid(g)


def _check(nr, ctxs, nreq, swa, kv_fp8, bal=False):
    from vllm.models.muse_spark.amd.mono.kernels import attn_frag as af

    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(sum(ctxs) + 7 * nr)
    case = _case(af, ctxs, kv_fp8, gen, device)
    out = torch.full(
        (nr * af.NQ, af.NH * af.HD), float("nan"), dtype=torch.bfloat16, device=device
    )
    part = torch.zeros(af.part_bytes() // 4, dtype=torch.int32, device=device)
    # the descriptor holds raw pointers: keep every tensor it names alive
    q = case["q"].to(device)
    table = case["table"].to(device)
    seq_lens = torch.tensor(case["seq"], dtype=torch.int32, device=device)
    words = af.vllm_desc(
        q,
        case["cache"],
        table,
        seq_lens,
        out,
        part,
        nreq,
        SCALE,
        case["k_scale"],
        case["v_scale"],
    )
    desc = torch.zeros(af.table_words(), dtype=torch.int64, device=device)
    row = desc[LAYER * af.DESC_WORDS :][: af.DESC_WORDS]
    row.copy_(torch.tensor(words, dtype=torch.int64))
    epoch = torch.ones(4, dtype=torch.int32, device=device)
    health = torch.zeros(4096, dtype=torch.int32, device=device)
    # gate rows with a wider stride than the output, as K3 passes them
    gs = af.NH * af.HD + 512
    g = torch.randn(nr * af.NQ, gs, generator=gen).to(torch.bfloat16).to(device)
    ptrs = (row.data_ptr(), epoch.data_ptr(), health.data_ptr())
    args = (*ptrs, LAYER, g.data_ptr(), gs)
    launch = _launcher(nr, swa, kv_fp8, bal)
    launch_gated = _launcher(nr, swa, kv_fp8, bal, gate=True)
    runs, gated = [], []
    for _ in range(REPEATS):
        for run, outs in ((launch, runs), (launch_gated, gated)):
            out.fill_(float("nan"))
            part.fill_(-1)  # NaN partials under no launch's tag: read early, they show
            run(*args)
            epoch.add_(1)
            outs.append(out.clone())
    torch.accelerator.synchronize()
    assert int(health[0]) == 0
    # the gated merge against a torch gate of the kernel's own ungated rows
    from vllm.models.muse_spark.amd.mono.kernels import k3

    want = _gate_reference(
        af, runs[0].float(), g[:, : af.NH * af.HD].float(), k3.PRE_EPS
    )
    torch.testing.assert_close(gated[0].float(), want, rtol=2**-7, atol=1e-6)
    # same inputs, same reduction order: every launch writes the same bits
    for outs in (runs, gated):
        for run in outs[1:]:
            assert torch.equal(run.view(torch.int16), outs[0].view(torch.int16))
    got = runs[0].float().cpu()
    rows = nreq * af.NQ
    ref = _reference(af, case, ctxs[:nreq], swa)[:rows]
    assert torch.isfinite(got[:rows]).all()
    err = (got[:rows] - ref).norm() / ref.norm()
    assert err < 5e-3, err
    assert (got[rows:] == 0).all()


@pytest.mark.parametrize(
    "nr,ctxs,nreq",
    [
        (1, [1], 1),
        (1, [57], 1),
        (1, [262_143], 1),
        (2, [63, 2_000], 2),
        (2, [4_093, 130_001], 2),
        (2, [100_000, 31], 1),
    ],
)
@pytest.mark.parametrize("swa", [False, True])
@pytest.mark.parametrize("kv_fp8", [False, True])
@torch.inference_mode()
def test_fragment_matches_the_float32_reference(nr, ctxs, nreq, swa, kv_fp8):
    """Masks (causal and window, block tails, keys of no visible block), the
    split over CTAs and waves, the merge (also gated, as K3 builds it), and
    graph-padding requests (rows of requests >= nreq are zero); repeated launches
    agree bit for bit."""
    _check(nr, ctxs, nreq, swa, kv_fp8)


@pytest.mark.parametrize(
    "ctxs,nreq",
    [
        ([200_000, 3_000], 2),
        ([3_000, 200_000], 2),
        ([130_000, 125_000], 2),
        ([100_000, 100_500], 2),
        ([1 << 20, (1 << 20) - 40_000], 2),
        ([100_000, 31], 1),
    ],
)
@pytest.mark.parametrize("kv_fp8", [False, True])
@torch.inference_mode()
def test_balanced_split_matches_the_float32_reference(ctxs, nreq, kv_fp8):
    """Full attention at two requests with the CTAs split in proportion to the
    requests' keys: uneven and near-equal pairs (both sides of the fixed-split
    shortcut), the most keys a request beside a near-equal one (a wave's run at its
    page-id capacity), and a padding request."""
    _check(2, ctxs, nreq, False, kv_fp8, bal=True)


@pytest.mark.parametrize(
    "ctxs,nreq",
    [([57], 1), ([130_000], 1), ([63, 2_000], 2), ([100_000, 31], 1)],
)
@pytest.mark.parametrize("kv_fp8", [False, True])
@torch.inference_mode()
def test_geometry_records_follow_the_block_table_of_the_forward(ctxs, nreq, kv_fp8):
    """K3's SWA build on two layers of one KV cache group. In a forward the later
    layer's split takes the page ids from the earlier layer's launch: the block table
    is overwritten in between, which it must not see (seq_lens stays, the merge reads
    it). In the next forward, launched on its own, the layer follows the new contents
    of both."""
    from vllm.models.muse_spark.amd.mono.kernels import attn_frag as af
    from vllm.models.muse_spark.amd.mono.kernels import k3

    device, nr, first, later = torch.device("cuda"), len(ctxs), LAYER, LAYER + 4
    gen = torch.Generator().manual_seed(sum(ctxs))
    # one case a launch: forward 1's two layers share a geometry, forward 2 has its own
    cases = [_case(af, ctxs, kv_fp8, gen, device)]
    q = torch.randn(cases[0]["q"].shape, generator=gen).to(torch.bfloat16)
    cases.append(cases[0] | {"q": q})
    ctxs2 = [c + 40 for c in ctxs]
    cases.append(_case(af, ctxs2, kv_fp8, gen, device))
    qs = [c["q"].to(device) for c in cases]
    block_table = torch.zeros(
        nr, cases[2]["table"].shape[1], dtype=torch.int32, device=device
    )
    seq_lens = torch.zeros(nr, dtype=torch.int32, device=device)

    def set_group(case):
        table = case["table"]
        block_table.zero_()
        block_table[:, : table.shape[1]] = table.to(device)
        seq_lens.copy_(torch.tensor(case["seq"], dtype=torch.int32))

    out = torch.zeros(nr * af.NQ, af.NH * af.HD, dtype=torch.bfloat16, device=device)
    part = torch.zeros(af.part_bytes() // 4, dtype=torch.int32, device=device)
    desc = torch.zeros(af.table_words(), dtype=torch.int64, device=device)
    epoch = torch.ones(4, dtype=torch.int32, device=device)
    health = torch.zeros(4096, dtype=torch.int32, device=device)
    g = torch.randn(nr * af.NQ, af.NH * af.HD, generator=gen).to(torch.bfloat16)
    g_dev = g.to(device)
    launch = _launcher(nr, True, kv_fp8, gate=True)

    def run(n, layer, next_layer=-1):
        case = cases[n]
        words = af.vllm_desc(
            qs[n],
            case["cache"],
            block_table,
            seq_lens,
            out,
            part,
            nreq,
            SCALE,
            case["k_scale"],
            case["v_scale"],
            next_layer,
        )
        row = desc[layer * af.DESC_WORDS :][: af.DESC_WORDS]
        row.copy_(torch.tensor(words, dtype=torch.int64))
        out.fill_(float("nan"))
        ptrs = (row.data_ptr(), epoch.data_ptr(), health.data_ptr())
        launch(*ptrs, layer, g_dev.data_ptr(), g.shape[1])
        return out.clone()

    set_group(cases[0])
    got = [run(0, first, next_layer=later)]
    block_table.zero_()
    got.append(run(1, later))
    epoch.add_(1)
    set_group(cases[2])
    got.append(run(2, later))
    torch.accelerator.synchronize()
    assert int(health[0]) == 0

    rows = nreq * af.NQ
    for case, keys, o in zip(cases, (ctxs, ctxs, ctxs2), got):
        ref = _reference(af, case, keys[:nreq], True)[:rows]
        ref = _gate_reference(af, ref, g[:rows].float(), k3.PRE_EPS)
        o = o.float().cpu()
        assert torch.isfinite(o).all()
        assert (o[:rows] - ref).norm() / ref.norm() < 5e-3
        assert (o[rows:] == 0).all()
