# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 specialized decode: the DCP sparse MLA decode (dsa/attn_sparse.py)
against an FP32 emulation of its stated precision (E4M3 query / cache, FP32 logits,
E4M3 P at 448 of the running max per chunk, FP32 sums, one BF16 output rounding)
and against exact attention, where its error must not exceed FlashInfer's prims_ts
sparse decode of the same rows (the kernel it replaces). One GPU."""

import math

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_prims_ts_sparse_mla

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="SM100 (Blackwell) only",
)

ROW, LATENT, PADDED, HEADS, WIDTH, CAP = 576, 512, 128, 96, 2048, 64
SOFTMAX = 1.0 / math.sqrt(192)
Q_SCALE, K_SCALE = 0.05, 0.03


def _inputs(counts, rows_total=40_000, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(counts)
    q = (torch.randn(CAP, PADDED, ROW, generator=g, device="cuda") * 2).clamp(-8, 8)
    q[:, HEADS:] = 0
    query = q.to(torch.float8_e4m3fn)
    kv = (torch.randn(rows_total, ROW, generator=g, device="cuda") * 3).clamp(-12, 12)
    kv = kv.to(torch.float8_e4m3fn)
    rows = torch.full((batch, WIDTH), -1, dtype=torch.int32, device="cuda")
    for b, n in enumerate(counts):
        perm = torch.randperm(rows_total, generator=g, device="cuda")[:n]
        rows[b, :n] = perm.to(torch.int32)
    valid = torch.tensor(counts, dtype=torch.int32, device="cuda")
    return query, kv, rows, valid


def _reference(query, kv, rows, valid, quantize_p):
    """FP32 attention of the first HEADS heads; `quantize_p`: the kernel's
    schedule (each of SPLIT CTAs takes a contiguous 1 / SPLIT of the keys in
    chunks of CHUNK, E4M3 P at 448 of its running max, FP32 sums; the CTAs'
    partials merge in FP32)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse import (
        CHUNK,
        SPLIT,
    )

    batch = rows.shape[0]
    scale_log2 = SOFTMAX * Q_SCALE * K_SCALE * math.log2(math.e)
    out = torch.zeros(batch, HEADS, LATENT, device="cuda")
    lse = torch.full((batch, HEADS), -math.inf, device="cuda")
    for b in range(batch):
        n = int(valid[b])
        if n == 0:
            continue
        q = query[b, :HEADS].float()
        k = kv[rows[b, :n].long()].float()
        s = (q @ k.T) * scale_log2  # [H, n] log2 units
        if not quantize_p:
            p = torch.exp2(s - s.max(dim=1, keepdim=True).values)
            out[b] = (p @ k[:, :LATENT]) / p.sum(1, keepdim=True) * K_SCALE
            m = s.max(dim=1).values
            lse[b] = (m + torch.log2(p.sum(1))) * math.log(2)
            continue
        per = -(-n // SPLIT)
        parts = []
        for first in range(0, n, per):
            m_run = torch.full((HEADS,), -math.inf, device="cuda")
            l_run = torch.zeros(HEADS, device="cuda")
            acc = torch.zeros(HEADS, LATENT, device="cuda")
            for c0 in range(first, min(n, first + per), CHUNK):
                c1 = min(c0 + CHUNK, first + per, n)
                sc = s[:, c0:c1]
                m_new = torch.maximum(m_run, sc.max(dim=1).values)
                alpha = torch.where(
                    torch.isinf(m_run),
                    torch.ones_like(m_run),
                    torch.exp2(m_run - m_new),
                )
                p = torch.exp2(sc - (m_new - math.log2(448))[:, None])
                pq = p.to(torch.float8_e4m3fn).float()
                l_run = l_run * alpha + p.sum(1)
                acc = acc * alpha[:, None] + pq @ k[c0:c1, :LATENT]
                m_run = m_new
            parts.append((m_run, l_run, acc))
        top = torch.stack([m for m, _, _ in parts]).max(0).values
        total = sum(torch.exp2(m - top) * part for m, part, _ in parts)
        merged = sum(torch.exp2(m - top)[:, None] * a for m, _, a in parts)
        out[b] = merged / total[:, None] * K_SCALE
        lse[b] = (top - math.log2(448) + torch.log2(total)) * math.log(2)
    return out, lse


def _run_sparse(query, kv, rows, valid):
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse import (
        compile_sparse,
        run_sparse,
    )

    batch = rows.shape[0]
    kernel = compile_sparse(batch, HEADS, PADDED, WIDTH, CAP, 0)
    latent = torch.full((batch, PADDED, LATENT), float("nan"), device="cuda")
    latent = latent.bfloat16()
    lse = torch.full((batch, PADDED), float("nan"), device="cuda")
    scale_log2 = SOFTMAX * Q_SCALE * K_SCALE * math.log2(math.e)
    run_sparse(kernel, query, kv, rows, valid, latent, lse, scale_log2, K_SCALE)
    torch.accelerator.synchronize()
    return latent, lse


_PLANS: dict = {}


def _run_prims_ts(query, kv, rows, valid):
    latent, lse = _run_prims_ts_nosync(query, kv, rows, valid)
    torch.accelerator.synchronize()
    return latent, lse


def _run_prims_ts_nosync(query, kv, rows, valid):
    """FlashInfer prims_ts on the plan of the batch's rows (planned once)."""
    from flashinfer.attention.prims_ts import (
        BatchSparseMLADecodePagedTSWrapper,
        get_prims_ts_sparse_mla_decode_workspace_size,
    )

    batch, device = rows.shape[0], torch.device("cuda")
    if batch in _PLANS:
        plan, latent, lse, indptr = _PLANS[batch]
        plan.run(
            query[:batch],
            kv,
            rows,
            valid,
            qo_indptr=indptr,
            softmax_scale=SOFTMAX * Q_SCALE * K_SCALE,
            output_scale=K_SCALE,
            out=latent,
            lse=lse,
            validate=False,
        )
        return latent, lse
    kwargs = dict(
        max_q_len=1,
        q_dtype=torch.float8_e4m3fn,
        max_topk=WIDTH,
        packed_query=True,
        qk_rope_head_dim=64,
        kv_cache_format="native",
    )
    size = get_prims_ts_sparse_mla_decode_workspace_size(
        device, batch, PADDED, return_lse=True, **kwargs
    )
    plan = BatchSparseMLADecodePagedTSWrapper(
        torch.empty(size, dtype=torch.uint8, device=device)
    )
    plan.plan(device, batch, PADDED, return_lse=True, **kwargs)
    latent = torch.empty(batch, PADDED, LATENT, dtype=torch.bfloat16, device=device)
    lse = torch.empty(batch, PADDED, dtype=torch.float32, device=device)
    indptr = torch.arange(batch + 1, dtype=torch.int32, device=device)
    _PLANS[batch] = plan, latent, lse, indptr
    return _run_prims_ts_nosync(query, kv, rows, valid)


@pytest.mark.parametrize(
    "counts",
    [
        [256, 255, 0, 1, 31],
        [300, 2048, 257, 513, 7],
        [240, 251, 262, 258, 247, 256, 230, 271, 266, 249],
    ],
    ids=["dcp8", "saturated", "ten"],
)
def test_sparse_matches_emulation(counts):
    query, kv, rows, valid = _inputs(counts)
    latent, lse = _run_sparse(query, kv, rows, valid)
    ref, ref_lse = _reference(query, kv, rows, valid, quantize_p=True)
    got = latent[:, :HEADS].float()
    for b, n in enumerate(counts):
        if n == 0:
            assert torch.all(got[b] == 0)
            assert torch.all(torch.isneginf(lse[b, :HEADS]))
            continue
        scale = ref[b].abs().max()
        err = (got[b] - ref[b]).abs().max() / scale
        # One BF16 rounding plus E4M3 P flips at rounding ties (exp2 approx).
        assert err < 2e-2, (b, n, float(err))
        torch.testing.assert_close(lse[b, :HEADS], ref_lse[b], atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("counts", [[256, 255, 1, 31, 200], [300, 2048, 257, 513, 7]])
def test_sparse_error_within_flashinfer(counts):
    if not has_flashinfer_prims_ts_sparse_mla():
        pytest.skip("FlashInfer has no prims_ts sparse MLA")
    query, kv, rows, valid = _inputs(counts, seed=1)
    exact, exact_lse = _reference(query, kv, rows, valid, quantize_p=False)
    ours, ours_lse = _run_sparse(query, kv, rows, valid)
    theirs, theirs_lse = _run_prims_ts(query, kv, rows, valid)
    for b in range(len(counts)):
        scale = exact[b].abs().max()
        e_ours = ((ours[b, :HEADS].float() - exact[b]) / scale).pow(2).mean().sqrt()
        e_fi = ((theirs[b, :HEADS].float() - exact[b]) / scale).pow(2).mean().sqrt()
        assert e_ours <= 1.25 * e_fi + 1e-4, (b, float(e_ours), float(e_fi))
        torch.testing.assert_close(
            ours_lse[b, :HEADS], theirs_lse[b, :HEADS], atol=2e-3, rtol=1e-4
        )


def test_sparse_push_into_value_mailbox():
    """`push`: the merged rows and base-2 LSEs land in DcpValue's "bf16" mailbox
    slot [parity, rank, row, head % H] of owner head // H (as DcpValue's own push
    of the unpushed rows: no negative zeros; a row with nothing to merge sends
    only EMPTY_LSE), and the q mailbox rows read are re-armed."""
    from types import SimpleNamespace

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse import (
        compile_sparse,
        run_sparse,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.dcp import (
        EMPTY_LSE,
        PAIR_SENT,
    )

    counts = [256, 0, 37, 300, 2048]
    owners, dcp, parity, rank = 12, 8, 1, 3
    query, kv, rows, valid = _inputs(counts, seed=2)
    latent, lse = _run_sparse(query, kv, rows, valid)
    batch = len(counts)
    shape = (dcp, 2, dcp, CAP, owners, LATENT)
    boxes = torch.empty(shape, dtype=torch.int16, device="cuda")
    boxes.view(torch.int32).fill_(PAIR_SENT - (1 << 32))
    lboxes = torch.full((dcp, 2, dcp, CAP, owners), -1, dtype=torch.int32).cuda()
    i64 = dict(dtype=torch.int64, device="cuda")
    mail = SimpleNamespace(
        peers=torch.tensor([boxes[o].data_ptr() for o in range(dcp)], **i64),
        lse_peers=torch.tensor([lboxes[o].data_ptr() for o in range(dcp)], **i64),
    )
    kernel = compile_sparse(batch, HEADS, PADDED, WIDTH, CAP, 0, push=(owners, dcp))
    pushed_q = query.clone()
    out = torch.zeros(batch, PADDED, LATENT, dtype=torch.bfloat16, device="cuda")
    out_lse = torch.zeros(batch, PADDED, device="cuda")
    scale_log2 = SOFTMAX * Q_SCALE * K_SCALE * math.log2(math.e)
    args = (pushed_q, kv, rows, valid, out, out_lse, scale_log2, K_SCALE)
    run_sparse(kernel, *args, push=(mail, parity, rank))
    torch.accelerator.synchronize()
    want = latent.view(torch.int16).clone()
    want[want == -32768] = 0  # no negative zeros
    for b, n in enumerate(counts):
        for gh in range(HEADS):
            owner, h = gh // owners, gh % owners
            got_lse = lboxes[owner, parity, rank, b, h].view(torch.float32)
            row = boxes[owner, parity, rank, b, h]
            if n == 0:
                empty = torch.tensor(EMPTY_LSE, dtype=torch.float32)
                assert float(got_lse) == float(empty)
                assert torch.all(row.view(torch.int32) == PAIR_SENT - (1 << 32))
                continue
            assert torch.equal(row, want[b, gh]), (b, gh)
            expect = float(lse[b, gh]) * math.log2(math.e)
            assert abs(float(got_lse) - expect) <= 1e-5 * abs(expect) + 1e-5
    rearmed = pushed_q[:batch, :HEADS].view(torch.uint8)
    assert torch.all(rearmed == 0xFF)
    assert torch.equal(pushed_q[:batch, HEADS:], query[:batch, HEADS:])
    assert torch.equal(pushed_q[batch:], query[batch:])


# DCP16 (TP16 + DCP16): 6 owner heads of the 96 gathered heads, 16 sources.
DCP16_OWNERS, DCP16 = 6, 16
LAYOUT_COUNTS = {
    "dcp16": [128, 117, 139, 104, 145, 122, 131, 110],
    "full": [192] * 8,
    "chunks": [520, 300, 0, 1, 257, 128, 2048, 64],
}


def test_sparse_layout_policy():
    """Two head tiles per CTA and the bulk exchange only for the pushing DCP16
    decode at 7-8 rows (one wave of clusters instead of two) and the DCP8 decode
    at 5-15 rows; every other shape keeps the one-tile kernel."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse import (
        sparse_layout,
    )

    for batch in range(1, 9):
        wide = (2, True) if batch >= 7 else (1, False)
        assert sparse_layout(batch, HEADS, (DCP16_OWNERS, DCP16)) == wide
        dcp8 = (2, True) if batch >= 5 else (1, False)
        assert sparse_layout(batch, HEADS, (12, 8)) == dcp8
        assert sparse_layout(batch, HEADS, None) == (1, False)
    assert sparse_layout(8, 80, (5, DCP16)) == (1, True)  # 80 % 32: one tile


def _pushed_mailboxes(
    counts, tiles, bulk, seed, px=False, owners=DCP16_OWNERS, dcp=DCP16
):
    """The pushing decode of `counts` rows over `dcp` ranks (`owners` heads each,
    DCP16 by default) with `tiles` / `bulk` (`px`: SparseDcpDecodePx instead): every
    owner's partial and LSE mailbox and the q mailbox after it."""
    from types import SimpleNamespace

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse import (
        compile_sparse,
        run_sparse,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.dcp import PAIR_SENT

    parity, rank = 1, 5
    query, kv, rows, valid = _inputs(counts, seed=seed)
    batch = len(counts)
    shape = (dcp, 2, dcp, CAP, owners, LATENT)
    boxes = torch.empty(shape, dtype=torch.int16, device="cuda")
    boxes.view(torch.int32).fill_(PAIR_SENT - (1 << 32))
    lboxes = torch.full((dcp, 2, dcp, CAP, owners), -1, dtype=torch.int32).cuda()
    i64 = dict(dtype=torch.int64, device="cuda")
    mail = SimpleNamespace(
        peers=torch.tensor([boxes[o].data_ptr() for o in range(dcp)], **i64),
        lse_peers=torch.tensor([lboxes[o].data_ptr() for o in range(dcp)], **i64),
    )
    push = (owners, dcp)
    kernel = compile_sparse(
        batch, HEADS, PADDED, WIDTH, CAP, 0, push=push, tiles=tiles, bulk=bulk, px=px
    )
    out = torch.zeros(batch, PADDED, LATENT, dtype=torch.bfloat16, device="cuda")
    out_lse = torch.zeros(batch, PADDED, device="cuda")
    scale_log2 = SOFTMAX * Q_SCALE * K_SCALE * math.log2(math.e)
    args = (query, kv, rows, valid, out, out_lse, scale_log2, K_SCALE)
    run_sparse(kernel, *args, push=(mail, parity, rank))
    torch.accelerator.synchronize()
    return boxes, lboxes, query


@pytest.mark.parametrize("counts", list(LAYOUT_COUNTS))
@pytest.mark.parametrize("batch", [7, 8])
@pytest.mark.parametrize(
    "tiles,bulk", [(2, False), (1, True), (2, True)], ids=["tiles2", "bulk", "both"]
)
def test_sparse_layouts_match_one_tile(tiles, bulk, batch, counts):
    """Two head tiles per CTA and the bulk cluster exchange change only which CTA
    and warp computes a head and how the partials move: the pushed rows, LSEs and
    the q mailbox re-arm match the one-tile kernel byte for byte (DCP16 shapes;
    rows of one chunk, full rows, several chunks and empty rows)."""
    seed = 3 + batch
    want = _pushed_mailboxes(LAYOUT_COUNTS[counts][:batch], 1, False, seed)
    got = _pushed_mailboxes(LAYOUT_COUNTS[counts][:batch], tiles, bulk, seed)
    for tensor, ref in zip(got, want):
        assert torch.equal(tensor.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize("counts", list(LAYOUT_COUNTS))
@pytest.mark.parametrize("batch", [7, 8])
def test_sparse_px_matches_partials_exchange(batch, counts):
    """SparseDcpDecodePx exchanges each split's P before PV instead of the FP32
    partials after it: the pushed rows, LSEs and the q mailbox re-arm match the
    two-tile bulk decode byte for byte (DCP16 shapes)."""
    seed = 3 + batch
    rows = LAYOUT_COUNTS[counts][:batch]
    want = _pushed_mailboxes(rows, 2, True, seed)
    got = _pushed_mailboxes(rows, 2, True, seed, px=True)
    for tensor, ref in zip(got, want):
        assert torch.equal(tensor.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize("batch", [4, 8])
def test_sparse_layouts_match_one_tile_latent(batch):
    """The same for the latent / LSE outputs of the non-pushing decode."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse import (
        compile_sparse,
        run_sparse,
    )

    counts = LAYOUT_COUNTS["chunks"][:batch]
    query, kv, rows, valid = _inputs(counts, seed=9)
    scale_log2 = SOFTMAX * Q_SCALE * K_SCALE * math.log2(math.e)
    outs = []
    for tiles, bulk in ((1, False), (2, True), (2, False)):
        kernel = compile_sparse(
            batch, HEADS, PADDED, WIDTH, CAP, 0, tiles=tiles, bulk=bulk
        )
        latent = torch.full((batch, PADDED, LATENT), float("nan"), device="cuda")
        latent = latent.bfloat16()
        lse = torch.full((batch, PADDED), float("nan"), device="cuda")
        run_sparse(kernel, query, kv, rows, valid, latent, lse, scale_log2, K_SCALE)
        torch.accelerator.synchronize()
        outs.append((latent[:, :HEADS], lse[:, :HEADS]))
    for latent, lse in outs[1:]:
        assert torch.equal(latent.view(torch.int16), outs[0][0].view(torch.int16))
        assert torch.equal(lse.view(torch.int32), outs[0][1].view(torch.int32))


# DCP8 (TP8 + DCP8, DSpark k = 4): 12 owner heads of the 96 gathered heads, 8
# sources; one to three requests are 5, 10 and 15 rows.
DCP8_OWNERS, DCP8 = 12, 8
LAYOUT8_COUNTS = {
    "dcp8": [256, 241, 270, 229, 263, 251, 248, 260, 233, 266, 244, 258, 237, 271, 249],
    "full": [384] * 15,
    "chunks": [520, 300, 0, 1, 257, 128, 2048, 64, 384, 0, 700, 33, 1024, 255, 96],
}


@pytest.mark.parametrize("counts", list(LAYOUT8_COUNTS))
@pytest.mark.parametrize("batch", [5, 10, 15])
def test_sparse_layouts_match_one_tile_dcp8(batch, counts):
    """The DCP8 entries of SPARSE_TILES / SPARSE_BULK (two head tiles per CTA and
    the bulk exchange at 5-15 rows, on by default): the pushed rows, LSEs and the
    q mailbox re-arm match the one-tile kernel byte for byte."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.attn_sparse import (
        sparse_layout,
    )

    assert sparse_layout(batch, HEADS, (DCP8_OWNERS, DCP8)) == (2, True)
    seed, rows = 11 + batch, LAYOUT8_COUNTS[counts][:batch]
    want = _pushed_mailboxes(rows, 1, False, seed, owners=DCP8_OWNERS, dcp=DCP8)
    got = _pushed_mailboxes(rows, 2, True, seed, owners=DCP8_OWNERS, dcp=DCP8)
    for tensor, ref in zip(got, want):
        assert torch.equal(tensor.view(torch.uint8), ref.view(torch.uint8))


def test_dcp_value_rows_policy():
    """DcpValue `pushed` merges with one CTA per (head, 2 rows) only for DCP16 at
    7-8 rows and DCP8 at 5-15 rows; every other shape keeps one CTA per (head, 16
    rows)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.dcp import DcpValue

    def value(size, batch, pushed=True, **kw):
        args = (DCP16_OWNERS, size, batch, 148, 1, 36, PADDED, 1.0, True, "bf16")
        return DcpValue(*args, False, pushed, **kw)

    for batch in range(1, 9):
        rows = 2 if batch >= 7 else 0
        dcp16 = value(DCP16, batch)
        assert dcp16.rows_per_cta == rows
        assert dcp16.grid == ((6, -(-batch // 2), 1) if rows else (6, 1, 1))
        assert value(8, batch).rows_per_cta == (2 if batch >= 5 else 0)
        assert value(DCP16, batch, pushed=False).rows_per_cta == 0
    assert value(DCP16, 8, rows_per_cta=1).grid == (6, 8, 1)


def _value_outputs(
    batch, rows_per_cta, seed=4, poll_all=None, heads=DCP16_OWNERS, size=DCP16
):
    """DcpValue `pushed` (DCP16, owner of 6 heads, by default) over a filled "bf16"
    mailbox of `size` sources (source 3 of row 2 empty: LSE only; row 1 inactive):
    the gated output and the mailbox after the merge (re-armed)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        layout,
        stream,
        to_cute,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.dcp import (
        EMPTY_LSE,
        PAIR_SENT,
        compile_value,
    )

    g = torch.Generator(device="cuda").manual_seed(seed)
    gathered = heads * size
    pitch = 2112 + heads * 128 + 160
    w_uv = (torch.randn(heads, 128, 512, generator=g, device="cuda") / 20).bfloat16()
    w_uv = w_uv.transpose(1, 2)
    projected = torch.randn(batch, pitch, generator=g, device="cuda").bfloat16()
    part = torch.randn(size, batch, heads, LATENT, generator=g, device="cuda") / 2
    part = part.bfloat16()
    part = torch.where(part == 0, torch.full_like(part, 0.5), part)  # no sentinels
    lse = torch.randn(size, batch, heads, generator=g, device="cuda") + 20.0
    box = torch.empty(size, CAP, heads, LATENT, dtype=torch.bfloat16, device="cuda")
    box.view(torch.int32).fill_(PAIR_SENT - (1 << 32))
    box[:, :batch] = part
    lbox = torch.full((size, CAP, heads), -1, dtype=torch.int32, device="cuda")
    lbox = lbox.view(torch.float32)
    lbox[:, :batch] = lse
    if batch > 2:
        lbox[3, 2] = EMPTY_LSE
        box[3, 2].view(torch.int32).fill_(PAIR_SENT - (1 << 32))
    totals = torch.full((batch,), 4096, dtype=torch.int32, device="cuda")
    if batch > 1:
        totals[1] = 0
    # The sparse decode's padded-head rows / LSE as run_value views them (unread).
    latent = torch.zeros(batch, PADDED, LATENT, dtype=torch.bfloat16, device="cuda")
    view = (batch, 1, gathered, LATENT), (PADDED * LATENT, 0, LATENT, 1)
    latent = latent.as_strided(*view)
    rows_lse = torch.zeros(batch, PADDED, device="cuda")
    rows_lse = rows_lse.as_strided((batch, 1, gathered), (PADDED, 0, 1))
    counts = torch.full((batch,), 128, dtype=torch.int32, device="cuda")
    peers = torch.zeros(size, dtype=torch.int64, device="cuda")
    mailbox = torch.zeros(CAP, PADDED, ROW, dtype=torch.uint8, device="cuda")
    out = torch.full((batch, heads * 128), float("nan"), device="cuda").bfloat16()
    gate = projected[:, 2112:]
    args = heads, size, batch, CAP, layout(w_uv), pitch, 0, 148, 1, PADDED
    kernel = compile_value(
        *args,
        False,
        False,
        "bf16",
        False,
        True,
        rows_per_cta=rows_per_cta,
        poll_all=poll_all,
    )
    kernel(
        to_cute(latent),
        to_cute(rows_lse, 4),
        to_cute(counts, 4),
        to_cute(box),
        to_cute(lbox, 4),
        to_cute(peers, 8),
        to_cute(peers, 8),
        to_cute(mailbox),
        to_cute(w_uv),
        to_cute(gate),
        to_cute(totals, 4),
        to_cute(out),
        cutlass_int(0),
        cutlass_int(0),
        stream(out.device),
    )
    torch.accelerator.synchronize()
    return out, box, lbox


def cutlass_int(value):
    import cutlass

    return cutlass.Int32(value)


@pytest.mark.parametrize("poll_all", [False, True])
@pytest.mark.parametrize("rows_per_cta", [1, 2, 3, 4])
@pytest.mark.parametrize("batch", [3, 8])
def test_dcp_value_rows_match_tiles(batch, rows_per_cta, poll_all):
    """DcpValue `pushed` with one CTA per (head, rows_per_cta rows) merges every
    value with the operations and order of one CTA per (head, 16 rows), whether it
    polls a row's sources one by one or together: the gated output and the
    re-armed mailbox match byte for byte."""
    want = _value_outputs(batch, 0)
    got = _value_outputs(batch, rows_per_cta, poll_all=poll_all)
    assert torch.equal(got[0].view(torch.int16), want[0].view(torch.int16))
    assert torch.all(got[0][1] == 0)  # the inactive row
    for tensor, ref in zip(got[1:], want[1:]):
        assert torch.equal(tensor.view(torch.int32), ref.view(torch.int32))


@pytest.mark.parametrize("rows_per_cta", [1, 2, 3, 4])
@pytest.mark.parametrize("batch", [5, 10, 15])
def test_dcp_value_rows_match_tiles_dcp8(batch, rows_per_cta):
    """The same at DCP8 (12 owner heads, 8 sources) for the 5-15-row batches whose
    VALUE_ROWS entry (2 rows per CTA) is on by default."""
    dcp8 = dict(heads=DCP8_OWNERS, size=DCP8)
    want = _value_outputs(batch, 0, **dcp8)
    got = _value_outputs(batch, rows_per_cta, **dcp8)
    assert torch.equal(got[0].view(torch.int16), want[0].view(torch.int16))
    assert torch.all(got[0][1] == 0)  # the inactive row
    for tensor, ref in zip(got[1:], want[1:]):
        assert torch.equal(tensor.view(torch.int32), ref.view(torch.int32))


@pytest.mark.parametrize("reqs, q_len", [(2, 8), (3, 8), (4, 8), (3, 6)])
@pytest.mark.parametrize("first_active", [True, False])
@pytest.mark.parametrize("cap", [CAP, 512])
def test_tp16_requests_match_single_q8(cap, first_active, reqs, q_len):
    """Every request owns its query, projection, sequence length and mail slots.
    q_len 6: four requests over three blocks of eight rows. `cap`: the mailbox rows."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        sparse_dcp_tp16 as tp16,
    )

    counts = [*LAYOUT_COUNTS["dcp16"]]
    counts = counts + LAYOUT_COUNTS["chunks"] + counts * 2
    if not first_active:
        counts[:q_len] = [0] * q_len
    batch = 8 * reqs
    query, kv, rows, valid = _inputs(counts[:batch], seed=17)
    rank, parity, h = 5, 1, DCP16_OWNERS
    shape = (2, DCP16, cap, h)
    # Stage replies locally so each rank's pushes can be inspected independently.
    with torch.device("cuda"):
        q = torch.empty(2, cap, PADDED, ROW, dtype=torch.uint8)
        partial = torch.empty(*shape, LATENT, dtype=torch.bfloat16)
        lse = torch.empty(shape, dtype=torch.float32)
        pushes = torch.empty(DCP16, *partial.shape, dtype=partial.dtype)
        scores = torch.empty(DCP16, *shape, dtype=lse.dtype)
        peers = torch.tensor([x.data_ptr() for x in pushes], dtype=torch.int64)
        lse_peers = torch.tensor([x.data_ptr() for x in scores], dtype=torch.int64)
        lens = [131072 if first_active else 0, 589824, 131072, 65536]
        lens = torch.tensor(lens, dtype=torch.int32)
        uv = torch.ones(h, 256, LATENT, dtype=partial.dtype)[:, :128].transpose(1, 2)
        values = torch.arange(1, batch + 1, dtype=partial.dtype) / 16
        proj = values[:, None].expand(batch, tp16.PITCH).contiguous()

    def run(start, n):
        sl = slice(start, start + n)
        q[parity, :n].copy_(query[sl].view(torch.uint8))
        partial[parity, :, :n].copy_(values[sl, None, None])
        lse.zero_()
        pushes[:, parity, rank, :n].zero_()
        scores[:, parity, rank, :n].zero_()
        out = proj.new_full((n, h * 128), float("nan"))
        p = tp16.Params(
            q=q.data_ptr(),
            peers=peers.data_ptr(),
            lse_peers=lse_peers.data_ptr(),
            box_partial=partial.data_ptr(),
            box_lse=lse.data_ptr(),
            w_uv=uv.data_ptr(),
            scale_log2=SOFTMAX * Q_SCALE * K_SCALE * math.log2(math.e),
            out_scale=K_SCALE,
            rank=rank,
            parity=parity,
        )
        p.batch, p.pitch, p.heads = n, tp16.PITCH, h
        p.lib = tp16.library(cap, reqs=n // 8, q=q_len if n > 8 else 8)
        assert p.lib is not None
        own = lens if n > 8 else lens[start // 8 :] if q_len == 8 else lens[1:]
        tp16.launch(p, kv, rows[sl], valid[sl], proj[sl], own, out)
        assert torch.isfinite(out).all()
        assert torch.all(q[parity, :n, :HEADS] == 255)
        assert torch.all(lse[parity, :, :n].view(torch.int32) == -1)
        assert torch.all(partial[parity, :, :n].view(torch.int32) == -(1 << 31))
        return out, *(
            x[:, parity, rank, :n].transpose(0, 1).clone() for x in (pushes, scores)
        )

    single = [run(8 * i, 8) for i in range(reqs)]
    joint = run(0, batch)
    assert torch.all(joint[0][q_len:] > 0)
    if not first_active:
        assert torch.all(joint[0][:q_len] == 0)
        single[0][0][:q_len] = 0  # q_len 6: one active flag for the block's 8 rows
    for *parts, result in zip(*single, joint):
        assert torch.equal(torch.cat(parts).view(torch.uint8), result.view(torch.uint8))
