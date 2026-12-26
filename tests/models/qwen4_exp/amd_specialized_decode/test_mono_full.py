# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen4-35B monokernel's full mode on one gfx950 GPU, on random weights:

- a launch of a GDN layer, a whole QSA layer (`att`) and the model-level mixer
  on vLLM's QSA caches (fp8 paged KV, the raw index-key ring with its RoPE
  positions, fp8 compressed index keys) holding contexts of 60 to 140k tokens.
  Every stage is checked on the kernel's own input from the stage before it
  against a torch reference of vLLM's QSA layer (projections, q / KV / index
  heads, cache stores, index scores, exact top-512, sparse attention with its
  output gate, o_proj, MLP half, final mixer); a CUDA graph replays it bitwise;
- the PLE prelude and block (`prelude` / `front="ple"`) against vLLM's own PLE
  kernels;
- the MTP draft's input fusion (`front="mtp"`)."""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import test_mono_gdn as G  # noqa: E402

if G.GFX942:  # the split plan only there (README: MI300X)
    pytest.skip("gfx942 does not build the full mode", allow_module_level=True)

from vllm.models.qwen4_exp.amd.specialized_decode.mono import layout as LY  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.mono import packing  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.mono.config import (  # noqa: E402
    EPS,
    HC,
    HC_DIM,
    HIDDEN,
    MOE_INTER,
    N_EXPERTS,
    MonoBuild,
)
from vllm.models.qwen4_exp.amd.specialized_decode.mono.runner import (  # noqa: E402
    MonoRunner,
)

DEV, L = G.DEV, G.NUM_SPEC + 1
FP8 = torch.float8_e4m3fn
MAX_R = 8
PAGE, CPAGE, RAW_ROW = 1152, 288, 140
QSA_GEOM = dict(kv_page=PAGE, comp_page=CPAGE, raw_row=RAW_ROW, rope_in_ring=True)
# request r's context: every context % 4, past one 8192-block index segment, and a
# step crossing the first segment boundary; LONG: past 9 segments (288k tokens)
CONTEXTS = (60, 1203, 9000, 70001, 32766, 2048, 140003, 61)
LONG = (300001,)
NRING = MAX_R + 3


def _bf(x):
    return x.bfloat16().float()


def _cos(a, b) -> float:
    return F.cosine_similarity(a.float(), b.float(), dim=-1).min().item()


def _gemm(x, w):
    """A bf16 linear as vLLM runs it: f32 accumulation, bf16 output."""
    return _bf(x.float() @ w.float().T)


# ---------------------------------------------------------------- random weights
def att_layer(seed: int) -> dict:
    """A QSA decoder layer: its raw weights (`w`, G.ref_* names) and packed views."""
    g = G.gen(seed)
    rnd = G.rnd
    w = {
        "hca": G._hc(g),
        "hcm": G._hc(g),
        "qkv_proj": rnd(g, LY.QP_IDX_OFF, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "index_qk_proj": rnd(
            g, (LY.IDX_HQ + 1) * LY.IDX_D, HIDDEN, scale=HIDDEN**-0.5
        ).bfloat16(),
        "o_proj": rnd(g, HIDDEN, LY.QSA_OUT_K, scale=LY.QSA_OUT_K**-0.5).bfloat16(),
        "q_norm": (0.1 * rnd(g, LY.QSA_D)).bfloat16(),
        "k_norm": (0.1 * rnd(g, LY.QSA_D)).bfloat16(),
        "index_q_norm": (0.1 * rnd(g, LY.IDX_D)).bfloat16(),
        "index_k_norm": (0.1 * rnd(g, LY.IDX_D)).bfloat16(),
        "gate": rnd(g, N_EXPERTS, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "shared_gate": rnd(g, 1, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "sh_gate": rnd(g, MOE_INTER, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "sh_up": rnd(g, MOE_INTER, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "sh_down": rnd(g, HIDDEN, MOE_INTER, scale=MOE_INTER**-0.5).bfloat16(),
    }
    moe = G._moe("mxfp4", g)
    hc = {k: packing.pack_hc(**w[k]) for k in ("hca", "hcm")}
    shared = packing.pack_shared(w["sh_gate"], w["sh_up"], w["sh_down"])
    return {"w": w, "t": packing.pack_att_layer(w | hc, moe, shared), "moe": moe}


def final_mixer(seed: int) -> dict:
    g = G.gen(seed)
    hc = G._hc(g)
    hc["inj"] = torch.zeros_like(hc["inj"])
    return {"w": hc, "t": packing.pack_hc(hc["norm"], hc["down"], hc["up"], None)}


def cos_sin(max_pos: int) -> torch.Tensor:
    """The bf16 RoPE table of vLLM [positions, 64] (theta 1e7, 64 rotated dims)."""
    inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2, device=DEV).float() / 64))
    f = torch.outer(torch.arange(max_pos, device=DEV, dtype=torch.float), inv)
    return torch.cat([f.cos(), f.sin()], -1).bfloat16().contiguous()


class QsaCaches:
    """vLLM's caches of a QSA layer, for requests over `contexts`, fp8 (unit scales,
    uint8 storage) or bf16: the main KV (pages of PAGE tokens x `[2 heads][K 256 |
    V 256]`), the compressed index keys (pages of CPAGE rows, the main KV's block
    table), the raw ring (bf16 rows of 128 keys + 3 int64 RoPE positions, a block a
    request). Page strides exceed the pages' contents (vLLM's hybrid pages)."""

    def __init__(self, g, fmt: str, contexts=CONTEXTS):
        self.fmt, self.contexts = fmt, contexts
        self.npage = sum((c + L + PAGE - 1) // PAGE for c in contexts) + 4
        # unwritten elements are NaNs: the null page and free pages hold whatever the
        # caches sharing them wrote, and a masked token must not read them in
        if fmt == "fp8":
            nan = dict(fill_value=0x7F, dtype=torch.uint8, device=DEV)
        else:
            nan = dict(fill_value=float("nan"), dtype=torch.bfloat16, device=DEV)
        self.kv = torch.full((self.npage, PAGE * 1024 + 256), **nan)
        self.comp = torch.full((self.npage, CPAGE * 128 + 128), **nan)
        self.raw = torch.zeros(
            NRING, LY.RING * RAW_ROW + 32, dtype=torch.bfloat16, device=DEV
        )
        width = max((c + L + PAGE - 1) // PAGE for c in contexts) + 1
        self.bt = torch.zeros(len(contexts), width, dtype=torch.int32, device=DEV)
        perm = torch.randperm(
            self.npage - 1, generator=torch.Generator().manual_seed(3)
        )
        perm = perm + 1
        used = 0
        for r, c in enumerate(contexts):
            n = (c + L + PAGE - 1) // PAGE
            self.bt[r, :n] = perm[used : used + n].to(DEV)
            used += n
        self.rbt = (
            torch.arange(len(contexts), dtype=torch.int32, device=DEV) + 2
        ).view(-1, 1)
        for r, c in enumerate(contexts):
            pos = torch.arange(c, device=DEV)
            k = torch.randn(c, 2, 256, generator=g, device=DEV) * 0.5
            v = torch.randn(c, 2, 256, generator=g, device=DEV) * 0.5
            pages, offs = self.bt[r, pos // PAGE].long(), pos % PAGE
            kvv = self.kv_rows()
            kvv[pages, offs, :, :256] = self.store(k)
            kvv[pages, offs, :, 256:] = self.store(v)
            cp = torch.arange(c // 4, device=DEV)
            ck = torch.randn(c // 4, 128, generator=g, device=DEV)
            self.comp_rows()[self.bt[r, cp // CPAGE].long(), cp % CPAGE] = self.store(
                ck
            )
            ring = self.ring_rows(self.raw, int(self.rbt[r, 0]))
            for p in range(max(c - LY.RING, 0), c):
                ring[p % LY.RING, :128] = (
                    torch.randn(128, generator=g, device=DEV) * 0.5
                ).bfloat16()
                ring[p % LY.RING, 128:].view(torch.int64)[:] = p

    def store(self, x):
        """f32 values -> the cache's storage."""
        return x.to(FP8).view(torch.uint8) if self.fmt == "fp8" else x.bfloat16()

    def value(self, x):
        """f32 values as the cache holds them."""
        return x.to(FP8).float() if self.fmt == "fp8" else _bf(x)

    def load(self, x):
        """Cache storage -> f32."""
        return x.view(FP8).float() if self.fmt == "fp8" else x.float()

    def bits(self, x):
        """Cache storage as integers (NaN rows compare equal)."""
        return x if self.fmt == "fp8" else x.view(torch.int16)

    def key_args(self) -> dict:
        bf = self.fmt == "bf16"
        return dict(QSA_GEOM, kv_bf16=bf, idx_bf16=bf)

    @staticmethod
    def ring_rows(raw, blk: int) -> torch.Tensor:
        return raw[blk, : LY.RING * RAW_ROW].view(LY.RING, RAW_ROW)

    def kv_rows(self, kv=None) -> torch.Tensor:
        kv = self.kv if kv is None else kv
        return kv[:, : PAGE * 1024].view(self.npage, PAGE, 2, 512)

    def comp_rows(self, comp=None) -> torch.Tensor:
        comp = self.comp if comp is None else comp
        return comp[:, : CPAGE * 128].view(self.npage, CPAGE, 128)

    def tensors(self) -> dict:
        return {"kv": self.kv, "comp": self.comp, "raw": self.raw}

    def snapshot(self) -> dict:
        return {k: t.clone() for k, t in self.tensors().items()}

    def restore(self, snap: dict) -> None:
        for k, t in self.tensors().items():
            t.copy_(snap[k])


@pytest.fixture(scope="module")
def runner():
    return MonoRunner(DEV, max_layers=4, nseg=LY.NSEG_LIMIT)


@pytest.fixture(scope="module")
def att_weights():
    return G.gdn_layer("mxfp4", seed=1), att_layer(seed=2), final_mixer(seed=3)


@pytest.fixture(scope="module", params=["fp8", "bf16"])
def qsa_caches(request):
    """The two cache formats vLLM serves: `--kv-cache-dtype fp8` with
    `indexer_kv_dtype` fp8, and the bf16 defaults."""
    return QsaCaches(G.gen(4), request.param)


# ---------------------------------------------------------------- reference
def _gemma_norm(x, w):
    x = x.float()
    return _bf(
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * (1 + w.float())
    )


def _rope(y, pos, cs):
    """Neox RoPE of the first 64 dims of y [..., D] at positions pos (text: one
    axis)."""
    c, s = cs[pos, :32].float(), cs[pos, 32:].float()
    while c.dim() < y.dim():
        c, s = c.unsqueeze(-2), s.unsqueeze(-2)
    x1, x2 = y[..., :32], y[..., 32:64]
    return torch.cat([_bf(x1 * c - x2 * s), _bf(x2 * c + x1 * s), y[..., 64:]], -1)


def _step_meta(qsa, own, pads):
    """A verify step of requests `own` (and `pads` pad requests: sequence length 0,
    every slot -1): positions [3, T] (a view of a larger buffer), sequence lengths,
    block tables and the three slot mappings."""
    Rt = len(own) + pads
    T = Rt * L
    pos = torch.zeros(3, T + 16, dtype=torch.int64, device=DEV)[:, :T]
    seq = torch.zeros(Rt, dtype=torch.int32, device=DEV)
    slot = torch.full((T,), -1, dtype=torch.int64, device=DEV)
    rslot, cslot = slot.clone(), slot.clone()
    bt = torch.zeros(Rt, qsa.bt.shape[1], dtype=torch.int32, device=DEV)
    rbt = torch.zeros(Rt, 1, dtype=torch.int32, device=DEV)
    for i, r in enumerate(own):
        c = qsa.contexts[r]
        seq[i] = c + L
        bt[i], rbt[i] = qsa.bt[r], qsa.rbt[r]
        for j in range(L):
            t, p = i * L + j, c + j
            pos[:, t] = p
            slot[t] = int(qsa.bt[r, p // PAGE]) * PAGE + p % PAGE
            rslot[t] = int(qsa.rbt[r, 0]) * LY.RING + p % LY.RING
            if (p + 1) % 4 == 0:
                cp = p // 4
                cslot[t] = int(qsa.bt[r, cp // CPAGE]) * CPAGE + cp % CPAGE
    cache = {"kv": qsa.kv, "raw": qsa.raw, "comp": qsa.comp, "bt": bt, "cbt": bt,
             "rbt": rbt, "slot": slot, "rslot": rslot, "cslot": cslot}  # fmt: skip
    return pos, seq, cache


@pytest.mark.parametrize(
    "R,pads,first",
    [(1, 0, 0), (2, 0, 0), (4, 0, 0), (8, 0, 0), (3, 1, 0), (1, 0, 6), (2, 0, 3)],
    ids=["R=1", "R=2", "R=4", "R=8", "R=3+1 pad", "R=1 ctx 140003", "R=2 ctx 70001"],
)
def test_att_launch(runner, att_weights, qsa_caches, R, pads, first):
    _att_launch(runner, att_weights, qsa_caches, R, pads, first, LY.NSEG_MAX)


def test_att_launch_long_context(runner, att_weights):
    """A context past the 9 index segments of a 288k build (`--max-model-len`
    1M: 32 segments): segment top-512s merged across 10 segments."""
    qsa = QsaCaches(G.gen(5), "bf16", LONG)
    _att_launch(runner, att_weights, qsa, 1, 0, 0, LY.nseg_for(1 << 20))


def _att_launch(runner, att_weights, qsa, R, pads, first, nseg):
    gdn, att, fin = att_weights
    cs = cos_sin(max(qsa.contexts) + 64)
    own = list(range(first, first + R))
    Rt, T = R + pads, (R + pads) * L
    real = slice(0, R * L)
    pos, seq, cache = _step_meta(qsa, own, pads)
    conv, ssm, sidx, nacc = G.caches(Rt, L, torch.bfloat16, seed=10 + Rt)
    sidx[R:] = 0  # pads: vLLM's null block
    h = G.rnd(G.gen(20 + R), T, HC_DIM).bfloat16()
    snap_q = qsa.snapshot()
    snap_g = (conv.clone(), ssm.clone())
    key = MonoBuild(
        plan="gdn,att", nreq=Rt, ntok=L, moe="mxfp4", conv_slot=conv.stride(0),
        conv_ch=conv.stride(1), conv_win=conv.stride(2), conv_len=conv.shape[2],
        ssm_slot=ssm.stride(0), sidx_row=sidx.stride(0), ssm_bf16=True,
        final_mix=True, nseg=nseg, **qsa.key_args(),
    )  # fmt: skip
    hin, hout = packing.residual_ssq(h), torch.zeros(T, 4, LY.NPART, device=DEV)
    x_out = torch.zeros(T, HIDDEN, dtype=torch.bfloat16, device=DEV)
    extra = {LY.G_POS: pos, LY.G_POS_STRIDE: pos.stride(0), LY.G_SEQ: seq,
             LY.G_COS: cs, LY.G_FIN_OUT: x_out}  # fmt: skip
    rows = [
        packing.gdn_ptr_row(gdn["t"], conv, ssm, sidx),
        packing.att_ptr_row(att["t"], cache),
        packing.global_ptr_row(nacc, hin, hout, extra),
        packing.mix_ptr_row(fin["t"]),
    ]
    table = torch.tensor(rows, dtype=torch.int64, device=DEV)
    out = torch.empty_like(h)
    tag = int(runner.epoch[0].item()) * LY.LAUNCH_SLOTS + 1
    runner.launch(key, h, out, table, 0)
    runner.end_step()
    torch.accelerator.synchronize()
    assert not runner.failed()
    got, x_got = out.clone(), x_out.clone()
    after = qsa.snapshot()
    regions = LY.scratch_layout(4, T, Rt, ("gdn", "att"), "", nseg)[0]

    def mbox(li, name, n, f32=False):
        off = regions[f"L{li}.{name}"] // 4
        pairs = runner.scratch[off : off + 2 * T * n].view(-1, 2)
        if not f32:
            pairs = pairs[: T * n // 2]
        assert bool((pairs[:, 1] == tag).all()), f"L{li}.{name}: stale pairs"
        v = pairs[:, 0].contiguous()
        if f32:
            return v.view(torch.float32).view(T, n)
        return v.view(torch.bfloat16).view(T, n).float()

    bad = []

    def check(what, a, b, tol=0.999):
        c = _cos(a[real], b[real])
        if c < tol:
            bad.append(f"{what}: min row cosine {c:.5f}")

    def check_stream(what, got_, want_, base):
        """Residual streams (bf16-rounded sums): as test_mono_gdn, the relative
        error of the streams and the row cosine of the layer's update."""
        g_, w_ = got_[real].float(), want_[real].float()
        rel = ((g_ - w_).norm() / w_.norm()).item()
        c = _cos(g_ - base[real], w_ - base[real])
        if rel > 1e-2 or c < 0.995:
            bad.append(f"{what}: rel {rel:.4f}, min update cosine {c:.5f}")

    # ---- the GDN layer (its own reference, on the kernel's router logits)
    logit0 = mbox(0, "logit", LY.ROUTER_ROWS, f32=True)[:, : N_EXPERTS + 1]
    ref_caches = [t.clone() for t in snap_g]
    want0, _ = G.ref_layer(gdn, h, Rt, L, *ref_caches, sidx, nacc, logit0)
    h_in = mbox(0, "h2", HC_DIM)
    check_stream("GDN layer", h_in, want0, h.float())
    # ---- the QSA layer on the kernel's own inputs
    w = att["w"]
    x, inj_a = G.ref_mix(h_in.bfloat16(), w["hca"])
    check("mix a", mbox(1, "a.mixx", HIDDEN), x)
    x = mbox(1, "a.mixx", HIDDEN)
    want_qp = _gemm(x, torch.cat([w["qkv_proj"], w["index_qk_proj"]]))
    check("QSA projections", mbox(1, "qp", LY.QP_ROWS), want_qp)
    qp = mbox(1, "qp", LY.QP_ROWS)
    tpos = pos[0]
    qh = qp[:, : LY.QP_K_OFF].view(T, LY.QSA_HQ, 2, LY.QSA_D)
    q = _rope(_gemma_norm(qh[:, :, 0], w["q_norm"]), tpos, cs)
    check("q heads", mbox(1, "q", LY.QSA_HQ * LY.QSA_D), q.reshape(T, -1))
    gate = qh[:, :, 1]
    kh = qp[:, LY.QP_K_OFF : LY.QP_V_OFF].view(T, LY.QSA_HKV, LY.QSA_D)
    k = _rope(_gemma_norm(kh, w["k_norm"]), tpos, cs)
    v = qp[:, LY.QP_V_OFF : LY.QP_IDX_OFF].view(T, LY.QSA_HKV, LY.QSA_D)
    kv_after = qsa.kv_rows(after["kv"])
    for tt in range(R * L):
        s_ = int(cache["slot"][tt])
        row = kv_after[s_ // PAGE, s_ % PAGE]
        got_k, got_v = qsa.load(row[:, :256]), qsa.load(row[:, 256:])
        if (got_k - qsa.value(k[tt])).abs().max() > 0.07 * k.abs().max() or not (
            torch.equal(got_v, qsa.value(v[tt]))
        ):
            bad.append(f"KV store of row {tt}")
            break
    # only the step's slots are written
    written = torch.zeros(qsa.npage, PAGE, dtype=torch.bool, device=DEV)
    sl = cache["slot"][real]
    written[sl // PAGE, sl % PAGE] = True
    before = qsa.kv_rows(snap_q["kv"])
    if not torch.equal(qsa.bits(kv_after[~written]), qsa.bits(before[~written])):
        bad.append("KV cache written outside the step's slots")
    # index q (fp8 values), raw keys -> ring, compressed keys of the step's groups
    qi = _rope(
        _gemma_norm(
            qp[:, LY.QP_IDX_OFF : LY.QP_IDX_OFF + 512].view(T, 4, 128),
            w["index_q_norm"],
        ),
        tpos,
        cs,
    )
    check("index q", mbox(1, "qi", 512), qsa.value(qi).view(T, -1))
    kraw = qp[:, LY.QP_IDX_OFF + 512 : LY.QP_IDX_OFF + 640]
    for i, r in enumerate(own):
        c = qsa.contexts[r]
        blk = int(qsa.rbt[r, 0])
        ring_after = qsa.ring_rows(after["raw"], blk)
        ring_before = qsa.ring_rows(snap_q["raw"], blk)
        for j in range(L):
            pp = c + j
            if (
                not torch.equal(
                    ring_after[pp % LY.RING, :128], kraw[i * L + j].bfloat16()
                )
                or (ring_after[pp % LY.RING, 128:].view(torch.int64)[:3] != pp).any()
            ):
                bad.append(f"request {r}: ring row of position {pp}")
            if (pp + 1) % 4:
                continue
            mem = [
                kraw[i * L + q_ - c] if q_ >= c else ring_before[q_ % LY.RING, :128]
                for q_ in range(pp - 3, pp + 1)
            ]
            pooled = _bf(sum(m.float() for m in mem) / 4)
            want = qsa.value(
                _rope(
                    _gemma_norm(pooled, w["index_k_norm"]),
                    torch.tensor(pp - 3, device=DEV),
                    cs,
                )
            )
            cp = pp // 4
            gotc = qsa.comp_rows(after["comp"])[int(qsa.bt[r, cp // CPAGE]), cp % CPAGE]
            err = (qsa.load(gotc) - want).abs().max().item()
            if err > 0.07 * want.abs().max().item():
                bad.append(f"request {r}: compressed key of group {cp} off by {err}")
    # index scores of every visible block, the exact top-512, the sparse attention
    ilog_off = regions["L1.ilog"] // 4
    sel_off = regions["L1.sel"] // 4
    qi_k = mbox(1, "qi", 512).view(T, 4, 128)
    comp_after = qsa.load(qsa.comp_rows(after["comp"]))
    og = mbox(1, "og", LY.QSA_OUT_K)
    qq_all = mbox(1, "q", LY.QSA_HQ * LY.QSA_D).view(T, LY.QSA_HQ, LY.QSA_D)
    att_bad = None
    for i, r in enumerate(own):
        c = qsa.contexts[r]
        for j in range(L):
            tt, pp = i * L + j, c + j
            nb = (pp + 1) // 4
            if not nb:
                continue
            b = torch.arange(nb, device=DEV)
            keys = comp_after[qsa.bt[r, b // CPAGE].long(), b % CPAGE]
            want = (qi_k[tt] @ keys.T).clamp_min(0).sum(0) / 128**0.5
            row = runner.scratch[ilog_off + 2 * tt * LY.SEG_BLOCKS * nseg :][: 2 * nb]
            row = row.view(-1, 2)
            gl = row[:, 0].contiguous().view(torch.float32)
            err = (gl - want).abs().max()
            if (row[:, 1] != tag).any() or err > 1e-2 * want.abs().max() + 1e-3:
                bad.append(f"row {tt}: index scores off by {err.item()}")
                continue
            sel = runner.scratch[sel_off + 2 * tt * LY.SEL_STRIDE :]
            sel = sel[: 2 * LY.SEL_STRIDE].view(-1, 2)
            n = int(sel[1024, 0])
            if n != min(512, nb):
                bad.append(f"row {tt}: {n} blocks selected of {nb}")
                continue
            blocks = sel[: 2 * n : 2, 0].long()
            locs = sel[1 : 2 * n : 2, 0].long()
            top = gl.topk(n).values.min()
            if (gl[blocks] < top).any() or blocks.unique().numel() != n:
                bad.append(f"row {tt}: not the top-{n} blocks")
                continue
            tok0 = 4 * blocks
            want_locs = qsa.bt[r, tok0 // PAGE].long() * PAGE + tok0 % PAGE
            if not torch.equal(locs, want_locs):
                bad.append(f"row {tt}: selected blocks' KV slots")
            toks = torch.cat(
                [
                    (tok0[:, None] + torch.arange(4, device=DEV)).flatten(),
                    torch.arange((pp + 1) // 4 * 4, pp + 1, device=DEV),
                ]
            )
            rows_kv = kv_after[qsa.bt[r, toks // PAGE].long(), toks % PAGE]
            kk = qsa.load(rows_kv[..., :256])
            vv = qsa.load(rows_kv[..., 256:])
            o = []
            for hh in range(LY.QSA_HQ):
                pr = torch.softmax((kk[:, hh // 8] @ qq_all[tt, hh]) / 16, 0)
                o.append(_bf(pr @ vv[:, hh // 8]) * torch.sigmoid(gate[tt, hh]))
            cc = F.cosine_similarity(og[tt], torch.stack(o).flatten(), dim=0).item()
            if cc < 0.999 and att_bad is None:
                att_bad = f"row {tt}: attention output cosine {cc:.5f}"
    if att_bad:
        bad.append(att_bad)
    h1 = mbox(1, "h1", HC_DIM)
    want_h1 = G.ref_combine(h_in.bfloat16(), _gemm(og, w["o_proj"]), inj_a)
    check_stream("o_proj + combine", h1, want_h1, h_in)
    x2, inj_m = G.ref_mix(h1.bfloat16(), w["hcm"])
    check("mix m", mbox(1, "m.mixx", HIDDEN), x2)
    x2 = mbox(1, "m.mixx", HIDDEN)
    logits = mbox(1, "logit", LY.ROUTER_ROWS, f32=True)[:, : N_EXPERTS + 1]
    check("router", logits, G.ref_logits(w, x2))
    want_h2 = G.ref_combine(h1.bfloat16(), G.ref_moe(w, att["moe"], x2, logits), inj_m)
    h2 = mbox(1, "h2", HC_DIM)
    check_stream("MoE + combine", h2, want_h2, h1)
    check("final streams", got.float(), h2)
    xf, _ = G.ref_mix(h2.bfloat16(), fin["w"])
    check("final mixer", x_got.float(), xf)
    torch.testing.assert_close(
        hout[real], packing.residual_ssq(got)[real], rtol=1e-3, atol=1e-3
    )
    assert not bad, "\n".join(bad)

    # a CUDA graph replays the step bitwise
    def restore():
        qsa.restore(snap_q)
        conv.copy_(snap_g[0])
        ssm.copy_(snap_g[1])

    restore()
    h_step = h.clone()
    h.mul_(0.5)  # captured: the replay, not the capture, computes the output
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner.launch(key, h, out, table, 0)
        runner.end_step()
    torch.accelerator.synchronize()
    h.copy_(h_step)
    restore()
    graph.replay()
    torch.accelerator.synchronize()
    assert not runner.failed()
    assert torch.equal(out[real], got[real]), "graph replay differs"
    assert torch.equal(x_out[real], x_got[real]), "graph replay's final mixer"
    restore()


# ---------------------------------------------------------------- PLE
NBLK = 2 * MAX_R * L + 3
SW = LY.PLE_STATE_LEN + L - 1  # the PLE short-conv state window
EOS = 7


def ple_weights(g) -> dict:
    """PLE block params (vLLM names) as `pack_ple_weights` takes them."""
    gc = torch.Generator().manual_seed(1)
    sizes = torch.randint(3000, 9000, (LY.NGRAM_HEADS,), generator=gc)
    offsets = torch.cumsum(sizes, 0) - sizes
    mult = torch.randint(1, 2**40, (LY.NGRAM_CTX + 1,), generator=gc) * 2 + 1

    def w(*shape, scale):
        return (torch.randn(shape, generator=g, device=DEV) * scale).bfloat16()

    return dict(
        kv_proj=w(LY.PLE_ROWS, LY.PLE_DIM, scale=LY.PLE_DIM**-0.5),
        norm_key=w(HC_DIM, scale=0.1),
        norm_query=w(HC_DIM, scale=0.1),
        norm_conv=w(HC_DIM, scale=0.1),
        conv1d=w(HC_DIM, 1, LY.PLE_KS, scale=0.5),
        mult=mult.to(DEV),
        eos=EOS,
        sizes=sizes.to(DEV),
        offsets=offsets.to(DEV),
        table=w(int(sizes.sum()), LY.NGRAM_DIM, scale=1.0),
    )


def _gdn_key(R, ntok, conv, ssm, sidx, **kw):
    return MonoBuild(
        plan="gdn", nreq=R, ntok=ntok, moe="mxfp4", conv_slot=conv.stride(0),
        conv_ch=conv.stride(1), conv_win=conv.stride(2), conv_len=conv.shape[2],
        ssm_slot=ssm.stride(0), sidx_row=sidx.stride(0), ssm_bf16=True, **kw,
    )  # fmt: skip


@pytest.mark.parametrize("R,pads", [(1, 0), (3, 0), (3, 1)], ids=str)
def test_ple_front(runner, R, pads):
    """Launch 0 (`prelude`) gathers the step's n-gram embedding rows; launch 1
    (`front="ple"`) applies the PLE block to its input before its GDN layer."""
    from vllm.models.qwen4_exp.common.ops.ple import (
        ple_conv,
        ple_gate,
        ple_ngram_ids,
    )

    g = G.gen(5)
    pw = ple_weights(g)
    pv = packing.pack_ple_weights(**pw)
    lays = [G.gdn_layer("mxfp4", seed=6 + k) for k in range(2)]
    Rt = R + pads
    S = Rt * L
    real = slice(0, R * L)
    gc = torch.Generator().manual_seed(100 + R)
    conv, ssm, sidx0, nacc = G.caches(2 * Rt, L, torch.bfloat16, seed=30 + R)
    sidxs = [sidx0[k * Rt : (k + 1) * Rt].contiguous() for k in range(2)]
    for s in sidxs:
        s[R:] = 0
    nacc = nacc[:Rt].contiguous()
    n = SW * HC_DIM
    page = torch.randn(NBLK, n + 128, generator=g, device=DEV) * 0.5
    state = page.bfloat16()[:, :n].view(NBLK, SW, HC_DIM)
    ple_slots = torch.zeros(Rt + 2, dtype=torch.int32, device=DEV)
    ple_slots[:R] = (torch.randperm(NBLK - 1, generator=gc)[:R] + 1).int().to(DEV)
    ids = torch.randint(0, 50000, (S,), generator=gc, dtype=torch.int32).to(DEV)
    ids[1] = EOS  # an EOS inside the step ends the history behind it
    ctx = torch.randint(0, 50000, (Rt, LY.NGRAM_CTX), generator=gc).int().to(DEV)
    ctx[0, 0] = EOS
    state0 = state.clone()
    ple_emb = torch.zeros(S, LY.PLE_DIM, dtype=torch.bfloat16, device=DEV)
    ssq = torch.zeros(3, S, 4, LY.NPART, device=DEV)
    h = G.rnd(G.gen(10 + R), S, HC_DIM).bfloat16()
    ssq[0].copy_(packing.residual_ssq(h))
    glob = {LY.G_INPUT_IDS: ids, LY.G_PLE_EMB: ple_emb}
    row1 = packing.gdn_ptr_row(lays[1]["t"], conv, ssm, sidxs[1])
    packing.ple_ptr_row(row1, pv, {"state": state, "slots": ple_slots, "nacc": nacc})
    tables = [
        [
            packing.gdn_ptr_row(lays[0]["t"], conv, ssm, sidxs[0]),
            packing.global_ptr_row(
                nacc,
                ssq[0],
                ssq[1],
                glob
                | {
                    LY.G_NGRAM_CTX: ctx,
                    LY.G_NGRAM_META: pv["meta"],
                    LY.G_NGRAM_W: pv["table"],
                },
            ),
        ],  # fmt: skip
        [row1, packing.global_ptr_row(nacc, ssq[1], ssq[2], glob)],
    ]
    tables = [torch.tensor(t, dtype=torch.int64, device=DEV) for t in tables]
    keys = [
        _gdn_key(Rt, L, conv, ssm, sidx0, prelude=True),
        _gdn_key(Rt, L, conv, ssm, sidx0, front="ple"),
    ]
    h1, h2 = torch.empty_like(h), torch.empty_like(h)
    tag1 = int(runner.epoch[0].item()) * LY.LAUNCH_SLOTS + 2
    runner.launch(keys[0], h, h1, tables[0], 0)
    runner.launch(keys[1], h1, h2, tables[1], 1)
    runner.end_step()
    torch.accelerator.synchronize()
    assert not runner.failed()

    # the prelude's n-gram rows: bitwise vLLM's ids and table rows
    qsl = torch.arange(0, (Rt + 1) * L, L, dtype=torch.int32, device=DEV)
    nid = ple_ngram_ids(ids, qsl, ctx, pw["mult"], pw["sizes"], pw["offsets"],
                        EOS, LY.HEADS_PER_NGRAM)  # fmt: skip
    want_emb = pw["table"][nid].view(S, LY.PLE_DIM)
    assert torch.equal(ple_emb[real], want_emb[real]), "n-gram embedding rows"
    regions = LY.scratch_layout(3, S, Rt, ("gdn",), "ple")[0]

    def mbox(name, n):
        off = regions[f"L0.{name}"] // 4
        pairs = runner.scratch[off : off + S * n].view(-1, 2)
        assert bool((pairs[:, 1] == tag1).all()), f"{name}: stale pairs"
        return pairs[:, 0].contiguous().view(torch.bfloat16).view(S, n).float()

    kv = mbox("ple_kv", LY.PLE_ROWS)
    assert _cos(kv[real], _gemm(want_emb, pw["kv_proj"])[real]) > 0.999, "kv_proj"
    # gate, norm and short conv on the kernel's kv: vLLM's kernels
    kvb = kv.bfloat16()
    gated, normed = ple_gate(
        kvb[:, :HC_DIM], kvb[:, HC_DIM:], h1, pw["norm_key"], pw["norm_query"],
        pw["norm_conv"], EPS,
    )  # fmt: skip
    ref_state = state0.clone()
    ple_conv(
        normed, gated, ref_state.transpose(1, 2), pw["conv1d"].squeeze(1),
        ple_slots[:Rt], h1, mode="spec", dilation=LY.PLE_DIL, query_start_loc=qsl,
        num_accepted_tokens=nacc, spec_query_len=L,
    )  # fmt: skip
    got = mbox("ple_h", HC_DIM)
    cos = _cos(got[real] - h1[real].float(), gated[real].float() - h1[real].float())
    assert cos > 0.999, f"PLE output: min row cosine {cos:.5f}"
    used = ple_slots[:R].long()
    assert _cos(state[used], ref_state[used]) > 0.999, "PLE conv state"
    others = torch.ones(NBLK, dtype=torch.bool, device=DEV)
    others[used] = False
    assert torch.equal(state[others], state0[others]), "PLE state outside the step"


# ---------------------------------------------------------------- MTP fusion
@pytest.mark.parametrize("R,ntok", [(1, L), (4, L), (4, 1)], ids=str)
def test_mtp_fusion(runner, R, ntok):
    """`front="mtp"`: the drafter's embedding and hidden-state norms and
    projections, the embedding added to every stream."""
    g = G.gen(7)
    vocab = 4096
    rnd = G.rnd
    mw = dict(
        fc_embedding=rnd(g, HIDDEN, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        fc_hidden=rnd(g, HIDDEN, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        norm_embedding=(0.1 * rnd(g, HIDDEN)).bfloat16(),
        norm_hidden=(0.1 * rnd(g, HC_DIM)).bfloat16(),
        embed=rnd(g, vocab, HIDDEN).bfloat16(),
    )
    f = packing.pack_mtp_weights(**mw)
    lay = G.gdn_layer("mxfp4", seed=8)
    S = R * ntok
    conv, ssm, sidx, nacc = G.caches(R, ntok, torch.bfloat16, seed=40 + S)
    ids = torch.randint(0, vocab, (S,), dtype=torch.int32).to(DEV)
    hin = rnd(g, S, HC_DIM).bfloat16()
    ssq = torch.zeros(2, S, 4, LY.NPART, device=DEV)
    extra = {LY.G_INPUT_IDS: ids, LY.G_MTP_HIN: hin, LY.G_EMBED_W: f["embed"],
             LY.G_MTP_FE: f["fe"], LY.G_MTP_FH: f["fh"], LY.G_MTP_NE: f["ne"],
             LY.G_MTP_NH: f["nh"]}  # fmt: skip
    rows = [
        packing.gdn_ptr_row(lay["t"], conv, ssm, sidx),
        packing.global_ptr_row(nacc, ssq[0], ssq[1], extra),
    ]
    table = torch.tensor(rows, dtype=torch.int64, device=DEV)
    key = _gdn_key(R, ntok, conv, ssm, sidx, front="mtp")
    out = torch.empty_like(hin)
    tag = int(runner.epoch[0].item()) * LY.LAUNCH_SLOTS + 1
    runner.launch(key, hin, out, table, 0)
    runner.end_step()
    torch.accelerator.synchronize()
    assert not runner.failed()
    e = _gemma_norm(mw["embed"][ids.long()], mw["norm_embedding"])
    fe = _gemm(e, mw["fc_embedding"])
    hn = _gemma_norm(hin, mw["norm_hidden"]).view(S, HC, HIDDEN)
    fh = _gemm(hn, mw["fc_hidden"])
    want = _bf(fh + fe[:, None]).view(S, HC_DIM)
    regions = LY.scratch_layout(2, S, R, ("gdn",), "mtp")[0]
    off = regions["L0.mtp_h"] // 4
    pairs = runner.scratch[off : off + S * HC_DIM].view(-1, 2)
    assert bool((pairs[:, 1] == tag).all()), "mtp_h: stale pairs"
    got = pairs[:, 0].contiguous().view(torch.bfloat16).view(S, HC_DIM).float()
    assert _cos(got, want) > 0.999, f"MTP input fusion: {_cos(got, want):.5f}"
