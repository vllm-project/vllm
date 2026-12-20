# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B monokernel GDN launches on one gfx950 GPU (or an MI300X, gfx942: bf16
experts, launches of at most GFX942_MAX_T rows) against a torch reference of
vLLM's GDN decoder layer (HC mixers, in_proj, causal conv1d + gated delta rule in
vLLM's speculative state layout, gated RMSNorm, out_proj, router, MoE), on random
weights: bf16 or MXFP4 routed experts (vLLM's AITER layout) and a bf16 shared
expert; verify steps of R requests x 4 tokens and decode steps of R x 1."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("flydsl")
from vllm.models.qwen4_exp.amd.specialized_decode.runtime import (  # noqa: E402
    launch_arch,
)

ARCH = launch_arch() if torch.cuda.is_available() else None
if ARCH is None:
    pytest.skip("gfx950 or MI300X (gfx942) only", allow_module_level=True)
GFX942 = ARCH == "gfx942"

from vllm.models.qwen4_exp.amd.specialized_decode.mono.common.plan import (  # noqa: E402
    BLOCKS,
)

_cus = torch.cuda.get_device_properties(0).multi_processor_count
if _cus < BLOCKS:
    pytest.fail(f"{_cus} CUs (a launch needs {BLOCKS}, a whole GPU)", pytrace=False)

from vllm.models.qwen4_exp.amd.specialized_decode.mono import layout as LY  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.mono import packing  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.mono.config import (  # noqa: E402
    EPS,
    GDN_CONV_DIM,
    GDN_CONV_K,
    GDN_DK,
    GDN_DV,
    GDN_HK,
    GDN_HV,
    GDN_KEY_DIM,
    GDN_QKVZ,
    GDN_VAL_DIM,
    GFX942_MAX_T,
    HC,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MOE_INTER,
    N_EXPERTS,
    TOPK,
    MonoBuild,
)
from vllm.models.qwen4_exp.amd.specialized_decode.mono.runner import (  # noqa: E402
    MonoRunner,
)

DEV = "cuda"
NUM_SPEC = 3  # MTP draft tokens: verify rows a request L = 4


def gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def rnd(g, *shape, scale=1.0):
    return torch.randn(*shape, generator=g, device=DEV) * scale


# ---------------------------------------------------------------- random weights
def _hc(g):
    return {
        "norm": (0.1 * rnd(g, HC_DIM)).bfloat16(),
        "down": rnd(g, HC_LOWRANK, HC_DIM, scale=HC_DIM**-0.5).bfloat16(),
        "up": rnd(g, HC_DIM, HC_LOWRANK, scale=HC_LOWRANK**-0.5).bfloat16(),
        "inj": rnd(g, HC, HC_DIM, scale=HC_DIM**-0.5).bfloat16(),
    }


def _moe(fmt: str, g) -> dict:
    """Routed experts as vLLM keeps them: bf16 (pack_bf16 order, = AITER's shuffle) or
    MXFP4 (AITER_MXFP4_MXFP4: shuffle_weight (16, 16), e8m0_shuffle'd scales; random
    codes, E8M0 scales 2^-8 .. 2^-5)."""
    E, I = N_EXPERTS, MOE_INTER  # noqa: E741
    if fmt == "bf16":
        gu = rnd(g, E, 2 * I, HIDDEN, scale=HIDDEN**-0.5).bfloat16()
        dn = rnd(g, E, HIDDEN, I, scale=I**-0.5).bfloat16()
        return {
            "fmt": "bf16",
            "gu": packing.pack_bf16(gu.view(E * 2 * I, HIDDEN)).view(torch.bfloat16),
            "dn": packing.pack_bf16(dn.view(E * HIDDEN, I)).view(torch.bfloat16),
            "ref": (gu, dn),
        }
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    def mxfp4(rows, k):
        u8 = dict(dtype=torch.uint8, generator=g, device=DEV)
        w = torch.randint(0, 256, (E, rows, k // 2), **u8)
        s = torch.randint(119, 123, (E * rows, k // 32), **u8)
        return w, e8m0_shuffle(s).view(E, rows, -1)

    gu, gu_s = mxfp4(2 * I, HIDDEN)
    dn, dn_s = mxfp4(HIDDEN, I)
    m = {"fmt": "mxfp4", "gu": shuffle_weight(gu, (16, 16)), "gu_s": gu_s,
         "dn": shuffle_weight(dn, (16, 16)), "dn_s": dn_s}  # fmt: skip
    packing.check_moe_params(m)
    return m


def _deq(w, s):
    from aiter.utility.fp4_utils import mxfp4_to_f32

    v = mxfp4_to_f32(w.contiguous().view(torch.uint8))
    sc = torch.pow(2.0, s.contiguous().view(torch.uint8).float() - 127)
    return (v.view(v.shape[0], -1, 32) * sc[..., None]).view(v.shape[0], -1)


def _expert_f32(moe: dict, e: int):
    """Expert e's (w13 [1024, 2048], w2 [2048, 512]) in f32."""
    if moe["fmt"] == "bf16":
        gu, dn = moe["ref"]
        return gu[e].float(), dn[e].float()
    g, u, d, gs, us, ds = packing.unshuffle_moe_expert(moe, e)
    return torch.cat([_deq(g, gs), _deq(u, us)]), _deq(d, ds)


def gdn_layer(fmt: str, seed: int) -> dict:
    g = gen(seed)
    w = {
        "hca": _hc(g),
        "hcm": _hc(g),
        "in_proj_qkvz": rnd(g, GDN_QKVZ, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "in_proj_ba": rnd(g, 2 * GDN_HV, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "out_proj": rnd(g, HIDDEN, GDN_VAL_DIM, scale=GDN_VAL_DIM**-0.5).bfloat16(),
        "conv1d": (0.5 * rnd(g, GDN_CONV_DIM, GDN_CONV_K)).bfloat16(),
        "A_log": rnd(g, GDN_HV).abs().bfloat16(),
        "dt_bias": (rnd(g, GDN_HV) * 0.5 - 3).bfloat16(),
        "norm": (1 + 0.1 * rnd(g, GDN_DV)).bfloat16(),
        "gate": rnd(g, N_EXPERTS, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "shared_gate": rnd(g, 1, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "sh_gate": rnd(g, MOE_INTER, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "sh_up": rnd(g, MOE_INTER, HIDDEN, scale=HIDDEN**-0.5).bfloat16(),
        "sh_down": rnd(g, HIDDEN, MOE_INTER, scale=MOE_INTER**-0.5).bfloat16(),
    }
    moe = _moe(fmt, g)
    hc = {k: packing.pack_hc(**w[k]) for k in ("hca", "hcm")}
    t = packing.pack_gdn_layer(
        w | hc, moe, packing.pack_shared(w["sh_gate"], w["sh_up"], w["sh_down"])
    )
    return {"w": w, "t": t, "moe": moe}


# ---------------------------------------------------------------- torch reference
def ref_mix(h, hc):
    """GatedResidual.mix of vLLM: -> (block input bf16 [S, H], injection f32 [S, 4])."""
    S = h.shape[0]
    hb = h.float().view(S, HC, HIDDEN)
    rs = torch.rsqrt(hb.pow(2).mean(-1, keepdim=True) + EPS)
    xn = (hb * rs * (1 + hc["norm"].float().view(HC, HIDDEN))).bfloat16()
    xn = xn.view(S, HC_DIM).float()
    down = (xn @ hc["down"].float().T).bfloat16().float() / HC
    low = (down * torch.sigmoid(down)).bfloat16().float()
    gate = (low @ hc["up"].float().T).bfloat16().float()
    x = (torch.sigmoid(gate) * xn).view(S, HC, HIDDEN).mean(1)
    return x.bfloat16(), xn @ hc["inj"].float().T


def ref_combine(h, block, inj):
    S = h.shape[0]
    gt = 2 * torch.sigmoid(inj / HC)
    out = h.float().view(S, HC, HIDDEN) + block.float()[:, None, :] * gt[:, :, None]
    return out.view(S, HC_DIM).bfloat16()


def ref_gdn(w, x, R, L, conv, ssm, sidx, nacc):
    """vLLM's GDN attention block for a verify (decode) step of R requests x L
    tokens on the caches conv [slots, CONV_DIM, len] / ssm [slots, HV, V, K]
    (updated in place)."""  # noqa: D403
    qkvz = (x.float() @ w["in_proj_qkvz"].float().T).bfloat16()
    ba = (x.float() @ w["in_proj_ba"].float().T).bfloat16().float()
    mixed, z = qkvz[:, :GDN_CONV_DIM].float(), qkvz[:, GDN_CONV_DIM:].float()
    cw = w["conv1d"].float()
    A = -torch.exp(w["A_log"].float())
    dtb = w["dt_bias"].float()
    out = torch.zeros(R * L, GDN_HV, GDN_DV, device=DEV)
    for r in range(R):
        rows = slice(r * L, r * L + L)
        cs, off = int(sidx[r, 0]), int(nacc[r]) - 1
        hist = conv[cs, :, off : off + GDN_CONV_K - 1].float()
        win = torch.cat([hist, mixed[rows].T], dim=1)  # [CONV_DIM, K - 1 + L]
        y = torch.stack([(win[:, j : j + GDN_CONV_K] * cw).sum(1) for j in range(L)])
        y = F.silu(y).bfloat16().float()  # [L, CONV_DIM]
        conv[cs, :, : GDN_CONV_K - 2 + L] = win[:, 1 : GDN_CONV_K - 1 + L].bfloat16()
        q = y[:, :GDN_KEY_DIM].view(L, GDN_HK, GDN_DK)
        k = y[:, GDN_KEY_DIM : 2 * GDN_KEY_DIM].view(L, GDN_HK, GDN_DK)
        v = y[:, 2 * GDN_KEY_DIM :].view(L, GDN_HV, GDN_DV)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * GDN_DK**-0.5
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        rep = GDN_HV // GDN_HK
        q, k = q.repeat_interleave(rep, 1), k.repeat_interleave(rep, 1)
        b, a = ba[rows, :GDN_HV], ba[rows, GDN_HV:]
        beta = torch.sigmoid(b)
        decay = torch.exp(A * F.softplus(a + dtb))
        st = ssm[int(sidx[r, off])].float()  # [HV, V, K]
        for j in range(L):
            st = st * decay[j][:, None, None]
            kv = (st * k[j][:, None, :]).sum(-1)  # [HV, V]
            vnew = (v[j] - kv) * beta[j][:, None]
            st = st + vnew[:, :, None] * k[j][:, None, :]
            out[r * L + j] = (st * q[j][:, None, :]).sum(-1)
            ssm[int(sidx[r, j])] = st.to(ssm.dtype)
    o = out.bfloat16().float()
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS) * w["norm"].float()
    og = (o * torch.sigmoid(z.view(-1, GDN_HV, GDN_DV))).bfloat16()
    return (og.view(-1, GDN_VAL_DIM).float() @ w["out_proj"].float().T).bfloat16()


def ref_logits(w, x):
    """Router logits (f32, as the kernel): 256 routed + the shared expert's gate."""
    return x.float() @ torch.cat([w["gate"], w["shared_gate"]]).float().T


def ref_moe(w, moe, x, logits):
    """Softmax top-8 of `logits` renormalized, the shared expert gated by sigmoid;
    mid rounded to bf16. The logits are rounded to bf16 first (vLLM's gate GEMM
    output, as the kernel)."""
    xf = x.float()
    logits = logits.bfloat16().float()
    p = torch.softmax(logits[:, :N_EXPERTS], -1)
    wts, ids = p.topk(TOPK, -1)
    wts = wts / wts.sum(-1, keepdim=True)
    y = torch.zeros(x.shape[0], HIDDEN, device=DEV)
    for e in ids.unique().tolist():
        rows, kk = (ids == e).nonzero(as_tuple=True)
        w13, w2 = _expert_f32(moe, e)
        gu = xf[rows] @ w13.T
        mid = (F.silu(gu[:, :MOE_INTER]) * gu[:, MOE_INTER:]).bfloat16().float()
        y.index_add_(0, rows, wts[rows, kk, None] * (mid @ w2.T))
    gu = xf @ torch.cat([w["sh_gate"], w["sh_up"]]).float().T
    mid = (F.silu(gu[:, :MOE_INTER]) * gu[:, MOE_INTER:]).bfloat16().float()
    y += torch.sigmoid(logits[:, N_EXPERTS:]) * (mid @ w["sh_down"].float().T)
    return y


def ref_layer(lay, h, R, L, conv, ssm, sidx, nacc, logits):
    """-> (the layer's output streams, its router logits). The top-8 comes from
    `logits` (the kernel's: near-ties of the reference's own would pick other
    experts)."""
    w = lay["w"]
    x, inj = ref_mix(h, w["hca"])
    h1 = ref_combine(h, ref_gdn(w, x, R, L, conv, ssm, sidx, nacc), inj)
    x2, inj2 = ref_mix(h1, w["hcm"])
    return ref_combine(h1, ref_moe(w, lay["moe"], x2, logits), inj2), ref_logits(w, x2)


# ---------------------------------------------------------------- the step
def caches(R, L, ssm_dtype, seed, dim_first=True):
    """The GDN caches of one vLLM layer: slot 0 the null block, request r's state
    slots 1 + 4 r .. 4 + 4 r; random accepted counts (1 for a decode step)."""
    g = gen(seed)
    n = 4 * R + 2
    conv_len = GDN_CONV_K - 1 + NUM_SPEC if L > 1 else GDN_CONV_K - 1
    if dim_first:
        conv = rnd(g, n, GDN_CONV_DIM, conv_len, scale=0.5).bfloat16()
    else:  # vLLM's SD layout [slots, len, dim], seen as [slots, dim, len]
        conv = rnd(g, n, conv_len, GDN_CONV_DIM, scale=0.5).bfloat16().transpose(1, 2)
    ssm = rnd(g, n, GDN_HV, GDN_DV, GDN_DK, scale=0.1).to(ssm_dtype)
    sidx = 1 + 4 * torch.arange(R, device=DEV)[:, None] + torch.arange(4, device=DEV)
    sidx = (
        sidx[:, :L].to(torch.int32).contiguous() if L == 1 else sidx.int().contiguous()
    )
    nacc = torch.randint(1, L + 1, (R,), generator=g, device=DEV).int()
    if L == 1:
        nacc.fill_(1)
    return conv, ssm, sidx, nacc


def run_launch(runner, lay, h, R, L, conv, ssm, sidx, nacc, launch_id=0):
    S = R * L
    key = MonoBuild(
        plan="gdn",
        nreq=R,
        ntok=L,
        moe=lay["moe"]["fmt"],
        conv_slot=conv.stride(0),
        conv_ch=conv.stride(1),
        conv_win=conv.stride(2),
        conv_len=conv.shape[2],
        ssm_slot=ssm.stride(0),
        sidx_row=sidx.stride(0),
        ssm_bf16=ssm.dtype == torch.bfloat16,
    )
    hin_ssq = packing.residual_ssq(h)
    hout_ssq = torch.zeros_like(hin_ssq)
    out = torch.empty_like(h)
    rows = [
        packing.gdn_ptr_row(lay["t"], conv, ssm, sidx),
        packing.global_ptr_row(nacc, hin_ssq, hout_ssq),
    ]
    table = torch.tensor(rows, dtype=torch.int64, device=DEV)
    tag = int(runner.epoch[0].item()) * LY.LAUNCH_SLOTS + launch_id + 1
    runner.launch(key, h, out, table, launch_id)
    runner.end_step()
    torch.accelerator.synchronize()
    assert not runner.failed()
    return out, hout_ssq, mailbox(runner, key, 0, "logit", S * LY.ROUTER_ROWS, tag)


def mailbox(runner, key, layer: int, name: str, n: int, tag: int) -> torch.Tensor:
    """The first n values of mailbox `name` of the launch's layer (int32 [n]),
    asserted written by this launch."""
    S = key.nreq * key.ntok
    w0 = LY.scratch_layout(layer + 1, S, key.nreq)[0][f"L{layer}.{name}"] // 4
    pairs = runner.scratch[w0 : w0 + 2 * n].view(n, 2)
    assert bool((pairs[:, 1] == tag).all()), f"layer {layer} {name}: stale pairs"
    return pairs[:, 0].contiguous()


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.fixture(scope="module")
def runner():
    return MonoRunner(DEV, max_layers=4)


def skip_unbuilt(fmt: str, R: int, L: int) -> None:
    """Skip a case gfx942 does not build (README: MI300X)."""
    if not GFX942:
        return
    if fmt == "mxfp4":
        pytest.skip("gfx942 has no MXFP4 MFMA")
    if R * L > GFX942_MAX_T:
        pytest.skip(f"gfx942: its LDS fits launches of {GFX942_MAX_T} rows")


# gfx942: every width its runtime plans beside the ones below (README: 1-3
# requests x 4 rows under MTP3, 1-12 requests x 1 row without)
GFX942_ROWS = (
    [(3, 4)] + [(r, 1) for r in (2, 3, 4, 5, 6, 7, 9, 10, 11, 12)] if GFX942 else []
)
# and the verify steps of 1-3 requests for the launches of several layers
GFX942_VERIFY = [(1, 4), (2, 4), (3, 4)] if GFX942 else []


def skip_covered(fmt: str) -> None:
    """The bf16-expert variant of a case written for MXFP4: run where MXFP4 cannot
    (gfx942), skipped where MXFP4 covers it."""
    if fmt == "bf16" and not GFX942:
        pytest.skip("covered by mxfp4")


@pytest.fixture(scope="module", params=["mxfp4", "bf16"])
def layer(request):
    skip_unbuilt(request.param, 1, 1)
    return gdn_layer(request.param, seed=1 if request.param == "mxfp4" else 2)


@pytest.mark.parametrize(
    "ssm_dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"]
)
@pytest.mark.parametrize(
    "R,L", [(1, 4), (2, 4), (8, 4), (1, 1), (8, 1), (16, 1), (32, 1)] + GFX942_ROWS
)
def test_gdn_launch(runner, layer, R, L, ssm_dtype):
    if R * L > 32:
        pytest.skip("past the kernel's rows")
    if R > 16:
        pytest.skip("decode steps of more than 16 requests: not yet")
    skip_unbuilt(layer["moe"]["fmt"], R, L)
    S = R * L
    h = rnd(gen(10 + S), S, HC_DIM).bfloat16()
    conv, ssm, sidx, nacc = caches(R, L, ssm_dtype, seed=20 + S, dim_first=R % 2 == 1)
    conv_ref, ssm_ref = conv.clone(), ssm.clone()
    out, hout_ssq, logit = run_launch(runner, layer, h, R, L, conv, ssm, sidx, nacc)
    logit = logit.view(torch.float32).view(S, -1)[:, : N_EXPERTS + 1]
    want, want_logit = ref_layer(layer, h, R, L, conv_ref, ssm_ref, sidx, nacc, logit)
    assert _rel(logit, want_logit) < 1e-2, _rel(logit, want_logit)
    assert torch.isfinite(out.float()).all()
    rel = _rel(out, want)
    cos = F.cosine_similarity(out.float() - h.float(), want.float() - h.float(), dim=1)
    assert rel < 2e-2 and cos.min() > 0.995, (rel, cos.min().item())
    torch.testing.assert_close(
        hout_ssq, packing.residual_ssq(out), rtol=1e-3, atol=1e-3
    )
    # every state slot the step writes, and none other
    assert _rel(ssm, ssm_ref) < 2e-2, _rel(ssm, ssm_ref)
    touched = sidx.flatten().long()
    keep = torch.ones(ssm.shape[0], dtype=torch.bool, device=DEV)
    keep[touched] = False
    assert torch.equal(ssm[keep], ssm_ref[keep])
    assert _rel(conv, conv_ref) < 1e-2, _rel(conv, conv_ref)
    cs = torch.zeros_like(keep, dtype=torch.bool)
    cs[sidx[:, 0].long()] = True
    assert torch.equal(conv[~cs], conv_ref[~cs])


@pytest.mark.parametrize("fmt", ["mxfp4", "bf16"])
@pytest.mark.parametrize(
    "R,L", [(2, 4), (8, 4), (4, 1)] + [w for w in GFX942_VERIFY if w != (2, 4)]
)
def test_gdn_launch_3_layers(runner, R, L, fmt):
    """A 3-layer launch as vLLM's hybrid KV cache lays its states out: the layers
    share one conv / SSM cache tensor, each with its own state slots (its KV cache
    group's spec state indices)."""
    skip_covered(fmt)
    skip_unbuilt(fmt, R, L)
    lays = [gdn_layer(fmt, seed=3 + k) for k in range(3)]
    S = R * L
    h = rnd(gen(30 + S), S, HC_DIM).bfloat16()
    conv, ssm, sidx0, nacc = caches(3 * R, L, torch.bfloat16, seed=40 + S)
    sidxs = [sidx0[k * R : (k + 1) * R].contiguous() for k in range(3)]
    conv_ref, ssm_ref = conv.clone(), ssm.clone()
    key = MonoBuild(
        plan="gdn,gdn,gdn", nreq=R, ntok=L, moe=fmt, conv_slot=conv.stride(0),
        conv_ch=conv.stride(1), conv_win=conv.stride(2), conv_len=conv.shape[2],
        ssm_slot=ssm.stride(0), sidx_row=sidx0.stride(0), ssm_bf16=True,
    )  # fmt: skip
    nacc = nacc[:R].contiguous()
    hin, out = packing.residual_ssq(h), torch.empty_like(h)
    hout = torch.zeros_like(hin)
    rows = [packing.gdn_ptr_row(lays[k]["t"], conv, ssm, sidxs[k]) for k in range(3)]
    rows.append(packing.global_ptr_row(nacc, hin, hout))
    table = torch.tensor(rows, dtype=torch.int64, device=DEV)
    tags = [int(runner.epoch[0].item()) * LY.LAUNCH_SLOTS + 1]
    runner.launch(key, h, out, table, 0)
    runner.end_step()
    torch.accelerator.synchronize()
    assert not runner.failed()
    want = h
    for k in range(3):
        logit = mailbox(runner, key, k, "logit", S * LY.ROUTER_ROWS, tags[0])
        logit = logit.view(torch.float32).view(S, -1)[:, : N_EXPERTS + 1]
        want, _ = ref_layer(
            lays[k], want, R, L, conv_ref, ssm_ref, sidxs[k], nacc, logit
        )
    rel = _rel(out, want)
    assert rel < 3e-2, rel
    assert _rel(ssm, ssm_ref) < 2e-2 and _rel(conv, conv_ref) < 1e-2


@pytest.mark.parametrize("fmt", ["mxfp4", "bf16"])
@pytest.mark.parametrize("kind", ["moe", "qsa"])
@pytest.mark.parametrize("n_gdn", [0, 1, 3])
@pytest.mark.parametrize(
    "R,L",
    [(1, 1), (4, 1), (16, 1), (1, 4), (4, 4)]
    + [w for w in GFX942_VERIFY if w != (1, 4)],
)
def test_qsa_head_launch(runner, fmt, kind, n_gdn, R, L):
    """A launch that starts with a QSA layer's half after its attention, alone or
    ahead of GDN layers. `moe`: the combine of vLLM's attention output with its
    injection logits, MLP mix, router, MoE; `qsa`: from the attention output
    before its sigmoid gate and o_proj."""
    if fmt == "bf16" and (n_gdn == 3 or kind == "moe") and not GFX942:
        pytest.skip("covered by mxfp4")
    skip_unbuilt(fmt, R, L)
    S = R * L
    q = gdn_layer(fmt, seed=50)
    wq = q["w"] | {"hcm": q["t"]["hcm"]}
    if kind == "qsa":
        wq["o_proj"] = q["w"]["out_proj"]
    tq = packing.pack_moe_layer(wq, q["moe"], q["t"]["shared"])
    lays = [gdn_layer(fmt, seed=51 + k) for k in range(n_gdn)]
    g = gen(60 + S)
    h = rnd(g, S, HC_DIM).bfloat16()
    gate = None
    if kind == "qsa":
        att = rnd(g, S, GDN_VAL_DIM).bfloat16()
        gate = rnd(g, S, GDN_VAL_DIM).bfloat16()
        blk = ((att * torch.sigmoid(gate)).float() @ wq["o_proj"].float().T).bfloat16()
    else:
        att = blk = rnd(g, S, HIDDEN).bfloat16()
    inj = rnd(g, S, HC).float().contiguous()
    conv, ssm, sidx0, nacc = caches(max(n_gdn, 1) * R, L, torch.bfloat16, seed=70 + S)
    sidxs = [sidx0[k * R : (k + 1) * R].contiguous() for k in range(n_gdn)]
    conv_ref, ssm_ref = conv.clone(), ssm.clone()
    key = MonoBuild(
        plan=",".join([kind] + ["gdn"] * n_gdn), nreq=R, ntok=L, moe=fmt,
        conv_slot=conv.stride(0), conv_ch=conv.stride(1), conv_win=conv.stride(2),
        conv_len=conv.shape[2], ssm_slot=ssm.stride(0), sidx_row=sidx0.stride(0),
        ssm_bf16=True,
    )  # fmt: skip
    nacc = nacc[:R].contiguous()
    hin, out = packing.residual_ssq(h), torch.empty_like(h)
    hout = torch.zeros_like(hin)
    rows = [packing.moe_ptr_row(tq)]
    rows += [
        packing.gdn_ptr_row(lays[k]["t"], conv, ssm, sidxs[k]) for k in range(n_gdn)
    ]
    rows.append(packing.global_ptr_row(nacc, hin, hout))
    table = torch.tensor(rows, dtype=torch.int64, device=DEV)
    tag = int(runner.epoch[0].item()) * LY.LAUNCH_SLOTS + 1
    runner.launch(key, h, out, table, 0, att, gate, inj)
    runner.end_step()
    torch.accelerator.synchronize()
    assert not runner.failed()

    def logits(k):
        v = mailbox(runner, key, k, "logit", S * LY.ROUTER_ROWS, tag)
        return v.view(torch.float32).view(S, -1)[:, : N_EXPERTS + 1]

    h1 = ref_combine(h, blk, inj)
    x2, inj2 = ref_mix(h1, q["w"]["hcm"])
    assert _rel(logits(0), ref_logits(q["w"], x2)) < 1e-2
    want = ref_combine(h1, ref_moe(q["w"], q["moe"], x2, logits(0)), inj2)
    for k in range(n_gdn):
        want, _ = ref_layer(
            lays[k], want, R, L, conv_ref, ssm_ref, sidxs[k], nacc, logits(k + 1)
        )
    rel = _rel(out, want)
    cos = F.cosine_similarity(out.float() - h.float(), want.float() - h.float(), dim=1)
    assert rel < (1e-2 if n_gdn == 0 else 3e-2) and cos.min() > 0.99, (rel, cos.min())
    torch.testing.assert_close(hout, packing.residual_ssq(out), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("fmt", ["mxfp4", "bf16"])
@pytest.mark.parametrize(
    "R,L",
    [(1, 1), (4, 1), (16, 1), (1, 4), (4, 4)]
    + [w for w in GFX942_VERIFY if w != (1, 4)],
)
def test_mix_tail_launch(runner, R, L, fmt):
    """A launch that ends with the next QSA layer's attention mix (`mix`): its
    block input and injection logits for vLLM, next to the residual streams."""
    skip_covered(fmt)
    skip_unbuilt(fmt, R, L)
    S = R * L
    lay = gdn_layer(fmt, seed=80)
    hca = _hc(gen(81))
    hca_t = packing.pack_hc(**hca)  # the table holds its pointers
    h = rnd(gen(82 + S), S, HC_DIM).bfloat16()
    conv, ssm, sidx, nacc = caches(R, L, torch.bfloat16, seed=90 + S)
    conv_ref, ssm_ref = conv.clone(), ssm.clone()
    key = MonoBuild(
        plan="gdn,mix", nreq=R, ntok=L, moe=fmt, conv_slot=conv.stride(0),
        conv_ch=conv.stride(1), conv_win=conv.stride(2), conv_len=conv.shape[2],
        ssm_slot=ssm.stride(0), sidx_row=sidx.stride(0), ssm_bf16=True,
    )  # fmt: skip
    hin, out = packing.residual_ssq(h), torch.empty_like(h)
    hout = torch.zeros_like(hin)
    xout = torch.zeros(S, HIDDEN, dtype=torch.bfloat16, device=DEV)
    injout = torch.zeros(S, HC, dtype=torch.float32, device=DEV)
    rows = [
        packing.gdn_ptr_row(lay["t"], conv, ssm, sidx),
        packing.mix_ptr_row(hca_t),
        packing.global_ptr_row(nacc, hin, hout),
    ]
    table = torch.tensor(rows, dtype=torch.int64, device=DEV)
    tag = int(runner.epoch[0].item()) * LY.LAUNCH_SLOTS + 1
    runner.launch(key, h, out, table, 0, xout=xout, injout=injout)
    runner.end_step()
    torch.accelerator.synchronize()
    assert not runner.failed()
    logit = mailbox(runner, key, 0, "logit", S * LY.ROUTER_ROWS, tag)
    logit = logit.view(torch.float32).view(S, -1)[:, : N_EXPERTS + 1]
    want, _ = ref_layer(lay, h, R, L, conv_ref, ssm_ref, sidx, nacc, logit)
    assert _rel(out, want) < 2e-2
    torch.testing.assert_close(hout, packing.residual_ssq(out), rtol=1e-3, atol=1e-3)
    # the mix of the launch's own output streams
    x, inj = ref_mix(out, hca)
    assert _rel(xout, x) < 1e-2, _rel(xout, x)
    assert (injout - inj).abs().max() < 2e-2, (injout - inj).abs().max()


@pytest.fixture(scope="module")
def runner5():
    return MonoRunner(DEV, max_layers=5)


# The GDN caches `runtime` bound when serving the BF16 checkpoint on an MI300X
# (--max-model-len auto, MTP3): vLLM's [slots, len, dim] conv layout and f32 SSM
# states inside the hybrid KV cache's blocks, whose pitches (elements) these were.
# They depend on the deployment; with them the build keys are the served ones.
SERVING_CONV_SLOT, SERVING_SSM_SLOT = 12638208, 6319104


def serving_caches(R, L, seed):
    """`caches` in that geometry -> (conv [slots, dim, len], ssm, sidx, nacc, the
    two blocks the states are views of)."""
    g = gen(seed)
    n = 4 * R + 2
    conv_len = GDN_CONV_K - 1 + NUM_SPEC
    cbig = torch.zeros(n * SERVING_CONV_SLOT, dtype=torch.bfloat16, device=DEV)
    conv = cbig.as_strided(
        (n, GDN_CONV_DIM, conv_len), (SERVING_CONV_SLOT, 1, GDN_CONV_DIM)
    )
    conv.copy_(rnd(g, n, conv_len, GDN_CONV_DIM, scale=0.5).bfloat16().transpose(1, 2))
    sbig = torch.zeros(n * SERVING_SSM_SLOT, dtype=torch.float32, device=DEV)
    ssm = sbig.as_strided(
        (n, GDN_HV, GDN_DV, GDN_DK), (SERVING_SSM_SLOT, GDN_DV * GDN_DK, GDN_DK, 1)
    )
    ssm.copy_(rnd(g, n, GDN_HV, GDN_DV, GDN_DK, scale=0.1))
    sidx = 1 + 4 * torch.arange(R, device=DEV)[:, None] + torch.arange(4, device=DEV)
    nacc = torch.randint(1, L + 1, (R,), generator=g, device=DEV).int()
    return conv, ssm, sidx.int().contiguous(), nacc, (cbig, sbig)


@pytest.mark.parametrize("head", [None, "moe", "qsa"])
@pytest.mark.parametrize(
    "R,L,geom",
    [(1, 4, "test"), (2, 4, "test"), (3, 4, "test"), (1, 1, "test")]
    + [(1, 4, "serving"), (2, 4, "serving"), (3, 4, "serving")],
)
def test_split_plan_launch(runner5, head, R, L, geom):
    """The split plan's launches as `runtime` builds them for the model, each as one
    launch: `gdn,gdn,mix` (layers 1, 2 and the next QSA layer's attention mix) and
    `moe|qsa,gdn,gdn,gdn,mix` (a QSA layer's half, its GDN run, the next mix); on
    the tests' caches and on the served geometry (`serving_caches`). The references
    and bounds are those of the launches' parts above."""
    if not GFX942:
        pytest.skip("gfx942 case: not validated on gfx950")
    fmt = "bf16"
    n_gdn = 2 if head is None else 3
    S = R * L
    lays = [gdn_layer(fmt, seed=101 + k) for k in range(n_gdn)]
    hca = _hc(gen(110))
    hca_t = packing.pack_hc(**hca)  # the table holds its pointers
    g = gen(120 + S)
    h = rnd(g, S, HC_DIM).bfloat16()
    att = gate = inj = None
    rows = []
    if head is not None:
        q = gdn_layer(fmt, seed=100)
        wq = q["w"] | {"hcm": q["t"]["hcm"]}
        if head == "qsa":
            wq["o_proj"] = q["w"]["out_proj"]
            att = rnd(g, S, GDN_VAL_DIM).bfloat16()
            gate = rnd(g, S, GDN_VAL_DIM).bfloat16()
            blk = (
                (att * torch.sigmoid(gate)).float() @ wq["o_proj"].float().T
            ).bfloat16()
        else:
            att = blk = rnd(g, S, HIDDEN).bfloat16()
        inj = rnd(g, S, HC).float().contiguous()
        tq = packing.pack_moe_layer(wq, q["moe"], q["t"]["shared"])
        rows.append(packing.moe_ptr_row(tq))  # the table holds tq's pointers
    blocks = None
    if geom == "serving":
        conv, ssm, sidx0, nacc, blocks = serving_caches(n_gdn * R, L, seed=130 + S)
        blocks_ref = [b.clone() for b in blocks]
    else:
        conv, ssm, sidx0, nacc = caches(n_gdn * R, L, torch.bfloat16, seed=130 + S)
    sidxs = [sidx0[k * R : (k + 1) * R].contiguous() for k in range(n_gdn)]
    conv_ref, ssm_ref = conv.clone(), ssm.clone()
    key = MonoBuild(
        plan=",".join(([head] if head else []) + ["gdn"] * n_gdn + ["mix"]),
        nreq=R, ntok=L, moe=fmt, conv_slot=conv.stride(0), conv_ch=conv.stride(1),
        conv_win=conv.stride(2), conv_len=conv.shape[2], ssm_slot=ssm.stride(0),
        sidx_row=sidx0.stride(0), ssm_bf16=ssm.dtype == torch.bfloat16,
    )  # fmt: skip
    nacc = nacc[:R].contiguous()
    hin, out = packing.residual_ssq(h), torch.empty_like(h)
    hout = torch.zeros_like(hin)
    xout = torch.zeros(S, HIDDEN, dtype=torch.bfloat16, device=DEV)
    injout = torch.zeros(S, HC, dtype=torch.float32, device=DEV)
    rows += [
        packing.gdn_ptr_row(lays[k]["t"], conv, ssm, sidxs[k]) for k in range(n_gdn)
    ]
    rows += [packing.mix_ptr_row(hca_t), packing.global_ptr_row(nacc, hin, hout)]
    table = torch.tensor(rows, dtype=torch.int64, device=DEV)
    tag = int(runner5.epoch[0].item()) * LY.LAUNCH_SLOTS + 1
    runner5.launch(key, h, out, table, 0, att, gate, inj, xout=xout, injout=injout)
    runner5.end_step()
    torch.accelerator.synchronize()
    assert not runner5.failed()

    def logits(k):
        v = mailbox(runner5, key, k, "logit", S * LY.ROUTER_ROWS, tag)
        return v.view(torch.float32).view(S, -1)[:, : N_EXPERTS + 1]

    want, first = h, 0
    if head is not None:
        h1 = ref_combine(h, blk, inj)
        x2, inj2 = ref_mix(h1, q["w"]["hcm"])
        assert _rel(logits(0), ref_logits(q["w"], x2)) < 1e-2
        want = ref_combine(h1, ref_moe(q["w"], q["moe"], x2, logits(0)), inj2)
        first = 1
    for k in range(n_gdn):
        want, _ = ref_layer(
            lays[k], want, R, L, conv_ref, ssm_ref, sidxs[k], nacc, logits(first + k)
        )
    rel = _rel(out, want)
    cos = F.cosine_similarity(out.float() - h.float(), want.float() - h.float(), dim=1)
    assert rel < 3e-2 and cos.min() > 0.99, (rel, cos.min())
    torch.testing.assert_close(hout, packing.residual_ssq(out), rtol=1e-3, atol=1e-3)
    assert _rel(ssm, ssm_ref) < 2e-2 and _rel(conv, conv_ref) < 1e-2
    if blocks is not None:
        # nothing written outside the states: the blocks are the blocks before the
        # launch with the states after it
        cbig, sbig = blocks_ref
        cbig.as_strided(conv.shape, conv.stride()).copy_(conv)
        sbig.as_strided(ssm.shape, ssm.stride()).copy_(ssm)
        assert torch.equal(blocks[0], cbig) and torch.equal(blocks[1], sbig)
    # the mix of the launch's own output streams
    x, inj_want = ref_mix(out, hca)
    assert _rel(xout, x) < 1e-2, _rel(xout, x)
    assert (injout - inj_want).abs().max() < 2e-2, (injout - inj_want).abs().max()
