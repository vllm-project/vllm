# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The split GDN launch on one gfx950 GPU: its MXFP4 input rows bit for bit
against AITER's quantizers (`per_1x32_f4_quant_hip` for the ASM GEMM layout,
`dynamic_mxfp4_quant` for the Triton one; the h32 rows after the Hadamard
rotation), its residual add exact, and its norm, states and core against the
stock-rounding float64 reference (`reference`). Single GPU: the launch's TP
exchange is not reached before the core."""

import pytest
import torch

from vllm.platforms import current_platform

# 1 and layout.SPLIT_MAX, the split launch's narrowest and widest
WIDTHS = [1, 16]
# Relative Frobenius error to the stock-rounding reference.
STAGE_TOL = 1e-2


def _on_cdna4() -> bool:
    if not current_platform.is_rocm() or torch.accelerator.device_count() < 1:
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 4


pytestmark = pytest.mark.skipif(not _on_cdna4(), reason="the kernels run on gfx950")


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


@pytest.mark.parametrize("variant", ["mxfp4", "mxfp4t", "h32"])
@pytest.mark.parametrize("rows", WIDTHS)
def test_gdn_quant(rows, variant):
    from aiter import per_1x32_f4_quant_hip
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    from vllm.models.qwen3_5.amd.specialized_decode import layout as L
    from vllm.models.qwen3_5.amd.specialized_decode.abi import FAILED, health_words
    from vllm.models.qwen3_5.amd.specialized_decode.wide import layer as K
    from vllm.models.qwen3_5.amd.specialized_decode.wide.grid import (
        FOLD_BASE,
        SLOT_WORDS,
        launch_slots,
        sync_words,
    )

    from . import reference as R

    S = rows
    fmt = {"bf16": "bf16", "mxfp4": "mxfp4", "mxfp4t": "mxfp4", "h32": "mxfp4_h32"}[
        variant
    ]
    shuffled = variant != "mxfp4t"
    q4 = K.q4_of(fmt, shuffled) or "none"
    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(7)

    def rn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, device=dev) * scale).to(dtype)

    def dense_or_fp4(rows, k):
        if fmt == "bf16":
            w = rn(rows, k, scale=0.02)
            return w, 0, w
        codes, sc = R.mxfp4(rows, k, g, lo=119, hi=123, device=dev)
        ref = R.dequant_mx(codes, sc)
        if shuffled:
            return R.shuffle_data(codes), R.shuffle_scale(sc), ref
        return codes.contiguous(), sc.T.contiguous(), ref

    qkvz, qkvz_s, qkvz_r = dense_or_fp4(L.QKVZ, L.HIDDEN)
    w = dict(
        ba=rn(L.BA, L.HIDDEN, scale=0.02),
        conv=rn(L.CONV_DIM, 1, 4, scale=0.5),
        a_log=torch.randn(L.NV, generator=g, device=dev) * 0.5,
        dt_bias=rn(L.NV, scale=0.5),
        norm=rn(L.GDN_DV, scale=0.2) + 1,
    )
    wr = dict(w, qkvz=qkvz_r, out=torch.zeros(1, L.VALUE_DIM, device=dev))
    n_in = rn(L.HIDDEN, scale=0.1)
    emb = rn(S, L.HIDDEN, scale=3.0)
    res_in = rn(S, L.HIDDEN, scale=3.0)
    slots = S + 2
    st_idx = (
        torch.randperm(S, generator=g, device=dev).to(torch.int32) + 1
    ).contiguous()
    conv = rn(slots, 3, L.CONV_DIM, scale=0.5)
    ssm = rn(slots, L.NV, L.GDN_DV, L.GDN_DK, scale=0.1, dtype=torch.float32)
    conv_k, ssm_k = conv.clone(), ssm.clone()

    sync = torch.zeros(sync_words(), dtype=torch.int32, device=dev)
    health = torch.zeros(health_words(L.BLOCKS), dtype=torch.int32, device=dev)
    epoch = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=dev)
    rip = L.RI
    scratch = torch.zeros(K.scratch_bytes(S, rip), dtype=torch.uint8, device=dev)
    lay = K.scratch_layout(S, rip)
    base = sync.data_ptr()
    sched = launch_slots(2)
    core = torch.empty(S, L.VALUE_DIM, dtype=torch.bfloat16, device=dev)

    def sview(name, cols, dtype=torch.bfloat16):
        off, n = lay[name]
        el = torch.tensor([], dtype=dtype).element_size()
        return scratch[off : off + S * cols * el].view(dtype).view(S, cols)

    key = K.LayerBuild(
        kind="gdn",
        tokens=S,
        tp=8,
        first=False,
        qkvz=fmt,
        qkvz_shuffled=shuffled,
        out=fmt,
        out_shuffled=shuffled,
        first_q4=q4,
    )
    a = dict.fromkeys(K.ABI.names, 0)
    a |= dict(
        scratch=scratch,
        emb=emb,
        res_in=res_in,
        core_out=core,
        n_in=n_in,
        w_qkvz=qkvz,
        w_qkvz_s=qkvz_s,
        w_ba=w["ba"],
        w_conv=w["conv"],
        a_log=w["a_log"],
        dt_bias=w["dt_bias"],
        gdn_norm=w["norm"],
        conv_state=conv_k,
        conv_stride=conv_k.stride(0),
        ssm=ssm_k,
        ssm_stride=ssm_k.stride(0),
        st_idx=st_idx,
        rank=0,
        epoch=epoch,
        layer=0,
        folds=base + 4 * FOLD_BASE,
        health=health,
        alarm=0,
        trace=0,
        sync=base + 4 * SLOT_WORDS * sched[0][0],
        sync_next=base + 4 * SLOT_WORDS * sched[0][1],
    )
    K.run(key, a)
    torch.accelerator.synchronize()
    if int(health[FAILED]):
        raise RuntimeError(f"in-kernel wait gave up: {health[:16].tolist()}")

    eps = 1e-6
    log = []

    def note(name, v, tol):
        log.append((name, v, tol))

    z = R.bf(res_in.double() + emb.double())
    note("residual", rel(sview("res", L.HIDDEN), z), 0)
    kx = sview("x", L.HIDDEN)
    note("x", rel(kx, R.gemma_norm(z, n_in, eps)), STAGE_TOL)
    if q4 != "none":
        xq = R.rotate32(kx.double()).to(torch.bfloat16) if q4.startswith("h32") else kx
        if q4.endswith("_t"):
            qq, qs = dynamic_mxfp4_quant(xq.contiguous())
        else:
            qq, qs = per_1x32_f4_quant_hip(xq.contiguous(), shuffle=False)
        kq = sview("x4", L.HIDDEN // 2, torch.uint8)
        ks = sview("x4s", L.HIDDEN // 32, torch.int32)
        qs = qs.view(torch.uint8)[:S, : L.HIDDEN // 32].int()
        note(
            "x4 scale codes differing (frac)",
            float((ks & 0xFF != qs).float().mean()),
            0,
        )
        flips = float((kq != qq.view(torch.uint8)[:S]).float().mean())
        note("x4 fp4 bytes differing (frac)", flips, 0)
    x_ref = kx.double()
    _, _, rconv, rssm, rcore, _ = R.gdn(
        x_ref, wr, st_idx, conv, ssm, eps, (fmt, "bf16"), shuffled
    )
    note("conv state", rel(conv_k, rconv), STAGE_TOL)
    note("ssm state", rel(ssm_k, rssm), STAGE_TOL)
    want = R.rotate32(rcore) if fmt == "mxfp4_h32" else rcore
    note("core", rel(core, want), STAGE_TOL)
    bad = [f"{name}: {v:.2e} > {tol:.0e}" for name, v, tol in log if not v <= tol]
    assert not bad, "\n".join(bad)
