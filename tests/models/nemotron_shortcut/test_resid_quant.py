# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Residual / norm / quant folds (vllm/models/nemotron_shortcut/nvidia/resid_quant.py).

Every fold must reproduce the separate passes it replaces byte for byte. The
references are the unfused kernels: resid_fast.resid_fused (Amit Zuker's
boundary kernel), vLLM's scaled_fp4_quant (cvt_fp16_to_fp4), torch's bf16 add,
and three Inductor kernels copied verbatim from a compile cache of the model's
blocks (the gated RMSNorm with its autotuned XBLOCK 8 / 2 warps, the clamped
relu2, the static FP8 quant).

CPU checks always; GPU checks (bitwise, CUDA graph == eager) on a GPU.
"""

import pytest
import torch

from vllm.models.nemotron_shortcut.nvidia import resid_fast as rf
from vllm.models.nemotron_shortcut.nvidia import resid_quant as rq
from vllm.triton_utils import tl, triton

H = 4096
I_TP = 2048

# ----------------------------------------------------------------------------- CPU


def test_fake_shapes():
    x = torch.empty(5, 3 * H, device="meta")
    o = rq._q_outputs(x, 5, H, True, 2, rq.A_BF16_FP8, rq.B_NVFP4)
    assert o[0].shape == (5, 3 * H)
    assert o[1].shape == (5, H) and o[1].dtype == torch.bfloat16
    assert o[2].shape == (5, H) and o[2].dtype == torch.float8_e4m3fn
    assert o[3].numel() == 0 and o[4].numel() == 0
    assert o[8].shape == (5, H // 2) and o[9].shape == (128, H // 16)
    o = rq._q_outputs(x, 130, H, False, 1, rq.A_NVFP4, rf.B_BF16)
    assert o[0].numel() == 0 and o[3].shape == (130, H // 2)
    assert o[4].shape == (256, H // 16)
    assert len({id(t) for t in o}) == len(o)  # never the same tensor twice


@pytest.mark.parametrize("hidden", [64, rf.MIN_HIDDEN_SIZE - 64])
def test_launchers_refuse_rows_below_the_kernels_tile(hidden):
    # The kernels' row tiling needs hidden >= 1024: both launchers refuse a
    # narrower row with a clear error before allocating or launching anything.
    x = torch.zeros(4, 3 * hidden)
    with pytest.raises(ValueError, match="need hidden_size >= 1024"):
        rf.resid_fused(
            x, None, None, None, None, None, None, True, None, None, 1e-5,
            None, None, 1e-5, None, None, None, 1, rf.B_BF16, rf.R0_DEFAULT,
        )  # fmt: skip
    with pytest.raises(ValueError, match="need hidden_size >= 1024"):
        rq.resid_fused_q(
            x, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, True, 1, rq.A_BF16, rf.B_BF16, 1e-5,
            1e-5, 0.1, rf.R0_DEFAULT, rf.PAT_ROLLED,
        )  # fmt: skip


# ----------------------------------------------------------------------------- references
# Verbatim from an Inductor compile cache of the model's blocks:
# the gated RMSNorm kernel (best_config XBLOCK 8, num_warps 2, num_stages 1).
from torch._inductor.runtime.triton_helpers import libdevice  # noqa: E402


@triton.jit
def triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_scaled_fp4_quant_silu_view_0(
    in_ptr0, in_ptr1, in_ptr2, out_ptr1, ks0, xnumel, r0_numel, XBLOCK: tl.constexpr
):
    r0_numel = 64  # noqa: F841
    R0_BLOCK: tl.constexpr = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(
        in_ptr0 + (r0_1 + 64 * x0), xmask, eviction_policy="evict_last", other=0.0
    ).to(tl.float32)  # noqa: E501
    tmp2 = tl.load(
        in_ptr1 + (r0_1 + 64 * x0), xmask, eviction_policy="evict_last", other=0.0
    ).to(tl.float32)  # noqa: E501
    tmp15 = tl.load(
        in_ptr0 + ((r0_1 + 64 * x0) % (640 * ks0)),
        xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)  # noqa: E501
    tmp17 = tl.load(
        in_ptr1 + ((r0_1 + 64 * x0) % (640 * ks0)),
        xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)  # noqa: E501
    tmp30 = tl.load(
        in_ptr2 + ((r0_1 + 64 * x0) % 640),
        xmask,
        eviction_policy="evict_last",
        other=0.0,
    ).to(tl.float32)  # noqa: E501
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = -tmp3
    tmp5 = libdevice.exp(tmp4)
    tmp6 = tl.full([1, 1], 1.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = tmp3 / tmp7
    tmp9 = tmp1 * tmp8
    tmp10 = tmp9 * tmp9
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(xmask, tmp11, 0)
    tmp14 = tl.sum(tmp13, 1)[:, None].to(tl.float32)
    tmp16 = tmp15.to(tl.float32)
    tmp18 = tmp17.to(tl.float32)
    tmp19 = -tmp18
    tmp20 = libdevice.exp(tmp19)
    tmp21 = tmp20 + tmp6
    tmp22 = tmp18 / tmp21
    tmp23 = tmp16 * tmp22
    tmp24 = tl.full([1, 1], 64.0, tl.float32)
    tmp25 = tmp14 / tmp24
    tmp26 = tl.full([1, 1], 1e-05, tl.float32)
    tmp27 = tmp25 + tmp26
    tmp28 = libdevice.rsqrt(tmp27)
    tmp29 = tmp23 * tmp28
    tmp31 = tmp30.to(tl.float32)
    tmp32 = tmp29 * tmp31
    tmp33 = tmp32.to(tl.float32)
    tl.store(out_ptr1 + ((r0_1 + 64 * x0) % (640 * ks0)), tmp33, xmask)


# The clamped relu2 (pointwise, in place).
@triton.jit
def triton_poi_fused__to_copy_div_mul_pow_relu_scaled_fp4_quant_tanh_1(
    in_out_ptr0, xnumel, XBLOCK: tl.constexpr
):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.full([1], 0.0625, tl.float32)
    tmp3 = tmp1 * tmp2
    tmp4 = libdevice.tanh(tmp3)
    tmp5 = tl.full([1], 16.0, tl.float32)
    tmp6 = tmp4 * tmp5
    tmp7 = tmp6.to(tl.float32)
    tmp8 = tl.full([1], 0, tl.int32)
    tmp9 = tl.maximum(tmp8, tmp7, tl.PropagateNan.ALL)
    tmp10 = tmp9 * tmp9
    tl.store(in_out_ptr0 + (x0), tmp10, xmask)


# The static FP8 quant (QuantFP8.forward_native, PER_TENSOR, as compiled).
@triton.jit
def triton_poi_fused__to_copy_clamp_mul_reciprocal_0(
    in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr
):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x2), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp1 = tmp0.to(tl.float32)
    tmp4 = tl.full([1], 1.0, tl.float32)
    tmp5 = tmp4 / tmp3
    tmp6 = tmp1 * tmp5
    tmp7 = tl.full([1], -448.0, tl.float32)
    tmp8 = tl.maximum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp9 = tl.full([1], 448.0, tl.float32)
    tmp10 = tl.minimum(tmp8, tmp9, tl.PropagateNan.ALL)
    tmp11 = tmp10.to(tl.float8e4nv)
    tl.store(out_ptr0 + (x2), tmp11, xmask)


def ref_q4(x_bf16, gs):
    from vllm._custom_ops import scaled_fp4_quant

    q, sf = scaled_fp4_quant(x_bf16, gs, is_sf_swizzled_layout=True)
    return q, sf.view(torch.uint8)


def ref_q8(x_bf16, s):
    out = torch.empty_like(x_bf16, dtype=torch.float8_e4m3fn)
    n = x_bf16.numel()
    triton_poi_fused__to_copy_clamp_mul_reciprocal_0[(triton.cdiv(n, 1024),)](
        x_bf16, s, out, n, XBLOCK=1024, num_warps=4
    )
    return out


def ref_relu2(x_bf16, inplace=False):
    y = x_bf16 if inplace else x_bf16.clone()
    n = y.numel()
    triton_poi_fused__to_copy_div_mul_pow_relu_scaled_fp4_quant_tanh_1[
        (triton.cdiv(n, 1024),)
    ](y, n, XBLOCK=1024, num_warps=4)
    return y


def ref_gnorm(x, z, w):
    T = x.shape[0]
    out = torch.empty_like(x)
    xnumel = T * 10
    triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_scaled_fp4_quant_silu_view_0[
        (triton.cdiv(xnumel, 8),)
    ](x, z, w, out, T, xnumel, 64, XBLOCK=8, num_warps=2, num_stages=1)
    return out


# ----------------------------------------------------------------------------- boundary cases
# kind: (u2 split, store, nread, a_mode, b_mode, r0, count per forward)
KINDS = {
    "mixer": (False, False, 1, rq.A_NVFP4, rf.B_BF16, 1024, 36, False),
    "moe_end>gdp": (True, True, 1, rq.A_NVFP4, rf.B_BF16, 1024, 12, True),
    "moe_end>scgdp": (True, True, 2, rq.A_BF16_FP8, rq.B_NVFP4, 1024, 24, True),
    # fc1_q8 is not used at the SDSA-prequant boundaries (slower there):
    # kernel-checked, not counted in the projection.
    "simple>scsdsa": (False, True, 2, rq.A_BF16_FP8, rf.B_FP8X3, 512, 0, False),
    "simple>gdp": (False, True, 1, rq.A_NVFP4, rf.B_BF16, 1024, 7, False),
}


def _inputs(T, seed, dev="cuda"):
    g = torch.Generator(device=dev).manual_seed(seed)

    def rn(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, generator=g, device=dev) * scale).to(dtype)

    inp = dict(
        x=rn(T, 3 * H, scale=4.0),
        u1=rn(T, H, dtype=torch.bfloat16, scale=2.0),
        u2=rn(T, H, dtype=torch.bfloat16, scale=2.0),
        u2b=rn(T, H, dtype=torch.bfloat16, scale=2.0),
        ret1=rn(3), gain1=rn(3), ret2=rn(3), gain2=rn(3),
        la=rn(3), lb=rn(3),
        na=(1.0 + 0.1 * rn(H)).to(torch.bfloat16),
        nb=(1.0 + 0.1 * rn(H)).to(torch.bfloat16),
        sb=[torch.tensor(v, device=dev) for v in (0.02, 0.03, 0.05)],
        # consumer scales: NVFP4 global scales around 448 * 6 / amax, FP8 static
        gsa=torch.tensor(448.0 * 6 / 9.0, device=dev),
        gsb=torch.tensor(448.0 * 6 / 7.0, device=dev),
        s8=torch.tensor(9.0 / 448.0, device=dev),
    )  # fmt: skip
    if T >= 4:  # edge rows: zero update (tiny reads), huge update (SF saturation)
        inp["u1"][1] = 0
        inp["x"][1] *= 1e-3
        inp["u1"][2] *= 300
    return inp


def run_ref(kind, inp):
    split, store, nread, a_mode, b_mode, r0, _, _ = KINDS[kind]
    u2 = None
    conn2 = (None, None)
    if split:
        u2 = inp["u2"] + inp["u2b"]  # torch's bf16 add (shared + routed)
        conn2 = (inp["ret2"], inp["gain2"])
    rb_mode = rf.B_FP8X3 if b_mode == rf.B_FP8X3 else rf.B_BF16
    sb = inp["sb"] if b_mode == rf.B_FP8X3 else (None, None, None)
    out, a, b, b1, b2 = rf.resid_fused(  # type: ignore[call-arg]
        inp["x"], inp["u1"], inp["ret1"], inp["gain1"], u2, *conn2, store,
        inp["la"], inp["na"], 1e-5, inp["lb"] if nread > 1 else None,
        inp["nb"] if nread > 1 else None, 1e-5, *sb, nread, rb_mode, r0,
    )  # fmt: skip
    res = {"streams": out if store else None}
    if a_mode == rq.A_NVFP4:
        res["qa"], res["sfa"] = ref_q4(a, inp["gsa"])
    else:
        res["a"] = a
        if a_mode == rq.A_BF16_FP8:
            res["a8"] = ref_q8(a, inp["s8"])
    if nread > 1:
        if b_mode == rq.B_NVFP4:
            res["qb"], res["sfb"] = ref_q4(b, inp["gsb"])
        else:
            res["b"], res["b1"], res["b2"] = b, b1, b2
    return res


def run_fused(kind, inp):
    split, store, nread, a_mode, b_mode, r0, _, _ = KINDS[kind]
    o = rq.resid_fused_q(  # type: ignore[call-arg]
        inp["x"], inp["u1"], inp["ret1"], inp["gain1"],
        inp["u2"] if split else None, inp["u2b"] if split else None,
        inp["ret2"] if split else None, inp["gain2"] if split else None,
        inp["la"], inp["na"], inp["lb"] if nread > 1 else None,
        inp["nb"] if nread > 1 else None,
        *(inp["sb"] if b_mode == rf.B_FP8X3 else (None, None, None)),
        inp["gsa"] if a_mode == rq.A_NVFP4 else inp["s8"] if a_mode == rq.A_BF16_FP8 else None,
        inp["gsb"] if b_mode == rq.B_NVFP4 else None,
        store, nread, a_mode, b_mode, 1e-5, 1e-5, 0.1, r0,
        rf.default_bpat(nread, b_mode),
    )  # fmt: skip
    res = {"streams": o[0] if store else None}
    if a_mode == rq.A_NVFP4:
        res["qa"], res["sfa"] = o[3], o[4]
    else:
        res["a"] = o[1]
        if a_mode == rq.A_BF16_FP8:
            res["a8"] = o[2]
    if nread > 1:
        if b_mode == rq.B_NVFP4:
            res["qb"], res["sfb"] = o[8], o[9]
        else:
            res["b"], res["b1"], res["b2"] = o[5], o[6], o[7]
    return res


def _bytes_equal(a, b):
    if a is None or b is None:
        return a is None and b is None, 0
    if a.shape != b.shape:
        return False, -1
    av = a.contiguous().view(torch.uint8)
    bv = b.contiguous().view(torch.uint8)
    n = int((av != bv).sum())
    return n == 0, n


def compare(ref, got):
    bad = {}
    for k in ref:
        ok, n = _bytes_equal(ref[k], got.get(k))
        if not ok:
            bad[k] = n
    for k in got:
        if k not in ref:
            bad[k] = "extra"
    return bad


TS = (1, 6, 128, 129, 768, 1024, 1026, 2816, 3840, 4096, 8192)


def check_resid(ts=TS):
    out = {}
    for kind in KINDS:
        for T in ts:
            inp = _inputs(T, seed=T * 7 + len(kind))
            bad = compare(run_ref(kind, inp), run_fused(kind, inp))
            out[f"{kind}@{T}"] = bad or "ok"
    return out


def check_relu2(ts=TS, hs=(I_TP, H)):
    out = {}
    for h in hs:
        for T in ts:
            g = torch.Generator(device="cuda").manual_seed(T + h)
            x = (torch.randn(T, h, generator=g, device="cuda") * 6).to(torch.bfloat16)
            if T >= 3:
                x[0] = 0
                x[1] *= 1e-6
                x[2] *= 40
            gs = torch.tensor(448.0 * 6 / 200.0, device="cuda")
            qr, sfr = ref_q4(ref_relu2(x), gs)
            q, sf = rq.relu2_quant(x, gs)
            bad = {}
            for name, a, b in (("q", qr, q), ("sf", sfr, sf)):
                ok, n = _bytes_equal(a, b)
                if not ok:
                    bad[name] = n
            out[f"relu2 H{h}@{T}"] = bad or "ok"
    return out


def check_gnorm(ts=TS):
    out = {}
    for T in ts:
        g = torch.Generator(device="cuda").manual_seed(T + 11)
        x = (torch.randn(T, 640, generator=g, device="cuda") * 3).to(torch.bfloat16)
        z = (torch.randn(T, 640, generator=g, device="cuda") * 2).to(torch.bfloat16)
        w = (1 + 0.2 * torch.randn(640, generator=g, device="cuda")).to(torch.bfloat16)
        if T >= 2:
            x[0] = 0
            z[1, :64] = -30
        gs = torch.tensor(448.0 * 6 / 12.0, device="cuda")
        qr, sfr = ref_q4(ref_gnorm(x, z, w), gs)
        q, sf = rq.gated_norm_quant(x, z, w, gs, 1e-5)
        bad = {}
        for name, a, b in (("q", qr, q), ("sf", sfr, sf)):
            ok, n = _bytes_equal(a, b)
            if not ok:
                bad[name] = n
        out[f"gnorm@{T}"] = bad or "ok"
    return out


def check_graph(ts=(6, 128, 1024, 3840)):
    """Each fused op replayed in a CUDA graph == its eager result."""
    out = {}
    for T in ts:
        for kind in KINDS:
            inp = _inputs(T, seed=T + 3)
            eager = run_fused(kind, inp)
            torch.accelerator.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = run_fused(kind, inp)
            for _ in range(3):
                graph.replay()
            torch.accelerator.synchronize()
            out[f"graph {kind}@{T}"] = compare(eager, got) or "ok"
        x = (torch.randn(T, I_TP, device="cuda") * 6).to(torch.bfloat16)
        gs = torch.tensor(13.4, device="cuda")
        e = rq.relu2_quant(x, gs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gq = rq.relu2_quant(x, gs)
        graph.replay()
        torch.accelerator.synchronize()
        out[f"graph relu2@{T}"] = (
            "ok" if all(_bytes_equal(a, b)[0] for a, b in zip(e, gq)) else "DIFF"
        )
        x = torch.randn(T, 640, device="cuda").to(torch.bfloat16)
        z = torch.randn(T, 640, device="cuda").to(torch.bfloat16)
        w = torch.ones(640, device="cuda", dtype=torch.bfloat16)
        e = rq.gated_norm_quant(x, z, w, gs, 1e-5)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gq = rq.gated_norm_quant(x, z, w, gs, 1e-5)
        graph.replay()
        torch.accelerator.synchronize()
        out[f"graph gnorm@{T}"] = (
            "ok" if all(_bytes_equal(a, b)[0] for a, b in zip(e, gq)) else "DIFF"
        )
    return out


# ----------------------------------------------------------------------------- timing
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _all_ok(d):
    return all(v == "ok" for v in d.values())


@cuda
def test_resid_bitwise():
    d = check_resid((1, 6, 128, 129, 1024))
    assert _all_ok(d), {k: v for k, v in d.items() if v != "ok"}


@cuda
def test_glue_bitwise():
    # Include partial tiles, scale padding and both sides of each cutoff.
    d = check_relu2((1, 6, 129, 1024))
    d.update(check_relu2((12, 127, 128, 129), hs=(896, 1792, 7168)))
    d.update(check_relu2((512, 513), hs=(2048,)))
    d.update(check_gnorm((1, 6, 129, 144, 1024, 3276, 3277)))
    assert _all_ok(d), {k: v for k, v in d.items() if v != "ok"}


@cuda
def test_graph_equals_eager():
    d = check_graph((6, 1024))
    assert _all_ok(d), {k: v for k, v in d.items() if v != "ok"}


@cuda
@pytest.mark.parametrize(
    "batch,heads,width", [(1, 10, 6), (3, 10, 5), (36, 10, 4), (24, 20, 3), (96, 40, 3)]
)
@torch.inference_mode()
def test_gdp_gated_norm_replay(batch, heads, width):
    """The last recurrence token must be visible before norm and packing."""
    from vllm.models.nemotron_shortcut.nvidia import gdp_recur

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 or SM103 gated norm")
    gen = torch.Generator(device="cuda").manual_seed(17)

    def values(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, generator=gen, device="cuda")

    rows = batch * width
    slots = torch.arange(batch + rows, device="cuda", dtype=torch.int32)
    read = slots[:batch].clone()
    if batch > 1:
        read[-1] = -1  # Keep at least one live request in every replay.
    out = values(batch, width, heads, 64)
    args = dict(
        q=values(batch, width, heads, 128),
        k=values(batch, width, 3, heads, 128),
        v=values(batch, width, 3, heads, 64),
        a=values(batch, width, heads),
        b=values(batch, width, 3, heads),
        A_log=values(heads, dtype=torch.float32),
        dt_bias=values(heads, dtype=torch.float32),
        initial_state=values(batch + rows, heads, 64, 128, dtype=torch.float32),
        initial_state_indices=read,
        ssm_state_indices=slots[batch:].view(batch, width),
        output=out,
    )
    gate = values(rows, heads * 64)
    w = values(heads * 64)
    gs = torch.tensor(224.0, device="cuda")

    def pack():
        return rq.gated_norm_quant(out.view(rows, -1), gate, w, gs, 1e-5)

    gdp_recur.gdp_recur_mtp_cuda(**args)
    pack()  # Compile before capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.zero_()
        gdp_recur.gdp_recur_mtp_cuda(**args)
        replay = pack()
    for _ in range(4):
        args["q"].normal_(generator=gen)
        gate.normal_(generator=gen)
        graph.replay()
        # Compare against the same output after the producer has finished.
        torch.accelerator.synchronize()
        for actual, expected in zip(replay, pack()):
            assert torch.equal(actual, expected)
