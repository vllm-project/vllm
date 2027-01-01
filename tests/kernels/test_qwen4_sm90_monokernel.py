# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and numerical parity tests for the SM90 Qwen4-35B-A3B persistent monokernel."""

import pytest
import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.nvidia.specialized_decode.mono import config as C
from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.layout import (
    ALIGN_BYTES,
    compute_scratch_layout,
)
from vllm.models.qwen4_exp.nvidia.specialized_decode.runtime import _build_split_plan
from vllm.platforms import current_platform


def _require_sm90_cutedsl() -> None:
    if not (current_platform.is_cuda() and current_platform.is_device_capability(90)):
        pytest.skip("SM90 Hopper GPU required")
    pytest.importorskip("cutlass.cute")


def test_runtime_lazy_import_without_cutlass():
    """Importing specialized_decode.runtime must not require cutlass/cuda."""
    import importlib
    import sys

    saved = {}
    for mod in list(sys.modules):
        if mod == "cutlass" or mod.startswith(
            (
                "cutlass.",
                "cuda",
                "vllm.models.qwen4_exp.nvidia.specialized_decode.runtime",
                "vllm.models.qwen4_exp.nvidia.specialized_decode.mono.runner",
                "vllm.models.qwen4_exp.nvidia.specialized_decode.mono.kernel",
                "vllm.models.qwen4_exp.nvidia.specialized_decode.mono.p2p",
            )
        ):
            saved[mod] = sys.modules.pop(mod)
    try:
        sys.modules["cutlass"] = None  # type: ignore[assignment]
        sys.modules["cutlass.cute"] = None  # type: ignore[assignment]
        sys.modules["cuda"] = None  # type: ignore[assignment]
        sys.modules["cuda.bindings"] = None  # type: ignore[assignment]
        rt = importlib.import_module(
            "vllm.models.qwen4_exp.nvidia.specialized_decode.runtime"
        )
        assert callable(rt.build_specialized_decode)
        assert callable(rt.build_specialized_mtp_decode)
    finally:
        for k in ("cutlass", "cutlass.cute", "cuda", "cuda.bindings"):
            sys.modules.pop(k, None)
        sys.modules.pop("vllm.models.qwen4_exp.nvidia.specialized_decode.runtime", None)
        sys.modules.update(saved)


def test_scratch_layout_alignment_and_bounds():
    for max_t in (1, 4, 8, 16):
        lay = compute_scratch_layout(max_t)
        offsets = [
            lay.h_off,
            lay.xn_off,
            lay.low_off,
            lay.inj_off,
            lay.blk_in_off,
            lay.blk_out_off,
            lay.qkvz_off,
            lay.ba_off,
            lay.gdn_out_off,
            lay.router_logits_off,
            lay.shared_gate_off,
            lay.topk_ids_off,
            lay.topk_weights_off,
            lay.unique_experts_off,
            lay.num_unique_off,
            lay.slot_row_mask_off,
            lay.slot_row_weight_off,
            lay.moe_mid_off,
            lay.moe_acc_off,
            lay.total_bytes,
        ]
        for off in offsets:
            assert off % ALIGN_BYTES == 0
        for a, b in zip(offsets, offsets[1:]):
            assert a < b
        # Keep scratch compact (< 4 MB) so activations stay L2-resident on H20/H100
        assert lay.total_bytes < 4 * 1024 * 1024


def test_split_plan_qwen4_35b_40_layers():
    layer_types = [
        "indexed_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(40)
    ]
    specs = _build_split_plan(layer_types, ple_layers={0})
    # Layer 0 has PLE (index 0 when ple_layer_ids=[1] -> 0-based 0):
    # [0,1,2|3], [3|4,5,6|7], ..., [35|36,37,38|39], [39+final] = 11 launches
    assert len(specs) == 11
    assert specs[0].lead_qsa is None
    assert specs[0].gdn_layers == (0, 1, 2)
    assert specs[0].trail_qsa == 3
    assert not specs[0].final_mix

    # With PLE on layer 1 (ple_layers={1}): 12 launches ([0], [1,2|3], ..., [39+final])
    specs_ple1 = _build_split_plan(layer_types, ple_layers={1})
    assert len(specs_ple1) == 12
    assert specs_ple1[0].gdn_layers == (0,)
    assert specs_ple1[0].trail_qsa is None
    assert specs_ple1[1].gdn_layers == (1, 2)
    assert specs_ple1[1].trail_qsa == 3
    assert specs_ple1[-1].lead_qsa == 39
    assert specs_ple1[-1].gdn_layers == ()
    assert specs_ple1[-1].final_mix


@pytest.mark.parametrize("num_tokens", [1, 4, 8, 16])
def test_sm90_hc_stage_parity(num_tokens: int):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int64

    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
        hc_up_gate_mix_small_m,
    )
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.hc import (
        run_hc_stage,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(0)

    h = torch.randn(num_tokens, C.HC_DIM, dtype=torch.bfloat16, device=dev)
    blk = torch.randn(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev)
    inj = torch.randn(num_tokens, C.HC, dtype=torch.bfloat16, device=dev)
    norm_w = torch.randn(C.HC_DIM, dtype=torch.bfloat16, device=dev) * 0.1
    w_down = torch.randn(272, C.HC_DIM, dtype=torch.bfloat16, device=dev) * 0.02
    w_up = torch.randn(C.HC_DIM, C.HC_LOWRANK, dtype=torch.bfloat16, device=dev) * 0.02

    ref_h, xn_ref = hc_combine_norm(h, blk, inj, norm_w, C.EPS, C.HC)
    low_ref, ref_inj = hc_down_silu(xn_ref, w_down, C.HC_LOWRANK, C.HC)
    ref_blk_in = hc_up_gate_mix_small_m(low_ref, xn_ref, w_up)

    lay = compute_scratch_layout(num_tokens)
    scratch = torch.empty(lay.total_bytes, dtype=torch.uint8, device=dev)
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS
    out_h = torch.empty_like(h)
    out_blk_in = torch.empty_like(ref_blk_in)
    out_inj = torch.empty_like(ref_inj)

    @cute.kernel
    def k(
        hi: Int64,
        ho: Int64,
        bo: Int64,
        pi: Int64,
        nw: Int64,
        wd: Int64,
        wu: Int64,
        xn: Int64,
        lw: Int64,
        io: Int64,
        bi: Int64,
        sy: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        phase = barrier_init(sy)
        run_hc_stage(
            hi,
            ho,
            bo,
            pi,
            nw,
            wd,
            wu,
            xn,
            lw,
            io,
            bi,
            sy,
            phase,
            sf,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            True,
            True,
            True,
        )

    @cute.jit
    def ll(
        hi: Int64,
        ho: Int64,
        bo: Int64,
        pi: Int64,
        nw: Int64,
        wd: Int64,
        wu: Int64,
        xn: Int64,
        lw: Int64,
        io: Int64,
        bi: Int64,
        sy: Int64,
        st: CUstream,
    ):
        k(hi, ho, bo, pi, nw, wd, wu, xn, lw, io, bi, sy).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(h.data_ptr()),
        Int64(out_h.data_ptr()),
        Int64(blk.data_ptr()),
        Int64(inj.data_ptr()),
        Int64(norm_w.data_ptr()),
        Int64(w_down.data_ptr()),
        Int64(w_up.data_ptr()),
        Int64(scratch.data_ptr() + lay.xn_off),
        Int64(scratch.data_ptr() + lay.low_off),
        Int64(out_inj.data_ptr()),
        Int64(out_blk_in.data_ptr()),
        Int64(sync.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    assert (out_h.float() - ref_h.float()).abs().max().item() <= 1e-2
    assert (out_inj.float() - ref_inj.float()).abs().max().item() <= 2e-2
    assert (out_blk_in.float() - ref_blk_in.float()).abs().max().item() <= 2e-2


@pytest.mark.parametrize(
    "num_tokens,tp_size",
    [(1, 1), (4, 1), (16, 1), (1, 2), (4, 2), (1, 4), (4, 4), (1, 8), (16, 8)],
)
def test_sm90_moe_stage_parity(num_tokens: int, tp_size: int):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.moe import (
        run_moe_stage,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(1 + tp_size)

    moe_inter = C.MOE_INTER // tp_size
    x = torch.randn(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.5
    w_gate = torch.randn(C.N_EXPERTS, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.05
    w_sh_gate = torch.randn(1, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.05
    w13 = (
        torch.randn(
            C.N_EXPERTS, 2 * moe_inter, C.HIDDEN, dtype=torch.bfloat16, device=dev
        )
        * 0.02
    )
    w2 = (
        torch.randn(C.N_EXPERTS, C.HIDDEN, moe_inter, dtype=torch.bfloat16, device=dev)
        * 0.02
    )
    w_sh13 = (
        torch.randn(2 * moe_inter, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    )
    w_sh2 = torch.randn(C.HIDDEN, moe_inter, dtype=torch.bfloat16, device=dev) * 0.02

    logits = F.linear(x, w_gate)
    probs = torch.softmax(logits.float(), dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=C.TOPK, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
    ref = torch.zeros_like(x, dtype=torch.float32)
    for t in range(num_tokens):
        xt = x[t : t + 1]
        for k in range(C.TOPK):
            eid = topk_ids[t, k].item()
            g, u = F.linear(xt, w13[eid]).chunk(2, dim=-1)
            mid = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
            ref[t] += topk_w[t, k] * F.linear(mid, w2[eid])[0].float()
        sg, su = F.linear(xt, w_sh13).chunk(2, dim=-1)
        sh_mid = (F.silu(sg.float()) * su.float()).to(torch.bfloat16)
        sh_gate = torch.sigmoid(F.linear(xt, w_sh_gate).float())
        ref[t] += sh_gate[0, 0] * F.linear(sh_mid, w_sh2)[0].float()
    ref = ref.to(torch.bfloat16)

    lay = compute_scratch_layout(num_tokens)
    sc = torch.empty(lay.total_bytes, dtype=torch.uint8, device=dev)
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS
    out = torch.empty_like(x)

    @cute.kernel
    def k(
        xa: Int64,
        wg: Int64,
        wsg: Int64,
        w13a: Int64,
        w2a: Int64,
        ws13: Int64,
        ws2: Int64,
        s: Int64,
        o: Int64,
        sy: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        si = al.allocate_tensor(Int32, cute.make_layout((512,)), byte_alignment=16)
        phase = barrier_init(sy)
        run_moe_stage(
            xa,
            wg,
            wsg,
            w13a,
            w2a,
            ws13,
            ws2,
            s + Int64(lay.router_logits_off),
            s + Int64(lay.shared_gate_off),
            s + Int64(lay.unique_experts_off),
            s + Int64(lay.num_unique_off),
            s + Int64(lay.slot_row_mask_off),
            s + Int64(lay.slot_row_weight_off),
            s + Int64(lay.moe_mid_off),
            s + Int64(lay.moe_acc_off),
            o,
            sy,
            phase,
            sf,
            si,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            True,
            tp_size,
        )

    @cute.jit
    def ll(
        xa: Int64,
        wg: Int64,
        wsg: Int64,
        w13a: Int64,
        w2a: Int64,
        ws13: Int64,
        ws2: Int64,
        s: Int64,
        o: Int64,
        sy: Int64,
        st: CUstream,
    ):
        k(xa, wg, wsg, w13a, w2a, ws13, ws2, s, o, sy).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_gate.data_ptr()),
        Int64(w_sh_gate.data_ptr()),
        Int64(w13.data_ptr()),
        Int64(w2.data_ptr()),
        Int64(w_sh13.data_ptr()),
        Int64(w_sh2.data_ptr()),
        Int64(sc.data_ptr()),
        Int64(out.data_ptr()),
        Int64(sync.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err <= 2e-2


@pytest.mark.parametrize(
    "nreq,ntok,tp_size",
    [
        (1, 1, 1),
        (4, 1, 1),
        (1, 4, 1),
        (4, 4, 1),
        (1, 1, 2),
        (4, 1, 2),
        (1, 1, 4),
        (4, 1, 8),
    ],
)
def test_sm90_gdn_stage_parity(nreq: int, ntok: int, tp_size: int):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.gdn import (
        run_gdn_stage,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(7 + nreq + ntok + tp_size)

    M = nreq * ntok
    is_spec = ntok > 1
    conv_len = (C.GDN_CONV_K - 1) + (ntok - 1)
    gdn_hk = C.GDN_HK // tp_size
    gdn_hv = C.GDN_HV // tp_size
    gdn_key_dim = C.GDN_KEY_DIM // tp_size
    gdn_val_dim = C.GDN_VAL_DIM // tp_size
    gdn_conv_dim = C.GDN_CONV_DIM // tp_size
    gdn_qkvz = C.GDN_QKVZ // tp_size

    x = torch.randn(M, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.3
    w_qkvz = torch.randn(gdn_qkvz, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    w_ba = torch.randn(2 * gdn_hv, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    conv_w = (
        torch.randn(gdn_conv_dim, C.GDN_CONV_K, dtype=torch.bfloat16, device=dev) * 0.2
    )
    a_log = torch.randn(gdn_hv, dtype=torch.float32, device=dev) * 0.5
    dt_bias = torch.randn(gdn_hv, dtype=torch.float32, device=dev) * 0.2
    norm_w = torch.randn(C.GDN_DV, dtype=torch.float32, device=dev) * 0.5 + 1.0
    w_out = torch.randn(C.HIDDEN, gdn_val_dim, dtype=torch.bfloat16, device=dev) * 0.02

    num_slots = M + 4
    conv_state = (
        torch.randn(num_slots, conv_len, gdn_conv_dim, dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    ssm_state = (
        torch.randn(
            num_slots, gdn_hv, C.GDN_DV, C.GDN_DK, dtype=torch.bfloat16, device=dev
        )
        * 0.1
    )
    sidx = torch.arange(1, 1 + M, dtype=torch.int32, device=dev).view(nreq, ntok)
    nacc = torch.randint(1, ntok + 1, (nreq,), dtype=torch.int32, device=dev)

    # Eager reference
    qkvz = F.linear(x, w_qkvz)
    ba = F.linear(x, w_ba)
    qkv = qkvz[:, :gdn_conv_dim].clone()
    z = qkvz[:, gdn_conv_dim:].view(M, gdn_hv, C.GDN_DV)
    b_all, a_all = ba.chunk(2, dim=-1)
    ref_cs = conv_state.clone()
    ref_ss = ssm_state.clone()
    gdn_out = torch.empty(M, gdn_hv, C.GDN_DV, dtype=torch.bfloat16, device=dev)
    for r in range(nreq):
        slot0 = sidx[r, 0].item()
        win_off = (nacc[r].item() - 1) if is_spec else 0
        h0, h1, h2 = (
            ref_cs[slot0, win_off].float(),
            ref_cs[slot0, win_off + 1].float(),
            ref_cs[slot0, win_off + 2].float(),
        )
        if is_spec:
            ref_cs[slot0, 0] = h1.to(torch.bfloat16)
            ref_cs[slot0, 1] = h2.to(torch.bfloat16)
        H = ref_ss[sidx[r, win_off].item()].float()
        for step in range(ntok):
            t = r * ntok + step
            xc = qkv[t].float()
            y = (
                conv_w[:, 0].float() * h0
                + conv_w[:, 1].float() * h1
                + conv_w[:, 2].float() * h2
                + conv_w[:, 3].float() * xc
            )
            y = F.silu(y).to(torch.bfloat16)
            if is_spec:
                ref_cs[slot0, 2 + step] = xc.to(torch.bfloat16)
            h0, h1, h2 = h1, h2, xc
            q = y[:gdn_key_dim].view(gdn_hk, C.GDN_DK).float()
            k = y[gdn_key_dim : 2 * gdn_key_dim].view(gdn_hk, C.GDN_DK).float()
            v = y[2 * gdn_key_dim :].view(gdn_hv, C.GDN_DV).float()
            q = (
                q
                * torch.rsqrt((q * q).sum(-1, keepdim=True) + C.EPS)
                * (C.GDN_DK**-0.5)
            ).repeat_interleave(2, 0)
            k = (
                k * torch.rsqrt((k * k).sum(-1, keepdim=True) + C.EPS)
            ).repeat_interleave(2, 0)
            sp = F.softplus(
                a_all[t].float() + dt_bias.float(), beta=1.0, threshold=20.0
            )
            decay = torch.exp(-torch.exp(a_log.float()) * sp).view(gdn_hv, 1, 1)
            beta = torch.sigmoid(b_all[t].float()).view(gdn_hv, 1)
            H = H * decay
            v_err = (v - (H * k[:, None, :]).sum(-1)) * beta
            H = H + v_err[:, :, None] * k[:, None, :]
            o = (H * q[:, None, :]).sum(-1).to(torch.bfloat16).float()
            ref_ss[sidx[r, step].item()] = H.to(torch.bfloat16)
            rrms = torch.rsqrt((o * o).mean(-1, keepdim=True) + C.EPS)
            gdn_out[t] = (o * rrms * norm_w.float() * torch.sigmoid(z[t].float())).to(
                torch.bfloat16
            )
        if not is_spec:
            ref_cs[slot0, 0] = h0.to(torch.bfloat16)
            ref_cs[slot0, 1] = h1.to(torch.bfloat16)
            ref_cs[slot0, 2] = h2.to(torch.bfloat16)
    ref_out = F.linear(gdn_out.view(M, gdn_val_dim), w_out)

    cs_mono = conv_state.clone()
    ss_mono = ssm_state.clone()
    out_mono = torch.empty_like(x)
    lay = compute_scratch_layout(M)
    sc = torch.empty(lay.total_bytes, dtype=torch.uint8, device=dev)
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS

    @cute.kernel
    def k(
        xa: Int64,
        wq: Int64,
        wba: Int64,
        cw: Int64,
        alog: Int64,
        dtb: Int64,
        nw: Int64,
        wo: Int64,
        cs_a: Int64,
        ss_a: Int64,
        si: Int64,
        na: Int64,
        s: Int64,
        o: Int64,
        sy: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        phase = barrier_init(sy)
        run_gdn_stage(
            xa,
            wq,
            wba,
            cw,
            alog,
            dtb,
            nw,
            wo,
            cs_a,
            ss_a,
            si,
            na,
            s + Int64(lay.qkvz_off),
            s + Int64(lay.ba_off),
            s + Int64(lay.gdn_out_off),
            o,
            sy,
            phase,
            sf,
            bidx,
            tidx,
            nreq,
            ntok,
            num_blocks,
            conv_len * gdn_conv_dim,
            1,
            gdn_conv_dim,
            gdn_hv * C.GDN_DV * C.GDN_DK,
            ntok,
            True,
            is_spec,
            True,
            tp_size,
        )

    @cute.jit
    def ll(
        xa: Int64,
        wq: Int64,
        wba: Int64,
        cw: Int64,
        alog: Int64,
        dtb: Int64,
        nw: Int64,
        wo: Int64,
        cs_a: Int64,
        ss_a: Int64,
        si: Int64,
        na: Int64,
        s: Int64,
        o: Int64,
        sy: Int64,
        st: CUstream,
    ):
        k(xa, wq, wba, cw, alog, dtb, nw, wo, cs_a, ss_a, si, na, s, o, sy).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_qkvz.data_ptr()),
        Int64(w_ba.data_ptr()),
        Int64(conv_w.data_ptr()),
        Int64(a_log.data_ptr()),
        Int64(dt_bias.data_ptr()),
        Int64(norm_w.data_ptr()),
        Int64(w_out.data_ptr()),
        Int64(cs_mono.data_ptr()),
        Int64(ss_mono.data_ptr()),
        Int64(sidx.data_ptr()),
        Int64(nacc.data_ptr()),
        Int64(sc.data_ptr()),
        Int64(out_mono.data_ptr()),
        Int64(sync.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    assert (out_mono.float() - ref_out.float()).abs().max().item() <= 2e-2
    assert (cs_mono.float() - ref_cs.float()).abs().max().item() <= 2e-2
    assert (ss_mono.float() - ref_ss.float()).abs().max().item() <= 2e-2


def _quantize_fp8_per_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w.float().abs().amax().clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32).reshape(1)
    q = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _quantize_fp8_block128(
    w: torch.Tensor, *, repeat_n_to: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = w.shape
    nb = (n + 127) // 128
    kb = (k + 127) // 128
    q = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    sc = torch.empty(nb, kb, dtype=torch.float32, device=w.device)
    wf = w.float()
    for bi in range(nb):
        r0, r1 = bi * 128, min((bi + 1) * 128, n)
        for bj in range(kb):
            c0, c1 = bj * 128, min((bj + 1) * 128, k)
            blk = wf[r0:r1, c0:c1]
            s = blk.abs().amax().clamp(min=1e-12) / 448.0
            sc[bi, bj] = s
            q[r0:r1, c0:c1] = (blk / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if repeat_n_to is not None and nb == 1 and repeat_n_to == 2:
        sc = sc.repeat(2, 1).contiguous()
    return q.contiguous(), sc.contiguous()


def _dequant_fp8(
    q: torch.Tensor, sc: torch.Tensor, fp8_mode: int, *, split_shards: int = 1
) -> torch.Tensor:
    qf = q.float()
    if fp8_mode == 1:
        return (qf * sc.float()).to(torch.bfloat16)
    n, k = q.shape
    out = torch.empty_like(qf)
    shard_n = n // split_shards
    nb_shard = (shard_n + 127) // 128
    for sh in range(split_shards):
        for bi in range(nb_shard):
            r0 = sh * shard_n + bi * 128
            r1 = min(r0 + 128, (sh + 1) * shard_n)
            for bj in range(sc.shape[1]):
                c0, c1 = bj * 128, min((bj + 1) * 128, k)
                out[r0:r1, c0:c1] = qf[r0:r1, c0:c1] * sc[sh * nb_shard + bi, bj]
    return out.to(torch.bfloat16)


@pytest.mark.parametrize(
    "fp8_mode,num_tokens,tp_size",
    [
        (1, 1, 1),
        (1, 4, 1),
        (1, 16, 1),
        (1, 1, 2),
        (1, 4, 4),
        (1, 1, 8),
        (2, 1, 1),
        (2, 4, 1),
        (2, 1, 2),
        (2, 4, 4),
        (2, 4, 8),
        (2, 16, 8),
    ],
)
def test_sm90_moe_stage_fp8_parity(fp8_mode: int, num_tokens: int, tp_size: int):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.moe import (
        run_moe_stage,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(101 + fp8_mode * 31 + num_tokens + tp_size)
    moe_inter = C.MOE_INTER // tp_size
    n_blks_shard = max(1, moe_inter // 128)
    k_blks_w2 = max(1, moe_inter // 128)

    x = torch.randn(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.5
    w_gate = torch.randn(C.N_EXPERTS, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.05
    w_sh_gate = torch.randn(1, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.05
    w13_bf = (
        torch.randn(
            C.N_EXPERTS, 2 * moe_inter, C.HIDDEN, dtype=torch.bfloat16, device=dev
        )
        * 0.03
    )
    w2_bf = (
        torch.randn(C.N_EXPERTS, C.HIDDEN, moe_inter, dtype=torch.bfloat16, device=dev)
        * 0.03
    )
    w_sh13_bf = (
        torch.randn(2 * moe_inter, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.03
    )
    w_sh2_bf = torch.randn(C.HIDDEN, moe_inter, dtype=torch.bfloat16, device=dev) * 0.03

    if fp8_mode == 1:
        w13_q = torch.empty_like(w13_bf, dtype=torch.float8_e4m3fn)
        w2_q = torch.empty_like(w2_bf, dtype=torch.float8_e4m3fn)
        s_w13 = torch.empty(C.N_EXPERTS, dtype=torch.float32, device=dev)
        s_w2 = torch.empty(C.N_EXPERTS, dtype=torch.float32, device=dev)
        for e in range(C.N_EXPERTS):
            w13_q[e], s_e13 = _quantize_fp8_per_tensor(w13_bf[e])
            w2_q[e], s_e2 = _quantize_fp8_per_tensor(w2_bf[e])
            s_w13[e] = s_e13[0]
            s_w2[e] = s_e2[0]
        w_sh13_q, s_sh13 = _quantize_fp8_per_tensor(w_sh13_bf)
        w_sh2_q, s_sh2 = _quantize_fp8_per_tensor(w_sh2_bf)
    else:
        w13_q = torch.empty_like(w13_bf, dtype=torch.float8_e4m3fn)
        w2_q = torch.empty_like(w2_bf, dtype=torch.float8_e4m3fn)
        s_w13 = torch.empty(
            C.N_EXPERTS, 2 * n_blks_shard, 16, dtype=torch.float32, device=dev
        )
        s_w2 = torch.empty(C.N_EXPERTS, 16, k_blks_w2, dtype=torch.float32, device=dev)
        for e in range(C.N_EXPERTS):
            qg, sg = _quantize_fp8_block128(w13_bf[e, :moe_inter])
            qu, su = _quantize_fp8_block128(w13_bf[e, moe_inter:])
            w13_q[e, :moe_inter] = qg
            w13_q[e, moe_inter:] = qu
            s_w13[e, :n_blks_shard] = sg
            s_w13[e, n_blks_shard:] = su
            w2_q[e], s_w2[e] = _quantize_fp8_block128(w2_bf[e])
        w_sh13_q, s_sh13 = _quantize_fp8_block128(
            w_sh13_bf, repeat_n_to=2 * n_blks_shard
        )
        w_sh2_q, s_sh2 = _quantize_fp8_block128(w_sh2_bf)

    # Eager reference using exact dequantized FP8 weights
    logits = F.linear(x, w_gate).float()
    probs = F.softmax(logits, dim=-1)
    topk_w, topk_i = torch.topk(probs, C.TOPK, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
    ref = torch.zeros(num_tokens, C.HIDDEN, dtype=torch.float32, device=dev)
    for t in range(num_tokens):
        xt = x[t : t + 1]
        for k_i in range(C.TOPK):
            e = topk_i[t, k_i].item()
            w13_d = _dequant_fp8(w13_q[e], s_w13[e], fp8_mode, split_shards=2)
            w2_d = _dequant_fp8(w2_q[e], s_w2[e], fp8_mode)
            h13 = F.linear(xt, w13_d)
            mid = (F.silu(h13[:, :moe_inter].float()) * h13[:, moe_inter:].float()).to(
                torch.bfloat16
            )
            ref[t] += topk_w[t, k_i] * F.linear(mid, w2_d)[0].float()
    sh_g = torch.sigmoid(F.linear(x, w_sh_gate).float())
    sh13_d = _dequant_fp8(w_sh13_q, s_sh13, fp8_mode, split_shards=2)
    sh2_d = _dequant_fp8(w_sh2_q, s_sh2, fp8_mode)
    sh_h = F.linear(x, sh13_d)
    sh_mid = (F.silu(sh_h[:, :moe_inter].float()) * sh_h[:, moe_inter:].float()).to(
        torch.bfloat16
    )
    ref = (ref + sh_g * F.linear(sh_mid, sh2_d).float()).to(torch.bfloat16)

    lay = compute_scratch_layout(num_tokens)
    sc_buf = torch.empty(lay.total_bytes, dtype=torch.uint8, device=dev)
    out = torch.empty_like(x)
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS

    @cute.kernel
    def k(
        xa: Int64,
        wg: Int64,
        wsg: Int64,
        w13a: Int64,
        w2a: Int64,
        ws13: Int64,
        ws2: Int64,
        sw13: Int64,
        sw2: Int64,
        ssh13: Int64,
        ssh2: Int64,
        s: Int64,
        o: Int64,
        sy: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        si = al.allocate_tensor(Int32, cute.make_layout((512,)), byte_alignment=16)
        phase = barrier_init(sy)
        run_moe_stage(
            xa,
            wg,
            wsg,
            w13a,
            w2a,
            ws13,
            ws2,
            s + Int64(lay.router_logits_off),
            s + Int64(lay.shared_gate_off),
            s + Int64(lay.unique_experts_off),
            s + Int64(lay.num_unique_off),
            s + Int64(lay.slot_row_mask_off),
            s + Int64(lay.slot_row_weight_off),
            s + Int64(lay.moe_mid_off),
            s + Int64(lay.moe_acc_off),
            o,
            sy,
            phase,
            sf,
            si,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            True,
            tp_size,
            sw13,
            sw2,
            ssh13,
            ssh2,
            fp8_mode,
        )

    @cute.jit
    def ll(
        xa: Int64,
        wg: Int64,
        wsg: Int64,
        w13a: Int64,
        w2a: Int64,
        ws13: Int64,
        ws2: Int64,
        sw13: Int64,
        sw2: Int64,
        ssh13: Int64,
        ssh2: Int64,
        s: Int64,
        o: Int64,
        sy: Int64,
        st: CUstream,
    ):
        k(xa, wg, wsg, w13a, w2a, ws13, ws2, sw13, sw2, ssh13, ssh2, s, o, sy).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_gate.data_ptr()),
        Int64(w_sh_gate.data_ptr()),
        Int64(w13_q.data_ptr()),
        Int64(w2_q.data_ptr()),
        Int64(w_sh13_q.data_ptr()),
        Int64(w_sh2_q.data_ptr()),
        Int64(s_w13.data_ptr()),
        Int64(s_w2.data_ptr()),
        Int64(s_sh13.data_ptr()),
        Int64(s_sh2.data_ptr()),
        Int64(sc_buf.data_ptr()),
        Int64(out.data_ptr()),
        Int64(sync.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err <= 2e-2, f"FP8 MoE parity failed: max_err={max_err}"


@pytest.mark.parametrize(
    "fp8_mode,nreq,ntok,tp_size",
    [
        (1, 1, 1, 1),
        (1, 1, 4, 1),
        (1, 4, 4, 1),
        (1, 1, 1, 4),
        (1, 1, 4, 8),
        (2, 1, 1, 1),
        (2, 1, 4, 1),
        (2, 1, 1, 4),
        (2, 1, 4, 8),
        (2, 4, 4, 4),
    ],
)
def test_sm90_gdn_stage_fp8_parity(fp8_mode: int, nreq: int, ntok: int, tp_size: int):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.gdn import (
        run_gdn_stage,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(203 + fp8_mode * 37 + nreq + ntok + tp_size)

    M = nreq * ntok
    is_spec = ntok > 1
    conv_len = (C.GDN_CONV_K - 1) + (ntok - 1)
    gdn_hk = C.GDN_HK // tp_size
    gdn_hv = C.GDN_HV // tp_size
    gdn_key_dim = C.GDN_KEY_DIM // tp_size
    gdn_val_dim = C.GDN_VAL_DIM // tp_size
    gdn_conv_dim = C.GDN_CONV_DIM // tp_size
    gdn_qkvz = C.GDN_QKVZ // tp_size

    x = torch.randn(M, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.3
    w_qkvz_bf = torch.randn(gdn_qkvz, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    w_ba_bf = torch.randn(2 * gdn_hv, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    w_out_bf = (
        torch.randn(C.HIDDEN, gdn_val_dim, dtype=torch.bfloat16, device=dev) * 0.02
    )

    qfn = _quantize_fp8_per_tensor if fp8_mode == 1 else _quantize_fp8_block128
    w_qkvz_q, s_qkvz = qfn(w_qkvz_bf)
    w_ba_q, s_ba = qfn(w_ba_bf)
    w_out_q, s_out = qfn(w_out_bf)

    w_qkvz_d = _dequant_fp8(w_qkvz_q, s_qkvz, fp8_mode)
    w_ba_d = _dequant_fp8(w_ba_q, s_ba, fp8_mode)
    w_out_d = _dequant_fp8(w_out_q, s_out, fp8_mode)

    conv_w = (
        torch.randn(gdn_conv_dim, C.GDN_CONV_K, dtype=torch.bfloat16, device=dev) * 0.2
    )
    a_log = torch.randn(gdn_hv, dtype=torch.float32, device=dev) * 0.5
    dt_bias = torch.randn(gdn_hv, dtype=torch.float32, device=dev) * 0.2
    norm_w = torch.randn(C.GDN_DV, dtype=torch.float32, device=dev) * 0.5 + 1.0

    num_slots = M + 4
    conv_state = (
        torch.randn(num_slots, conv_len, gdn_conv_dim, dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    ssm_state = (
        torch.randn(
            num_slots, gdn_hv, C.GDN_DV, C.GDN_DK, dtype=torch.bfloat16, device=dev
        )
        * 0.1
    )
    sidx = torch.arange(1, 1 + M, dtype=torch.int32, device=dev).view(nreq, ntok)
    nacc = torch.randint(1, ntok + 1, (nreq,), dtype=torch.int32, device=dev)

    # Eager reference using exact dequantized FP8 weights
    qkvz = F.linear(x, w_qkvz_d)
    ba = F.linear(x, w_ba_d)
    qkv = qkvz[:, :gdn_conv_dim].clone()
    z = qkvz[:, gdn_conv_dim:].view(M, gdn_hv, C.GDN_DV)
    b_all, a_all = ba.chunk(2, dim=-1)
    ref_cs = conv_state.clone()
    ref_ss = ssm_state.clone()
    gdn_out = torch.empty(M, gdn_hv, C.GDN_DV, dtype=torch.bfloat16, device=dev)
    for r in range(nreq):
        slot0 = sidx[r, 0].item()
        win_off = (nacc[r].item() - 1) if is_spec else 0
        h0, h1, h2 = (
            ref_cs[slot0, win_off].float(),
            ref_cs[slot0, win_off + 1].float(),
            ref_cs[slot0, win_off + 2].float(),
        )
        if is_spec:
            ref_cs[slot0, 0] = h1.to(torch.bfloat16)
            ref_cs[slot0, 1] = h2.to(torch.bfloat16)
        H = ref_ss[sidx[r, win_off].item()].float()
        for step in range(ntok):
            t = r * ntok + step
            xc = qkv[t].float()
            y = (
                conv_w[:, 0].float() * h0
                + conv_w[:, 1].float() * h1
                + conv_w[:, 2].float() * h2
                + conv_w[:, 3].float() * xc
            )
            y = F.silu(y).to(torch.bfloat16)
            if is_spec:
                ref_cs[slot0, 2 + step] = xc.to(torch.bfloat16)
            h0, h1, h2 = h1, h2, xc
            q = y[:gdn_key_dim].view(gdn_hk, C.GDN_DK).float()
            k = y[gdn_key_dim : 2 * gdn_key_dim].view(gdn_hk, C.GDN_DK).float()
            v = y[2 * gdn_key_dim :].view(gdn_hv, C.GDN_DV).float()
            q = (
                q
                * torch.rsqrt((q * q).sum(-1, keepdim=True) + C.EPS)
                * (C.GDN_DK**-0.5)
            ).repeat_interleave(2, 0)
            k = (
                k * torch.rsqrt((k * k).sum(-1, keepdim=True) + C.EPS)
            ).repeat_interleave(2, 0)
            sp = F.softplus(
                a_all[t].float() + dt_bias.float(), beta=1.0, threshold=20.0
            )
            decay = torch.exp(-torch.exp(a_log.float()) * sp).view(gdn_hv, 1, 1)
            beta = torch.sigmoid(b_all[t].float()).view(gdn_hv, 1)
            H = H * decay
            v_err = (v - (H * k[:, None, :]).sum(-1)) * beta
            H = H + v_err[:, :, None] * k[:, None, :]
            o = (H * q[:, None, :]).sum(-1).to(torch.bfloat16).float()
            ref_ss[sidx[r, step].item()] = H.to(torch.bfloat16)
            rrms = torch.rsqrt((o * o).mean(-1, keepdim=True) + C.EPS)
            gdn_out[t] = (o * rrms * norm_w.float() * torch.sigmoid(z[t].float())).to(
                torch.bfloat16
            )
        if not is_spec:
            ref_cs[slot0, 0] = h0.to(torch.bfloat16)
            ref_cs[slot0, 1] = h1.to(torch.bfloat16)
            ref_cs[slot0, 2] = h2.to(torch.bfloat16)
    ref_out = F.linear(gdn_out.view(M, gdn_val_dim), w_out_d)

    cs_mono = conv_state.clone()
    ss_mono = ssm_state.clone()
    out_mono = torch.empty_like(x)
    lay = compute_scratch_layout(M)
    sc_buf = torch.empty(lay.total_bytes, dtype=torch.uint8, device=dev)
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS

    @cute.kernel
    def k(
        xa: Int64,
        wq: Int64,
        wba: Int64,
        cw: Int64,
        alog: Int64,
        dtb: Int64,
        nw: Int64,
        wo: Int64,
        sq: Int64,
        sba: Int64,
        so: Int64,
        cs_a: Int64,
        ss_a: Int64,
        si: Int64,
        na: Int64,
        s: Int64,
        o: Int64,
        sy: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        phase = barrier_init(sy)
        run_gdn_stage(
            xa,
            wq,
            wba,
            cw,
            alog,
            dtb,
            nw,
            wo,
            cs_a,
            ss_a,
            si,
            na,
            s + Int64(lay.qkvz_off),
            s + Int64(lay.ba_off),
            s + Int64(lay.gdn_out_off),
            o,
            sy,
            phase,
            sf,
            bidx,
            tidx,
            nreq,
            ntok,
            num_blocks,
            conv_len * gdn_conv_dim,
            1,
            gdn_conv_dim,
            gdn_hv * C.GDN_DV * C.GDN_DK,
            ntok,
            True,
            is_spec,
            True,
            tp_size,
            sq,
            sba,
            so,
            fp8_mode,
        )

    @cute.jit
    def ll(
        xa: Int64,
        wq: Int64,
        wba: Int64,
        cw: Int64,
        alog: Int64,
        dtb: Int64,
        nw: Int64,
        wo: Int64,
        sq: Int64,
        sba: Int64,
        so: Int64,
        cs_a: Int64,
        ss_a: Int64,
        si: Int64,
        na: Int64,
        s: Int64,
        o: Int64,
        sy: Int64,
        st: CUstream,
    ):
        k(
            xa,
            wq,
            wba,
            cw,
            alog,
            dtb,
            nw,
            wo,
            sq,
            sba,
            so,
            cs_a,
            ss_a,
            si,
            na,
            s,
            o,
            sy,
        ).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_qkvz_q.data_ptr()),
        Int64(w_ba_q.data_ptr()),
        Int64(conv_w.data_ptr()),
        Int64(a_log.data_ptr()),
        Int64(dt_bias.data_ptr()),
        Int64(norm_w.data_ptr()),
        Int64(w_out_q.data_ptr()),
        Int64(s_qkvz.data_ptr()),
        Int64(s_ba.data_ptr()),
        Int64(s_out.data_ptr()),
        Int64(cs_mono.data_ptr()),
        Int64(ss_mono.data_ptr()),
        Int64(sidx.data_ptr()),
        Int64(nacc.data_ptr()),
        Int64(sc_buf.data_ptr()),
        Int64(out_mono.data_ptr()),
        Int64(sync.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    assert (out_mono.float() - ref_out.float()).abs().max().item() <= 2e-2
    assert (cs_mono.float() - ref_cs.float()).abs().max().item() <= 2e-2
    assert (ss_mono.float() - ref_ss.float()).abs().max().item() <= 2e-2


@pytest.mark.parametrize(
    "fp8_mode,num_tokens,qkv_dim",
    [
        (0, 1, 9856),
        (0, 4, 9856),
        (0, 16, 9856),
        (0, 1, 5248),
        (0, 4, 3200),
        (0, 1, 2176),
        (1, 1, 9856),
        (1, 4, 5248),
        (1, 16, 5248),
        (2, 1, 9856),
        (2, 4, 3200),
        (2, 4, 2176),
        (2, 16, 2176),
    ],
)
def test_sm90_qsa_qkv_proj_parity(fp8_mode: int, num_tokens: int, qkv_dim: int):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.qsa_proj import (
        stage_qsa_qkv_proj,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(303 + fp8_mode * 19 + num_tokens * 7 + qkv_dim)

    x = torch.randn(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.5
    w_bf = torch.randn(qkv_dim, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.03
    if fp8_mode == 0:
        w_in = w_bf
        s_in = torch.ones(1, dtype=torch.float32, device=dev)
        ref = F.linear(x, w_bf)
    elif fp8_mode == 1:
        w_in, s_in = _quantize_fp8_per_tensor(w_bf)
        ref = F.linear(x, _dequant_fp8(w_in, s_in, 1))
    else:
        w_in, s_in = _quantize_fp8_block128(w_bf)
        ref = F.linear(x, _dequant_fp8(w_in, s_in, 2))

    out = torch.empty(num_tokens, qkv_dim, dtype=torch.bfloat16, device=dev)

    @cute.kernel
    def k(xa: Int64, wa: Int64, oa: Int64, sa: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        stage_qsa_qkv_proj(
            xa, wa, oa, sf, bidx, tidx, num_tokens, num_blocks, qkv_dim, sa, fp8_mode
        )

    @cute.jit
    def ll(xa: Int64, wa: Int64, oa: Int64, sa: Int64, st: CUstream):
        k(xa, wa, oa, sa).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_in.data_ptr()),
        Int64(out.data_ptr()),
        Int64(s_in.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err <= 2e-2, f"QSA qkv_proj parity failed: max_err={max_err}"


def test_sm90_runner_disk_cache_roundtrip(tmp_path, monkeypatch):
    """Verify persistent on-disk CuTe-DSL binary cache & CUDA Graph replay."""
    _require_sm90_cutedsl()
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono import runner as rmod
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.kernel import (
        PTRS_PER_LAYER,
    )

    monkeypatch.setenv("QWEN4_SM90_MONO_DISK_CACHE", "1")
    monkeypatch.setenv("QWEN4_SM90_MONO_CACHE_DIR", str(tmp_path))

    dev = torch.device("cuda")
    r = rmod.SM90MonoRunner(dev)
    key = rmod.LaunchKey(
        nreq=1,
        ntok=1,
        lead_moe=False,
        lead_combine=False,
        trail_mix=True,
        final_mix=False,
        conv_slot_stride=1,
        conv_ch_stride=1,
        conv_win_stride=1,
        ssm_slot_stride=1,
        sidx_row_stride=1,
        ssm_bf16=True,
        gate_sigmoid=True,
        tp_size=1,
        fp8_mode=0,
        lead_unit_inj=True,
        has_gdn=False,
    )
    cache_key = (r.num_blocks, r.ctas_per_sm, key)
    rmod._COMPILE_CACHE.pop(cache_key, None)

    torch.manual_seed(777)
    h_in = torch.randn(1, C.HC_DIM, dtype=torch.bfloat16, device=dev) * 0.2
    blk_in = torch.randn(1, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.2
    norm_w = torch.randn(C.HC, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.1
    w_down = (
        torch.randn(C.HC_LOWRANK + C.HC, C.HC_DIM, dtype=torch.bfloat16, device=dev)
        * 0.02
    )
    w_up = torch.randn(C.HC_DIM, C.HC_LOWRANK, dtype=torch.bfloat16, device=dev) * 0.02
    ptrs = torch.zeros((1, PTRS_PER_LAYER), dtype=torch.int64, device=dev)
    ptrs[0, 0] = norm_w.data_ptr()
    ptrs[0, 1] = w_down.data_ptr()
    ptrs[0, 2] = w_up.data_ptr()

    h_out1 = torch.empty_like(h_in)
    blk_out1 = torch.empty_like(blk_in)
    inj_out1 = torch.empty((1, C.HC), dtype=torch.bfloat16, device=dev)

    # 1. Cold compile -> writes atomic .o binary to tmp_path
    r.launch(
        key,
        h_in=h_in,
        h_out=h_out1,
        ptrs=ptrs,
        n_gdn=0,
        sidx=None,
        nacc=None,
        blk_in_ext=blk_in,
        blk_out_ext=blk_out1,
        inj_out_ext=inj_out1,
    )
    torch.accelerator.synchronize()
    obj_files = list(tmp_path.glob("qwen4_mono_*.o"))
    assert len(obj_files) == 1 and obj_files[0].stat().st_size > 1024

    # 2. Drop in-memory cache -> must reload from disk via load_module
    rmod._COMPILE_CACHE.pop(cache_key, None)
    r.get_compiled(key)
    assert rmod._COMPILE_CACHE[cache_key][0] is not None  # loaded ExternalBinaryModule

    h_out2 = torch.empty_like(h_in)
    blk_out2 = torch.empty_like(blk_in)
    inj_out2 = torch.empty((1, C.HC), dtype=torch.bfloat16, device=dev)

    # 3. Verify CUDA Graph capture & replay with disk-loaded module
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        r.launch(
            key,
            h_in=h_in,
            h_out=h_out2,
            ptrs=ptrs,
            n_gdn=0,
            sidx=None,
            nacc=None,
            blk_in_ext=blk_in,
            blk_out_ext=blk_out2,
            inj_out_ext=inj_out2,
        )
    g.replay()
    torch.accelerator.synchronize()

    assert torch.equal(h_out1, h_out2)
    assert torch.equal(blk_out1, blk_out2)
    assert torch.equal(inj_out1, inj_out2)


@pytest.mark.parametrize(
    "fp8_mode,vocab_local",
    [
        (0, 31040),
        (0, 1000),  # non-multiple of 16 tail check
        (1, 31040),
        (1, 1000),
        (2, 31040),
        (2, 1000),
    ],
)
def test_sm90_lm_head_stage_parity(fp8_mode: int, vocab_local: int):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.lm_head import (
        stage_lm_head,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(404 + fp8_mode * 31 + vocab_local)

    x = torch.randn(1, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.5
    w_bf = torch.randn(vocab_local, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    if fp8_mode == 0:
        w_in = w_bf
        s_in = torch.ones(1, dtype=torch.float32, device=dev)
        ref = F.linear(x, w_bf)
    elif fp8_mode == 1:
        w_in, s_in = _quantize_fp8_per_tensor(w_bf)
        ref = F.linear(x, _dequant_fp8(w_in, s_in, 1))
    else:
        w_in, s_in = _quantize_fp8_block128(w_bf)
        ref = F.linear(x, _dequant_fp8(w_in, s_in, 2))

    out = torch.empty(1, vocab_local, dtype=torch.bfloat16, device=dev)

    @cute.kernel
    def k(xa: Int64, wa: Int64, oa: Int64, sa: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        stage_lm_head(xa, wa, oa, sf, bidx, tidx, num_blocks, vocab_local, sa, fp8_mode)

    @cute.jit
    def ll(xa: Int64, wa: Int64, oa: Int64, sa: Int64, st: CUstream):
        k(xa, wa, oa, sa).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_in.data_ptr()),
        Int64(out.data_ptr()),
        Int64(s_in.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err <= 2e-2, f"LM Head parity failed: max_err={max_err}"


@pytest.mark.parametrize(
    "fp8_mode,vocab_local,vocab_start,valid_local",
    [
        (0, 31040, 0, 31040),
        (0, 1000, 62080, 950),  # shifted vocab_start + padding cutoff
        (1, 31040, 0, 31040),
        (2, 1000, 124160, 900),
    ],
)
def test_sm90_lm_head_argmax_parity(
    fp8_mode: int, vocab_local: int, vocab_start: int, valid_local: int
):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.lm_head import (
        stage_lm_head_argmax,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(505 + fp8_mode * 29 + vocab_local + vocab_start)

    x = torch.randn(1, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.5
    w_bf = torch.randn(vocab_local, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    # Inject a distinct peak inside valid range AND a larger decoy in masked tail
    win_local = min(valid_local - 7, 421)
    w_bf[win_local] = x[0] * 0.1
    if valid_local < vocab_local:
        w_bf[valid_local + 3] = x[0] * 0.5

    if fp8_mode == 0:
        w_in = w_bf
        s_in = torch.ones(1, dtype=torch.float32, device=dev)
        logits_ref = F.linear(x, w_bf)
    elif fp8_mode == 1:
        w_in, s_in = _quantize_fp8_per_tensor(w_bf)
        logits_ref = F.linear(x, _dequant_fp8(w_in, s_in, 1))
    else:
        w_in, s_in = _quantize_fp8_block128(w_bf)
        logits_ref = F.linear(x, _dequant_fp8(w_in, s_in, 2))
    logits_ref[:, valid_local:] = float("-inf")
    ref_tok = int(logits_ref.argmax(dim=-1).item()) + vocab_start

    argmax_out = torch.full((1,), -1, dtype=torch.int64, device=dev)
    partial_buf = torch.empty(num_blocks * 8, dtype=torch.uint8, device=dev)
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS
    vocab_meta = (vocab_start & 0xFFFFFFFF) | ((valid_local & 0xFFFFFFFF) << 32)

    @cute.kernel
    def k(xa: Int64, wa: Int64, oa: Int64, pa: Int64, vm: Int64, sy: Int64, sa: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        phase = barrier_init(sy)
        stage_lm_head_argmax(
            xa,
            wa,
            oa,
            pa,
            vm,
            sy,
            phase,
            sf,
            bidx,
            tidx,
            num_blocks,
            vocab_local,
            sa,
            fp8_mode,
        )

    @cute.jit
    def ll(
        xa: Int64,
        wa: Int64,
        oa: Int64,
        pa: Int64,
        vm: Int64,
        sy: Int64,
        sa: Int64,
        st: CUstream,
    ):
        k(xa, wa, oa, pa, vm, sy, sa).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_in.data_ptr()),
        Int64(argmax_out.data_ptr()),
        Int64(partial_buf.data_ptr()),
        Int64(vocab_meta),
        Int64(sync.data_ptr()),
        Int64(s_in.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    assert argmax_out[0].item() == ref_tok, (
        f"LM Head argmax mismatch: got {argmax_out[0].item()} vs ref {ref_tok}"
    )


@pytest.mark.parametrize(
    "fp8_mode,num_tokens,vocab_local",
    [
        (0, 2, 31040),
        (0, 4, 31040),
        (0, 8, 31040),
        (0, 16, 1000),  # dual-N-tile + non-multiple-of-32 tail
        (1, 4, 1000),
        (1, 8, 31040),
        (2, 4, 1000),
        (2, 16, 2048),
    ],
)
def test_sm90_lm_head_stage_multitoken_parity(
    fp8_mode: int, num_tokens: int, vocab_local: int
):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.lm_head import (
        stage_lm_head,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(606 + fp8_mode * 37 + num_tokens * 13 + vocab_local)

    x = torch.randn(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.5
    w_bf = torch.randn(vocab_local, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    if fp8_mode == 0:
        w_in = w_bf
        s_in = torch.ones(1, dtype=torch.float32, device=dev)
        ref = F.linear(x, w_bf)
    elif fp8_mode == 1:
        w_in, s_in = _quantize_fp8_per_tensor(w_bf)
        ref = F.linear(x, _dequant_fp8(w_in, s_in, 1))
    else:
        w_in, s_in = _quantize_fp8_block128(w_bf)
        ref = F.linear(x, _dequant_fp8(w_in, s_in, 2))

    out = torch.empty(num_tokens, vocab_local, dtype=torch.bfloat16, device=dev)

    @cute.kernel
    def k(xa: Int64, wa: Int64, oa: Int64, sa: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        stage_lm_head(
            xa,
            wa,
            oa,
            sf,
            bidx,
            tidx,
            num_blocks,
            vocab_local,
            sa,
            fp8_mode,
            num_tokens,
        )

    @cute.jit
    def ll(xa: Int64, wa: Int64, oa: Int64, sa: Int64, st: CUstream):
        k(xa, wa, oa, sa).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_in.data_ptr()),
        Int64(out.data_ptr()),
        Int64(s_in.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err <= 2e-2, f"LM Head M={num_tokens} parity failed: max_err={max_err}"


@pytest.mark.parametrize(
    "fp8_mode,num_tokens,vocab_local,vocab_start,valid_local",
    [
        (0, 2, 31040, 0, 31040),
        (0, 4, 1000, 62080, 950),
        (0, 8, 31040, 124160, 31000),
        (0, 16, 1000, 31040, 960),
        (1, 4, 31040, 0, 31040),
        (2, 8, 1000, 124160, 900),
    ],
)
def test_sm90_lm_head_argmax_multitoken_parity(
    fp8_mode: int,
    num_tokens: int,
    vocab_local: int,
    vocab_start: int,
    valid_local: int,
):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int32, Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.lm_head import (
        stage_lm_head_argmax,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(707 + fp8_mode * 41 + num_tokens * 19 + vocab_local)

    x = torch.randn(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.5
    w_bf = torch.randn(vocab_local, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    for t in range(num_tokens):
        win_local = (t * 53 + 17) % valid_local
        w_bf[win_local] = x[t] * 0.15
    if valid_local < vocab_local:
        for t in range(min(num_tokens, vocab_local - valid_local)):
            w_bf[valid_local + t] = x[t] * 0.8

    if fp8_mode == 0:
        w_in = w_bf
        s_in = torch.ones(1, dtype=torch.float32, device=dev)
        logits_ref = F.linear(x, w_bf)
    elif fp8_mode == 1:
        w_in, s_in = _quantize_fp8_per_tensor(w_bf)
        logits_ref = F.linear(x, _dequant_fp8(w_in, s_in, 1))
    else:
        w_in, s_in = _quantize_fp8_block128(w_bf)
        logits_ref = F.linear(x, _dequant_fp8(w_in, s_in, 2))
    logits_ref[:, valid_local:] = float("-inf")
    ref_toks = (logits_ref.argmax(dim=-1) + vocab_start).tolist()

    argmax_out = torch.full((num_tokens,), -1, dtype=torch.int64, device=dev)
    partial_buf = torch.empty(
        num_tokens * num_blocks * 8, dtype=torch.uint8, device=dev
    )
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS
    vocab_meta = (vocab_start & 0xFFFFFFFF) | ((valid_local & 0xFFFFFFFF) << 32)

    @cute.kernel
    def k(xa: Int64, wa: Int64, oa: Int64, pa: Int64, vm: Int64, sy: Int64, sa: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        si = al.allocate_tensor(Int32, cute.make_layout((512,)), byte_alignment=16)
        phase = barrier_init(sy)
        stage_lm_head_argmax(
            xa,
            wa,
            oa,
            pa,
            vm,
            sy,
            phase,
            sf,
            bidx,
            tidx,
            num_blocks,
            vocab_local,
            sa,
            fp8_mode,
            1,
            Int64(0),
            Int32(0),
            cutlass.Uint64(0),
            num_tokens,
            si,
        )

    @cute.jit
    def ll(
        xa: Int64,
        wa: Int64,
        oa: Int64,
        pa: Int64,
        vm: Int64,
        sy: Int64,
        sa: Int64,
        st: CUstream,
    ):
        k(xa, wa, oa, pa, vm, sy, sa).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(w_in.data_ptr()),
        Int64(argmax_out.data_ptr()),
        Int64(partial_buf.data_ptr()),
        Int64(vocab_meta),
        Int64(sync.data_ptr()),
        Int64(s_in.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    got_toks = argmax_out.tolist()
    assert got_toks == ref_toks, (
        f"LM Head argmax M={num_tokens} mismatch: got {got_toks} vs ref {ref_toks}"
    )


@pytest.mark.parametrize(
    "fp8_mode,num_tokens,tp_size",
    [
        (0, 1, 1),
        (0, 4, 1),
        (0, 1, 2),
        (0, 4, 4),
        (1, 1, 1),
        (1, 4, 2),
        (2, 1, 1),
        (2, 4, 8),
    ],
)
def test_sm90_mtp_pre_fc_parity(fp8_mode: int, num_tokens: int, tp_size: int):
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int64

    from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms_split
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.mtp_pre import (
        stage_mtp_fc_proj,
        stage_mtp_pre_fc_norm,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
        grid_barrier,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(606 + fp8_mode * 37 + num_tokens * 7 + tp_size)

    n_local = C.HIDDEN // tp_size
    emb = torch.randn(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.5
    hid = torch.randn(num_tokens, C.HC_DIM, dtype=torch.bfloat16, device=dev) * 0.5
    ew = torch.randn(C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.1
    hw = torch.randn(C.HC_DIM, dtype=torch.bfloat16, device=dev) * 0.1
    w_fe_bf = torch.randn(n_local, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.03
    w_fh_bf = torch.randn(n_local, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.03

    if fp8_mode == 0:
        w_fe_in, w_fh_in = w_fe_bf, w_fh_bf
        s_fe = s_fh = torch.ones(1, dtype=torch.float32, device=dev)
        w_fe_d, w_fh_d = w_fe_bf, w_fh_bf
    elif fp8_mode == 1:
        w_fe_in, s_fe = _quantize_fp8_per_tensor(w_fe_bf)
        w_fh_in, s_fh = _quantize_fp8_per_tensor(w_fh_bf)
        w_fe_d = _dequant_fp8(w_fe_in, s_fe, 1)
        w_fh_d = _dequant_fp8(w_fh_in, s_fh, 1)
    else:
        w_fe_in, s_fe = _quantize_fp8_block128(w_fe_bf)
        w_fh_in, s_fh = _quantize_fp8_block128(w_fh_bf)
        w_fe_d = _dequant_fp8(w_fe_in, s_fe, 2)
        w_fh_d = _dequant_fp8(w_fh_in, s_fh, 2)

    emb_n_ref, hid_n_ref = fused_pre_fc_norms_split(emb, hid, ew, hw, C.EPS)
    emb_out_ref = F.linear(emb_n_ref, w_fe_d)
    hid_out_ref = F.linear(hid_n_ref.view(num_tokens * C.HC, C.HIDDEN), w_fh_d)

    emb_n = torch.empty_like(emb)
    hid_n = torch.empty_like(hid)
    emb_out = torch.empty(num_tokens, n_local, dtype=torch.bfloat16, device=dev)
    hid_out = torch.empty(num_tokens * C.HC, n_local, dtype=torch.bfloat16, device=dev)
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS

    @cute.kernel
    def k(
        ea: Int64,
        ha: Int64,
        ewa: Int64,
        hwa: Int64,
        ena: Int64,
        hna: Int64,
        wfe: Int64,
        wfh: Int64,
        eoa: Int64,
        hoa: Int64,
        sfe: Int64,
        sfh: Int64,
        sy: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        phase = barrier_init(sy)
        stage_mtp_pre_fc_norm(
            ea, ha, ewa, hwa, ena, hna, sf, bidx, tidx, num_tokens, num_blocks
        )
        phase = grid_barrier(sy, phase, num_blocks, bidx, tidx)
        stage_mtp_fc_proj(
            ena,
            hna,
            wfe,
            wfh,
            eoa,
            hoa,
            sf,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            tp_size,
            sfe,
            sfh,
            fp8_mode,
        )

    @cute.jit
    def ll(
        ea: Int64,
        ha: Int64,
        ewa: Int64,
        hwa: Int64,
        ena: Int64,
        hna: Int64,
        wfe: Int64,
        wfh: Int64,
        eoa: Int64,
        hoa: Int64,
        sfe: Int64,
        sfh: Int64,
        sy: Int64,
        st: CUstream,
    ):
        k(ea, ha, ewa, hwa, ena, hna, wfe, wfh, eoa, hoa, sfe, sfh, sy).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(emb.data_ptr()),
        Int64(hid.data_ptr()),
        Int64(ew.data_ptr()),
        Int64(hw.data_ptr()),
        Int64(emb_n.data_ptr()),
        Int64(hid_n.data_ptr()),
        Int64(w_fe_in.data_ptr()),
        Int64(w_fh_in.data_ptr()),
        Int64(emb_out.data_ptr()),
        Int64(hid_out.data_ptr()),
        Int64(s_fe.data_ptr()),
        Int64(s_fh.data_ptr()),
        Int64(sync.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    torch.testing.assert_close(
        emb_out.float(), emb_out_ref.float(), atol=2e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        hid_out.float(), hid_out_ref.float(), atol=2e-2, rtol=1e-2
    )


@pytest.mark.parametrize(
    "w13_layout,num_tokens",
    [
        (1, 1),
        (1, 4),
        (2, 1),
        (2, 4),
        (2, 8),
    ],
)
def test_sm90_moe_flashinfer_w13_layouts(w13_layout: int, num_tokens: int):
    """Verify BF16 MoE parity with swapped `[up; gate]` and FlashInfer CuTe-DSL
    32-row interleaved `[up 0:32 | gate 0:32 | ...]` `w13_weight` layouts."""
    _require_sm90_cutedsl()
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int32, Int64

    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        interleave_w13_up_gate_for_flashinfer_cutedsl_sm90,
        swap_w13_to_w31,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.layout import (
        compute_scratch_layout,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.moe import (
        run_moe_stage,
    )
    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.sync import (
        SYNC_STATE_U64S,
        barrier_init,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(909 + w13_layout * 17 + num_tokens)

    x = torch.randn(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.3
    wg = torch.randn(C.N_EXPERTS, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.1
    wsg = torch.randn(1, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.1
    w13_std = (
        torch.randn(
            C.N_EXPERTS, 2 * C.MOE_INTER, C.HIDDEN, dtype=torch.bfloat16, device=dev
        )
        * 0.02
    )
    w2 = (
        torch.randn(
            C.N_EXPERTS, C.HIDDEN, C.MOE_INTER, dtype=torch.bfloat16, device=dev
        )
        * 0.02
    )
    wsh13 = (
        torch.randn(2 * C.MOE_INTER, C.HIDDEN, dtype=torch.bfloat16, device=dev) * 0.02
    )
    wsh2 = torch.randn(C.HIDDEN, C.MOE_INTER, dtype=torch.bfloat16, device=dev) * 0.02

    # PyTorch reference on standard `[gate; up]` weights
    router = F.linear(x.float(), wg.float())
    probs = torch.softmax(router, dim=-1)
    topw, topi = torch.topk(probs, C.TOPK, dim=-1)
    topw = topw / topw.sum(dim=-1, keepdim=True)
    sh_g = torch.sigmoid(F.linear(x.float(), wsg.float()))
    ref = torch.zeros(num_tokens, C.HIDDEN, dtype=torch.float32, device=dev)
    for t in range(num_tokens):
        xt = x[t : t + 1]
        for k in range(C.TOPK):
            eid = int(topi[t, k].item())
            gu = F.linear(xt, w13_std[eid])
            mid = (
                F.silu(gu[:, : C.MOE_INTER].float()) * gu[:, C.MOE_INTER :].float()
            ).to(torch.bfloat16)
            ref[t] += topw[t, k] * F.linear(mid, w2[eid]).float().squeeze(0)
        gu_s = F.linear(xt, wsh13)
        mid_s = (
            F.silu(gu_s[:, : C.MOE_INTER].float()) * gu_s[:, C.MOE_INTER :].float()
        ).to(torch.bfloat16)
        ref[t] += sh_g[t, 0] * F.linear(mid_s, wsh2).float().squeeze(0)
    ref_bf = ref.to(torch.bfloat16)

    if w13_layout == 1:
        w13_in = swap_w13_to_w31(w13_std).contiguous()
    else:
        w13_in = interleave_w13_up_gate_for_flashinfer_cutedsl_sm90(
            w13_std
        ).contiguous()

    lay = compute_scratch_layout(num_tokens)
    scratch = torch.zeros(lay.total_bytes, dtype=torch.uint8, device=dev)
    out = torch.empty(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev)
    sync = torch.zeros(SYNC_STATE_U64S, dtype=torch.int64, device=dev)
    sync[3] = C.DEFAULT_DEADLINE_NS

    @cute.kernel
    def k(
        xa: Int64,
        wga: Int64,
        wsga: Int64,
        w13a: Int64,
        w2a: Int64,
        ws13a: Int64,
        ws2a: Int64,
        sc: Int64,
        oa: Int64,
        sy: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        al = cutlass.memory.SmemAllocator()
        sf = al.allocate_tensor(Float32, cute.make_layout((2048,)), byte_alignment=16)
        si = al.allocate_tensor(Int32, cute.make_layout((512,)), byte_alignment=16)
        phase = barrier_init(sy)
        run_moe_stage(
            xa,
            wga,
            wsga,
            w13a,
            w2a,
            ws13a,
            ws2a,
            sc + Int64(lay.router_logits_off),
            sc + Int64(lay.shared_gate_off),
            sc + Int64(lay.unique_experts_off),
            sc + Int64(lay.num_unique_off),
            sc + Int64(lay.slot_row_mask_off),
            sc + Int64(lay.slot_row_weight_off),
            sc + Int64(lay.moe_mid_off),
            sc + Int64(lay.moe_acc_off),
            oa,
            sy,
            phase,
            sf,
            si,
            bidx,
            tidx,
            num_tokens,
            num_blocks,
            True,
            1,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            0,
            w13_layout,
        )

    @cute.jit
    def ll(
        xa: Int64,
        wga: Int64,
        wsga: Int64,
        w13a: Int64,
        w2a: Int64,
        ws13a: Int64,
        ws2a: Int64,
        sc: Int64,
        oa: Int64,
        sy: Int64,
        st: CUstream,
    ):
        k(xa, wga, wsga, w13a, w2a, ws13a, ws2a, sc, oa, sy).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (
        Int64(x.data_ptr()),
        Int64(wg.data_ptr()),
        Int64(wsg.data_ptr()),
        Int64(w13_in.data_ptr()),
        Int64(w2.data_ptr()),
        Int64(wsh13.data_ptr()),
        Int64(wsh2.data_ptr()),
        Int64(scratch.data_ptr()),
        Int64(out.data_ptr()),
        Int64(sync.data_ptr()),
        st,
    )
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    assert sync[2].item() == 0
    torch.testing.assert_close(out.float(), ref_bf.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "tp_size,num_tokens",
    [
        (2, 1),
        (4, 1),
        (4, 4),
    ],
)
def test_sm90_moe_p2p_acc_to_bf16(tp_size: int, num_tokens: int):
    """Verify NVLink P2P FP32 AllReduce -> BF16 store used before external PLE."""
    _require_sm90_cutedsl()
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Int64

    from vllm.models.qwen4_exp.nvidia.specialized_decode.mono.stages.moe import (
        stage_moe_p2p_acc_to_bf16,
    )

    dev = torch.device("cuda")
    num_blocks = torch.cuda.get_device_properties(dev).multi_processor_count * 2
    torch.manual_seed(909 + tp_size * 17 + num_tokens)

    slot_off = 256
    peer_bufs = []
    partials = []
    for _ in range(tp_size):
        buf = torch.zeros(
            slot_off + num_tokens * C.HIDDEN * 4, dtype=torch.uint8, device=dev
        )
        part = torch.randn(num_tokens, C.HIDDEN, dtype=torch.float32, device=dev) * 0.5
        buf[slot_off:].view(torch.float32).copy_(part.view(-1))
        peer_bufs.append(buf)
        partials.append(part)

    peer_bases = torch.tensor(
        [b.data_ptr() for b in peer_bufs], dtype=torch.int64, device=dev
    )
    out = torch.empty(num_tokens, C.HIDDEN, dtype=torch.bfloat16, device=dev)
    ref = torch.stack(partials, dim=0).sum(dim=0).to(torch.bfloat16)

    @cute.kernel
    def k(pba: Int64, oa: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        stage_moe_p2p_acc_to_bf16(
            pba, Int64(slot_off), oa, bidx, tidx, num_tokens, num_blocks, tp_size
        )

    @cute.jit
    def ll(pba: Int64, oa: Int64, st: CUstream):
        k(pba, oa).launch(
            grid=(num_blocks, 1, 1),
            block=(C.THREADS, 1, 1),
            stream=st,
            min_blocks_per_mp=2,
        )

    st = CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (Int64(peer_bases.data_ptr()), Int64(out.data_ptr()), st)
    fn = cute.compile(ll, *args)
    fn(*args)
    torch.accelerator.synchronize()

    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
