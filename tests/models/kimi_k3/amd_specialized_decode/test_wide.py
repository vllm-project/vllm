# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wide KDA layer launch (``mono/wide``, 2 .. 8 requests of L rows past 16
rows: L = 8 24 .. 64, L = 6 18 .. 48, L = 5 20 .. 40) against the ops vLLM runs
for the same spec-verify step, with random
checkpoint-format weights, on eight GPUs:

- layer A, a run's first launch: AttnRes -> in_proj -> KDA (the conv and SSM
  states in vLLM's spec-decode layout) -> o_proj + reduce-scatter -> MLP AttnRes
  -> MoE front, then vLLM's routed experts (AITER) on the launch's latent and
  top-16;
- layer B, chained: its launch first runs A's MoE tail (latent all-reduce +
  RMSNorm + up_proj + the shared partials), then B's layer, gathering the
  stream's columns of every rank in-kernel (a run's last launch), then the run's
  exit (vLLM's latent-MoE tail as ops) hands back (prefix_sum, prefix_delta).

Each layer is compared on its own inputs (B on the stream A left), its MoE front
on vLLM's MLP input; the routed experts are vLLM's, on the launch's latent and
top-16 (as test_numerics compares K2's MoE on K2's own MLP input).

With ReplaySSM (``replay``) the same launches read the request's one state slot
and write the layers' rings; ``test_wide_ring_tp8_matches_full_state`` checks
them against the per-position launches, the stock ReplaySSM verify on the
launch's own in_proj output, and the commit's fold.
"""

import os
import sys
import time
from functools import partial

import pytest
import ray
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tests.models.kimi_k3.amd_specialized_decode.test_numerics import (
    COS_MIN,
    _all_reduce_fp32,
    _cos,
    _init_worker,
    _kda_reference,
    _moe_weights,
    _randn,
    _rel_l2,
    needs_gfx950,
)
from tests.utils import multi_gpu_test, multi_process_parallel

bf = torch.bfloat16
# rows a request: the tests run at each of WIDE_QS (``wide_q``); a Ray worker
# imports this module with the test's VLLM_TEST_KIMI_SD_WIDE_Q in its env
Q_ENV, WIDE_QS = "VLLM_TEST_KIMI_SD_WIDE_Q", (5, 6, 8)


def _widths(q: int) -> tuple[int, ...]:
    """The wide widths at q rows a request: 2 .. 8 requests past 16 rows."""
    return tuple(q * r for r in range(2, 9) if 16 < q * r <= 64)


# rows a request (default DSpark k = 7); AttnRes blocks before the layers
L, NB = int(os.environ.get(Q_ENV, "8")), 4
WIDTHS = _widths(L)


@pytest.fixture(params=WIDE_QS, ids=lambda q: f"q{q}")
def wide_q(request, monkeypatch: pytest.MonkeyPatch) -> int:
    """The test at q rows a request: this module's L and widths, and the env
    var the Ray workers (started after this) read them from."""
    q = request.param
    monkeypatch.setenv(Q_ENV, str(q))
    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "L", q)
    monkeypatch.setattr(mod, "WIDTHS", _widths(q))
    monkeypatch.setattr(mod, "DSA_WIDTHS", _widths(q))
    return q


def _say_q(rank: int) -> None:
    """A worker's q and widths, to check the run took the test's q."""
    assert int(os.environ.get(Q_ENV, "8")) == L, (L, os.environ.get(Q_ENV))
    if rank == 0:
        print(f"wide worker: L={L} widths={WIDTHS}", flush=True)


# the launches' (AttnRes blocks before, chained, block-write layer, a run's last):
# A (plain or writing block NB, a run's first launch), B (chained, the run's
# last; NB + 1 blocks after a writing A)
KINDS = (
    (NB, False, False, False),
    (NB, False, True, False),
    (NB, True, False, True),
    (NB + 1, True, False, True),
)


def _together() -> None:
    """Every TP rank's host gets here before any goes on."""
    from vllm.distributed import get_tp_group

    dist.barrier(group=get_tp_group().cpu_group)


_COMPILED: set = set()


def _launch_together(key) -> None:
    """Compile `key` if new, then wait for every TP rank, before a launch: a
    first launch compiling in place would leave the peers spinning on this
    rank's mailbox words past their deadline. In a graph capture nothing runs
    yet; the graph's first replay calls `_together` instead."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
        compile_build,
    )

    if torch.cuda.is_current_stream_capturing():
        return
    if key not in _COMPILED:
        compile_build(key)
        _COMPILED.add(key)
    _together()


def _wide_kda(device, rank, group, launches=2, replay=False):
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide as wd

    # vLLM's conv state: CONV_W - 1 + num_spec entries
    return wd.WideKda(
        device, rank, group, q=L, launches=launches, state_len=L + 2, kinds=KINDS,
        deadline_s=300.0, replay=replay,
    )  # fmt: skip


@needs_gfx950
@pytest.mark.parametrize("replay", [False, True])
def test_wide_builds_compile(replay: bool, wide_q: int) -> None:
    """Every wide build of the layers (a run's first launch, a block-write one,
    a chained one) at every width (WIDTHS) compiles in FlyDSL's compile-only
    mode, per position states and the ReplaySSM ring."""
    kda = _wide_kda(torch.device("cuda"), 0, None, replay=replay)
    for m in WIDTHS:
        for nvb, t1, write, gather in kda.variants():
            kda.compile(m, nvb, t1, write, 1e-5, 1e-5, gather)


def _stream(device, S):
    g = torch.Generator(device=device).manual_seed(5)  # replicated
    return {
        "prefix": _randn(g, S, 7168, scale=2.0),
        "delta": _randn(g, S, 7168, scale=0.5),
        "blocks": _randn(g, S, 8, 7168, scale=2.0),
    }


def _layer(rank, device, S, seed):
    """One KDA layer's weights and states (TP-sharded ones differ by rank)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.k3.kda import (
        HD,
        HIDDEN,
        NH,
        NPROJ,
        PROJ,
        QKV,
    )

    gc = torch.Generator(device=device).manual_seed(1000 * seed + 1)
    gr = torch.Generator(device=device).manual_seed(1000 * seed + 100 + rank)
    f32 = torch.float32
    R, slots, sl = S // L, S + 4, L + 2

    def norm_w(g, n):
        return (1 + _randn(g, n, scale=0.1, dtype=f32)).to(bf)

    w = {
        "ares_nw": norm_w(gc, HIDDEN),
        "ares_qk": _randn(gc, HIDDEN, scale=0.05),
        "in_nw": norm_w(gc, HIDDEN),
        "mlp_nw": norm_w(gc, HIDDEN),
        "mlp_qk": _randn(gc, HIDDEN, scale=0.05),
        "post_ln": norm_w(gc, HIDDEN),
        "w_in": _randn(gr, NPROJ, HIDDEN, scale=0.02),
        "w_fb": _randn(gr, PROJ, HD, scale=0.08),
        "conv_w": _randn(gr, QKV, 4, scale=0.4, dtype=f32),
        "a_log": _randn(gr, NH, scale=0.5, dtype=f32),
        "dt_bias": _randn(gr, PROJ, scale=0.5, dtype=f32),
        "on_w": norm_w(gr, HD),
        "w_o": _randn(gr, HIDDEN, PROJ, scale=0.02),
    }
    w["w_in"][NPROJ - 4 :].zero_()
    # vLLM packs a layer's conv and SSM state in one padded page: strided slots
    pad = _randn(gr, slots, NH * HD * HD + 24576, scale=0.05, dtype=f32)
    w["rstate"] = pad[:, : NH * HD * HD].view(slots, NH, HD, HD)
    conv = _randn(gr, slots, QKV * sl + 4096)[:, : QKV * sl]
    w["conv_state"] = conv.view(slots, sl, QKV).transpose(-1, -2)
    # the step's requests: each KV cache group (seed) has its own state slots
    # (slots 3 .., in another order a group) and accepted counts
    idx = torch.arange(3, 3 + S, dtype=torch.int32, device=device)
    w["st_idx"] = (idx if seed % 2 else idx.flip(0)).view(R, L).contiguous()
    w["num_acc"] = torch.tensor(
        [1 + (2 + seed + r) % L for r in range(R)], dtype=torch.int32, device=device
    )
    return w


def _reference(prefix, delta, blocks, lw, S, nb=NB, write=False):
    """vLLM's layer on (prefix_sum, prefix_delta) up to the MoE's input: K1's
    reference ops, o_proj + all-reduce, the MLP AttnRes. `write`: a block-write
    layer (block nb := the stream entering it; the prefix restarts at the
    attention output, the MLP AttnRes reads nb + 1 blocks)."""
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

    ref = _kda_reference(
        {**lw, "prefix": prefix, "delta": delta, "blocks": blocks},
        nb, S, L, nb if write else -1,
    )  # fmt: skip
    attn = _all_reduce_fp32(F.linear(ref["core"], lw["w_o"]))
    p1 = attn.clone() if write else ref["prefix"].clone()
    x = attn_res(
        p1, None if write else attn, ref["blocks"], lw["mlp_nw"], lw["mlp_qk"],
        lw["post_ln"], nb + int(write), -1, 1e-5, 1e-5,
    )  # fmt: skip
    return {**ref, "p1": p1, "x": x}


def _experts(mw):
    """The routed experts as KimiMoE's decode runs them (AITER's MXFP4 MoE)."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    def run(lat, wts, ids):
        return fused_moe(
            lat, mw["w13"], mw["w2"], wts, ids, None, ActivationType.Situv2,
            QuantType.per_1x32, False, mw["w13s"], mw["w2s"], None, None, dtype=bf,
            gate_mode="separated", beta=4.0, linear_beta=25.0,
        )  # fmt: skip

    return run


def _norm(mw):
    def run(x):
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        return (x * mw["ln_w"].float()).to(bf)

    return run


def _weights(lw, mw, rank, chained: bool, nvb=NB, write=False):
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide as wd

    def cw(nw, qk):
        return (nw.float() * qk.float()).contiguous()

    bias = mw["bias"].float()
    if chained:  # the previous layer's latent norm weight, for its MoE tail
        bias = torch.cat([bias, mw["ln_w"].float()])
    return wd.WideWeights(
        nvb=nvb, write=write, eps=1e-5, eps_n=1e-5, w_ip=lw["w_in"],
        cw_a=cw(lw["ares_nw"], lw["ares_qk"]), w_in=lw["in_nw"], wo=lw["w_o"],
        cw_m=cw(lw["mlp_nw"], lw["mlp_qk"]), w_ln=lw["post_ln"], wf=mw["wf"],
        bias=bias.contiguous(), w_sd=mw["w_sd"], w_fb=lw["w_fb"],
        conv_w=lw["conv_w"], a_log=lw["a_log"], dt_bias=lw["dt_bias"],
        on_w=lw["on_w"], experts=_experts(mw), norm=_norm(mw),
        w_up=mw["w_up_shard"], w_up_prev=mw["w_up_shard"] if chained else None,
    )  # fmt: skip


def _gather_cols(t):
    outs = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(outs, t)
    return torch.cat(outs, dim=-1)


def _front(p, x, mw, lat, w, ids, sh):
    """The launch's MoE front against vLLM's ops on the reference MLP input x:
    the experts' latent, the shared experts' partial, the top-16 (the rows routed
    alike; a top-16 of 896 flips where the 16th and 17th keys are closer than
    bf16 rounding) and its weights."""
    from tests.models.kimi_k3.amd_specialized_decode.test_numerics import _situ
    from vllm.models.kimi_k3.amd.specialized_decode.mono.stages.moe import SI

    sig = torch.sigmoid(torch.mm(x.float(), mw["w_gate"].float().t()))
    ids_ref = torch.topk(sig + mw["bias"], 16, dim=-1, sorted=True).indices
    w_ref = sig.gather(-1, ids_ref)
    w_ref = w_ref / w_ref.sum(-1, keepdim=True)
    gu = F.linear(x, mw["w_sgu"])
    sh_ref = F.linear(_situ(gu[:, :SI], gu[:, SI:]), mw["w_sd"])
    ids_s, order = torch.sort(ids.long(), -1)
    same = (ids_s == torch.sort(ids_ref, -1).values).all(-1)
    w_ref_s = w_ref.gather(-1, torch.sort(ids_ref, -1).indices)
    return {
        f"{p}.lat": _rel_l2(lat, F.linear(x, mw["w_ld"])),
        f"{p}.sh": _rel_l2(sh, sh_ref),
        f"{p}.route": same.float().mean().item(),
        f"{p}.w": _rel_l2(w.gather(-1, order)[same], w_ref_s[same]),
    }


def _host_tail(latp, sh, mw, cols):
    """vLLM's latent-MoE tail (``_shard_up_proj_tail``) on a launch's partials."""
    lat = _norm(mw)(_all_reduce_fp32(latp))
    sh[:, cols] = (sh[:, cols].float() + lat.float() @ mw["w_up_shard"].float().t()).to(
        bf
    )
    return _all_reduce_fp32(sh)


def _layer_errs(p, ref, core, cs, rs, prefix, cols=slice(None)):
    """`prefix`: the stream after the layer's attention (`cols` of it)."""
    return {
        f"{p}.core.cos": _cos(core, ref["core"]),
        f"{p}.conv": _rel_l2(cs, ref["conv_state"]),
        f"{p}.rstate": _rel_l2(rs, ref["rstate"]),
        f"{p}.prefix": _rel_l2(prefix, ref["p1"][:, cols]),
    }


@ray.remote(num_gpus=1, max_calls=1)
def _wide_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)
    _say_q(rank)
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.common import guard
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide as wd

    mw = _moe_weights(rank, device)
    # the MoE front weights as the wide runtime lays them out: one tensor, the
    # router / latent down / shared gate_up its row views (the references read them)
    front = [mw["w_gate"], mw["w_ld"], mw["w_sgu"]]
    mw["wf"], (mw["w_gate"], mw["w_ld"], mw["w_sgu"]) = wd.merge_rows(front)
    again, _ = wd.merge_rows([mw["w_gate"], mw["w_ld"], mw["w_sgu"]])
    assert again.data_ptr() == mw["wf"].data_ptr() and again.shape == mw["wf"].shape
    kda = _wide_kda(device, rank, get_tp_group().cpu_group)
    cols = kda.cols
    for S, write in [(s, w) for s in WIDTHS for w in (False, True)]:
        for nvb, t1, wr, g in kda.variants():
            kda.compile(S, nvb, t1, wr, 1e-5, 1e-5, g)
        st = _stream(device, S)
        blocks = st["blocks"].clone()  # vLLM's bank: A's block lands in it
        la, lb = _layer(rank, device, S, 1), _layer(rank, device, S, 2)
        nb_b = NB + int(write)
        wa = _weights(la, mw, rank, False, NB, write)
        wb = _weights(lb, mw, rank, True, nb_b)

        cs_a, rs_a = la["conv_state"].clone(), la["rstate"].clone()
        cs_b, rs_b = lb["conv_state"].clone(), lb["rstate"].clone()
        # A and B in two KV cache groups
        tab_a = kda.kda_table(S, ("a", write), wa, cs_a, rs_a, 0)
        tab_b = kda.kda_table(S, ("b", write), wb, cs_b, rs_b, 1)
        b = kda.ensure(S)
        epoch = int(kda.epoch[0])
        kda.step_begin(
            S, [(la["st_idx"], la["num_acc"]), (lb["st_idx"], lb["num_acc"])]
        )
        kda.enter(S, st["prefix"], blocks, st["delta"], NB, write=write)
        torch.accelerator.synchronize()
        # the entry's columns: the stream's, rounded as vLLM's add; the step's
        # first entry bumped the epoch
        mid_a = (st["prefix"] + st["delta"])[:, cols]
        assert torch.equal(b["mid"], mid_a) and torch.equal(
            b["bank"][:, :NB], blocks[:, :NB, cols]
        )
        assert int(kda.epoch[0]) == epoch + 1
        _together()
        kda.launch(S, 0, wa, tab_a, t1=False)
        core_a = b["core"].clone()
        pout_a = b["pout"][b["ping"]].clone()
        ids_a = b["ids"].clone()
        lat_a, w_a = b["lat"].clone(), b["w"].clone()
        latp_a, sh_a = b["moe"].clone(), b["sh"][b["ping"]].clone()
        # the column bank's block NB (written in-kernel) is vLLM's block NB
        bank_a = _gather_cols(b["bank"][:, NB].contiguous()) if write else None
        kda.launch(S, 1, wb, tab_b, t1=True, gather=True)
        mid_b = b["mid"].clone()
        core_b = b["core"].clone()
        pout_b = b["pout"][b["ping"]].clone()
        ids_b, lat_b, w_b = b["ids"].clone(), b["lat"].clone(), b["w"].clone()
        latp_b, sh_b = b["moe"].clone(), b["sh"][b["ping"]].clone()
        prefix, delta = kda.exit(S, wb, _all_reduce_fp32)
        torch.accelerator.synchronize()
        words = kda.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1]
        assert not words.any(), words.tolist()

        # Each layer against vLLM's ops on its own inputs. The routed experts are
        # vLLM's (AITER's MXFP4 MoE, whose per-1x32 rounding turns a 0.5 % input
        # difference into ~12 %): they run on the launch's latent and top-16, the
        # launch's front is checked against vLLM's ops on vLLM's MLP input.
        ref_a = _reference(
            st["prefix"], st["delta"], st["blocks"], la, S, NB, write
        )
        errs = _layer_errs("a", ref_a, core_a, cs_a, rs_a, pout_a, cols)
        errs.update(_front("a", ref_a["x"], mw, lat_a, w_a, ids_a, sh_a))
        # vLLM's bank after A (a block-write A: block NB, the stream entering A)
        errs["a.blocks"] = _rel_l2(blocks, ref_a["blocks"])
        if write:
            errs["a.bank"] = _rel_l2(bank_a, blocks[:, NB])
        # layer B on the stream A left: its prefix (gathered) and A's MoE output
        # (vLLM's tail on A's partials), which B's launch computed in-kernel
        p1_a = _gather_cols(pout_a)
        moe_a = _host_tail(latp_a, sh_a.clone(), mw, cols)
        errs["b.mid"] = _rel_l2(mid_b, (p1_a + moe_a)[:, cols])
        ref_b = _reference(p1_a, moe_a, ref_a["blocks"], lb, S, nb_b)
        errs.update(_layer_errs("b", ref_b, core_b, cs_b, rs_b, prefix))
        errs.update(_front("b", ref_b["x"], mw, lat_b, w_b, ids_b, sh_b))
        # the run's exit: vLLM's tail on B's partials; the stream B's launch
        # gathered, every rank's columns as they left the launch
        errs["b.moe"] = _rel_l2(delta, _host_tail(latp_b, sh_b.clone(), mw, cols))
        errs["b.gather"] = float(torch.equal(prefix, _gather_cols(pout_b)))
        if rank == 0:
            print(
                f"WIDE S={S} write={int(write)} "
                + " ".join(f"{k}={v:.6f}" for k, v in errs.items()),
                flush=True,
            )
        for p in "ab":
            # the in_proj / o_proj / latent up K slices merge in bf16 (sgl-amd-mono's
            # linbf), so the states carry a few bf16 ulps more than K1's
            assert errs[f"{p}.core.cos"] > COS_MIN, errs
            assert errs[f"{p}.conv"] < 5e-3 and errs[f"{p}.rstate"] < 2e-2, errs
            # a block-write A's prefix restarts at its attention output: core's
            # error undiluted by the stream (sgl-amd-mono's bound: 3e-2)
            assert errs[f"{p}.prefix"] < (3e-2 if p == "a" and write else 1e-2), errs
            assert errs[f"{p}.lat"] < 2e-2 and errs[f"{p}.sh"] < 2e-2, errs
            assert errs[f"{p}.route"] >= 0.75 and errs[f"{p}.w"] < 1e-3, errs
        assert errs["a.blocks"] < 1e-2, errs
        # the launch's column bank and vLLM's bank hold the same block
        assert not write or errs["a.bank"] == 0.0, errs
        assert errs["b.mid"] < 1e-2 and errs["b.moe"] < 1e-2, errs
        assert errs["b.gather"] == 1.0, errs
        outs = [torch.empty_like(delta) for _ in range(tp_size)]
        dist.all_gather(outs, delta)
        assert all(torch.equal(outs[0], o) for o in outs), "ranks disagree"


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_wide_kda_layers_tp8_match_vllm_ops(
    monkeypatch: pytest.MonkeyPatch, wide_q: int
) -> None:
    multi_process_parallel(monkeypatch, 8, 1, _wide_worker)


# ---------------------------------------------------------------- ReplaySSM


def _launch_proj(b, S, nvb, write):
    """A launch's in_proj output as its KDA stage read it (f32 [S, NPROJ] of
    bf16 values): the value words of the scratch region "proj"'s tagged pairs."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide import layer as lay
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.k3.kda import NPROJ
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide as wd

    pl = lay.plan(S, wd.layer_cfg(S, L), L, nvb, nvb + int(write), wd.NF)[0]
    off = pl.scratch_offsets[0]["proj"]
    pairs = b["scratch"][off : off + S * NPROJ * 8].view(torch.int32)
    return pairs.view(S, NPROJ, 2)[..., 0].contiguous().view(torch.float32)


def _run_ab(kda, S, st, la, lb, wa, wb, write, metas, rings=(None, None)):
    """Layer A (a run's first launch), B (chained) and the run's exit on copies
    of the layers' states; `metas`: A's and B's (state slots, accepted counts),
    `rings`: their ReplaySSM rings (a replay `kda`)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.common import guard

    b = kda.ensure(S)
    blocks = st["blocks"].clone()
    o = {
        "cs_a": la["conv_state"].clone(),
        "rs_a": la["rstate"].clone(),
        "cs_b": lb["conv_state"].clone(),
        "rs_b": lb["rstate"].clone(),
    }
    tab_a = kda.kda_table(S, ("ra", write), wa, o["cs_a"], o["rs_a"], 0, rings[0])
    tab_b = kda.kda_table(S, ("rb", write), wb, o["cs_b"], o["rs_b"], 1, rings[1])
    kda.step_begin(S, metas)
    kda.enter(S, st["prefix"], blocks, st["delta"], NB, write=write)
    torch.accelerator.synchronize()
    _together()
    kda.launch(S, 0, wa, tab_a, t1=False)
    o["core_a"] = b["core"].clone()
    o["proj_a"] = _launch_proj(b, S, NB, write)
    kda.launch(S, 1, wb, tab_b, t1=True, gather=True)
    o["core_b"] = b["core"].clone()
    o["proj_b"] = _launch_proj(b, S, NB + int(write), False)
    o["prefix"], o["delta"] = kda.exit(S, wb, _all_reduce_fp32)
    assert torch.equal(o["prefix"], _gather_cols(b["pout"][b["ping"]]))
    torch.accelerator.synchronize()
    words = kda.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1]
    assert not words.any(), words.tolist()
    return o


def _stock_verify(proj, lw, st, S):
    """vLLM's stock spec verify (``amd/kda.py``: causal_conv1d_update, then
    fused_recurrent_kda, then the gated norm) on a launch's in_proj output and
    the layer's states before it, one accepted token a request. `st` [R, 1]:
    ReplaySSM, returns (its ring, its output); [R, L]: per-position states,
    returns (the recurrent states after it, its output)."""
    from einops import rearrange

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.models.kimi_k3.amd.ops.kda_replayssm import KDAReplaySSMRing
    from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.k3.kda import (
        HD,
        NH,
        PROJ,
        QKV,
    )
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    R, dev = S // L, proj.device
    p = proj.to(bf)
    mixed_qkv, g2, f_a, beta = p.split([QKV, PROJ, HD, NH + 4], dim=-1)[:4]
    g1 = F.linear(f_a, lw["w_fb"])
    qsl = torch.arange(0, S + 1, L, dtype=torch.int32, device=dev)
    ones = torch.ones(R, dtype=torch.int32, device=dev)
    conv = causal_conv1d_update(
        mixed_qkv.contiguous(), lw["conv_state"].clone(), lw["conv_w"], None,
        activation="silu", conv_state_indices=st[:, 0].contiguous(),
        num_accepted_tokens=ones, query_start_loc=qsl, max_query_len=L,
        validate_data=False, out=torch.empty_like(mixed_qkv),
    )  # fmt: skip
    q, k, v = (
        rearrange(t, "n (h d) -> 1 n h d", d=HD) for t in conv.split(PROJ, dim=-1)
    )
    ring = KDAReplaySSMRing.allocate(R, NH, L, HD, bf, dev) if st.size(1) == 1 else None
    rstate = lw["rstate"].clone()
    core = torch.empty(1, S, NH, HD, dtype=bf, device=dev)
    fused_recurrent_kda(
        q=q, k=k, v=v, raw_g=rearrange(g1, "n (h d) -> 1 n h d", d=HD),
        raw_beta=beta[:, :NH].unsqueeze(0), A_log=lw["a_log"],
        dt_bias=lw["dt_bias"], lower_bound=-5.0, initial_state=rstate,
        cu_seqlens=qsl, ssm_state_indices=st, num_accepted_tokens=ones,
        uniform_sequence_length=L, out=core, ring=ring,
    )  # fmt: skip
    with set_current_vllm_config(VllmConfig()):
        norm = FusedRMSNormGated(HD, activation="sigmoid").cuda()
    norm.weight.data = lw["on_w"].clone()
    out = norm.forward_cuda(core, rearrange(g2, "n (h d) -> 1 n h d", d=HD))
    return (rstate if ring is None else ring), out.reshape(S, PROJ)


def _fold(cs, rs, ring, st1, accepted, S):
    """vLLM's ReplaySSM commit of one layer: the accepted positions folded into
    the state, the conv state compacted (in place)."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.models.kimi_k3.amd.ops.kda_replayssm import KDAReplaySSMCommitContext

    page = cs if is_conv_state_dim_first() else cs.transpose(-1, -2)
    layer = SimpleNamespace(kv_cache=(page, rs), replayssm_ring=ring)
    ctx = KDAReplaySSMCommitContext.create(
        [layer], spec_query_len=L, max_num_reqs=S // L
    )
    qsl = torch.arange(0, S + 1, L, dtype=torch.int32, device=rs.device)
    ctx.commit(accepted, st1[:, 0].contiguous(), qsl)


@ray.remote(num_gpus=1, max_calls=1)
def _ring_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)
    _say_q(rank)
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.ops.kda_replayssm import KDAReplaySSMRing
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.k3.kda import (
        HD,
        HIDDEN as H,
        NH,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide as wd

    mw = _moe_weights(rank, device)
    front = [mw["w_gate"], mw["w_ld"], mw["w_sgu"]]
    mw["wf"], (mw["w_gate"], mw["w_ld"], mw["w_sgu"]) = wd.merge_rows(front)
    group = get_tp_group().cpu_group
    full_kda = _wide_kda(device, rank, group)
    ring_kda = _wide_kda(device, rank, group, replay=True)
    for S, write in [(s, w) for s in WIDTHS for w in (False, True)]:
        R = S // L
        # a FULL graph pads whole requests: at the widest width the last one has
        # the null slot
        live = R - 1 if WIDTHS[-1] == S else R
        for kda in (full_kda, ring_kda):
            for nvb, t1, wr, g in kda.variants():
                kda.compile(S, nvb, t1, wr, 1e-5, 1e-5, g)
        st = _stream(device, S)
        la, lb = _layer(rank, device, S, 1), _layer(rank, device, S, 2)
        # in_proj's K slices merge by bf16 atomic adds in arrival order; A's
        # weight in the first slice only (the others add exact zeros) gives both
        # runs A's same in_proj output, so they compare bit for bit. B starts from
        # A's MoE tail, whose merges round differently from run to run.
        la["w_in"][:, H // wd.layer_cfg(S, L).inp.ks :] = 0
        nb_b = NB + int(write)
        wa = _weights(la, mw, rank, False, NB, write)
        wb = _weights(lb, mw, rank, True, nb_b)
        ones = torch.ones(R, dtype=torch.int32, device=device)
        # ReplaySSM's slots: column 0 of the per-position ones (the slot a
        # per-position verify with one accepted token reads)
        st_full = {"a": la["st_idx"].clone(), "b": lb["st_idx"].clone()}
        for t in st_full.values():
            t[live:] = 0
        st1 = {p: t[:, :1].contiguous() for p, t in st_full.items()}
        # one spare ring row: the launches write rows < R only
        rings = {
            p: KDAReplaySSMRing.allocate(R + 1, NH, L, HD, bf, device) for p in "ab"
        }

        full = _run_ab(
            full_kda, S, st, la, lb, wa, wb, write,
            [(st_full["a"], ones), (st_full["b"], ones)],
        )  # fmt: skip
        rep = _run_ab(
            ring_kda, S, st, la, lb, wa, wb, write,
            [(st1["a"], ones), (st1["b"], ones)], (rings["a"], rings["b"]),
        )  # fmt: skip

        g = torch.Generator().manual_seed(S + int(write))
        accepted = torch.randint(1, L + 1, (R,), generator=g).to(torch.int32)
        accepted[0] = L
        accepted = accepted.to(device)
        errs = {"a.same_proj": float(torch.equal(rep["proj_a"], full["proj_a"]))}
        for p, lw in (("a", la), ("b", lb)):
            ring, s1, n = rings[p], st1[p], live
            core_r, cs_r = rep[f"core_{p}"], rep[f"cs_{p}"]
            # the committed states are read only, the spare ring row untouched
            torch.testing.assert_close(rep[f"rs_{p}"], lw["rstate"], atol=0, rtol=0)
            assert not ring.kd[R:].any() and not ring.v[R:].any()
            assert not ring.beta[R:].any()
            # the per-position launch (B: other inputs, printed only)
            errs[f"{p}.core_vs_full"] = _rel_l2(core_r, full[f"core_{p}"])
            if p == "a":
                errs["a.core_equal"] = float(torch.equal(core_r, full["core_a"]))
                errs["a.conv_equal"] = float(torch.equal(cs_r, full["cs_a"]))

            # the stock verify on this launch's in_proj output: its ring and output
            # (ReplaySSM), its per-position states
            ref, out = _stock_verify(rep[f"proj_{p}"], lw, s1, S)
            ref_rs, _ = _stock_verify(rep[f"proj_{p}"], lw, st_full[p], S)
            errs[f"{p}.ring.k"] = _rel_l2(ring.kd[:n, ..., :HD], ref.kd[:n, ..., :HD])
            errs[f"{p}.ring.decay"] = _rel_l2(
                ring.kd[:n, ..., HD:], ref.kd[:n, ..., HD:]
            )
            errs[f"{p}.ring.v"] = _rel_l2(ring.v[:n], ref.v[:n])
            errs[f"{p}.ring.beta"] = _rel_l2(ring.beta[:n], ref.beta[:n])
            errs[f"{p}.stock.cos"] = _cos(core_r[: n * L], out[: n * L])

            # the commit: the folded state == the state at the last accepted
            # position (A: the per-position launch's; both: the stock verify's),
            # the conv state compacted from the launch's
            cs_pre = cs_r.clone()
            _fold(cs_r, rep[f"rs_{p}"], ring, s1, accepted, S)
            torch.accelerator.synchronize()
            fold, fold_stock = [], []
            for r in range(n):
                k = int(accepted[r])
                slot, want = int(s1[r, 0]), int(st_full[p][r, k - 1])
                got = rep[f"rs_{p}"][slot]
                fold.append(_rel_l2(got, full[f"rs_{p}"][want]))
                fold_stock.append(_rel_l2(got, ref_rs[want]))
                torch.testing.assert_close(
                    cs_r[slot, :, :3], cs_pre[slot, :, k - 1 : k + 2], atol=0, rtol=0
                )
            errs[f"{p}.fold_vs_full"] = max(fold)
            errs[f"{p}.fold_vs_stock"] = max(fold_stock)
        errs["delta_vs_full"] = _rel_l2(rep["delta"], full["delta"])
        if rank == 0:
            print(
                f"WIDE-RING S={S} write={int(write)} "
                + " ".join(f"{k}={v:.3g}" for k, v in errs.items()),
                flush=True,
            )
        # A: the same in_proj output, so the same recurrence and conv state bit
        # for bit; the fold differs by the K reduction order only (K1's bound)
        assert errs["a.same_proj"] == 1.0, errs
        assert errs["a.core_equal"] == 1.0 and errs["a.conv_equal"] == 1.0, errs
        assert errs["a.fold_vs_full"] < 1e-5, errs
        for p in "ab":
            # the stock conv / f_b GEMM / l2norm / exp round alike or by an ulp
            for t in ("k", "decay", "v"):
                assert errs[f"{p}.ring.{t}"] < 1e-4, errs
            assert errs[f"{p}.ring.beta"] < 1e-6, errs
            assert errs[f"{p}.stock.cos"] > COS_MIN, errs
            # the stock verify's states follow its own k / decay / v (an ulp off
            # where its conv rounds differently: ~3e-4 for a flipped v)
            assert errs[f"{p}.fold_vs_stock"] < 1e-3, errs
    if rank == 0:
        time.sleep(2)  # Ray forwards a worker's last lines after it returns


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_wide_ring_tp8_matches_full_state(
    monkeypatch: pytest.MonkeyPatch, wide_q: int
) -> None:
    """The ReplaySSM wide launches (A plain or block-write, B chained; every
    width (WIDTHS), a padded request at the widest): the states untouched; A (the same
    in_proj output in both runs) bit for bit the per-position launch's outputs and
    conv state; A and B's ring as the stock ReplaySSM verify records it on the
    launch's in_proj output, and the commit's fold equal to the per-position
    state at the last accepted position (A's launch's, the stock verify's)."""
    multi_process_parallel(monkeypatch, 8, 1, _ring_worker)


def test_merge_front_keeps_one_front_pair_copy() -> None:
    """KimiMoE's front pair (router + latent down as one GEMM weight, its own
    concatenation) reads the merged MoE front's first rows after `merge_front`."""
    from types import SimpleNamespace

    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide as wd

    def param(rows, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.nn.Parameter(
            torch.randn(rows, 16, generator=g).to(bf), requires_grad=False
        )

    gate, down, gate_up = param(4, 1), param(6, 2), param(8, 3)
    pair = torch.cat([gate.data, down.data])
    gate.data, down.data = pair[:4], pair[4:]
    mlp = SimpleNamespace(
        gate=SimpleNamespace(weight=gate),
        routed_expert_down_proj=SimpleNamespace(weight=down),
        shared_experts=SimpleNamespace(gate_up_proj=SimpleNamespace(weight=gate_up)),
        _front_pair_weight=pair,
    )
    want = torch.cat([pair, gate_up.data])
    merged, copied = wd.merge_front(mlp)
    assert copied and torch.equal(merged, want)
    assert gate.data_ptr() == mlp._front_pair_weight.data_ptr() == merged.data_ptr()
    assert torch.equal(mlp._front_pair_weight, pair)


# ---------------------------------------------------------------- a DSA layer
# between two runs (``dsa.WideDsaLayer``): dsa_front + K2 on what a run's exit
# hands over, the next run's entry on K2's prefix and MoE output

DSA_CTXS = (1000, 5000, 8000, 2600, 300, 9000, 2047, 17000)  # a request's tokens
DSA_LAYER = 7
# the DSA layer's wide widths (L-row requests)
DSA_WIDTHS = WIDTHS
# block-table columns past the longest request: the table wider than the
# front's max_pages (--prefix-match-unit 1280: 16400 vs 16384 at 1M tokens)
DSA_PAD = 160


def _dsa_keys(runner, S):
    """The DSA layer's front and K2 builds at S rows of L-row requests."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
        dsa_attn,
        dsa_front,
    )

    p = dsa_attn.splits_for(S)
    pages = -(-(max(DSA_CTXS[: S // L]) + S) // 8192) * 128
    front = dsa_front.DsaFrontBuild(
        tokens=S, nblocks=NB, delta=True, max_pages=pages, qlen=L
    )
    dk = dsa_attn.DsaAttnBuild(
        tokens=S, splits=p, chunk=dsa_attn.TOPK // p, fold=True, standalone=False,
        qlen=L,
    )  # fmt: skip
    key = k2.K2Build(
        tokens=S, nblocks=NB, m1b_qlen=S, m1b_ranks=1, m1b_off=runner.mla_post_off,
        m1b_splits=p, dsa=2, dsa_p=p, dsa_fold=True, dsa_qlen=L, uv_bf16=True,
    )  # fmt: skip
    assert k2.dsa_build(key) == dk
    return front, dk, key, pages


def _front_only(key):
    """`key` up to the MoE front (vLLM's routed experts after the launch)."""
    from dataclasses import replace

    return replace(key, experts=False)


def _dsa_layer(rank, device, S, seed):
    """A DSA layer's weights (this rank's 12 heads differ by rank) and the
    step's paged caches (replicated): S // L requests of L new rows."""
    from tests.models.kimi_k3.amd_specialized_decode.test_numerics import (
        _dsa_multi_cache,
    )

    gc = torch.Generator(device=device).manual_seed(1000 * seed + 1)
    gr = torch.Generator(device=device).manual_seed(1000 * seed + 100 + rank)
    H = 7168

    def norm_w(g, n):
        return (1 + _randn(g, n, scale=0.1, dtype=torch.float32)).to(bf)

    w = {
        "ares_nw": norm_w(gc, H),
        "ares_qk": _randn(gc, H, scale=0.05),
        "in_nw": norm_w(gc, H),
        "mlp_nw": norm_w(gc, H),
        "mlp_qk": _randn(gc, H, scale=0.05),
        "post_ln": norm_w(gc, H),
        "w_qkv": _randn(gc, 2112, H, scale=0.02),
        "q_nw": norm_w(gc, 1536),
        "kv_nw": norm_w(gc, 512),
        "w_wk": _randn(gc, 128, H, scale=0.02),
        "w_wv": _randn(gc, 32, H, scale=0.02),
        "w_iq": _randn(gc, 4096, 1536, scale=0.03),
        "ln_w": norm_w(gc, 128),
        "ln_b": _randn(gc, 128, scale=0.1),
        "w_g": _randn(gr, 1536, H, scale=0.02),
        "w_qb": _randn(gr, 2304, 1536, scale=0.03),
        "w_uk_t": _randn(gr, 12, 128, 512, scale=0.05),
        "w_v": _randn(gr, 12, 128, 512, scale=0.05),  # W_UV [heads, v, kv_lora]
        "w_o": _randn(gr, H, 1536, scale=0.02),
    }
    w["w_uk"] = w["w_uk_t"].transpose(1, 2).contiguous()
    w["cache"] = _dsa_multi_cache(gc, DSA_CTXS[: S // L], L, pad=DSA_PAD)
    return w


def _dsa_bufs(front, S, pages, device):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_front

    u8, f32 = torch.uint8, torch.float32

    def z(*shape, dt=bf):
        return torch.zeros(*shape, dtype=dt, device=device)

    return {
        "scratch": z(dsa_front.scratch_bytes(front), dt=u8),
        "pay": z(S, 32, 64, dt=u8),
        "sc": z(S, 256, dt=u8),
        "iw": z(S, 32, dt=f32),
        "topk": torch.full((S, 2048), -7, dtype=torch.int32, device=device),
        "scores": z(S * pages * 64 + 16384, dt=f32)[: S * pages * 64].view(
            S, pages * 64
        ),
        "q": z(S, 12, 576),
        "gate": z(S, 1536),
    }


def _dsa_front_launch(runner, front, w, b, prefix, delta, blocks):
    """`dsa.DsaFront.launch`'s kernel call: AttnRes, the query and KV prologue,
    the indexer's scores and top-k of every request on its block-table row."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_front

    _, kv, idx, bt, slots, ends = w["cache"]
    dsa_front.dsa_front(
        front, prefix=prefix, delta=delta, blocks=blocks, ares_nw=w["ares_nw"],
        ares_qk=w["ares_qk"], in_nw=w["in_nw"], w_qkv=w["w_qkv"], w_g=w["w_g"],
        w_wk=w["w_wk"], w_wv=w["w_wv"], q_nw=w["q_nw"], kv_nw=w["kv_nw"],
        w_qb=w["w_qb"], w_iq=w["w_iq"], w_uk=w["w_uk"], ln_w=w["ln_w"],
        ln_b=w["ln_b"], kv_cache=kv, idx_cache=idx, slots=slots, islots=slots,
        gate_out=b["gate"], q_out=b["q"], iq_pay=b["pay"], iq_sc=b["sc"],
        iq_w=b["iw"], idx_bt=bt, row_ends=ends, scores=b["scores"],
        topk_out=b["topk"], scratch=b["scratch"], layer=DSA_LAYER,
        epoch=runner.epoch, health=runner.health, alarm=runner.alarm,
    )  # fmt: skip


def _dsa_k2_inputs(dk, w, b, S):
    """`dsa.dsa_inputs` and M1b's inputs on the test's metadata: the split
    partials, every row's top-k bound (min(seq_len, 2048)), a request a
    block-table row."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    _, kv, _, bt, _, ends = w["cache"]
    dev = ends.device
    so, sl = dsa_attn.partial_shapes(dk)
    po = torch.empty(so, dtype=bf, device=dev)
    pl = torch.empty(sl, dtype=torch.float32, device=dev)
    rows = dsa_attn.kv_rows(kv, 64)
    pitch = flat_kv_row_view(kv.view(torch.uint8), 64)[1]
    n_t = ends.clamp(max=dsa_attn.TOPK).int()
    iptr = torch.cat([n_t.new_zeros(1), n_t.cumsum(0).int()]).int()
    dsa_in = dict(
        q=b["q"], kv=rows, iptr=iptr, scale=192**-0.5, topk=b["topk"], bt=bt,
        bsr=pitch, bs=64,
    )  # fmt: skip
    m1b_in = dict(
        o=po[0],
        lse=pl[0],
        seq_lens=ends.view(-1, L)[:, -1].contiguous(),
        qsl=torch.arange(0, S + 1, L, dtype=torch.int32, device=dev),
        w_v=w["w_v"],
        w_v_scale=None,
        gate=b["gate"],
    )
    return dsa_in, m1b_in, rows, pitch


def _dsa_k2_launch(runner, key, w, mw, core, prefix, blocks, out, dsa_in, m1b_in,
                   front=None):  # fmt: skip
    from tests.models.kimi_k3.amd_specialized_decode.test_numerics import _moe_args
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2

    k2.k2_launch(
        key, core=core, w_o=w["w_o"], prefix=prefix, blocks=blocks,
        ares_nw=w["mlp_nw"], ares_qk=w["mlp_qk"], in_nw=w["post_ln"], out=out,
        layer=128 + DSA_LAYER, m1b_in=m1b_in, dsa_in=dsa_in, front=front,
        **_moe_args(mw), **runner.launch_args(), **runner.peer_args(),
    )  # fmt: skip


def _dsa_errs(front, w, b, mw, rank, S, p_x, d_x, blocks, p_f, core, p_k2, out,
              x_f, x_k2, rows, pitch):  # fmt: skip
    """The DSA layer against vLLM's ops, each stage on its own inputs: the
    front's stream and AttnRes, gate and query, its top-k as the stock top-k's
    set; K2's sparse attention + W_UV + gate on the front's query and top-k,
    its prefix, MLP AttnRes and MoE (on K2's own MLP input)."""
    from tests.models.kimi_k3.amd_specialized_decode.test_numerics import (
        _assert_same_topk,
        _moe_reference,
        _rms,
        _stock_topk,
    )
    from vllm.models.kimi_k3.amd.ops import fp4_indexer
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
    from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla import (
        flydsl_sparse_mla_fp8ds_fwd,
    )

    _, kv, idx, bt, _, ends = w["cache"]
    e = {}
    e["d.prefix"] = _rel_l2(p_f, (p_x.float() + d_x.float()).to(bf))
    x_ref = attn_res(
        p_x.clone(), d_x, blocks, w["ares_nw"], w["ares_qk"], w["in_nw"], NB, -1,
        1e-5, 1e-5,
    )  # fmt: skip
    e["d.x.cos"] = _cos(x_f, x_ref)
    e["d.gate"] = _rel_l2(b["gate"], torch.sigmoid(F.linear(x_f, w["w_g"])))
    qa = F.linear(x_f, w["w_qkv"])
    qb = F.linear(_rms(qa[:, :1536], w["q_nw"], 1e-5), w["w_qb"]).view(S, 12, 192)
    lat = torch.bmm(qb[..., :128].transpose(0, 1), w["w_uk_t"]).transpose(0, 1)
    e["d.q_pe"] = _rel_l2(b["q"][..., 512:], qb[..., 128:])
    e["d.q_lat"] = _rel_l2(b["q"][..., :512], lat)
    # the top-k: the stock scorer and top-k on the front's own index query
    a, n = _front_layout(front)["iq"]
    words = b["scratch"][a : a + n].view(torch.int32).view(-1, 2)[:, 0].contiguous()
    iq = words.view(bf)[: S * 4096].view(S, 32, 128).contiguous()
    starts = torch.arange(0, S + 1, L, dtype=torch.int32, device=iq.device)
    logits = fp4_indexer.score_paged(iq, idx, b["iw"], bt.contiguous(), starts, ends, L)
    _assert_same_topk(b["topk"], _stock_topk(logits, ends), logits, ends)
    # K2's attention: the stock sparse MLA on the front's query and top-k
    topk = b["topk"]
    valid = topk >= 0
    req = torch.arange(S, device=topk.device) // L
    phys = (
        bt.long()[req.unsqueeze(1), topk.clamp_min(0).long() // 64] * pitch
        + topk.long() % 64
    )
    flat = torch.cat([phys[t][valid[t]] for t in range(S)]).int()
    n_ok = valid.sum(1).int()
    ref_iptr = torch.cat([n_ok.new_zeros(1), n_ok.cumsum(0).int()]).int()
    att, _ = flydsl_sparse_mla_fp8ds_fwd(
        b["q"], rows, ref_iptr, flat, 192**-0.5, return_lse=True
    )
    want = torch.einsum("thk,hvk->thv", att.float(), w["w_v"].float())
    e["d.core"] = _rel_l2(core, want.reshape(S, 1536) * b["gate"].float())
    attn = _all_reduce_fp32(F.linear(core, w["w_o"]))
    p1 = p_f.clone()
    x_mlp = attn_res(
        p1, attn, blocks, w["mlp_nw"], w["mlp_qk"], w["post_ln"], NB, -1, 1e-5, 1e-5
    )
    e["d.p1"] = _rel_l2(p_k2, p1)
    e["d.xmlp.cos"] = _cos(x_k2, x_mlp)
    e["d.moe.cos"] = _cos(out, _moe_reference(x_k2, mw, rank))
    return e


def _front_layout(front) -> dict:
    """The front's scratch regions: name -> (byte offset, bytes)."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_front

    return dsa_front.scratch_layout(front)


def _time_us(fn, reps=20):
    """Mean device time of `fn` (all ranks together), microseconds."""
    for _ in range(3):
        fn()
    torch.accelerator.synchronize()
    _together()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(reps):
        fn()
    t1.record()
    torch.accelerator.synchronize()
    return 1000.0 * t0.elapsed_time(t1) / reps


def _stepped(runner, launch, *args, **kwargs):
    """`launch(runner, *args, **kwargs)` as a step of its own, for _time_us."""

    def once():
        runner.step_begin()
        launch(runner, *args, **kwargs)

    return once


@ray.remote(num_gpus=1, max_calls=1)
def _chain_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port) -> None:
    device = _init_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)
    _say_q(rank)
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.common import guard
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import wide as wd
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.runner import MonoRunner
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.wide import WideKda

    H = 7168
    mw = _moe_weights(rank, device)
    front = [mw["w_gate"], mw["w_ld"], mw["w_sgu"]]
    mw["wf"], (mw["w_gate"], mw["w_ld"], mw["w_sgu"]) = wd.merge_rows(front)
    group = get_tp_group().cpu_group
    # three plain KDA layers (NB blocks before each): A, B chained (the run's
    # last), C (a run of one)
    kda = WideKda(
        device, rank, group, q=L, launches=3, state_len=L + 2,
        kinds=((NB, False, False, False), (NB, True, False, True),
               (NB, False, False, True)),
        deadline_s=300.0,
    )  # fmt: skip
    runner = MonoRunner(device)
    cols = kda.cols
    for S in DSA_WIDTHS:
        for nvb, t1, wr, g in kda.variants():
            kda.compile(S, nvb, t1, wr, 1e-5, 1e-5, g)
        front, dk, key, pages = _dsa_keys(runner, S)
        st = _stream(device, S)
        blocks = st["blocks"]
        la, lb, lc = (_layer(rank, device, S, s) for s in (1, 2, 3))
        wa = _weights(la, mw, rank, False)
        wb = _weights(lb, mw, rank, True)
        wc = _weights(lc, mw, rank, False)
        cs = {k: (lw["conv_state"].clone(), lw["rstate"].clone())
              for k, lw in zip("abc", (la, lb, lc))}  # fmt: skip
        tabs = {
            k: kda.kda_table(S, ("chain", k), wt, *cs[k], g)
            for g, (k, wt) in enumerate(zip("abc", (wa, wb, wc)))
        }
        dw = _dsa_layer(rank, device, S, 4)
        bd = _dsa_bufs(front, S, pages, device)
        dsa_in, m1b_in, rows, pitch = _dsa_k2_inputs(dk, dw, bd, S)
        key_fo = _front_only(key)
        _launch_together(front)
        _launch_together(key)
        _launch_together(key_fo)
        b = kda.ensure(S)

        # the step: run A -> B (exit), the DSA layer D, run C (exit)
        kda.step_begin(S, [(lw["st_idx"], lw["num_acc"]) for lw in (la, lb, lc)])
        runner.step_begin()
        kda.enter(S, st["prefix"], blocks, st["delta"], NB)
        torch.accelerator.synchronize()
        _together()
        kda.launch(S, 0, wa, tabs["a"], t1=False)
        kda.launch(S, 1, wb, tabs["b"], t1=True, gather=True)
        latp_b, sh_b = b["moe"].clone(), b["sh"][b["ping"]].clone()
        p_x, d_x = kda.exit(S, wb, _all_reduce_fp32)
        gather_b = float(torch.equal(p_x, _gather_cols(b["pout"][b["ping"]])))
        p_x0 = p_x.clone()
        _dsa_front_launch(runner, front, dw, bd, p_x, d_x, blocks)
        torch.accelerator.synchronize()
        p_f = p_x.clone()
        xa, xn = _front_layout(front)["x"]
        x_f = bd["scratch"][xa : xa + xn].view(bf)[: S * H].view(S, H).clone()
        core = torch.empty_like(bd["gate"])
        out = torch.empty(S, H, dtype=bf, device=device)
        _dsa_k2_launch(runner, key, dw, mw, core, p_x, blocks, out, dsa_in, m1b_in)
        torch.accelerator.synchronize()
        lay = k2.scratch_layout(key)["xrow"][0]
        x_k2 = runner.scratch[lay : lay + S * H * 2].view(bf).view(S, H).clone()
        p_k2 = p_x.clone()
        kda.enter(S, p_k2, blocks, out, NB)
        kda.launch(S, 2, wc, tabs["c"], t1=False, gather=True)
        core_c = b["core"].clone()
        pout_c = b["pout"][b["ping"]].clone()
        ids_c, lat_c, w_c = b["ids"].clone(), b["lat"].clone(), b["w"].clone()
        latp_c, sh_c = b["moe"].clone(), b["sh"][b["ping"]].clone()
        prefix, delta = kda.exit(S, wc, _all_reduce_fp32)
        # the DSA layer again, K2 up to the MoE front (`WideDsaLayer` with
        # VLLM_KIMI_SD_WIDE_DSA=aiter), on the front's outputs (a new epoch)
        fo = (
            torch.zeros(S, 3584, dtype=bf, device=device),
            torch.zeros(S, 16, dtype=torch.int32, device=device),
            torch.zeros(S, 16, dtype=torch.float32, device=device),
        )
        p_fo, sh_fo = p_f.clone(), torch.empty(S, H, dtype=bf, device=device)
        runner.step_begin()
        _dsa_k2_launch(
            runner, key_fo, dw, mw, torch.empty_like(core), p_fo, blocks, sh_fo,
            dsa_in, m1b_in, front=fo,
        )  # fmt: skip
        torch.accelerator.synchronize()
        x_fo = runner.scratch[lay : lay + S * H * 2].view(bf).view(S, H).clone()
        words = kda.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1]
        assert not words.any(), words.tolist()
        assert not runner.health.any() and not runner.flags.any()

        errs = {"b.moe": _rel_l2(d_x, _host_tail(latp_b, sh_b.clone(), mw, cols))}
        errs["b.gather"] = gather_b
        errs["c.gather"] = float(torch.equal(prefix, _gather_cols(pout_c)))
        errs.update(
            _dsa_errs(
                front, dw, bd, mw, rank, S, p_x0, d_x, blocks, p_f, core, p_k2,
                out, x_f, x_k2, rows, pitch,
            )
        )  # fmt: skip
        # run C from K2's prefix_sum and MoE output, as from vLLM's layer
        ref_c = _reference(p_k2, out, blocks, lc, S, NB)
        errs.update(_layer_errs("c", ref_c, core_c, *cs["c"], pout_c, cols))
        errs.update(_front("c", ref_c["x"], mw, lat_c, w_c, ids_c, sh_c))
        errs["c.moe"] = _rel_l2(delta, _host_tail(latp_c, sh_c.clone(), mw, cols))
        errs["c.prefix_full"] = _rel_l2(prefix, ref_c["p1"])
        # the front-only K2: the same stream and MLP input, its MoE front against
        # vLLM's ops on that input, then AITER's experts on its latent and
        # top-16 and vLLM's tail against the full K2's MoE output
        errs["e.p1"] = _rel_l2(p_fo, p_k2)
        errs["e.x"] = _rel_l2(x_fo, x_k2)
        errs.update(_front("e", x_k2, mw, fo[0], fo[2], fo[1], sh_fo))
        moe_fo = _host_tail(wa.experts(fo[0], fo[2], fo[1]), sh_fo.clone(), mw, cols)
        errs["e.moe.cos"] = _cos(moe_fo, out)

        # launch times (random routing: ~all experts hit, as dummy weights)
        p_t = p_f.clone()
        k2_step = partial(_stepped, runner, _dsa_k2_launch)
        k2_args = (dw, mw, core, p_t, blocks)
        times = {
            "front": _time_us(
                _stepped(runner, _dsa_front_launch, front, dw, bd, p_t, d_x, blocks)
            ),
            "k2dsa": _time_us(k2_step(key, *k2_args, out, dsa_in, m1b_in)),
            "k2dsa_front_only": _time_us(
                k2_step(key_fo, *k2_args, sh_fo, dsa_in, m1b_in, front=fo)
            ),
            "aiter_moe": _time_us(partial(wa.experts, b["lat"], b["w"], b["ids"])),
        }
        assert not runner.health.any() and not runner.flags.any()
        if rank == 0:
            print(
                f"WIDE-DSA S={S} "
                + " ".join(f"{k}={v:.6f}" for k, v in errs.items())
                + " | us: "
                + " ".join(f"{k}={v:.1f}" for k, v in times.items()),
                flush=True,
            )
        assert errs["b.moe"] < 1e-2, errs
        assert errs["b.gather"] == 1.0 and errs["c.gather"] == 1.0, errs
        assert errs["d.prefix"] < 1e-3 and errs["d.x.cos"] > COS_MIN, errs
        assert errs["d.gate"] < 1e-2, errs
        assert errs["d.q_pe"] < 2e-2 and errs["d.q_lat"] < 2e-2, errs
        assert errs["d.core"] < 2e-2, errs
        assert errs["d.p1"] < 1e-2 and errs["d.xmlp.cos"] > COS_MIN, errs
        assert errs["d.moe.cos"] > COS_MIN, errs
        assert errs["c.core.cos"] > COS_MIN, errs
        assert errs["c.conv"] < 5e-3 and errs["c.rstate"] < 2e-2, errs
        assert errs["c.prefix"] < 1e-2 and errs["c.prefix_full"] < 1e-2, errs
        assert errs["c.lat"] < 2e-2 and errs["c.sh"] < 2e-2, errs
        assert errs["c.route"] >= 0.75 and errs["c.w"] < 1e-3, errs
        assert errs["c.moe"] < 1e-2, errs
        assert errs["e.p1"] == 0 and errs["e.x"] == 0, errs
        assert errs["e.lat"] < 2e-2 and errs["e.sh"] < 2e-2, errs
        assert errs["e.route"] >= 0.75 and errs["e.w"] < 1e-3, errs
        assert errs["e.moe.cos"] > COS_MIN, errs
        outs = [torch.empty_like(delta) for _ in range(tp_size)]
        dist.all_gather(outs, delta)
        assert all(torch.equal(outs[0], o) for o in outs), "ranks disagree"


@needs_gfx950
@multi_gpu_test(num_gpus=8)
def test_wide_dsa_chain_tp8_matches_vllm_ops(
    monkeypatch: pytest.MonkeyPatch, wide_q: int
) -> None:
    """A wide step's chain at every width (DSA_WIDTHS): run A -> B (exit as vLLM's tail)
    -> the DSA layer on dsa_front + K2 (sparse attention, M1b, o_proj, MLP
    AttnRes, latent MoE) -> run C's first launch from K2's prefix_sum and MoE
    output (exit), every stage against vLLM's ops on its own inputs."""
    multi_process_parallel(monkeypatch, 8, 1, _chain_worker)


@needs_gfx950
def test_wide_dsa_builds_compile(wide_q: int) -> None:
    """The DSA layer's front and K2 builds at every width (L-row requests)
    compile in FlyDSL's compile-only mode."""
    from types import SimpleNamespace

    from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import MAX_TOKENS
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import (
        compile_build,
    )

    # MonoRunner's M1b offset at DCP1 (no M1 peer regions)
    runner = SimpleNamespace(mla_post_off=k2.peer_bytes(MAX_TOKENS))
    for S in DSA_WIDTHS:
        front, _, key, _ = _dsa_keys(runner, S)
        compile_build(front)
        compile_build(key)
        compile_build(_front_only(key))
