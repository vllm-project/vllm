# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash whole-layer KDA MonoKernel on CDNA4, one process a TP rank.

Every stage is measured against the fp64 reference of `reference.py` on the
kernel's own input to it, and so are vLLM's ops on the same input: the
attention-side mHC, the merged projection, the f_b / g_b gates, the short conv,
the gated delta rule (and both state updates), the gated RMSNorm, then the FFN
seam on the TP sum of the o_proj partials and the MoE."""

import torch

from ._ffn import (
    POLL_TIMEOUT_US,
    REPLAYS,
    _Layer,
    _on_gfx942,
    _vllm_seam,
    add_ffn_half,
)
from .reference import F64, Bound, Numerics, kda_decode, mhc_post, mhc_pre

SLOTS = 12


class _Kda:
    """One KDA layer's random attention weights (every rank builds the same) and
    this rank's shard, in vLLM's post-load layouts."""

    def __init__(
        self, rank: int, tp: int, device, tpr: int = 1, slots: int = SLOTS
    ) -> None:
        from vllm.models.glm5next.amd.specialized_decode.mono.config import (
            HC_MULT,
            HIDDEN,
            KDA_DIM,
            KDA_HEADS,
            KDA_PROJ,
        )

        g = torch.Generator(device=device).manual_seed(1)
        D, PF, HF = KDA_DIM, KDA_PROJ, KDA_HEADS
        P, H = PF // tp, HF // tp
        self.P, self.H, self.tp, self.rank = P, H, tp, rank

        def rnd(*shape, scale=1.0):
            return torch.randn(*shape, generator=g, device=device) * scale

        nmix = HC_MULT * (2 + HC_MULT)
        self.hc_fn = rnd(nmix, HC_MULT * HIDDEN, scale=0.01)
        self.hc_scale = torch.rand(3, generator=g, device=device) + 0.5
        self.hc_base = rnd(nmix, scale=0.1)
        self.g_in = (1 + 0.1 * rnd(HIDDEN)).bfloat16()
        wq, wk, wv = (rnd(PF, HIDDEN, scale=HIDDEN**-0.5) for _ in range(3))
        wb = rnd(HF, HIDDEN, scale=HIDDEN**-0.5)
        wfa, wga = (rnd(D, HIDDEN, scale=HIDDEN**-0.5) for _ in range(2))
        self.w_fb_full = rnd(PF, D, scale=D**-0.5).bfloat16()
        self.w_gb_full = rnd(PF, D, scale=D**-0.5).bfloat16()
        self.w_o_full = rnd(HIDDEN, PF, scale=PF**-0.5).bfloat16()
        conv = rnd(3, PF, 4, scale=0.5)
        self.a_log_full = torch.log(torch.rand(HF, generator=g, device=device) * 8 + 1)
        self.dt_full = rnd(PF, scale=0.5)
        self.w_on = (1 + 0.1 * rnd(D)).float()

        def sh(t, n):
            return t[rank * n : (rank + 1) * n]

        self.w_in = torch.cat(
            [sh(wq, P), sh(wk, P), sh(wv, P), sh(wb, H), wfa, wga]
        ).bfloat16()
        self.w_fb = sh(self.w_fb_full, P).contiguous()
        self.w_gb = sh(self.w_gb_full, P).contiguous()
        self.w_o = self.w_o_full[:, rank * P : (rank + 1) * P].contiguous()
        self.conv_w = torch.cat([sh(conv[i], P) for i in range(3)]).contiguous()
        self.a_log = sh(self.a_log_full, H).contiguous()
        self.dt_bias = sh(self.dt_full, P).contiguous()
        # a verify step's conv state keeps one more column a draft token
        self.conv0 = rnd(slots, 3 * P, 2 + tpr).bfloat16()
        self.rec0 = rnd(slots, H, D, D, scale=0.05)

    def weights(self):
        from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
            FlashKdaWeights,
        )

        return FlashKdaWeights(
            hc_fn=self.hc_fn,
            hc_scale=self.hc_scale,
            hc_base=self.hc_base,
            g_norm=self.g_in,
            w_in=self.w_in,
            w_fb=self.w_fb,
            w_gb=self.w_gb,
            conv_w=self.conv_w,
            a_log=self.a_log,
            dt_bias=self.dt_bias,
            w_on=self.w_on,
            w_o=self.w_o,
        )


def _seam(k: _Kda, x, res, post, comb):
    from types import SimpleNamespace

    lay = SimpleNamespace(fn=k.hc_fn, scale=k.hc_scale, base=k.hc_base, gamma=k.g_in)
    return _vllm_seam(lay, x, res, post, comb)


def _kda_vllm(k: _Kda, proj, gates, conv, rec, idx, dim_first, tpr=1, acc=None):
    """The decode ops of vLLM (causal_conv1d_update, fused_recurrent_kda,
    FusedRMSNormGated) on the given projection and gate rows; update `conv` and
    `rec` in place and return the gated-RMSNorm output [S, P]. With `tpr` > 1
    they are vLLM's spec-decode calls: `idx` [S] is the requests' state slots
    row by row, `acc` their accepted-token counts."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.models.glm5next.amd.ops.third_party.kda import fused_recurrent_kda
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        KDA_DIM,
        KDA_LOWER_BOUND,
    )
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    S, P, H, D = proj.shape[0], k.P, k.H, KDA_DIM
    cu = torch.arange(0, S + 1, tpr, dtype=torch.int32, device=proj.device)
    spec = dict(
        conv_state_indices=idx.view(-1, tpr)[:, 0].contiguous(),
        num_accepted_tokens=acc,
        query_start_loc=cu,
        max_query_len=tpr,
    )
    qkv = causal_conv1d_update(
        proj[:, : 3 * P].contiguous(),
        conv if dim_first else conv.transpose(-1, -2),
        k.conv_w,
        None,
        "silu",
        **(spec if tpr > 1 else dict(conv_state_indices=idx)),
    )
    q, kk, v = (t.reshape(1, S, H, D) for t in qkv.split(P, dim=-1))
    beta = proj[:, 3 * P : 3 * P + H].reshape(1, S, H).contiguous()
    g1 = gates[:, :P].reshape(1, S, H, D).contiguous()
    o, _ = fused_recurrent_kda(
        q=q.contiguous(),
        k=kk.contiguous(),
        v=v.contiguous(),
        g=g1,
        beta=beta,
        initial_state=rec,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        ssm_state_indices=idx.view(-1, tpr) if tpr > 1 else idx,
        num_accepted_tokens=acc,
        sigmoid_beta=True,
        a_log=k.a_log.view(1, 1, H, 1),
        g_bias=k.dt_bias,
        compute_gate=True,
        lower_bound=KDA_LOWER_BOUND,
    )
    with set_current_vllm_config(VllmConfig()):
        norm = FusedRMSNormGated(D, activation="sigmoid").to(proj.device)
        norm.weight.data.copy_(k.w_on)
        out = norm(o, gates[:, P:].reshape(S, H, D).contiguous())
    return out.reshape(S, P)


def _box(rt, name, n, packed=False):
    """The first `n` values of a mailbox: f32 pairs, or packed bf16 pairs."""
    words = rt.scratch[rt.sc[name] :].view(torch.int32)
    if packed:
        return words[:n:2].contiguous().view(torch.bfloat16)
    return words[: 2 * n : 2].contiguous().view(torch.float32)


def _worst_slot(got, ref, slots) -> float:
    """The largest relative L2 error of one state slot among `slots`."""
    got, ref = got[slots].to(F64).flatten(1), ref[slots].to(F64).flatten(1)
    return ((got - ref).norm(dim=1) / ref.norm(dim=1)).max().item()


def _check(
    rank: int,
    tp: int,
    device,
    dim_first: bool,
    saturate: bool,
    tpr: int,
    widths: tuple[int, ...],
    bounds: dict[str, Bound],
    accs: tuple[int, ...] = (),
    served: int = 0,
) -> None:
    """`saturate` drives half the gate channels far below the sigmoid's range
    (amp * g < -88.7), where exp(-amp * g) is inf and the gate divides by it.
    `tpr` > 1: an MTP verify step, `tpr` tokens a request; `kda_decode` is one
    token a row, so its KDA stages are measured against vLLM's spec-decode ops
    (stage names end in "vs vLLM"); on gfx942 the step is then run from every
    accepted count, which sets the conv column and the recurrent slot it starts
    from. `accs`: a verify step's requests start from these accepted counts and
    none of them is padding. `served`: the launch is built as the service builds
    it, for that many KDA launches a step and with early-out polls; the step's
    next launch, in the other peer slot, must give the first one's bytes."""
    import torch.distributed as dist

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
        FlashShard,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
        FlashKdaState,
    )

    # a slot a row, and the null slot 0
    slots = max(SLOTS, max(widths) + 1)
    lay, kda = _Layer(rank, tp, device), _Kda(rank, tp, device, tpr, slots)
    if not dim_first:
        kda.conv0 = kda.conv0.transpose(1, 2).contiguous()
    if saturate:
        kda.dt_bias[::2] = -1e3
    n_in = FlashShard(tp).kda_in_rows
    P, H = kda.P, kda.H
    group = get_tp_group().cpu_group
    layout = "dim-first" if dim_first else "width-first"
    title = f"KDA layer, TP{tp}, conv state {layout}" + (", saturated gates" * saturate)
    if tpr > 1:
        title += f", verify step of {tpr} tokens a request"
    num = Numerics(title, bounds, rank)
    for S in widths:
        rt = FlashFfnRuntime(
            S,
            rank,
            tp,
            group,
            2048 // tp,
            served or 1,
            POLL_TIMEOUT_US,
            served > 0,
            kda=True,
            conv_dim_first=dim_first,
            tpr=tpr,
        )
        op = FlashFfnOp(rt, lay.weights(), 0, kda.weights())
        g = lay.g
        x = torch.randn(S, HIDDEN, generator=g, device=device).bfloat16()
        res = torch.randn(S, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
        post = torch.rand(S, HC_MULT, 1, generator=g, device=device) * 2
        comb = torch.softmax(
            torch.randn(S, HC_MULT, HC_MULT, generator=g, device=device), -1
        )
        # the last row is padding (state index -1); the rest decode one token each
        idx = torch.arange(1, S + 1, dtype=torch.int32, device=device)
        nreq = S // tpr
        # the last request pads (when there is more than one and `accs` names none)
        pad = (nreq > 1 or tpr == 1) and not accs
        if pad:
            idx[S - tpr :] = -1
        live = S - tpr if pad else S
        slots = idx[:live].long()
        acc = None
        if tpr > 1:
            acc = torch.randint(
                1, tpr + 1, (nreq,), generator=g, device=device, dtype=torch.int32
            )
        if accs:
            assert tpr > 1 and len(accs) == nreq
            acc = torch.tensor(accs, dtype=torch.int32, device=device)
        kidx = idx if tpr == 1 else torch.cat([idx, acc])
        state = FlashKdaState(kda.conv0.clone(), kda.rec0.clone())
        dist.barrier(group)
        outs = [t.clone() for t in op.launch(x, res, post, comb, state, kidx)]
        torch.accelerator.synchronize()
        assert not rt.words.any(), f"S={S}: expired waits {rt.words.tolist()}"
        assert state.rec_state.isfinite().all(), f"S={S}: non-finite state"
        y, r2, p2, c2 = outs

        gathered = [torch.empty_like(y).cpu() for _ in range(tp)]
        dist.all_gather(gathered, y.cpu(), group=group)
        assert all(torch.equal(gathered[0], o) for o in gathered), f"S={S}: ranks"

        # attention-side mHC (post of the previous layer, pre of this one)
        ra, pa, ca, a_vllm = _seam(kda, x, res, post, comb)
        ra64 = mhc_post(x, res, post, comb)
        pa64, ca64, a64 = mhc_pre(ra64, kda.hc_fn, kda.hc_scale, kda.hc_base, kda.g_in)
        a_in = _box(rt, "a_in", S * HIDDEN, packed=True).view(S, HIDDEN)
        num.add("attention input", S, a_in[:live], a64[:live], a_vllm[:live])

        # merged projection and the f_b / g_b gates on the kernel's own inputs;
        # vLLM's GEMMs are bf16 torch matmuls on the same inputs
        proj = _box(rt, "proj", S * n_in).view(S, n_in)
        num.add(
            "projection",
            S,
            proj[:live],
            (a_in.to(F64) @ kda.w_in.to(F64).T)[:live],
            (a_in @ kda.w_in.T)[:live],
        )
        gates = _box(rt, "gates", S * 2 * P).view(S, 2 * P)
        fa = proj[:, 3 * P + H :].bfloat16()
        gates64 = torch.cat(
            [
                fa[:, :128].to(F64) @ kda.w_fb.to(F64).T,
                fa[:, 128:].to(F64) @ kda.w_gb.to(F64).T,
            ],
            1,
        )
        gates_vllm = torch.cat([fa[:, :128] @ kda.w_fb.T, fa[:, 128:] @ kda.w_gb.T], 1)
        num.add("gates", S, gates[:live], gates64[:live], gates_vllm[:live])

        # short conv + gated delta rule + gated RMSNorm and both state updates:
        # fp64 on the kernel's own fp32 rows, vLLM on them rounded to bf16 as its
        # projection GEMM gives them
        conv_v, rec_v = kda.conv0.clone(), kda.rec0.clone()
        o_v = _kda_vllm(
            kda,
            proj.bfloat16(),
            gates.bfloat16(),
            conv_v,
            rec_v,
            idx,
            dim_first,
            tpr,
            acc,
        )
        o_in = _box(rt, "o_in", S * P, packed=True).view(S, P)
        if tpr == 1:
            conv64, rec64 = kda.conv0.to(F64), kda.rec0.to(F64)
            kw = (kda.conv_w, kda.a_log, kda.dt_bias, kda.w_on)
            o64 = kda_decode(proj, gates, conv64, rec64, idx, kw, dim_first)
            num.add("KDA output", S, o_in[:live], o64[:live], o_v[:live])
            num.add(
                "conv state",
                S,
                state.conv_state[slots],
                conv64[slots],
                conv_v[slots],
            )
            num.add(
                "recurrent state", S, state.rec_state[slots], rec64[slots], rec_v[slots]
            )
        else:
            # a verify step: vLLM's spec-decode ops on the same rows, whole states
            num.add("KDA output vs vLLM", S, o_in[:live], o_v[:live])
            num.add("conv state vs vLLM", S, state.conv_state, conv_v)
            num.add("recurrent state vs vLLM", S, state.rec_state, rec_v)
        top = int(idx.max()) + 1
        assert torch.equal(state.rec_state[top:], kda.rec0[top:]), "untouched slots"
        assert torch.equal(state.conv_state[top:], kda.conv0[top:]), "untouched slots"

        # R'' on the TP sum of every rank's o_proj partial: fp64 over the fp64
        # attention-side streams, vLLM's sum of bf16 partials (its all-reduce) over
        # its own; then the FFN half on the kernel's own R''
        o_all = [torch.empty_like(o_in) for _ in range(tp)]
        dist.all_gather(o_all, o_in.contiguous())
        x_attn = torch.zeros(S, HIDDEN, device=device)
        x_attn64 = torch.zeros(S, HIDDEN, device=device, dtype=F64)
        for r in range(tp):
            w_o = kda.w_o_full[:, r * P : (r + 1) * P]
            x_attn += (o_all[r].float() @ w_o.float().T).bfloat16().float()
            x_attn64 += o_all[r].to(F64) @ w_o.to(F64).T
        v_r = _vllm_seam(lay, x_attn.bfloat16(), ra, pa, ca)[0]
        r64 = mhc_post(x_attn64, ra64, pa64, ca64)
        num.add("residual", S, r2[:live], r64[:live], v_r[:live])
        add_ffn_half(num, S, lay, r2, p2, c2, y, rt, live)

        if served:
            # the step's next KDA launch (the other peer slot) from the same states
            st = FlashKdaState(kda.conv0.clone(), kda.rec0.clone())
            nxt = FlashFfnOp(rt, lay.weights(), 1, kda.weights())
            dist.barrier(group)
            z = [t.clone() for t in nxt.launch(x, res, post, comb, st, kidx)]
            torch.accelerator.synchronize()
            assert not rt.words.any(), f"S={S}: expired waits in the next launch"
            assert all(torch.equal(a, b) for a, b in zip(z, outs)), (
                f"S={S}: the step's next launch differs from its first"
            )
            assert torch.equal(st.conv_state, state.conv_state)
            assert torch.equal(st.rec_state, state.rec_state)

        # gfx942's verify step from each accepted count: every slot it writes
        for a in range(1, tpr + 1) if tpr > 1 and _on_gfx942() else ():
            acc_a = torch.full_like(acc, a)
            st = FlashKdaState(kda.conv0.clone(), kda.rec0.clone())
            dist.barrier(group)
            rt.advance_step()
            op.launch(x, res, post, comb, st, torch.cat([idx, acc_a]))
            torch.accelerator.synchronize()
            assert not rt.words.any(), f"S={S}, {a} accepted: expired waits"
            conv_v, rec_v = kda.conv0.clone(), kda.rec0.clone()
            rows = (proj.bfloat16(), gates.bfloat16())
            _kda_vllm(kda, *rows, conv_v, rec_v, idx, dim_first, tpr, acc_a)
            e_conv = _worst_slot(st.conv_state, conv_v, slots[::tpr])
            num.add_errors("conv slot vs vLLM (worst)", S, e_conv)
            e_rec = _worst_slot(st.rec_state, rec_v, slots)
            num.add_errors("rec slot vs vLLM (worst)", S, e_rec)

        if not pad:
            dist.barrier(group)
            rt.close()
            continue
        # a non-finite padding row stays in its own row
        bad = x.clone()
        bad[-1] = float("nan")
        state_bad = FlashKdaState(kda.conv0.clone(), kda.rec0.clone())
        dist.barrier(group)
        rt.advance_step()
        z = [t.clone() for t in op.launch(bad, res, post, comb, state_bad, kidx)]
        torch.accelerator.synchronize()
        for got, want in zip(z, outs):
            assert torch.equal(got[:-1], want[:-1]), f"S={S}: a NaN row leaked"
        assert torch.equal(state_bad.rec_state, state.rec_state)

        # graph replays from the same state, every one bit for bit the first
        dist.barrier(group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            state.conv_state.copy_(kda.conv0)
            state.rec_state.copy_(kda.rec0)
            rt.advance_step()
            res_g = op.launch(x, res, post, comb, state, kidx)
        for i in range(REPLAYS):
            graph.replay()
            if i % 100 == 99 or i == REPLAYS - 1:
                torch.accelerator.synchronize()
                assert all(torch.equal(o, w) for o, w in zip(res_g, outs)), (
                    f"S={S}: replay {i} differs"
                )
        assert not rt.words.any()
        dist.barrier(group)
        rt.close()
    num.check()


def _check_steps(
    rank: int, tp: int, device, steps: tuple[int, ...], bounds: dict[str, Bound]
) -> None:
    """One request decoding `max(steps)` tokens at width 2 (the other row padding):
    its conv and recurrent state after each of `steps` against fp64 and vLLM's ops,
    both stepped on the kernel's own projection and gate rows."""
    import torch.distributed as dist

    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        HC_MULT,
        HIDDEN,
        FlashShard,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
        FlashKdaState,
    )

    lay, kda = _Layer(rank, tp, device), _Kda(rank, tp, device)
    S, P, n_in = 2, kda.P, FlashShard(tp).kda_in_rows
    group = get_tp_group().cpu_group
    rt = FlashFfnRuntime(
        S, rank, tp, group, 2048 // tp, 1, POLL_TIMEOUT_US, False, kda=True
    )
    op = FlashFfnOp(rt, lay.weights(), 0, kda.weights())
    idx = torch.tensor([1, -1], dtype=torch.int32, device=device)
    state = FlashKdaState(kda.conv0.clone(), kda.rec0.clone())
    conv64, rec64 = kda.conv0.to(F64), kda.rec0.to(F64)
    conv_v, rec_v = kda.conv0.clone(), kda.rec0.clone()
    kw = (kda.conv_w, kda.a_log, kda.dt_bias, kda.w_on)
    num = Numerics(f"KDA state over {max(steps)} steps, TP{tp}", bounds, rank)
    g = lay.g
    dist.barrier(group)
    for n in range(1, max(steps) + 1):
        x = torch.randn(S, HIDDEN, generator=g, device=device).bfloat16()
        res = torch.randn(S, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
        post = torch.rand(S, HC_MULT, 1, generator=g, device=device) * 2
        comb = torch.softmax(
            torch.randn(S, HC_MULT, HC_MULT, generator=g, device=device), -1
        )
        op.launch(x, res, post, comb, state, idx)
        torch.accelerator.synchronize()
        rt.advance_step()
        proj = _box(rt, "proj", S * n_in).view(S, n_in)
        gates = _box(rt, "gates", S * 2 * P).view(S, 2 * P)
        kda_decode(proj, gates, conv64, rec64, idx, kw, True)
        _kda_vllm(kda, proj.bfloat16(), gates.bfloat16(), conv_v, rec_v, idx, True)
        if n in steps:
            for name, got, want, v in (
                ("conv", state.conv_state, conv64, conv_v),
                ("recurrent", state.rec_state, rec64, rec_v),
            ):
                num.add(f"{name} state, {n} steps", S, got[1], want[1], v[1])
    assert not rt.words.any(), f"expired waits {rt.words.tolist()}"
    dist.barrier(group)
    rt.close()
    num.check()
