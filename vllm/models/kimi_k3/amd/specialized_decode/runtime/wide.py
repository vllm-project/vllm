# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wide steps of the KDA layers: 16 < rows <= 64 (Kimi-K3.1, q = 5, 6 or 8 rows
a request), one persistent launch a KDA layer (``mono/wide/layer.py``, from
sgl-project/sgl-amd-mono's ``kimi_k31``):

    MoE tail (layer i - 1) -> attention AttnRes -> in_proj -> KDA -> o_proj ->
    reduce-scatter + residual -> MLP AttnRes -> MoE front (router top-16, latent
    down, shared experts) of layer i

with vLLM's routed experts (``forward_modular``: AITER's MXFP4 MoE) between
launches. Inside a run of consecutive KDA layers the stream is column-sharded
(this rank's 896 of 7168 columns); a run's first launch starts from vLLM's
(prefix_sum, block_residual, prefix_delta) without a MoE tail, its last launch
gathers the stream's columns of every rank in-kernel, and its MoE tail runs as
vLLM ops (``WideKda.exit``): the next layer (DSA: ``dsa.WideDsaLayer``'s
dsa_front + K2, or vLLM's layer) gets vLLM's tensors again.
The column bank takes vLLM's blocks once a step; an AttnRes block-write layer
(Kimi-K3.1: KDA layers 12, 24, .. 84, each a run's first) writes its block into
the column bank in-kernel (its prefix restarts at the attention output), and the
host writes the same block, the stream entering the layer, into vLLM's bank.

Widths: q x {2, .., 8} requests in (16, 64] (q = 8: 24, 32, .. 64 rows; q = 5:
20, 25, .. 40), up to max_num_seqs requests, those
a FULL decode graph is captured for
(``runtime.specialized_decode_config``); a FULL graph of fewer requests pads
whole requests (null state slot, one accepted token), as vLLM's stock decode
does. The KDA states are written in vLLM's spec-decode layout (``state="full"``,
the K1 convention), or with ReplaySSM (``--use-replayssm``, ``state="replay"``,
K1's ring build) read from the request's one slot and not written: request r's
positions go to row r of the layer's ``replayssm_ring``, which vLLM's commit
folds after sampling.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import run_launch
from vllm.triton_utils import tl, triton

TP, H, SL, LAT, E, NF = 8, 7168, 896, 3584, 896, 2096
NBK = 8  # the bank's AttnRes blocks (cdiv(93, 12))
MAX_GROUPS = 8  # KV cache groups of KDA layers a step's metadata buffer holds
WIDE_Q = (5, 6, 8)  # rows a request (sgl-amd-mono's SUPPORTED_L since #220)
REQ_BUCKETS = (2, 3, 4, 5, 6, 7, 8)  # requests a width holds
NARROW, MAX_WIDE = 16, 64
# row tile -> GEMM configs (latent up, in_proj, o_proj, MoE front, shared down)
# bm:bn:wm:wn:ks (sgl-amd-mono kimi_k31/wide.py CFGS). A width takes the smallest
# tile that holds its rows (``row_tile``): one row tile, as sgl-amd-mono runs 8
# requests of 6 rows; smaller tiles read every weight twice (MI355X, 8-row
# requests: 24 rows 222 us a layer on a 32-row tile vs 245 on two 16-row ones,
# 40 rows 283 on a 64-row tile vs 300 on two 32-row ones)
CFGS = {
    16: ("16:128:1:8:8", "16:128:1:8:4", "16:128:1:8:4", "16:128:1:8:8", "16:128:1:8:1"),
    32: ("32:128:2:4:8", "32:128:2:4:4", "32:128:2:4:2", "32:128:2:4:8", "32:128:2:4:1"),
    64: ("64:128:2:4:8", "64:128:2:4:4", "64:64:2:4:2", "64:128:2:4:8", "64:64:2:4:1"),
}


@triton.jit
def _entry_kernel(
    ps,
    pd,
    mid,
    bank,
    blocks,
    epoch,
    stride_ps,
    stride_pd,
    stride_bm,
    stride_bb,
    col0,
    banked,
    nvb,
    HAS_DELTA: tl.constexpr,
    WRITE: tl.constexpr,
    BUMP: tl.constexpr,
    SLICE: tl.constexpr,
    NBANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Row r, column slice t: s = prefix_sum + prefix_delta (bf16 rounding as
    torch's add); the rank's slice -> mid and blocks banked .. nvb - 1 of the
    bank -> the column bank; with WRITE every slice of s -> block nvb. BUMP:
    the step's epoch += 1 (the step's first entry)."""
    r = tl.program_id(0)
    if BUMP:
        if (r == 0) & (tl.program_id(1) == 0):
            tl.store(epoch, tl.load(epoch) + 1)
    c0 = tl.program_id(1) * SLICE if WRITE else col0
    offs = tl.arange(0, BLOCK)
    mask = offs < SLICE
    s = tl.load(ps + r * stride_ps + c0 + offs, mask=mask)
    if HAS_DELTA:
        d = tl.load(pd + r * stride_pd + c0 + offs, mask=mask)
        s = (s.to(tl.float32) + d.to(tl.float32)).to(tl.bfloat16)
    if WRITE:
        tl.store(blocks + r * stride_bm + nvb * stride_bb + c0 + offs, s, mask=mask)
    if c0 == col0:
        tl.store(mid + r * SLICE + offs, s, mask=mask)
        for b in range(banked, nvb):
            v = tl.load(blocks + r * stride_bm + b * stride_bb + col0 + offs, mask=mask)
            tl.store(bank + (r * NBANK + b) * SLICE + offs, v, mask=mask)


def wide_widths(
    q: int, max_num_seqs: int, requests: tuple[int, ...] | None = None
) -> tuple[int, ...]:
    """The wide widths a deployment builds: q x requests of a bucket, of the
    `requests` counts a FULL decode graph is captured for (None: every bucket;
    a FULL replay never runs the others, eager steps run vLLM's decode there)."""
    if q not in WIDE_Q:
        return ()
    return tuple(
        q * r
        for r in REQ_BUCKETS
        if r <= max_num_seqs
        and NARROW < q * r <= MAX_WIDE
        and (requests is None or r in requests)
    )


def row_tile(m: int) -> int:
    """The GEMM configs' row tile of an m-row launch (`CFGS`)."""
    assert 0 < m <= MAX_WIDE, m
    return min(t for t in CFGS if t >= m)


def layer_cfg(m: int, q: int):
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide import layer as lay
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.chain import Gemm

    assert m % q == 0, (m, q)
    return lay.LayerCfg(
        *(Gemm(*(int(v) for v in c.split(":"))) for c in CFGS[row_tile(m)])
    )


@dataclass
class WideWeights:
    """One KDA layer's tensors as the launch reads them: views of the loaded
    weights (the MoE front's: `merge_front`), except the f32 AttnRes weights
    (norm x proj) and the router bias (+ the previous layer's latent norm
    weight), which are copies."""

    nvb: int  # AttnRes blocks before the layer
    write: bool  # an AttnRes block-write layer: writes block nvb, its prefix restarts
    eps: float  # AttnRes and the input / post-attention norms
    eps_n: float  # o_norm and the previous layer's latent norm
    w_ip: torch.Tensor  # in_proj [NPROJ, H]
    cw_a: torch.Tensor  # f32 [H]
    w_in: torch.Tensor  # input_layernorm [H]
    wo: torch.Tensor  # o_proj [H, 1536]
    cw_m: torch.Tensor  # f32 [H]
    w_ln: torch.Tensor  # post_attention_layernorm [H]
    wf: torch.Tensor  # the merged MoE front weight [E + LAT + 2 SI, H] (`merge_front`)
    bias: torch.Tensor  # f32 [E] (+ [LAT]: the previous layer's latent norm)
    w_sd: torch.Tensor  # shared down [H, 768]
    w_fb: torch.Tensor
    conv_w: torch.Tensor  # f32 [QKV, 4]
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    on_w: torch.Tensor
    # the routed experts on the launch's latent: (lat, topk_w, topk_ids) -> [m, LAT]
    experts: Callable
    # this layer's latent norm (a callable on [m, LAT]) and up rows [SL, LAT], for
    # a run's exit; the next launch's MoE tail reads them as its w_up / bias
    norm: Callable
    w_up: torch.Tensor
    w_up_prev: torch.Tensor | None = None  # the previous layer's (t1 launches)


def front_rows(rank: int) -> tuple[int, int, int]:
    """The rows of the merged MoE front weight (`merge_rows`) this rank's launch
    reads: its router rows, its latent down rows, the shared gate_up rows."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.stages import (
        moe_front as mf,
    )

    return (rank * mf.E_R, mf.E + rank * mf.L_R, mf.E + mf.LAT)


def merge_rows(ts) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """`ts` (router [E, H], latent down [LAT, H], shared gate_up [2 SI, H]) as
    one tensor and its row views (`ts` themselves when they already are)."""
    n = sum(t.size(0) for t in ts)
    base = ts[0]
    end = base.data_ptr()
    merged_already = True
    for t in ts:
        merged_already &= (
            t.is_contiguous()
            and t.dtype == base.dtype
            and t.size(1) == base.size(1)
            and t.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
            and t.data_ptr() == end
        )
        end = t.data_ptr() + t.numel() * t.element_size()
    if merged_already:
        return base.as_strided((n, base.size(1)), (base.size(1), 1)), list(ts)
    merged = base.new_empty(n, base.size(1))
    views, o = [], 0
    for t in ts:
        v = merged[o : o + t.size(0)]
        v.copy_(t)
        views.append(v)
        o += t.size(0)
    return merged, views


def _front_params(mlp) -> tuple | None:
    """A KimiMoE's router, latent down and shared gate_up weights, if they are
    plain 2-D weights of one dtype over the hidden size (else None)."""
    try:
        params = (
            mlp.gate.weight,
            mlp.routed_expert_down_proj.weight,
            mlp.shared_experts.gate_up_proj.weight,
        )
    except AttributeError:
        return None
    p0 = params[0]
    if not all(
        isinstance(p, torch.Tensor)
        and p.dim() == 2
        and p.dtype == p0.dtype
        and p.size(1) == p0.size(1)
        and p.device == p0.device
        for p in params
    ):
        return None
    return params


def lay_out_front(vllm_config, mlp) -> None:
    """At a KimiMoE's construction, before its weights load, when the deployment
    serves wide steps: the router, latent down and shared gate_up weights become
    row views of one tensor, which the loaders fill in place (`merge_front` then
    finds it, no copy)."""
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
        SPECIALIZED,
        decode_backend,
        wide_capable,
    )

    if decode_backend(vllm_config) != SPECIALIZED or not wide_capable(vllm_config):
        return
    params = _front_params(mlp)
    if params is None:
        return
    p0 = params[0]
    merged = torch.empty(
        sum(p.size(0) for p in params), p0.size(1), dtype=p0.dtype, device=p0.device
    )
    o = 0
    for p in params:
        p.data = merged[o : o + p.size(0)]
        o += p.size(0)


def merge_front(mlp) -> tuple[torch.Tensor, bool]:
    """A KimiMoE's router, latent down and shared gate_up weights as one tensor
    [E + LAT + 2 SI, H] the three parameters are row views of, so vLLM's ops, K2
    and the wide launch read one copy; and whether it had to be merged now (a
    copy, the old storage freed) rather than at construction (`lay_out_front`).
    KimiMoE's front pair (`k31_moe_front_pair`: router + latent down, one GEMM)
    reads the merged tensor's first rows: its own concatenation is dropped."""
    params = _front_params(mlp)
    assert params is not None, mlp
    merged, views = merge_rows([p.data for p in params])
    copied = merged.data_ptr() != params[0].data_ptr()
    for p, v in zip(params, views):
        p.data = v
    if getattr(mlp, "_front_pair_weight", None) is not None:
        mlp._front_pair_weight = merged[: params[0].size(0) + params[1].size(0)]
    return merged, copied


def layer_weights(layer, prev, rank: int, wf: torch.Tensor) -> WideWeights:
    """`layer`'s WideWeights from vLLM's loaded KimiDecoderLayer; `prev` the
    layer before it when this launch runs its MoE tail (else None); `wf` its
    merged MoE front weight (`merge_front`)."""
    attn, m = layer.self_attn, layer.mlp
    ex = getattr(m.experts, "routed_experts", m.experts)
    up = m.routed_expert_up_proj.weight
    if not getattr(m.routed_output_transform, "row_sharded", False):
        up = up.narrow(0, rank * SL, SL)

    def cw(norm, proj):
        return (norm.weight.float() * proj.weight.view(H).float()).contiguous()

    def experts(lat, topk_w, topk_ids):
        return ex.forward_modular(lat, topk_w, topk_ids)

    bias = m.gate.e_score_correction_bias.float()
    w_up_prev = None
    if prev is not None:
        pm = prev.mlp
        w_up_prev = pm.routed_expert_up_proj.weight
        if not getattr(pm.routed_output_transform, "row_sharded", False):
            w_up_prev = w_up_prev.narrow(0, rank * SL, SL)
        bias = torch.cat([bias, pm.routed_expert_norm.weight.float()])
    write = bool(layer.is_block_write_layer)
    # the block written is the next one (block_write_idx == prev_valid_blocks)
    assert not write or layer.block_write_idx == layer.prev_valid_blocks, layer
    return WideWeights(
        nvb=layer.prev_valid_blocks,
        write=write,
        eps=layer.input_layernorm.variance_epsilon,
        eps_n=float(attn.o_norm.eps),
        w_ip=attn.in_proj_qkvgfab.weight,
        cw_a=cw(layer.self_attention_res_norm, layer.self_attention_res_proj),
        w_in=layer.input_layernorm.weight,
        wo=attn.o_proj.weight,
        cw_m=cw(layer.mlp_res_norm, layer.mlp_res_proj),
        w_ln=layer.post_attention_layernorm.weight,
        wf=wf,
        bias=bias.contiguous(),
        w_sd=m.shared_experts.down_proj.weight,
        w_fb=attn.f_b_proj.weight,
        conv_w=attn.conv1d.weight.view(-1, 4),
        a_log=attn.A_log.detach().reshape(-1).contiguous(),
        dt_bias=attn.dt_bias.view(-1),
        on_w=attn.o_norm.weight,
        experts=experts,
        norm=m.routed_expert_norm,
        w_up=up,
        w_up_prev=w_up_prev,
    )


class WideKda:
    """The wide launches of a deployment: per width the activation buffers, the
    scratch and the peer buffer (collective on first use: every rank builds the
    same widths in the same order), one epoch buffer (the guard's words) for all.

    A step bumps the epoch once (`step_begin`, in its first `enter`); its KDA
    layers take slots 0 .. launches - 1 in order, so consecutive launches
    alternate the peer buffer's halves."""

    def __init__(
        self,
        device,
        rank: int,
        group,
        q: int,
        launches: int,
        state_len: int,
        kinds,
        deadline_s: float = 10.0,
        replay: bool = False,
    ):
        """`kinds`: the launches' (AttnRes blocks before, runs the previous
        layer's MoE tail, block-write layer, a run's last: gathers the stream),
        the builds of every width. Every layer's `wf` is a merged MoE front
        weight (`merge_rows`). `replay`: ReplaySSM (one state slot a request,
        the layers' rings)."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.common import guard

        assert q in WIDE_Q, q
        self.device, self.rank, self.group = device, rank, group
        self.q, self.launches, self.state_len = q, launches, state_len
        self.replay = replay
        self.front_rows = front_rows(rank)
        self.kinds = tuple(sorted(set(kinds)))
        self.cols = slice(rank * SL, (rank + 1) * SL)
        self.epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
        ticks = guard.deadline_ticks(deadline_s)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.bufs: dict[int, dict] = {}
        self.tabs: dict[tuple, torch.Tensor] = {}
        self._launches: dict[tuple, Callable] = {}
        self._halves: dict[int, int] = {}
        self._bump = False

    # ------------------------------------------------------------ builds
    def variants(self):
        """(nvb, t1, write, gather) of every build a width needs (`kinds`; a
        block-write layer always starts a run)."""
        assert all(not (t1 and write) for _, t1, write, _ in self.kinds)
        return list(self.kinds)

    def build(
        self,
        m: int,
        nvb: int,
        t1: bool,
        write: bool,
        eps: float,
        eps_n: float,
        gather: bool = False,
    ):
        """The launch of width m (rows), a layer with nvb AttnRes blocks before
        it; `t1`: it runs the previous layer's MoE tail; `write`: a block-write
        layer (block nvb := the stream entering it; its prefix restarts at the
        attention output); `gather`: a run's last launch, the stream after its
        attention gathered full width into `pfull`."""
        key = (m, nvb, t1, write, eps, eps_n, gather)
        launch = self._launches.get(key)
        if launch is None:
            launch = self._launches[key] = self._build(*key)
        return launch

    def _build(self, m, nvb, t1, write, eps, eps_n, gather):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.wide import layer as lay

        return lay.kda_layer(
            m,
            layer_cfg(m, self.q),
            self.q,
            NF,
            nvb_a=nvb,
            nvb_m=nvb + int(write),
            write_a=write,
            nbk=NBK,
            launches=self.launches,
            eps=eps,
            eps_n=eps_n,
            capture=False,
            t1=t1,
            restart=write,
            half_bytes=self._half(m),
            front_rows=self.front_rows,
            up_norm=t1,
            sort=None,
            state="replay" if self.replay else "full",
            state_len=self.state_len,
            pfx_ld=SL,
            gather=gather,
        )[0]

    def _plans(self, m: int):
        from vllm.models.kimi_k3.amd.specialized_decode.mono.wide import layer as lay

        cfg = layer_cfg(m, self.q)
        return [
            lay.plan(m, cfg, self.q, nvb, nvb + int(w), NF, gather=g)[0]
            for nvb, _, w, g in self.variants()
        ]

    def _half(self, m: int) -> int:
        """The peer buffer's half (every variant of the width agrees on it)."""
        if m not in self._halves:
            self._halves[m] = max(p.peer_offsets[1] for p in self._plans(m))
        return self._halves[m]

    def _scratch(self, m: int) -> int:
        return max(p.scratch_bytes() for p in self._plans(m))

    def compile(self, m, nvb, t1, write, eps, eps_n, gather=False) -> None:
        """Compile a build without running it (FlyDSL's compile-only mode)."""
        import os

        launch = self.build(m, nvb, t1, write, eps, eps_n, gather)
        old = os.environ.get("COMPILE_ONLY")
        os.environ["COMPILE_ONLY"] = "1"
        try:
            launch(*[0] * 36, stream=torch.cuda.current_stream())
        finally:
            if old is None:
                del os.environ["COMPILE_ONLY"]
            else:
                os.environ["COMPILE_ONLY"] = old

    # ------------------------------------------------------------ buffers
    def ensure(self, m: int) -> dict:
        """Width m's buffers and peer buffer (collective on first use)."""
        if m in self.bufs:
            return self.bufs[m]
        from vllm.models.kimi_k3.amd.specialized_decode.mono.wide import layer as lay
        from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.common import guard
        from vllm.models.kimi_k3.amd.specialized_decode.mono.wide.k3 import kda as k1
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import PeerBuffer

        dev, bf = self.device, torch.bfloat16

        def z(*shape, dt=bf):
            return torch.zeros(*shape, dtype=dt, device=dev)

        half = self._half(m)
        peers = PeerBuffer(2 * half + guard.FLAG_BYTES, self.group, self.rank, TP, dev)
        peers.bytes.zero_()
        # the launch's hand-off mailboxes uncached: a consumer reads a line at its
        # home memory, not through the producer XCD's L2
        scr = PeerBuffer(self._scratch(m), self.group, self.rank, 1, dev)
        scr.bytes.zero_()
        cfg = layer_cfg(m, self.q)
        r = m // self.q
        # each KV cache group's state slots [r, q] (ReplaySSM: [r, 1]) and accepted
        # counts [r], one buffer: a step's metadata lands in it in one copy
        # (`step_begin`)
        sq = 1 if self.replay else self.q
        meta = torch.zeros(MAX_GROUPS, r * sq + r, dtype=torch.int32, device=dev)
        meta[:, r * sq :] = 1
        b = dict(
            peers=peers,
            scratch_pb=scr,
            scratch=scr.bytes,
            mid=z(m, SL),
            bank=z(m, NBK, SL),
            # the stream after a launch's attention, this rank's columns (ping-pong)
            pout=[z(m, SL), z(m, SL)],
            lat=z(m, LAT),
            # the routed experts' output of the last launch (vLLM's tensor): the
            # next launch's MoE tail reads it in place
            moe=None,
            sh=[z(m, H), z(m, H)],
            ids=z(m, 16, dt=torch.int32),
            w=z(m, 16, dt=torch.float32),
            logits=z(m, E, dt=torch.float32),
            # a run's last launch: the stream after its attention, every rank's
            # columns (the exit's prefix_sum, which vLLM's next layer updates in
            # place; read up to the next run's entry)
            pfull=z(m, H),
            gathered=False,
            core=z(m, k1.PROJ),
            ip_buf=z(m, k1.NPROJ),
            acc_u=z(m, SL),
            acc_o=z(m * H),
            cnt=torch.zeros(lay.counters(m, cfg, NF), dtype=torch.int32, device=dev),
            sort=torch.zeros(256, dtype=torch.uint8, device=dev),
            # a KV cache group's state slots and accepted counts (each group of
            # KDA layers has its own block table, so its own slots)
            meta=meta,
            st_idx=[g[: r * sq].view(r, sq) for g in meta],
            num_acc=[g[r * sq :] for g in meta],
            ping=0,
        )
        self.bufs[m] = b
        return b

    def _group(self, m: int, group: int):
        b = self.ensure(m)
        assert group < MAX_GROUPS, group
        return b["st_idx"][group], b["num_acc"][group]

    def kda_table(
        self, m: int, key, w: WideWeights, conv_state, rstate, group=0, ring=None
    ):
        """The KDA stage's argument table of (width, layer `key`): the state
        caches by their strides, the step metadata buffers of the layer's KV
        cache `group`, with ReplaySSM the layer's `ring` (a KDAReplaySSMRing of
        at least m / q rows). Built eagerly (a host-to-device copy) before any
        graph capture."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono.wide import (
            pre_attn as pa,
        )

        assert (ring is not None) == self.replay, (key, self.replay)
        k = (m, key, group, conv_state.data_ptr(), rstate.data_ptr())
        tab = self.tabs.get(k)
        if tab is None:
            assert not torch.cuda.is_current_stream_capturing(), (
                f"wide KDA table ({m}, {key}) first built in a capture"
            )
            assert ring is None or (ring.rows >= m // self.q and ring.length == self.q), (
                ring.rows,
                ring.length,
                m,
            )
            st_idx, num_acc = self._group(m, group)
            tab = self.tabs[k] = pa.kda_table(
                self.device,
                w_fb=w.w_fb,
                conv_w=w.conv_w,
                conv_state=conv_state,
                a_log=w.a_log,
                dt_bias=w.dt_bias,
                on_w=w.on_w,
                rstate=rstate,
                st_idx=st_idx,
                num_acc=num_acc,
                core_out=self.ensure(m)["core"],
                replay=ring,
            )
        return tab

    # ------------------------------------------------------------ a step
    def step_begin(self, m: int, metas) -> None:
        """Once a step, before its first `enter`: every KV cache group's KDA
        metadata, `metas`: [(state slots [R, q] (ReplaySSM: [R, 1]), accepted
        counts [R])] by group (the "replay" launch reads no accepted counts);
        the step's first `enter` bumps the epoch (a device op, so a graph
        replays it)."""
        b = self.ensure(m)
        self._bump = True
        assert len(metas) <= MAX_GROUPS, len(metas)
        srcs = [t for pair in metas for t in pair]
        if all(t.dtype == torch.int32 and t.is_contiguous() for t in srcs):
            # group g's slots then counts at row g of `meta`: one copy for all
            n = sum(t.numel() for t in srcs)
            assert n == len(metas) * b["meta"].size(1), (n, b["meta"].shape)
            torch.cat([t.view(-1) for t in srcs], out=b["meta"].view(-1)[:n])
            return
        for g, (st_idx, num_acc) in enumerate(metas):
            s, n = self._group(m, g)
            s.copy_(st_idx)
            n.copy_(num_acc)

    def enter(
        self,
        m: int,
        prefix_sum,
        block_residual,
        prefix_delta,
        nvb: int,
        banked=0,
        write=False,
    ):
        """A run's first launch's inputs from vLLM's, one kernel: the stream's
        columns (prefix + delta, rounded as AttnRes adds them) and the bank's
        blocks `banked` .. nvb - 1 (the column bank holds the step's earlier
        ones). `write`: a block-write layer, whose block nvb (the launch writes
        this rank's columns of it into the column bank) also goes into vLLM's
        bank, for the layers past the run: the stream entering the layer."""
        b = self.ensure(m)
        pd = prefix_sum if prefix_delta is None else prefix_delta
        for t in (prefix_sum, pd, block_residual):
            assert t.dtype == torch.bfloat16 and t.stride(-1) == 1, t.stride()
        _entry_kernel[(m, TP if write else 1)](
            prefix_sum,
            pd,
            b["mid"],
            b["bank"],
            block_residual,
            self.epoch,
            prefix_sum.stride(0),
            pd.stride(0),
            block_residual.stride(0),
            block_residual.stride(1),
            self.cols.start,
            banked,
            nvb,
            HAS_DELTA=prefix_delta is not None,
            WRITE=write,
            BUMP=self._bump,
            SLICE=SL,
            NBANK=NBK,
            BLOCK=1024,
        )
        self._bump = False

    def launch(
        self, m: int, slot: int, w: WideWeights, tab, t1: bool, gather: bool = False
    ) -> None:
        """Layer launch `slot` of the step, then the routed experts on its
        latent. `t1`: the launch runs the previous launch's MoE tail (else it
        starts from `enter`'s columns); `gather`: a run's last launch (`exit`
        hands back its gathered stream)."""
        assert not self._bump, "a step's first launch follows its first enter"
        b = self.ensure(m)
        ping = b["ping"]
        prev, cur = ping, 1 - ping
        pre = b["pout"][prev]
        zt = b["mid"]
        assert not t1 or (w.w_up_prev is not None and b["moe"] is not None)
        args = (
            # a launch without the MoE tail reads no latent partials
            (b["moe"] if t1 else b["lat"]).data_ptr(),
            b["sh"][prev].data_ptr(),
            (w.w_up_prev if t1 else zt).data_ptr(),
            pre.data_ptr(),
            b["mid"].data_ptr(),
            b["pout"][cur].data_ptr(),
            b["bank"].data_ptr(),
            w.cw_a.data_ptr(),
            w.w_in.data_ptr(),
            w.w_ip.data_ptr(),
            b["ip_buf"].data_ptr(),
            b["acc_u"].data_ptr(),
            tab.data_ptr(),
            b["core"].data_ptr(),
            w.wo.data_ptr(),
            w.cw_m.data_ptr(),
            w.w_ln.data_ptr(),
            w.wf.data_ptr(),
            b["acc_o"].data_ptr(),
            w.bias.data_ptr(),
            b["lat"].data_ptr(),
            b["ids"].data_ptr(),
            b["w"].data_ptr(),
            w.w_sd.data_ptr(),
            b["sh"][cur].data_ptr(),
            b["pfull"].data_ptr(),
            H,
            b["logits"].data_ptr(),
            b["cnt"].data_ptr(),
            b["scratch"].data_ptr(),
            b["peers"].addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            slot,
            pre.numel() * pre.element_size(),
            b["sort"].data_ptr(),
        )
        assert not (t1 and w.write), "a block-write layer starts a run"
        # the compiled callable: a plain call traces the launcher again (about 1 s)
        run_launch(
            self.build(m, w.nvb, t1, w.write, w.eps, w.eps_n, gather),
            *args,
            torch.cuda.current_stream(),
        )
        out = w.experts(b["lat"], b["w"], b["ids"])
        assert out.shape == (m, LAT) and out.is_contiguous(), (out.shape, out.stride())
        # held until the next launch is queued (it reads the experts' output by
        # pointer; a FULL graph keeps the address)
        b["moe"] = out
        b["ping"] = cur
        b["gathered"] = gather

    def exit(self, m: int, w: WideWeights, all_reduce):
        """A run's end (its last launch gathered the stream) as vLLM's latent-MoE
        tail (``_shard_up_proj_tail``) on the last launch's partials:
        (prefix_sum, prefix_delta) full width for the next layer, vLLM's own
        form."""
        b = self.ensure(m)
        assert b["gathered"], "a run's last launch gathers the stream"
        latent = w.norm(all_reduce(b["moe"]))
        sh = b["sh"][b["ping"]]
        sh[:, self.cols].addmm_(latent, w.w_up.t())
        delta = all_reduce(sh)
        return b["pfull"], delta


def kda_caches(layer) -> tuple[torch.Tensor, torch.Tensor]:
    """A KDA layer's conv state as [slots, dim, state_len] (a view) and its
    recurrent state, as K1 reads them."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    conv_state, rstate = layer.self_attn.kv_cache
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    return conv_state, rstate


def kda_ring(layer):
    """A KDA layer's ReplaySSM ring (None without ReplaySSM)."""
    return layer.self_attn.replayssm_ring if replayssm(layer) else None


def replayssm(layer) -> bool:
    return bool(getattr(layer.self_attn, "use_kda_replayssm", False))


class WideRuntime:
    """The wide path of a deployment: every KDA layer's weights, the builds of
    every width (compiled at construction) and the per-step run state.
    Collective: every TP rank builds it at the same point."""

    def __init__(self, backbone, layers: list[int], widths: tuple[int, ...], q: int):
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        self.backbone, self.widths, self.q = backbone, widths, q
        self.rank = tp.rank_in_group
        device = next(backbone.parameters()).device
        kda = set(layers)
        fronts = {i: merge_front(backbone.layers[i].mlp) for i in layers}
        copied = sum(c for _, c in fronts.values())
        if copied:
            torch.accelerator.empty_cache()
        self.weights = {
            i: layer_weights(
                backbone.layers[i],
                backbone.layers[i - 1] if (i - 1) in kda else None,
                self.rank,
                fronts[i][0],
            )
            for i in layers
        }
        self.slots = {i: n for n, i in enumerate(layers)}
        self.first = layers[0]
        # the layers' KV cache groups (`prepare_kv`)
        self.group_of = dict.fromkeys(layers, 0)
        self.reps = [layers[0]]
        eps = {(w.eps, w.eps_n) for w in self.weights.values()}
        # the launch's latent norm (a run's MoE tail) takes o_norm's eps; its
        # shared SiTU is beta 4, linear beta 25
        latent_eps = {
            backbone.layers[i].mlp.routed_expert_norm.variance_epsilon for i in layers
        }
        text = backbone.config
        assert len(eps) == 1 and latent_eps == {next(iter(eps))[1]}, (eps, latent_eps)
        assert (text.activation_situ_beta, text.activation_situ_linear_beta) == (
            4.0,
            25.0,
        )
        self.eps, self.eps_n = eps.pop()
        replay = {replayssm(backbone.layers[i]) for i in layers}
        assert len(replay) == 1, "every KDA layer with ReplaySSM or none"
        # DSpark's capture points (set before the model state builds this)
        self.aux = set(getattr(backbone, "aux_hidden_state_layers", ()))
        self.kda = WideKda(
            device,
            self.rank,
            tp.cpu_group,
            q,
            launches=len(layers),
            # vLLM's spec-decode conv state: CONV_W - 1 + num_spec entries
            state_len=q + 2,
            kinds=[
                (w.nvb, self.chains(i - 1), w.write, not self.chains(i))
                for i, w in self.weights.items()
            ],
            replay=replay.pop(),
        )
        for m in widths:
            for nvb, t1, write, gather in self.kda.variants():
                self.kda.compile(m, nvb, t1, write, self.eps, self.eps_n, gather)
            self.kda.ensure(m)
        self.open = False  # a run is open: the next launch runs this one's MoE tail
        self.banked = 0  # the step's AttnRes blocks the column banks hold
        init_logger(__name__).info(
            "Kimi-K3 specialized decode: wide KDA launches at widths %s "
            "(%d layers, %d builds, KDA states: %s, MoE front weights merged at "
            "construction: %d of %d)",
            list(widths),
            len(layers),
            len(self.kda._launches),
            "ReplaySSM ring" if self.kda.replay else "per position",
            len(layers) - copied,
            len(layers),
        )

    def chains(self, i: int) -> bool:
        """KDA layer i's run goes on into layer i + 1 (`WideLayer`)."""
        nxt = self.weights.get(i + 1)
        return (
            i in self.weights
            and nxt is not None
            and not nxt.write
            and (i + 1) not in self.aux
        )

    def state_reasons(self) -> list[str]:
        """The bound KDA states the wide KDA stage reads (K1's checks cover the
        dtypes)."""
        reasons = []
        for i in self.weights:
            conv_state, _ = kda_caches(self.backbone.layers[i])
            if conv_state.size(-1) != self.kda.state_len:
                reasons.append(
                    f"layer {i}: conv state of {conv_state.size(-1)} entries, the wide "
                    f"launch writes {self.kda.state_len}"
                )
        return reasons

    def prepare_kv(self, kv_cache_config=None) -> None:
        """Builds every width's KDA tables on the states vLLM just bound, each
        layer's on the metadata buffers of its KV cache group (`kv_cache_config`;
        None: one group)."""
        name = {i: self.backbone.layers[i].self_attn.prefix for i in self.weights}
        gid: dict[str, int] = {}
        for g, group in enumerate(getattr(kv_cache_config, "kv_cache_groups", ())):
            gid.update(dict.fromkeys(group.layer_names, g))
        groups = sorted({gid.get(n, -1) for n in name.values()})
        self.group_of = {i: groups.index(gid.get(name[i], -1)) for i in self.weights}
        # a layer of each group: the step's metadata of the group
        self.reps = [
            min(i for i, g in self.group_of.items() if g == k)
            for k in range(len(groups))
        ]
        init_logger(__name__).info_once(
            "Kimi-K3 specialized decode: the wide launches' KDA layers are in %d "
            "KV cache groups",
            len(groups),
        )
        for m in self.widths:
            for i, w in self.weights.items():
                layer = self.backbone.layers[i]
                self.kda.kda_table(
                    m, i, w, *kda_caches(layer), self.group_of[i], kda_ring(layer)
                )


class WideLayer:
    """A KDA layer at a wide width (`Step.layer(i)`'s kernel): its launch, and
    at a run's end the MoE tail as vLLM ops. A run ends before a layer that is
    not a KDA layer, before a DSpark capture point (the stream is needed whole
    there) and before a block-write layer (its launch starts from the stream
    entering it, as a run's first launch does)."""

    def __init__(self, rt: WideRuntime, idx: int, width: int):
        self.rt, self.idx, self.width = rt, idx, width
        self.layer = rt.backbone.layers[idx]

    def builds(self) -> list:
        return []  # WideRuntime compiles them

    def launch(self, step, positions, prefix_sum, block_residual, prefix_delta):
        from vllm.distributed import tensor_model_parallel_all_reduce

        rt, m, i = self.rt, self.width, self.idx
        kda, w = rt.kda, rt.weights[i]
        if i == rt.first:
            aux = set(getattr(rt.backbone, "aux_hidden_state_layers", ()))
            assert aux == rt.aux, "DSpark's capture points changed after the builds"
            r = m // rt.q
            metas = []
            for rep in rt.reps:
                md = step.attn_metadata[rt.backbone.layers[rep].self_attn.prefix]
                metas.append(
                    (md.spec_state_indices_tensor[:r], md.num_accepted_tokens[:r])
                )
            kda.step_begin(m, metas)
            rt.open = False
            rt.banked = 0
        t1 = rt.open
        if not t1:
            kda.enter(
                m, prefix_sum, block_residual, prefix_delta, w.nvb, rt.banked, w.write
            )
            rt.banked = max(rt.banked, w.nvb)
        tab = kda.kda_table(
            m, i, w, *kda_caches(self.layer), rt.group_of[i], kda_ring(self.layer)
        )
        rt.open = rt.chains(i)
        kda.launch(m, rt.slots[i], w, tab, t1, gather=not rt.open)
        if w.write:
            # the launch wrote block nvb into the column bank
            rt.banked = w.nvb + 1
        if rt.open:
            # the next launch reads this one's partials: the stream stays in it
            return prefix_sum, block_residual, prefix_delta
        prefix, delta = kda.exit(m, w, tensor_model_parallel_all_reduce)
        return prefix, block_residual, delta
