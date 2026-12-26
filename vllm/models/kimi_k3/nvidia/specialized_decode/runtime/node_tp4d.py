# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The node group is node_tp's when it is built, else one formed here.

TP4-BUILD (opt-in, D pools): node-TP4 de-replication of the DEP decode's replicated non-MoE BF16 weights over the
P = 4 DEP ranks of one GB300 node, inside the wide (FULL-graph) decode step.

  K31_D_NODE_TP4=1            on (default families "mla,l0")
  K31_D_NODE_TP4_FAMS=a,b     families:
    mla   every DSA layer's packed input projection [q_a | kv_a | gate | wk | wv] (14560 x 7168) column-parallel:
          x all-gather -> shard GEMM [P*S, 3640] -> column scatter to the owners -> [S, 14560] (today's layout, so the
          core is untouched); o_proj (7168 x 12288) column-parallel: attention-output all-gather -> [P*S, 1792] ->
          column scatter -> [S, 7168]. Each element keeps its K order (the GEMM kernel differs: Q2).
    kdao  every KDA layer's BF16 o_proj (7168 x 12288) column-parallel as the MLA o_proj (MXFP4
          checkpoint; the NVFP4 checkpoint's MXFP8 o_proj is not taken). Sites alternate by KDA ordinal; the odd
          count's last and first sites share a slot across steps, safe as the KDA in_proj exchange (node_tp) and the
          MoE all-to-alls of every member lie between them.
    se    every DEP MoE layer's BF16 shared expert (MXFP4 checkpoint): SeMoe.
    l0    the layer-0 dense MLP: x all-gather -> gate_up shard [P*S, 2 x 8448] -> the layer's act_fn -> down shard
          [P*S, 8448] x [8448, 7168] -> node reduce-scatter (BF16 partials, FP32 member-order sum, one rounding: R2d's
          NodeReduceScatter) -> [S, 7168]. Q2 (the TP-row-parallel class).
  K31_D_NODE_TP4=1 (v0) keeps the full weights resident (the stock and fallback paths use them), so it frees no KV:
  the shards ADD 1/4 of each family's bytes (MLA 2.3 GB, L0 0.36 GB per rank).
  K31_D_NODE_TP4=free (v1, TP4-BUILD2): the shards live in symmetric memory and the full weights are dropped after
  every provider is built (MLA 3/4 x 9.24 GB + L0 3/4 x 1.45 GB per rank, minus one 209 MB pull buffer). Every other
  path pulls the static peer shards (one-sided reads: legal in eager steps and in captured graphs, as node_tp FREE /
  r2d OFREE): the wide step at rows outside `runtime.wide` (MLA in / o: whole-weight pull + cuBLAS) and the stock
  forward (`torch.ops.vllm.k31p_tp4d_pull` behind quant_method stand-ins on fused_qkv_a_proj / g_proj / wkv_index /
  o_proj / L0 gate_up / down; the stock DSA fused-input path (`_packed`) is switched to the module path so it goes
  through the stand-ins too). MLA stand-ins pull the linear's whole weight: bitwise the stock GEMM (checked at
  build). L0 pulls per member (gate_up) / per 1792 output rows (down) through the same buffer: Q2 (cuBLAS N differs).
  The shards are copies: a weight reload (process_weights_after_loading) does not refresh them.

Cross-rank coupling (as R2a / R2d, node_tp.py): every node member must take the same path at every call. Wide steps
satisfy it (vLLM syncs the CUDA graph mode across DP ranks and pads every rank to the same row count; the wide step
runs at those rows). Mailbox parities: the MLA sites alternate by DSA ordinal (24 sites, even); the single L0 site
reuses its slot once per step, which is safe because every member passes the MoE layers' all-to-alls between two L0
calls (a member can only publish step n + 1's L0 rows after every member re-armed step n's)."""

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MODE = os.environ.get("K31_D_NODE_TP4", "0")
ON = MODE not in ("", "0")
FREE = MODE == "free"
FAMS = {f.strip() for f in os.environ.get("K31_D_NODE_TP4_FAMS", "mla,l0").split(",") if f.strip()}
SE_MODE = os.environ.get("K31_D_NODE_TP4_SE", "c1")      # family se: c1 | c2 (SeMoe)
SE_GEMM = os.environ.get("K31_D_NODE_TP4_SE_GEMM", "mm")  # family se gate_up shard GEMM: mm | proj
H = 7168


def _group():
    from . import node_tp

    node = node_tp.node_tp()  # this tree's KDA in_proj node group, when built
    if node is not None:
        return node.group, node.member, node.p
    return node_tp._node_group()


IN_ROWS, O_K = 14560, 12288      # the packed DSA input projection [q_a | kv_a | gate | wk | wv] rows; o_proj K
_TP: list = []                    # the live NodeTp4D (free mode's pull op reads it)


def _store(shape_elems, group, free):
    """One flat BF16 shard store: symmetric (peer-mapped) in free mode, else plain; returns (store, peers)."""
    if not free:
        return torch.empty(shape_elems, dtype=torch.bfloat16, device=torch.cuda.current_device()), None
    import torch.distributed._symmetric_memory as symm_mem

    from ..symm import peer_rendezvous

    store = symm_mem.empty(shape_elems, dtype=torch.bfloat16, device=torch.cuda.current_device())
    return store, peer_rendezvous(store, group)


class MlaIn:
    """DepAttention.projection replacement: node-TP4 at the wide rows, else the TP1 `fallback`."""

    def __init__(self, tp, site, shard, fallback):
        self.tp, self.site, self.parity, self.fallback = tp, site, site % 2, fallback
        self.w = shard
        self.mx = None

    def run(self, x, out):
        tp, s = self.tp, x.shape[0]
        if s not in tp.wide:
            if self.fallback is None:  # free mode: the whole packed weight from the node's shards
                return torch.mm(x, tp.pull_in(self.site, 0, IN_ROWS).t(), out=out)
            return self.fallback.run(x, out)
        x = x if x.is_contiguous() else x.contiguous()
        xg = tp.in_ex.all_gather(self.parity, x, tp.xg[: tp.p * s])
        y = torch.mm(xg, self.w.t(), out=tp.y_in[: tp.p * s])
        return tp.in_ex.scatter_cols(self.parity, y, s, out)


class MlaOut:
    """DepAttention.output replacement (o_proj column-parallel)."""

    def __init__(self, tp, site, shard, fallback):
        self.tp, self.site, self.parity, self.fallback = tp, site, site % 2, fallback
        self.w = shard
        self.mx = None

    def run(self, x, out):
        tp, s = self.tp, x.shape[0]
        if s not in tp.wide:
            if self.fallback is None:
                return torch.mm(x, tp.pull_o(self.site).t(), out=out)
            return self.fallback.run(x, out)
        x = x if x.is_contiguous() else x.contiguous()
        xg = tp.o_ex.all_gather(self.parity, x, tp.ag[: tp.p * s])
        y = torch.mm(xg, self.w.t(), out=tp.y_o[: tp.p * s])
        return tp.o_ex.scatter_cols(self.parity, y, s, out)


class ColPar:
    """DepKda.output replacement (family kdao): node-TP4 column-parallel at the wide rows, else `fallback` (free
    mode: the whole weight pulled from the node's shards)."""

    def __init__(self, tp, ex, site, shard, xbuf, ybuf, fallback, pull):
        self.tp, self.ex, self.site, self.parity, self.w = tp, ex, site, site % 2, shard
        self.xbuf, self.ybuf, self.fallback, self.pull = xbuf, ybuf, fallback, pull
        self.mx = None

    def run(self, x, out):
        tp, s = self.tp, x.shape[0]
        if s not in tp.wide:
            if self.fallback is None:
                return torch.mm(x, self.pull(self.site).t(), out=out)
            return self.fallback.run(x, out)
        x = x if x.is_contiguous() else x.contiguous()
        xg = self.ex.all_gather(self.parity, x, self.xbuf[: tp.p * s])
        y = torch.mm(xg, self.w.t(), out=self.ybuf[: tp.p * s])
        return self.ex.scatter_cols(self.parity, y, s, out)


def _se_tactic(m):
    """Split-K projection tactic of the shared gate_up shard at m node rows: the packed front's 64-row weight tiles
    and one K split (each element's K order as the TP1 front), token tile up to 128 (more rows: several tiles)."""
    from ..cutedsl.moe.ep.layer import front_tactic

    return front_tactic(min(m, 128))


class SeMoe:
    """DepMoeBf16 replacement (family se; the MXFP4 checkpoint's BF16 shared expert) at the wide rows.

    Router + top-16 (side stream), latent down, routed experts, latent RMSNorm and up-projection stay TP1 (the
    EpMoeLayer engines at its batches, else cuBLAS as its stock order). The latent down runs the packed front's
    tactic on the latent rows only (bitwise the packed front's latent columns; checked at build). Shared expert:
    x all-gather -> [gate_g | up_g] shard [P*S, 2 x 1536] (K31_D_NODE_TP4_SE_GEMM: mm = cuBLAS, proj = the front's
    split-K tactic) -> act_fn -> h_g [P*S, 1536], then K31_D_NODE_TP4_SE:
      c1  h column scatter -> [S, 6144] -> the TP1 shared down (kept; side stream beside the routed experts). Each
          element keeps its K order: same math (bitwise when the gate_up engine matches; checked at build).
      c2  down shard [P*S, 1536] x [1536, 7168] -> node reduce-scatter (FP32 member-order sum, one rounding): Q2.
    Sites alternate by MoE ordinal (92 sites, even)."""

    def __init__(self, tp, site, dep, module, store):
        from ..cutedsl.gemm.projection import PreparedProjection
        from ..cutedsl.moe.ep.layer import FRONT_MAX, front_tactic

        L = dep.layer
        p, m = tp.p, tp.member
        self.tp, self.site, self.parity, self.layer, self.w = tp, site, site % 2, L, L.w
        self.module = module
        self.act = module.shared_experts.act_fn
        packed = L.w["front"]
        self.inter2 = L.inter2
        self.inter = inter = self.inter2 // 2
        self.n = n = inter // p
        self.store = store
        self.gu = store[: 2 * n * H].view(2 * n, H)
        self.gu[:n].copy_(packed[m * n : (m + 1) * n])
        self.gu[n:].copy_(packed[inter + m * n : inter + (m + 1) * n])
        self.dn = None
        if SE_MODE == "c2":
            self.dn = store[2 * n * H : 3 * n * H].view(H, n)
            self.dn.copy_(L.w["shared_down"][:, m * n : (m + 1) * n])
        lat = packed[self.inter2 :]
        self.lat = lat.clone() if FREE else lat  # free mode drops the packed front (gate_up rows) later
        lb = sorted(b for b in tp.wide if b <= FRONT_MAX)
        self.lat_proj = PreparedProjection(self.lat, {b: front_tactic(b) for b in lb}).prepare()
        self.gu_proj = None
        if SE_GEMM == "proj":
            self.gu_proj = PreparedProjection(self.gu, {p * b: _se_tactic(p * b) for b in tp.wide}).prepare()

    def serves(self, b):
        return b in self.tp.wide

    def shared_h(self, x):
        """This member's h columns [P*S, 1536] of every node row."""
        tp, s = self.tp, x.shape[0]
        xg = tp.se_ex.all_gather(self.parity, x, tp.xg[: tp.p * s])
        gu = tp.se_gu[: tp.p * s]
        if self.gu_proj is not None:
            self.gu_proj.run(xg, gu)
        else:
            torch.mm(xg, self.gu.t(), out=gu)
        return self.act(gu)

    def _down(self, h, out):
        L = self.layer
        if L.sdown is not None and h.shape[0] in L.sdown.kernels:
            return L.sdown.run(h, out)
        return torch.mm(h, self.w["shared_down"].t(), out=out)

    def shared(self, x):
        """The shared expert's output [S, 7168] (main stream)."""
        tp, s = self.tp, x.shape[0]
        a = self.shared_h(x)
        if self.dn is not None:  # c2
            part = torch.mm(a, self.dn.t(), out=tp.se_part[: tp.p * s])
            return tp.se_rs.reduce_scatter(self.parity, part, s, x.new_empty((s, H)))
        h = tp.se_ex.scatter_cols(self.parity, a, s, x.new_empty((s, self.inter)))
        return self._down(h, torch.empty_like(x))

    def run(self, x):
        from vllm import _custom_ops as ops

        tp, L, w, mod, s = self.tp, self.layer, self.w, self.module, x.shape[0]
        x = x if x.is_contiguous() else x.contiguous()
        if s not in L.batches:  # the stock module's order (its router, latent down, routed, output transform)
            latent, topk_w, topk_ids = mod._maybe_overlap_router_and_down_proj(x)
            shared = self.shared(x)
            return mod.routed_output_transform(mod.experts(latent, topk_w, topk_ids), residual=shared)
        main, ev = torch.cuda.current_stream(), L.events
        ev[0].record(main)
        with torch.cuda.stream(L.side):  # router + top-16 (TP1, no cross-rank wait)
            L.side.wait_event(ev[0])
            logits = torch.empty(s, w["gate"].shape[0], device=x.device, dtype=torch.float32)
            L.router.run(x, logits)
            topk_w, topk_ids = L.topk(x, logits)
            topk_w.record_stream(main)
            topk_ids.record_stream(main)
            ev[1].record(L.side)
        latent = self.lat_proj.run(x, x.new_empty((s, self.lat.shape[0])))
        a = self.shared_h(x)  # the node exchange stays on the main stream (every member, same order)
        if self.dn is not None:  # c2
            part = torch.mm(a, self.dn.t(), out=tp.se_part[: tp.p * s])
            shared = tp.se_rs.reduce_scatter(self.parity, part, s, x.new_empty((s, H)))
        else:  # c1: the TP1 down beside the routed experts, as EpMoeLayer
            h = tp.se_ex.scatter_cols(self.parity, a, s, x.new_empty((s, self.inter)))
            shared = torch.empty_like(x)
            ev[2].record(main)
            with torch.cuda.stream(L.side):
                L.side.wait_event(ev[2])
                h.record_stream(L.side)
                self._down(h, shared)
                ev[3].record(L.side)
        main.wait_event(ev[1])
        routed = L.routed(latent, topk_w, topk_ids)
        normed = torch.empty_like(routed)
        ops.rms_norm(normed, routed, w["norm"], w.get("eps", 1e-5))
        if self.dn is None:
            main.wait_event(ev[3])
        return shared.addmm_(normed, w["up"].t())

    @torch.no_grad()
    def check(self, sizes):
        """Collective: the node shared output vs today's TP1 shared expert at S rows (EpMoeLayer engines at its
        batches, else the stock linears), and (EpMoeLayer batches) the latent vs the packed front's latent columns
        -> [(S, shared elements differing, max |d| / max |ref|, latent elements differing)]."""
        L, w, out = self.layer, self.w, []
        sx, mod = self.module.shared_experts, self.module
        apply = lambda lin, v: lin.quant_method.apply(lin, v)  # noqa: E731
        gen = torch.Generator(device=self.tp.device).manual_seed(1234 + self.tp.member)
        for s in sizes:
            x = (torch.randn(s, H, device=self.tp.device, generator=gen) * 0.5).to(torch.bfloat16)
            ld = 0
            if s in L.batches:
                front = L.front.run(x, x.new_empty((s, w["front"].shape[0])))
                ref = self._down(self.act(L.gate_up(front)), torch.empty_like(x))
                lat = self.lat_proj.run(x, x.new_empty((s, self.lat.shape[0])))
                ld = int((lat.view(torch.int16) != front[:, self.inter2 :].contiguous().view(torch.int16)).sum())
            else:
                ref = apply(sx.down_proj, self.act(apply(sx.gate_up_proj, x)))
            got = self.shared(x)
            torch.accelerator.synchronize(self.tp.device)
            nd = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
            rel = float((got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30))
            out.append((s, nd, rel, ld))
        return out


class DenseL0:
    """The layer-0 dense MLP (KimiMLP) node-TP4: column-parallel gate_up, row-parallel down + reduce-scatter."""

    def __init__(self, tp, mlp):
        from ..cutedsl.common import node_x

        p, m = tp.p, tp.member
        gu = mlp.gate_up_proj.weight
        self.inter = inter = gu.shape[0] // 2
        self.n = n = inter // p
        self.tp, self.mlp, self.wide = tp, mlp, tp.wide
        self.store, handle = _store(3 * n * H, tp.group, FREE)
        self.gu = self.store[: 2 * n * H].view(2 * n, H)
        self.dn = self.store[2 * n * H :].view(H, n)
        self.gu[:n].copy_(gu[m * n : (m + 1) * n])
        self.gu[n:].copy_(gu[inter + m * n : inter + (m + 1) * n])
        self.dn.copy_(mlp.down_proj.weight[:, m * n : (m + 1) * n])
        self.peers = None
        if handle is not None:
            self.peers = [handle.get_buffer(q, (3 * n * H,), torch.bfloat16) if q != m else self.store
                          for q in range(p)]
        cap = tp.cap
        self.ex = node_x.NodeRowExchange(tp.group, tp.device, p, m, widths=[H], out_width=16 * p, cap=cap)
        self.rs = node_x.NodeReduceScatter(tp.group, tp.device, p, m, width=H, cap=cap, slots=1)
        self.h = torch.empty(p * cap, 2 * n, dtype=torch.bfloat16, device=tp.device)
        self.part = torch.empty(p * cap, H, dtype=torch.bfloat16, device=tp.device)

    def serves(self, b):
        return b in self.wide

    def run(self, x):
        tp, s = self.tp, x.shape[0]
        x = x if x.is_contiguous() else x.contiguous()
        xg = self.ex.all_gather(0, x, tp.xg[: tp.p * s])
        h = torch.mm(xg, self.gu.t(), out=self.h[: tp.p * s])
        a = self.mlp.act_fn(h)
        part = torch.mm(a, self.dn.t(), out=self.part[: tp.p * s])
        return self.rs.reduce_scatter(0, part, s, x.new_empty((s, H)))

    # free mode: the stock gate_up / down on weights pulled through the shared buffer (Q2: per-chunk cuBLAS)
    def pull_gate_up(self, x):
        n, inter, buf = self.n, self.inter, self.tp.buf
        out = x.new_empty((x.shape[0], 2 * inter))
        for q, src in enumerate(self.peers):
            for half in (0, 1):
                w = buf[: n * H].view(n, H)
                w.copy_(src[half * n * H : (half + 1) * n * H].view(n, H))
                lo = half * inter + q * n
                out[:, lo : lo + n] = torch.mm(x, w.t())
        return out

    def pull_down(self, a, rows=1792):
        n, p, buf = self.n, self.tp.p, self.tp.buf
        out = a.new_empty((a.shape[0], H))
        for r0 in range(0, H, rows):
            w = buf[: rows * p * n].view(rows, p * n)
            for q, src in enumerate(self.peers):
                w[:, q * n : (q + 1) * n].copy_(src[2 * n * H :].view(H, n)[r0 : r0 + rows])
            out[:, r0 : r0 + rows] = torch.mm(a, w.t())
        return out


class NodeTp4D:
    def __init__(self, runtime):
        from ..cutedsl.common import node_x

        self.group, self.member, self.p = _group()
        self.device, self.wide = runtime.device, set(runtime.wide)
        self.cap = cap = max(self.wide)
        p, dev, bf = self.p, self.device, torch.bfloat16
        self.xg = torch.empty(p * cap, H, dtype=bf, device=dev)
        self.dense = {}
        self.sites = 0
        self.mla = []          # (DepAttention, stock attention module) per site
        self.buf = None
        if "mla" in FAMS:
            from .dep import DepAttention
            from .providers import pack_dsa_projection

            atts = [runtime.attention[i] for i in sorted(runtime.attention)
                    if isinstance(runtime.attention[i], DepAttention)]
            ni, no = IN_ROWS // p, H // p
            self.per_site = ni * H + no * O_K
            self.mla_store, handle = _store(max(1, len(atts)) * self.per_site, self.group, FREE)
            self.mla_peers = None
            if handle is not None:
                self.mla_peers = [handle.get_buffer(q, (self.mla_store.numel(),), bf) if q != self.member
                                  else self.mla_store for q in range(p)]
            self.in_ex = node_x.NodeRowExchange(self.group, dev, p, self.member, widths=[H], out_width=IN_ROWS, cap=cap)
            self.o_ex = node_x.NodeRowExchange(self.group, dev, p, self.member, widths=[O_K], out_width=H, cap=cap)
            self.y_in = torch.empty(p * cap, IN_ROWS // p, dtype=bf, device=dev)
            self.ag = torch.empty(p * cap, O_K, dtype=bf, device=dev)
            self.y_o = torch.empty(p * cap, H // p, dtype=bf, device=dev)
            for att in atts:
                w_in = pack_dsa_projection(att.attention)
                w_o = att.attention.o_proj.weight
                if w_in.dtype != bf or w_o.dtype != bf or tuple(w_o.shape) != (H, O_K) \
                        or w_in.shape[0] != IN_ROWS or getattr(att.output, "mx", None) is not None:
                    raise RuntimeError(f"K31_D_NODE_TP4 mla: unexpected DSA weights {w_in.dtype} {tuple(w_in.shape)} "
                                       f"{w_o.dtype} {tuple(w_o.shape)}")
                si, so = self._mla_views(self.mla_store, self.sites)
                m = self.member
                si.copy_(w_in[m * ni : (m + 1) * ni])
                so.copy_(w_o[m * no : (m + 1) * no])
                att.projection = MlaIn(self, self.sites, si, att.projection)
                att.output = MlaOut(self, self.sites, so, att.output)
                self.mla.append(att)
                self.sites += 1
        self.kda = []      # DepKda per kdao site
        if "kdao" in FAMS:
            from .dep import DepKda

            kdas = [runtime.attention[i] for i in sorted(runtime.attention)
                    if isinstance(runtime.attention[i], DepKda)]
            no = H // p
            self.kda_store, handle = _store(max(1, len(kdas)) * no * O_K, self.group, FREE)
            self.kda_peers = None
            if handle is not None:
                self.kda_peers = [handle.get_buffer(q, (self.kda_store.numel(),), bf) if q != self.member
                                  else self.kda_store for q in range(p)]
            self.ko_ex = node_x.NodeRowExchange(self.group, dev, p, self.member, widths=[O_K], out_width=H, cap=cap)
            self.k_ag = torch.empty(p * cap, O_K, dtype=bf, device=dev)
            self.ky_o = torch.empty(p * cap, no, dtype=bf, device=dev)
            for site, k in enumerate(kdas):
                w_o = k.attention.o_proj.weight
                if w_o.dtype != bf or tuple(w_o.shape) != (H, O_K) or k.output.mx is not None or k.r2d is not None:
                    raise RuntimeError(f"K31_D_NODE_TP4 kdao: unexpected KDA o_proj {w_o.dtype} {tuple(w_o.shape)}")
                so = self._kda_view(self.kda_store, site)
                so.copy_(w_o[self.member * no : (self.member + 1) * no])
                k.output = ColPar(self, self.ko_ex, site, so, self.k_ag, self.ky_o, k.output, self.pull_ko)
                self.kda.append(k)
        self.se = []       # SeMoe per se site (MoE ordinal)
        if "se" in FAMS:
            from .dep import DepMoeBf16

            mods = [(layer.layer_idx, layer.mlp) for layer in runtime.layers
                    if isinstance(runtime.wide_moe.get(layer.layer_idx), DepMoeBf16)]
            inter = mods[0][1].shared_experts.gate_up_proj.weight.shape[0] // 2 if mods else p
            n = inter // p
            self.se_per = (3 if SE_MODE == "c2" else 2) * n * H
            self.se_store, handle = _store(max(1, len(mods)) * self.se_per, self.group, FREE)
            self.se_peers = None
            if handle is not None:
                self.se_peers = [handle.get_buffer(q, (self.se_store.numel(),), bf) if q != self.member
                                 else self.se_store for q in range(p)]
            self.se_ex = node_x.NodeRowExchange(self.group, dev, p, self.member, widths=[H], out_width=inter, cap=cap)
            self.se_gu = torch.empty(p * cap, 2 * n, dtype=bf, device=dev)
            if SE_MODE == "c2":
                self.se_rs = node_x.NodeReduceScatter(self.group, dev, p, self.member, width=H, cap=cap, slots=2)
                self.se_part = torch.empty(p * cap, H, dtype=bf, device=dev)
            for site, (idx, mod) in enumerate(mods):
                store = self.se_store[site * self.se_per : (site + 1) * self.se_per]
                se = SeMoe(self, site, runtime.wide_moe[idx], mod, store)
                runtime.wide_moe[idx] = se
                self.se.append(se)
            torch.accelerator.synchronize(dev)
            torch.distributed.barrier(group=self.group)
            if self.se:
                sizes = sorted({min(self.wide), max((b for b in self.wide if b <= 80), default=min(self.wide)),
                                max(self.wide)})
                got = {i: self.se[i].check(sizes) for i in sorted({0, len(self.se) - 1})}
                logger.info("TP4-BUILD K31_D_NODE_TP4 se (%s, gate_up %s): sites %s (S, shared elements differing, "
                            "max |d| / max |ref|, latent elements differing) %s", SE_MODE, SE_GEMM, list(got),
                            got)
                bad = [r for v in got.values() for r in v if r[3] or not r[2] <= 2**-6]
                flag = torch.tensor([len(bad)], device=dev)
                torch.distributed.all_reduce(flag, group=self.group)
                if int(flag):
                    raise RuntimeError(f"K31_D_NODE_TP4 se: node shared expert / latent differ {bad}")
        if "l0" in FAMS:
            for layer in runtime.layers:
                if not layer.is_moe_layer and hasattr(layer.mlp, "gate_up_proj"):
                    self.dense[layer.layer_idx] = DenseL0(self, layer.mlp)
        if FREE:  # one pull buffer for every family (the largest pull: the packed MLA input projection)
            self.buf = torch.empty(IN_ROWS * H, dtype=bf, device=dev)
        torch.accelerator.synchronize(dev)
        torch.distributed.barrier(group=self.group)
        logger.info("TP4-BUILD K31_D_NODE_TP4: node member %d/%d, cap %d rows, families %s: %d MLA sites, %d KDA "
                    "o_proj sites, dense %s", self.member, p, cap, sorted(FAMS), self.sites, len(self.kda),
                    sorted(self.dense))
        _TP[:] = [self]

    def _mla_views(self, store, site):
        ni, no = IN_ROWS // self.p, H // self.p
        base = site * self.per_site
        return (store[base : base + ni * H].view(ni, H), store[base + ni * H : base + self.per_site].view(no, O_K))

    # free mode: whole-weight pulls of the static peer shards into the shared buffer (one-sided reads)
    def pull_in(self, site, r0, r1):
        """Rows [r0, r1) of layer `site`'s packed input projection [14560, 7168] (TP1 layout)."""
        ni = IN_ROWS // self.p
        w = self.buf[: (r1 - r0) * H].view(r1 - r0, H)
        for q, peer in enumerate(self.mla_peers):
            lo, hi = max(r0, q * ni), min(r1, (q + 1) * ni)
            if lo < hi:
                w[lo - r0 : hi - r0].copy_(self._mla_views(peer, site)[0][lo - q * ni : hi - q * ni])
        return w

    def _kda_view(self, store, site):
        no = H // self.p
        return store[site * no * O_K : (site + 1) * no * O_K].view(no, O_K)

    def pull_ko(self, site):
        """KDA site `site`'s whole o_proj [7168, 12288] from the node's shards."""
        no = H // self.p
        w = self.buf[: H * O_K].view(H, O_K)
        for q, peer in enumerate(self.kda_peers):
            w[q * no : (q + 1) * no].copy_(self._kda_view(peer, site))
        return w

    def pull_se(self, site, down):
        """se site `site`'s whole shared gate_up [2 x 6144, 7168] (down: the c2 down [7168, 6144]) from the node's
        shards."""
        se, p = self.se[site], self.p
        n, inter = se.n, se.inter
        views = [peer[site * self.se_per : (site + 1) * self.se_per] for peer in self.se_peers]
        if down:
            w = self.buf[: H * inter].view(H, inter)
            for q, v in enumerate(views):
                w[:, q * n : (q + 1) * n].copy_(v[2 * n * H : 3 * n * H].view(H, n))
            return w
        w = self.buf[: 2 * inter * H].view(2 * inter, H)
        for q, v in enumerate(views):
            w[q * n : (q + 1) * n].copy_(v[: n * H].view(n, H))
            w[inter + q * n : inter + (q + 1) * n].copy_(v[n * H : 2 * n * H].view(n, H))
        return w

    def pull_o(self, site):
        no = H // self.p
        w = self.buf[: H * O_K].view(H, O_K)
        for q, peer in enumerate(self.mla_peers):
            w[q * no : (q + 1) * no].copy_(self._mla_views(peer, site)[1])
        return w


# ------------------------------------------------------------------------------------- free mode: the stock path
_PULLS: list = []                 # key -> (fn(x2) -> [M, N], N)


_NPULL = [0]


def _pull(x: torch.Tensor, key: int) -> torch.Tensor:
    _NPULL[0] += 1
    if _NPULL[0] in (1, 10, 100, 1000, 10000, 100000):  # stock-path pulls are rare on D pools: count them
        logger.info("TP4-BUILD2 K31_D_NODE_TP4=free: stock-path pull #%d (key %d, %d rows, capturing %s)", _NPULL[0],
                    key, x.reshape(-1, x.shape[-1]).shape[0], torch.cuda.is_current_stream_capturing())
    return _PULLS[key][0](x.reshape(-1, x.shape[-1]))


def _pull_fake(x: torch.Tensor, key: int) -> torch.Tensor:
    return x.new_empty((x.reshape(-1, x.shape[-1]).shape[0], _PULLS[key][1]))


_OPS: list = []


def _register_ops():
    if _OPS:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op("k31p_tp4d_pull", _pull, mutates_args=[], fake_impl=_pull_fake)
    _OPS.append(True)


class _PullMethod:
    """quant_method stand-in for a freed BF16 linear: apply() -> torch.ops.vllm.k31p_tp4d_pull (opaque to the
    compiled stock forward)."""

    def __init__(self, orig, key):
        self.orig, self.key = orig, key

    def __getattr__(self, name):
        return getattr(self.__dict__["orig"], name)

    def apply(self, layer, x, bias=None):
        assert bias is None
        out = torch.ops.vllm.k31p_tp4d_pull(x, self.key)
        return out.view(*x.shape[:-1], out.shape[-1])


def _stock_gemm(orig, layer):
    """The stock linear's GEMM on a pulled weight (UnquantizedLinearMethod._gemm_impl when present)."""
    impl = getattr(orig, "_gemm_impl", None)
    if impl is not None:
        return lambda x, w: impl(layer, x, w, None)
    return lambda x, w: torch.nn.functional.linear(x, w)


@torch.no_grad()
def free_full_weights(runtime):
    """K31_D_NODE_TP4=free: install the pull stand-ins, check them against the stock linears on random rows (MLA:
    bitwise; L0: max |diff| logged, Q2), then drop the full weights. Called after every provider is built."""
    from torch.nn import Parameter

    tp = getattr(runtime, "tp4d", None)
    if not (FREE and tp is not None):
        return
    _register_ops()
    dev = runtime.device
    gen = torch.Generator(device=dev).manual_seed(4321)
    rnd = lambda m, k: (torch.randn(m, k, device=dev, generator=gen) * 0.5).to(torch.bfloat16)  # noqa: E731
    plan = []      # (module holding .weight, key, checked, bitwise)
    for site, att in enumerate(tp.mla):
        a = att.attention
        lins = (a.fused_qkv_a_proj, a.g_proj, a.dsa_indexer.wkv_index)
        r0 = 0
        for lin in lins:  # pack_dsa_projection's order: fused_qkv_a | g_proj | wkv_index
            r1 = r0 + lin.weight.shape[0]
            gemm = _stock_gemm(lin.quant_method, lin)
            _PULLS.append(((lambda s, lo, hi, g: (lambda x: g(x, tp.pull_in(s, lo, hi))))(site, r0, r1, gemm), r1 - r0))
            plan.append((lin, len(_PULLS) - 1, site in (0, len(tp.mla) - 1), True))
            r0 = r1
        assert r0 == IN_ROWS, r0
        gemm = _stock_gemm(a.o_proj.quant_method, a.o_proj)
        _PULLS.append(((lambda s, g: (lambda x: g(x, tp.pull_o(s))))(site, gemm), H))
        plan.append((a.o_proj, len(_PULLS) - 1, site in (0, len(tp.mla) - 1), True))
    for site, k in enumerate(tp.kda):
        o = k.attention.o_proj
        gemm = _stock_gemm(o.quant_method, o)
        _PULLS.append(((lambda s, g: (lambda x: g(x, tp.pull_ko(s))))(site, gemm), H))
        plan.append((o, len(_PULLS) - 1, site in (0, len(tp.kda) - 1), True))
    for site, se in enumerate(tp.se):  # whole-weight pulls of the shared gate_up (c2: and down): bitwise
        sx = se.module.shared_experts
        for lin, down, width in ((sx.gate_up_proj, False, 2 * se.inter), (sx.down_proj, True, H)):
            if down and se.dn is None:
                continue
            gemm = _stock_gemm(lin.quant_method, lin)
            _PULLS.append(((lambda s, d, g: (lambda x: g(x, tp.pull_se(s, d))))(site, down, gemm), width))
            plan.append((lin, len(_PULLS) - 1, site in (0, len(tp.se) - 1), True))
    for l0 in tp.dense.values():
        _PULLS.append((l0.pull_gate_up, 2 * l0.inter))
        plan.append((l0.mlp.gate_up_proj, len(_PULLS) - 1, True, False))
        _PULLS.append((l0.pull_down, H))
        plan.append((l0.mlp.down_proj, len(_PULLS) - 1, True, False))
    checks = []
    for lin, key, chk, exact in plan:
        if chk:
            x = rnd(24, lin.weight.shape[1])
            checks.append((lin, key, x, lin.quant_method.apply(lin, x).clone(), exact))
    origs = [entry[0].quant_method for entry in plan]
    for lin, key, _, _ in plan:  # stand-ins first (the full weights still held): a failed check restores them
        lin.quant_method = _PullMethod(lin.quant_method, key)
    bad, l0diff = 0, 0.0
    for lin, key, x, ref, exact in checks:
        y = lin.quant_method.apply(lin, x)
        if not exact:  # L0 (chunked pulls): Q2
            l0diff = max(l0diff, float((y.float() - ref.float()).abs().max()))
        else:
            bad += int((y.view(torch.int16) != ref.view(torch.int16)).sum())
    if bad or l0diff > 0.05:
        for (lin, _, _, _), orig in zip(plan, origs):
            lin.quant_method = orig
        raise RuntimeError(f"K31_D_NODE_TP4=free: pulled weights differ from the stock linears ({bad} MLA elements, "
                           f"L0 max |diff| {l0diff:.3g})")
    before = torch.cuda.mem_get_info(dev)[0]
    for se in tp.se:  # the latent down gets its own copy; the packed front (gate_up rows) goes
        mod, L = se.module, se.layer
        mod.routed_expert_down_proj.weight = Parameter(se.lat, requires_grad=False)
        mod.ep_front_weight = None
        mod._front_situ = None  # the stock front-SiTU GEMM would read the packed weight
        L.front, L.w["front"] = None, None
        if se.dn is not None:
            L.sdown, L.w["shared_down"] = None, None
    freed = 0
    for lin, _, _, _ in plan:
        freed += lin.weight.numel() * lin.weight.element_size()
        lin.weight = Parameter(torch.empty(lin.weight.shape, dtype=lin.weight.dtype, device="meta"),
                               requires_grad=False)
    for att in tp.mla:
        a = att.attention
        if hasattr(a, "packed_projection"):
            del a.packed_projection
        if getattr(a, "_packed", None) is not None:  # the stock fused-input path holds [qkv_a | wkv_index]: use
            a._packed = None                         # the module path (through the stand-ins) instead
        att.projection.fallback = None
        att.output.fallback = None
    for k in tp.kda:
        k.output.fallback = None
    import gc

    gc.collect()
    torch.accelerator.empty_cache()
    after = torch.cuda.mem_get_info(dev)[0]
    logger.info("TP4-BUILD2 K31_D_NODE_TP4=free: freed %.2f GB of full weights (%d linears; device free %.2f -> %.2f "
                "GB, +%.2f GB; MLA shards %.2f GB, KDA o_proj shards %.2f GB, L0 shards %.2f GB, pull buffer %.3f "
                "GB, se shards %.2f GB); MLA pulls bitwise on sites %s, L0 max |diff| %.3g", freed / 1e9, len(plan),
                before / 1e9, after / 1e9, (after - before) / 1e9, tp.mla_store.numel() * 2 / 1e9 if tp.mla else 0.0,
                tp.kda_store.numel() * 2 / 1e9 if tp.kda else 0.0,
                sum(d.store.numel() for d in tp.dense.values()) * 2 / 1e9, tp.buf.numel() * 2 / 1e9,
                tp.se_store.numel() * 2 / 1e9 if tp.se else 0.0, sorted({0, len(tp.mla) - 1}) if tp.mla else [],
                l0diff)


def _why_not(runtime):
    """Why the configured families cannot be sharded over the node, else None (engine flags and weight formats only)."""
    from .dep import DepAttention, DepKda

    if os.environ.get("VLLM_K31_DP_SPLIT_CG", "0") not in ("", "0"):
        return "VLLM_K31_DP_SPLIT_CG lets the ranks of a node run different steps"
    bf = torch.bfloat16

    def plain_o(att):
        w = att.attention.o_proj.weight
        return w.dtype == bf and tuple(w.shape) == (H, O_K) and getattr(att.output, "mx", None) is None

    for att in runtime.attention.values():
        if "mla" in FAMS and isinstance(att, DepAttention):
            a = att.attention
            ins = [m.weight for m in (a.fused_qkv_a_proj, a.g_proj, a.dsa_indexer.wkv_index)]
            if not plain_o(att) or any(w.dtype != bf for w in ins) or sum(w.shape[0] for w in ins) != IN_ROWS:
                return f"the DSA projections are not BF16 [{IN_ROWS}, {H}] / [{H}, {O_K}]"
        if "kdao" in FAMS and isinstance(att, DepKda) and not (plain_o(att) and att.r2d is None):
            return f"the KDA o_proj is not a BF16 [{H}, {O_K}] weight of its own"
    return None


def build(runtime):
    """Collective (every rank, same order) after the DEP providers are built; None when off, no wide rows or
    unsupported (`_why_not`)."""
    if not ON or not runtime.wide:
        return None
    why = _why_not(runtime)
    if why is not None:  # the served defaults may have set the variable: same answer on every rank
        logger.warning("K31_D_NODE_TP4 off: %s", why)
        return None
    return NodeTp4D(runtime)
