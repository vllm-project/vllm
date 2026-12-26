# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""I2b (opt-in K31_DRF_NODE_SHARD=G, G in {4, 8}): de-replicate the GQA DSpark
drafter's MLP weights (5 layers x [gate_up 28672 x 7168 | down 7168 x 14336] BF16 = 3.08 GB per rank per step) over a
group of G DEP decode ranks on NVLink. Today every DEP rank streams the whole drafter every draft step (bytes-bound,
replicated). Here each member streams 1/G of every MLP and the rows travel instead:

  per draft layer, every member of the group at the same row count S (the drafter FULL graph's descriptor):
    1. all-gather   x [S, 7168] -> X [G * S, 7168]           (node_x.NodeRowExchange: PublishRows + GatherRows, BF16)
    2. gate_up      X @ [gate_m | up_m]^T -> [G * S, 2 I/G]  (DraftGemm on the member's rows of the gate and up halves)
    3. act          SiluAndMul (the layer's act_fn) -> [G * S, I/G]
    4. down         A @ down[:, m I/G : (m + 1) I/G]^T -> partial [G * S, 7168] (DraftGemm, BF16 out)
    5. reduce-scat. partial -> owner rows [S, 7168]           (node_x.NodeReduceScatter: BF16 partials, FP32 sum in
                                                               member order, one BF16 rounding)
  2 exchanges per layer, 10 per draft step. G = 4: the ranks of one node (host). G = 8: two consecutive hosts (by
  lowest world rank) of the same NVLink domain (node_x is peer-mapped symmetric memory; the dep_shard 8-rank rig ran
  it across a node pair, kcard_dep_shard_1214 s4).

Arithmetic (Q2, the stock TP row-parallel class): gate_up and act are column-parallel, each output element keeps its
full-K dot product (only the GEMM kernel differs). down is row-parallel: G BF16 partials over K/G summed in FP32 in a
fixed member order and rounded once, exactly what the stock drafter at TP = G does (BF16 partial all-reduce).
The fused attention, the context path (fc on the K31_SE2 side stream), the lm_head (K31_LMHEAD_TP4) and the Markov
head are untouched.

Engagement (every member takes the same path at every call, or a peer waits forever in an exchange):
  * only inside the drafter's FULL CUDA graph capture (`dflash_cg.draft_full_capture_active()` and the stream is
    capturing): every DP rank replays the same drafter graph descriptor or all run eager (vLLM agrees the descriptor
    across DP, dummy batches included; the K31_LMHEAD_TP4 draft head relies on the same rule). Eager drafter steps keep
    the replicated MLP on every rank.
  * rows S <= K31_DRF_NODE_SHARD_CAP (default 24 rows per member: k5 b1-4 query rows).
  * the value of K31_DRF_NODE_SHARD read through K31_AB (`k31_ab.env` at capture time), so a same-boot A/X arm captures
    the sharded drafter graph as its own variant set (note "drf_nshard"); provision (shards, exchanges, engines) happens
    when any variant asks for it (`k31_ab.values`). Under K31_AB a drafter-only variant follows the target tick of the
    same step on every rank (lockstep), so node members replay the same variant. Never run this arm with a skewed
    (mixed-variant) K31_AB cycle: members of one group would take different paths (a hang by construction).
  * mailbox parity alternates by layer; two uses of one slot are always separated by the reduce-scatter of the layer in
    between (a member publishes layer l + 2's rows only after it summed every peer's layer-l partial, which each peer
    sent after its own gather re-armed the slot) and, across draft steps, by the target forward's MoE all-to-all.

Scope (world-agreed at build; anything else keeps the replicated drafter on every rank): DEP decode instance (drafter
TP 1, DP > 1, P/D decode role), no PP / micro-batches / elastic EP / dynamic speculative depth, the GQA DSpark drafter
with plain BF16 gate_up / down (not the permuted K31_DRF_ACT layout), SiluAndMul, equal ranks per host and the host
count divisible by G / ranks-per-host. v0 keeps the full MLP weights resident (the stock and eager paths use them):
the shards ADD 3 I/G x 7168 x 2 B per layer (G4 0.77 GB, G8 0.39 GB per rank).

Build-time exactness check (collective, real drafter weights): every member runs the sharded MLP of layer 0 and 4
eagerly on seeded random rows at S = 1 and min(cap, 5) and compares with the replicated MLP and an FP32 reference;
the build is refused (agreed) if the sharded error vs FP32 exceeds 2x the replicated error + 2^-8 of the output scale.
"""

import os
import socket
import types

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "K31_DRF_NODE_SHARD"
H = 7168
_STATE = {"obj": None, "captured": 0, "layers": 0}


def _want():
    """Every G any K31_AB variant (or the env) asks for, as a set of ints (provision)."""
    from vllm.v1.worker.gpu import k31_ab

    out = set()
    for v in k31_ab.values(ENV, "0"):
        try:
            g = int(v or 0)
        except ValueError:
            g = 0
        if g:
            out.add(g)
    return out


def _groups(g):
    """(group, member, members) of this rank's G-group: G // ranks-per-host consecutive hosts (sorted by their lowest
    world rank). Collective over the world (every rank creates every group in the same order). None (on every rank)
    when the hosts do not tile into G-groups."""
    import torch.distributed as dist

    from vllm.distributed.parallel_state import get_world_group

    world = get_world_group()
    hosts = [None] * world.world_size
    dist.all_gather_object(hosts, socket.gethostname(), group=world.cpu_group)
    nodes: dict = {}
    for r, h in enumerate(hosts):
        nodes.setdefault(h, []).append(world.ranks[r])
    order = sorted(nodes.values(), key=lambda rs: rs[0])
    per = len(order[0])
    if any(len(rs) != per for rs in order) or g % per or len(order) % (g // per):
        return None
    k = g // per
    mine = None
    me = dist.get_rank()
    for i in range(0, len(order), k):
        ranks = sorted(sum(order[i : i + k], []))
        grp = dist.new_group(ranks)
        if me in ranks:
            mine = (grp, ranks.index(me), len(ranks))
    return mine


class DrafterNodeShard:
    """The drafter MLP shards of one G-group member and the group's exchanges (one per process)."""

    def __init__(self, backbone, group, member, members, cap):
        from ..cutedsl.common import node_x
        from .linears import WARP_ROWS, DraftGemm

        self.group, self.member, self.p, self.cap = group, member, members, cap
        layers = list(backbone.layers)
        dev = layers[0].mlp.gate_up_proj.weight.device
        self.device = dev
        p, m, bf = members, member, torch.bfloat16
        self.inter = inter = layers[0].mlp.down_proj.weight.shape[1]
        self.n = n = inter // p
        self.gu, self.dn, self.mlps = [], [], []
        for layer in layers:
            mlp = layer.mlp
            gu, dn = mlp.gate_up_proj.weight, mlp.down_proj.weight
            wg = torch.empty(2 * n, H, dtype=bf, device=dev)
            wg[:n].copy_(gu[m * n : (m + 1) * n])
            wg[n:].copy_(gu[inter + m * n : inter + (m + 1) * n])
            wd = dn[:, m * n : (m + 1) * n].contiguous()
            self.gu.append(DraftGemm(wg))
            self.dn.append(DraftGemm(wd))
            self.mlps.append(mlp)
        # Engines for the gathered row counts the warp split-K serves (host compile, never under capture).
        self.warm = sorted({p * s for s in range(1, cap + 1) if p * s <= WARP_ROWS})
        for gm in self.gu + self.dn:
            for r in self.warm:
                gm.prepare(r)
        self.ex = node_x.NodeRowExchange(group, dev, p, m, widths=[H], out_width=16 * p, cap=cap)
        self.rs = node_x.NodeReduceScatter(group, dev, p, m, width=H, cap=cap, slots=2)
        self.xg = torch.empty(p * cap, H, dtype=bf, device=dev)
        self.h = torch.empty(p * cap, 2 * n, dtype=bf, device=dev)
        self.part = torch.empty(p * cap, H, dtype=bf, device=dev)
        self.kinds = {}

    def run(self, i, x):
        """x [S, 7168] (S <= cap, the same S on every member) -> the layer's MLP output [S, 7168] (summed)."""
        s, p = x.shape[0], self.p
        x = x if x.is_contiguous() else x.contiguous()
        par = i % 2
        xg = self.ex.all_gather(par, x, self.xg[: p * s])
        h = self.h[: p * s]
        self.gu[i].run(xg, h)
        a = self.mlps[i].act_fn(h)
        a = a if a.is_contiguous() else a.contiguous()
        part = self.part[: p * s]
        self.dn[i].run(a, part)
        out = torch.empty(s, H, dtype=x.dtype, device=x.device)
        self.kinds[(i, s)] = (self.gu[i].kind(p * s), self.dn[i].kind(p * s))
        return self.rs.reduce_scatter(par, part, s, out)


def _engaged(rows):
    obj = _STATE["obj"]
    if obj is None or not 1 <= rows <= obj.cap:
        return False
    if not torch.cuda.is_current_stream_capturing():
        return False
    from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dflash_cg

    if not dflash_cg.draft_full_capture_active():
        return False
    from vllm.v1.worker.gpu import k31_ab

    return k31_ab.env(ENV, "0") == str(obj.p)


def _install(obj):
    for i, mlp in enumerate(obj.mlps):
        orig = mlp.forward

        def fwd(x, _i=i, _orig=orig):
            if x.dim() == 2 and _engaged(x.shape[0]):
                from vllm.v1.worker.gpu import k31_ab

                k31_ab.note("drf_nshard")
                _STATE["layers"] += 1
                if _i == len(obj.mlps) - 1:
                    _STATE["captured"] += 1
                    n = _STATE["captured"]
                    if n in (1, 2, 4, 8, 16, 32, 64):
                        logger.info(
                            "K31_DRF_NODE_SHARD engaged: %d drafter graphs captured with the sharded MLP "
                            "(%d layer sites, last %d rows/member, engines gu/dn %s)",
                            n, _STATE["layers"], x.shape[0], obj.kinds.get((0, x.shape[0])),
                        )
                return obj.run(_i, x)
            return _orig(x)

        mlp.forward = fwd


@torch.no_grad()
def _check(obj, backbone):
    """Sharded vs replicated vs FP32 on seeded random rows (eager, collective over the group). Returns (ok, text)."""
    dev = obj.device
    lines, ok = [], True
    for li in sorted({0, len(obj.mlps) - 1}):
        mlp = obj.mlps[li]
        for s in sorted({1, min(obj.cap, 5)}):
            gen = torch.Generator(device=dev).manual_seed(1000 + 17 * obj.member + s)
            x = (torch.randn(s, H, device=dev, generator=gen)).to(torch.bfloat16)
            rep = mlp.down_proj(mlp.act_fn(mlp.gate_up_proj(x)[0]))[0]
            sh = obj.run(li, x)
            torch.accelerator.synchronize(dev)
            xf = x.float()
            hf = xf @ mlp.gate_up_proj.weight.float().t()
            d = hf.shape[1] // 2
            af = torch.nn.functional.silu(hf[:, :d]) * hf[:, d:]
            ref = af @ mlp.down_proj.weight.float().t()
            scale = float(ref.abs().max())
            e_rep = float((rep.float() - ref).abs().max())
            e_sh = float((sh.float() - ref).abs().max())
            d_sr = float((sh.float() - rep.float()).abs().max())
            bit = int((sh.view(torch.int16) != rep.view(torch.int16)).sum())
            good = e_sh <= 2.0 * e_rep + scale / 256.0
            ok = ok and good
            lines.append(f"L{li} S{s}: |sh-ref| {e_sh:.4g} |rep-ref| {e_rep:.4g} |sh-rep| {d_sr:.4g} "
                         f"bit_ne {bit}/{sh.numel()} scale {scale:.4g} {'ok' if good else 'FAIL'}")
    return ok, "; ".join(lines)


def build(model) -> None:
    """Collective over the world (every rank, same point: the GQA drafter's after-loading). No-op unless
    K31_DRF_NODE_SHARD (env or a K31_AB variant) asks for a group size."""
    want = _want()
    if not want or _STATE["obj"] is not None:
        return
    import torch.distributed as dist

    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.distributed.parallel_state import get_world_group
    from vllm.k31_served_defaults import pd_role

    config = get_current_vllm_config()
    pc = config.parallel_config
    spec = config.speculative_config
    backbone = model.model
    why = None
    if len(want) != 1 or next(iter(want)) not in (4, 8):
        why = f"{ENV} values {sorted(want)} (one of 4, 8 over every K31_AB variant)"
    elif pc.data_parallel_size <= 1 or get_tensor_model_parallel_world_size() != 1:
        why = "not a DEP decode build (drafter TP 1, DP > 1)"
    elif pc.pipeline_parallel_size != 1:
        why = "pipeline parallel"
    elif pd_role(config) != "decode":
        why = "not a P/D decode instance"
    elif pc.use_ubatching:
        why = "micro-batches"
    elif pc.enable_elastic_ep or pc.enable_fault_tolerance:
        why = "elastic EP / fault tolerance"
    elif spec is not None and getattr(spec, "num_speculative_tokens_per_batch_size", None):
        why = "dynamic speculative depth"
    if why is not None:
        logger.info("K31_DRF_NODE_SHARD: replicated drafter MLP: %s", why)
        return
    g = next(iter(want))
    cap = int(os.environ.get("K31_DRF_NODE_SHARD_CAP", "24"))
    world = get_world_group()

    def agree(ok):
        t = torch.tensor([int(ok)], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=world.cpu_group)
        return int(t.item()) == 1

    local = None
    layers = list(getattr(backbone, "layers", []))
    if not layers:
        local = "no drafter layers"
    else:
        for layer in layers:
            mlp = layer.mlp
            gu = getattr(mlp.gate_up_proj, "weight", None)
            dn = getattr(mlp.down_proj, "weight", None)
            if getattr(mlp, "_drf_gu_key", None) is not None:
                local = "gate_up permuted for the K31_DRF_ACT epilogue"
            elif type(mlp.act_fn).__name__ != "SiluAndMul":
                local = f"act {type(mlp.act_fn).__name__}"
            elif gu is None or dn is None or gu.dtype != torch.bfloat16 or dn.dtype != torch.bfloat16:
                local = "gate_up / down not plain BF16"
            elif gu.shape[1] != H or dn.shape[0] != H or gu.shape[0] != 2 * dn.shape[1] or dn.shape[1] % (16 * g):
                local = f"shapes gu {tuple(gu.shape)} dn {tuple(dn.shape)}"
            elif getattr(mlp.gate_up_proj, "bias", None) is not None or getattr(mlp.down_proj, "bias", None) is not None:
                local = "biased MLP"
            if local:
                break
    if not 1 <= cap <= 128:
        local = local or f"K31_DRF_NODE_SHARD_CAP {cap} outside [1, 128]"
    if not agree(local is None):
        logger.warning("K31_DRF_NODE_SHARD: replicated drafter MLP on every rank (this rank: %s)", local or "ok")
        return
    mine = _groups(g)
    if not agree(mine is not None):
        logger.warning("K31_DRF_NODE_SHARD: hosts do not tile into groups of %d; replicated drafter MLP", g)
        return
    group, member, p = mine
    obj, err = None, None
    try:
        obj = DrafterNodeShard(backbone, group, member, p, cap)
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    if not agree(obj is not None):
        logger.warning("K31_DRF_NODE_SHARD: build failed (this rank: %s); replicated drafter MLP", err or "ok")
        return
    ok, txt = False, ""
    try:
        ok, txt = _check(obj, backbone)
    except Exception as e:  # noqa: BLE001
        txt = f"check raised {e!r}"
    logger.info("K31_DRF_NODE_SHARD check (member %d/%d): %s", member, p, txt)
    if not agree(ok):
        logger.warning("K31_DRF_NODE_SHARD: exactness check failed on some rank; replicated drafter MLP")
        return
    _STATE["obj"] = obj
    _install(obj)
    logger.info(
        "K31_DRF_NODE_SHARD: drafter MLP de-replicated over G=%d (member %d, %d layers, I/G %d, cap %d rows/member, "
        "warp engines at gathered rows %s, cuBLAS above; shards +%.2f GB)",
        p, member, len(obj.mlps), obj.n, cap, obj.warm, 3 * obj.n * H * 2 * len(obj.mlps) / 1e9,
    )


def active():
    return _STATE["obj"]
