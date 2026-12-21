# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner side of prefill context parallelism across DP ranks (PFCP).

The scheduler (v1/core/sched/pfcp.py) hands every DP rank the same step plan in
``SchedulerOutput.pfcp``. On a step with a multi-slice pooled request
(``PfcpStepOutput.collective``) every rank of the DP group, including one that
only runs the dummy batch, does, in order:

  1. ``helper_inputs``: one all_to_all of the slices' token ids, owner ->
     helpers (a helper's pseudo request carries placeholder ids);
  2. ``copy_context``: the owner's context KV [0, ctx) of every attention layer
     cache, whole blocks, owner -> helper temporary blocks (one all_to_all per
     cache tensor; skipped when no pooled chunk has context);
  3. the forward runs eager with ``pf_cp.STEP`` set: each KDA layer runs the
     halo + scan exchanges, each DSA layer gathers the helper slices' KV rows
     (models/kimi_k3/nvidia/ops/pf_cp.py).
The owner's batch row is its last slice (the scheduler advanced its computed
tokens by the earlier slices), so logits, final KDA / conv state and its own KV
land where the request lives; helpers' rows are discarded with the pseudo
requests.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist

from vllm.models.kimi_k3.nvidia.ops import pf_cp
from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch


def is_mamba_layer(kvg, name: str) -> bool:
    spec = kvg.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.kv_cache_specs[name]
    return isinstance(spec, MambaSpec)


def collective(out: Any) -> bool:
    return out is not None and bool(getattr(out, "collective", False))


def _group():
    from vllm.distributed.parallel_state import get_dp_group

    return get_dp_group().device_group


def _tensors(kv):
    if isinstance(kv, torch.Tensor):
        if kv.numel():
            yield kv
    elif isinstance(kv, (list, tuple)):
        for item in kv:
            yield from _tensors(item)


def _block_dim(t: torch.Tensor, num_blocks: int) -> tuple[int, int]:
    for dim in range(min(2, t.dim())):
        if t.shape[dim] >= num_blocks and t.shape[dim] % num_blocks == 0:
            return dim, t.shape[dim] // num_blocks
    raise ValueError(f"PFCP: no block dim of {num_blocks} in {tuple(t.shape)}")


class PfcpRunner:
    def __init__(self, runner):
        self.r = runner
        self.stash = None  # plan of a step this rank runs as the dummy batch
        self.stats = dict(steps=0, ctx_bytes=0)
        # Engineered exchange state
        self._slot_rule: dict[str, str] = {}  # DSA cache name -> verified slot rule
        self._symm = None  # pf_cp_xk.XkSymm (grown on demand, collective)
        self._symm_caps = (0, 0, 0)
        self._ship = None  # pf_cp_xk.CtxShipper (own communicator)
        self._kda_heads: int | None = None
        self._kda_chans: int | None = None
        self.knobs = pf_cp.knobs()

    # -- step setup --------------------------------------------------------------
    def build(
        self,
        out,
        input_batch: InputBatch | None,
        block_tables: tuple[torch.Tensor, ...] | None,
        attn_metadata: dict | None = None,
    ) -> pf_cp.PfcpStep:
        """The step context, after prepare_attn (input_batch None: dummy run)."""
        r = self.r
        plan = out.plan
        assert plan.rank == r.dp_rank, (plan.rank, r.dp_rank)
        group = _group()
        reqs = plan.reqs
        seq_of: dict[tuple[int, int], int] = {}
        if input_batch is not None:
            row = {rid: i for i, rid in enumerate(input_batch.req_ids)}
            for rid, (ri, _skip, _chunk) in out.owner.items():
                if reqs[ri].multi:
                    seq_of[(ri, len(reqs[ri].slices) - 1)] = row[rid]
            for rid, (ri, p) in out.helpers.items():
                seq_of[(ri, p)] = row[rid]
        qsl = input_batch.query_start_loc_np if input_batch is not None else None
        works = []
        for ri, p in plan.local():
            if not reqs[ri].multi:
                continue
            seq = seq_of[(ri, p)]
            lo, hi = int(qsl[seq]), int(qsl[seq + 1])
            assert hi - lo == reqs[ri].slices[p].tokens, (ri, p, lo, hi)
            works.append(pf_cp.PfcpWork(ri, p, lo, hi, seq))
        kv_cfg = r.kv_cache_config
        groups = kv_cfg.kv_cache_groups
        bsizes = r.block_tables.block_sizes
        # KDA: the slot holding an owned request's state at ctx.
        x0_slots: dict[str, dict[int, int]] = {}
        owned = [
            (ri, seq_of[(ri, len(rq.slices) - 1)])
            for ri, rq in enumerate(reqs)
            if rq.multi and rq.owner == plan.rank
        ]
        self._x0_lists: dict[str, list[int]] = {}
        for g, kvg in enumerate(groups):
            kda_names = [n for n in kvg.layer_names if is_mamba_layer(kvg, n)]
            if not kda_names:
                continue
            slots = {}
            for ri, seq in owned:
                ctx = reqs[ri].ctx
                if ctx == 0:
                    slots[ri] = -1
                else:
                    assert block_tables is not None
                    col = (ctx - 1) // bsizes[g]
                    slots[ri] = int(block_tables[g][seq, col])
            for name in kda_names:
                x0_slots[name] = slots
                self._x0_lists[name] = [slots[ri] for ri, _seq in owned]
        # DSA: rows sent (non-last local slices) and rows inserted here.
        sp = pf_cp.send_plan(plan)
        sizes = [sum(reqs[ri].slices[p].tokens for ri, p, _ in s) for s in sp]
        m = max(sizes) if sizes else 0
        send_rows = []
        for ri, p, _off in sp[plan.rank]:
            w = next(w for w in works if (w.req, w.idx) == (ri, p))
            send_rows.append((w.lo, w.hi))
        off_of = {(ri, p): (src, off) for src, s in enumerate(sp) for ri, p, off in s}
        idx_parts, pos_parts, seq_parts = [], [], []
        for w in works:
            rq = reqs[w.req]
            last = len(rq.slices) - 1
            need = range(last) if w.idx == last else range(w.idx)
            for q in need:
                s = rq.slices[q]
                src, off = off_of[(w.req, q)]
                idx_parts.append(np.arange(s.tokens) + src * m + off)
                pos_parts.append(np.arange(s.tokens) + rq.ctx + s.start)
                seq_parts.append(np.full(s.tokens, w.seq))
        recv_index = None
        dsa_slots: dict[str, torch.Tensor] = {}
        dev = r.device
        if idx_parts:
            recv_index = torch.from_numpy(np.concatenate(idx_parts)).to(dev)
            pos = torch.from_numpy(np.concatenate(pos_parts)).to(dev)
            seqs = torch.from_numpy(np.concatenate(seq_parts)).to(dev)
            assert block_tables is not None and input_batch is not None
            attn_groups = r.step_attn_groups
            # this step's own rows, to tell each layer's slot rule apart
            nt = int(qsl[input_batch.num_reqs])
            own_seq = torch.from_numpy(
                np.repeat(np.arange(input_batch.num_reqs), np.diff(qsl[: input_batch.num_reqs + 1]))
            ).to(dev)
            own_pos = input_batch.positions[:nt].to(torch.int64)
            for g, kvg in enumerate(groups):
                names = [n for n in kvg.layer_names if not is_mamba_layer(kvg, n)]
                if not names:
                    continue
                bs = bsizes[g]
                bt = block_tables[g]
                # Candidate slot rules, each checked against this step's own rows
                # in the layer's metadata (helper rows must follow the same one):
                #  lin:   manager block table, linear
                #  klin:  packed kernel blocks (map_to_kernel_slot_mapping)
                #  ktail: DSA indexer keys, one circular tail kernel block per
                #         request (mla/indexer.py compute_kpool_tail_slot_mapping
                #         on the kernel block table; measured on L13 NVFP4: the
                #         metadata is kernel_block_table[req, 0] * 64 + pos, i.e.
                #         kbt / ktail_m, identical within one manager block, which
                #         a CP chunk never crosses: pfcp.py section())
                def rules(sq, ps, ag=None):
                    out = {"lin": bt[sq, ps // bs].to(torch.int64) * bs + ps % bs}
                    if ag is not None and ag.kernel_block_size is not None:
                        out["klin"] = ag.map_to_kernel_slot_mapping(
                            out["lin"], out=torch.empty_like(out["lin"])
                        )
                        kbs = ag.kernel_block_size
                        kbt = ag.map_to_kernel_block_table(bt)
                        k0 = kbt[sq, 0].to(torch.int64) * kbs
                        # kernel-block linear (a request's kernel blocks in order)
                        out["kbt"] = kbt[sq, ps // kbs].to(torch.int64) * kbs + ps % kbs
                        # tail from the first kernel block, kpool = manager block
                        out["ktail_m"] = k0 + ps % bs
                        out["ktail"] = k0 + ps % kbs
                    else:
                        out["tail"] = bt[sq, 0].to(torch.int64) * bs + ps % bs
                    return out

                ag_of = {}
                for ag in (a for gs in attn_groups for a in gs):
                    if ag.kv_cache_group_id == g:
                        for name in ag.layer_names:
                            ag_of[name] = ag
                # helper slot tensors per (kernel layout, rule): computed once
                # per step and shared by every layer with that layout
                memo: dict = {}

                def helper_rules(ag):
                    key = None if ag is None else (ag.kernel_block_size, id(ag))
                    if ag is not None:
                        # layers sharing a kernel block size share the mapping
                        key = ("k", ag.kernel_block_size)
                    got = memo.get(key)
                    if got is None:
                        got = memo[key] = rules(seqs, pos, ag)
                    return got

                for name in names:
                    ag = ag_of.get(name)
                    md = attn_metadata.get(name) if attn_metadata is not None else None
                    sm = getattr(md, "slot_mapping", None)
                    known = self._slot_rule.get(name)
                    if known is not None and sm is not None and nt:
                        # (verified on an earlier step: the rule is a property of
                        # the layer's cache layout, not of the step; re-checking
                        # costs a host sync per cache)
                        helper = helper_rules(ag)
                        if known in helper:
                            dsa_slots[name] = helper[known]
                            continue
                    helper = helper_rules(ag)
                    if sm is None or nt == 0:
                        # (MLA layers: written through the step's manager slot
                        # mapping, mapped to kernel blocks when packed)
                        dsa_slots[name] = helper.get("klin", helper["lin"])
                        continue
                    sm = sm.flatten()[:nt].to(torch.int64)
                    own = rules(own_seq, own_pos, ag)
                    hit = [k for k, v in own.items() if torch.equal(sm, v)]
                    if not hit:
                        raise AssertionError(
                            f"PFCP: no slot rule matches {name}: metadata "
                            f"{sm[:4].tolist()}..{sm[-2:].tolist()} vs "
                            + str({k: v[:4].tolist() for k, v in own.items()})
                        )
                    dsa_slots[name] = helper[hit[0]]
                    self._slot_rule[name] = hit[0]
                    self.stats.setdefault("slot_rule", {})[name] = hit[0]
            bad = [n for n, v in dsa_slots.items() if v is None]
            assert not bad, f"PFCP: unknown slot rule for {bad}"
        self.stats["steps"] += 1
        return pf_cp.PfcpStep(
            plan=plan,
            group=group,
            works=works,
            x0_slots=x0_slots,
            dsa_recv_index=recv_index,
            dsa_slots=dsa_slots,
            dsa_max_send=m,
            dsa_send_rows=send_rows,
            stats={},
        )

    # -- 1. helper token ids -----------------------------------------------------
    def helper_inputs(self, st: pf_cp.PfcpStep, input_ids: torch.Tensor | None):
        r = self.r
        plan = st.plan
        world, me = plan.world, plan.rank
        dev = r.device
        dtype = input_ids.dtype if input_ids is not None else torch.int32
        # all_to_all_single: the send buffer is grouped by destination rank;
        # inside a group (and in the receive buffer, per source) plan order.
        by_dst: list[list[torch.Tensor]] = [[] for _ in range(world)]
        in_splits, out_splits = [0] * world, [0] * world
        for ri, rq in enumerate(plan.reqs):
            if not rq.multi:
                continue
            for p, s in enumerate(rq.slices[:-1]):
                if rq.owner == me:
                    req_idx = self._owner_req_index(ri)
                    a = rq.ctx + s.start
                    toks = r.req_states.all_token_ids.gpu[req_idx, a : a + s.tokens]
                    by_dst[s.rank].append(toks.to(device=dev, dtype=dtype))
                    in_splits[s.rank] += s.tokens
                if s.rank == me:
                    out_splits[rq.owner] += s.tokens
        send_parts = [x for parts in by_dst for x in parts]
        send = (
            torch.cat(send_parts) if send_parts else torch.empty(0, dtype=dtype, device=dev)
        )
        recv = torch.empty(sum(out_splits), dtype=dtype, device=dev)
        dist.all_to_all_single(recv, send, out_splits, in_splits, group=st.group)
        # recv is ordered by source rank, then plan order: place it.
        off = 0
        for src in range(world):
            for ri, rq in enumerate(plan.reqs):
                if not rq.multi or rq.owner != src:
                    continue
                for p, s in enumerate(rq.slices[:-1]):
                    if s.rank != me:
                        continue
                    w = next(w for w in st.works if (w.req, w.idx) == (ri, p))
                    assert input_ids is not None
                    input_ids[w.lo : w.hi] = recv[off : off + s.tokens]
                    off += s.tokens

    def _owner_req_index(self, ri: int) -> int:
        out = self._out
        for rid, (j, _skip, _chunk) in out.owner.items():
            if j == ri:
                return self.r.req_states.req_id_to_index[rid]
        raise KeyError(ri)

    # -- 2. context KV -------------------------------------------------------------
    def copy_context(self, st: pf_cp.PfcpStep, block_tables) -> None:
        r = self.r
        plan = st.plan
        me, world = plan.rank, plan.world
        reqs = plan.reqs
        xfer = [
            (ri, rq) for ri, rq in enumerate(reqs) if rq.multi and rq.ctx > 0
        ]
        if not xfer:
            return
        kv_cfg = r.kv_cache_config
        nblocks = kv_cfg.num_blocks
        ctx_fwd = r.vllm_config.compilation_config.static_forward_context
        seq = {(w.req, w.idx): w.seq for w in st.works}
        for g, kvg in enumerate(kv_cfg.kv_cache_groups):
            names = [n for n in kvg.layer_names if not is_mamba_layer(kvg, n)]
            if not names:
                continue
            bs = r.block_tables.block_sizes[g]
            ag_of = {}
            for ag in (a for gs in r.attn_groups for a in gs):
                if ag.kv_cache_group_id != g:
                    continue
                for name in ag.layer_names:
                    ag_of[name] = ag
            for name in names:
                layer = ctx_fwd.get(name)
                kv = getattr(layer, "kv_cache", None)
                ag = ag_of.get(name)
                if ag is not None and ag.kernel_block_stride and isinstance(
                    kv, torch.Tensor
                ):
                    kv = ag.map_kv_cache_to_manager_blocks(kv, nblocks)
                for t in _tensors(kv):
                    self._xfer_tensor(t, nblocks, bs, g, xfer, seq, block_tables, st)

    def _xfer_tensor(self, t, nblocks, bs, g, xfer, seq, block_tables, st):
        plan = st.plan
        me, world = plan.rank, plan.world
        dim, factor = _block_dim(t, nblocks)
        per_block = t.numel() // t.shape[dim] * factor
        dev = t.device
        sel: list[list[torch.Tensor]] = [[] for _ in range(world)]
        in_splits, out_splits = [0] * world, [0] * world
        recv_dst = []
        for ri, rq in xfer:
            nb = -(-rq.ctx // bs)
            helpers = [(p, s) for p, s in enumerate(rq.slices[:-1])]
            for p, s in helpers:
                if rq.owner == me:
                    oseq = seq[(ri, len(rq.slices) - 1)]
                    blocks = block_tables[g][oseq, :nb].to(torch.int64)
                    idx = (blocks[:, None] * factor + torch.arange(factor, device=dev)).flatten()
                    sel[s.rank].append(t.index_select(dim, idx).reshape(-1))
                    in_splits[s.rank] += nb * per_block
                if s.rank == me:
                    out_splits[rq.owner] += nb * per_block
                    hb = block_tables[g][seq[(ri, p)], :nb].to(torch.int64)
                    hidx = (hb[:, None] * factor + torch.arange(factor, device=dev)).flatten()
                    recv_dst.append((rq.owner, ri, hidx, nb))
        flat = [x for parts in sel for x in parts]
        send = torch.cat(flat) if flat else torch.empty(0, dtype=t.dtype, device=dev)
        recv = torch.empty(sum(out_splits), dtype=t.dtype, device=dev)
        dist.all_to_all_single(recv, send, out_splits, in_splits, group=st.group)
        self.stats["ctx_bytes"] += recv.numel() * recv.element_size()
        off = 0
        # recv order: by source rank, then the plan order of (request, slice).
        for src in range(world):
            for owner, ri, hidx, nb in recv_dst:
                if owner != src:
                    continue
                n = nb * per_block
                shape = list(t.shape)
                shape[dim] = hidx.numel()
                t.index_copy_(dim, hidx, recv[off : off + n].view(shape))
                off += n

    # -- entry points used by GPUModelRunner.execute_model -------------------------
    def begin(
        self, out, input_batch, block_tables, input_ids, attn_metadata=None
    ) -> pf_cp.PfcpStep:
        """Set up a collective PFCP step: steps 1-2, then pf_cp.STEP."""
        self._out = out
        t0 = time.perf_counter()
        self.knobs = xk, _rows, ablate = pf_cp.knobs()
        nvtx = torch.cuda.nvtx
        tp = self.stats.setdefault("host_parts", {})

        def mark(key, t):
            now = time.perf_counter()
            lst = tp.setdefault(key, [])
            lst.append(round((now - t) * 1e3, 3))
            del lst[:-64]
            return now

        nvtx.range_push("pfcp.build")
        st = self.build(out, input_batch, block_tables, attn_metadata)
        st.ablate = ablate
        t1 = mark("build", t0)
        if xk != "off":
            self._build_xk(st, xk)
        t1 = mark("xk", t1)
        nvtx.range_pop()
        nvtx.range_push("pfcp.ids")
        if "ids" not in ablate:
            self.helper_inputs(st, input_ids if input_batch is not None else None)
        t1 = mark("ids", t1)
        nvtx.range_pop()
        nvtx.range_push("pfcp.ctx")
        if "ctx" not in ablate:
            if st.xs is not None and self._ship_ok(st):
                self._ship_context(st, block_tables)
            else:
                self.copy_context(st, block_tables)
        mark("ctx", t1)
        nvtx.range_pop()
        # host time of the step setup (plan tables, ids, ctx launch), last 64
        h = self.stats.setdefault("host_ms", [])
        h.append(round((time.perf_counter() - t0) * 1e3, 3))
        del h[:-64]
        pf_cp.STEP = st
        return st

    @staticmethod
    def end() -> None:
        st = pf_cp.STEP
        if st is not None and st.ship is not None:
            # helper temporary blocks are freed after the step: no broadcast
            # may still be writing into them
            st.ship.wait_all()
        pf_cp.STEP = None

    # -- Engineered exchange (ops/pf_cp_xk.py) ------------------------------
    def _kda_dims(self) -> tuple[int, int]:
        if self._kda_heads is None:
            ctx_fwd = self.r.vllm_config.compilation_config.static_forward_context
            for layer in ctx_fwd.values():
                if hasattr(layer, "local_num_heads") and hasattr(layer, "conv_size"):
                    self._kda_heads = int(layer.local_num_heads)
                    self._kda_chans = 3 * int(layer.local_projection_size)
                    break
            else:
                raise AssertionError("PFCP: no KDA layer found")
        return self._kda_heads, self._kda_chans

    def _build_xk(self, st: pf_cp.PfcpStep, mode: str) -> None:
        from vllm.models.kimi_k3.nvidia.ops import pf_cp_xk as XK

        plan = st.plan
        H, C = self._kda_dims()
        lists = self._x0_lists
        base = next(iter(lists.values())) if lists else None
        xs = XK.XkStep(
            plan,
            heads=H,
            device=self.r.device,
            rows=[(w.lo, w.hi) for w in st.works],
            x0_slots=base,
            conv_width=3,
        )
        assert xs.works == [(w.req, w.idx) for w in st.works], (xs.works, st.works)
        # x0 slots per KDA layer: one table unless KV groups disagree
        uniq = {tuple(v) for v in lists.values()}
        self.stats["x0_uniform"] = len(uniq) <= 1
        if len(uniq) > 1:
            tabs = {}
            for name, v in lists.items():
                t = tabs.get(tuple(v))
                if t is None:
                    t = torch.tensor(v or [-1], dtype=torch.int64, device=xs.dev)
                    tabs[tuple(v)] = t
                st.xk_x0slot[name] = t
        st.xs = xs
        if mode == "symm":
            st.symm = self._symm_for(plan, H, C)

    def _symm_for(self, plan, H: int, C: int):
        """XkSymm sized from rank-independent plan bounds (every rank decides
        the same; growing it is a collective rendezvous)."""
        from vllm.models.kimi_k3.nvidia.ops import pf_cp_xk as XK
        from vllm.v1.core.sched.pf_cp_plan import head_shards

        W = plan.world
        hs = max(hi - lo for lo, hi in head_shards(H, W))
        DD = 128 * 128
        multi = [r for r in plan.reqs if r.multi]
        need1 = sum((len(r.slices) - 1) * 2 + 1 for r in multi) * hs * DD
        nloc = max(
            sum(1 for r in multi for s in r.slices if s.rank == q) for q in range(W)
        )
        need2 = nloc * H * DD
        needh = nloc * 3 * C
        caps = self._symm_caps
        if self._symm is None or need1 > caps[0] or need2 > caps[1] or needh > caps[2]:
            # at least one pooled request split over every rank, x1.25 headroom
            floor1 = (2 * W - 1) * hs * DD
            caps = (
                int(max(need1, floor1, caps[0]) * 1.25),
                int(max(need2, 2 * H * DD, caps[1]) * 1.25),
                int(max(needh, 2 * 3 * C, caps[2]) * 1.25),
            )
            self._symm = None
            self._symm = XK.XkSymm(_group(), self.r.device, cap_halo=caps[2], cap1=caps[0],
                                   cap2=caps[1])  # fmt: skip
            self._symm_caps = caps
            self.stats["symm_caps"] = caps
        return self._symm

    def _ship_ok(self, st) -> bool:
        """CtxShipper needs at most one slice per (request, rank) among the
        helpers (one broadcast destination per request on a rank)."""
        seen = set()
        for w in st.works:
            rq = st.plan.reqs[w.req]
            if w.idx == len(rq.slices) - 1:
                continue
            if w.req in seen:
                return False
            seen.add(w.req)
        return True

    def _ship_context(self, st: pf_cp.PfcpStep, block_tables) -> None:
        from vllm.models.kimi_k3.nvidia.ops import pf_cp_xk as XK

        r = self.r
        plan = st.plan
        me = plan.rank
        reqs = plan.reqs
        xfer = [(ri, rq) for ri, rq in enumerate(reqs) if rq.multi and rq.ctx > 0]
        if not xfer:
            return
        if self._ship is None:
            if XK.CtxShipper.MODE == "sync":
                # main stream, DP group (no side stream: deadlocks with MegaMoE)
                side = _group()
            else:
                from vllm.distributed.parallel_state import get_dp_group

                side = dist.new_group(
                    ranks=list(get_dp_group().ranks), use_local_synchronization=True
                )
            self._ship = XK.CtxShipper(side, r.device)
        kv_cfg = r.kv_cache_config
        nblocks = kv_cfg.num_blocks
        ctx_fwd = r.vllm_config.compilation_config.static_forward_context
        seq = {(w.req, w.idx): w.seq for w in st.works}
        layers = []
        bs_all = set()
        for g, kvg in enumerate(kv_cfg.kv_cache_groups):
            names = [n for n in kvg.layer_names if not is_mamba_layer(kvg, n)]
            if not names:
                continue
            bs = r.block_tables.block_sizes[g]
            bs_all.add(bs)
            rows, keys = [], []
            for ri, rq in xfer:
                nb = -(-rq.ctx // bs)
                if rq.owner == me:
                    s_ = seq[(ri, len(rq.slices) - 1)]
                else:
                    mine = [p for p, sl in enumerate(rq.slices[:-1]) if sl.rank == me]
                    if not mine:
                        continue
                    s_ = seq[(ri, mine[0])]
                rows.append(block_tables[g][s_, :nb])
                keys.append(ri)
            ids = {}
            if rows:
                # one host sync per KV group (block ids of the owner / helper rows)
                flat = torch.cat(rows).tolist()
                o = 0
                for ri, t in zip(keys, rows):
                    ids[ri] = flat[o : o + t.numel()]
                    o += t.numel()
            ag_of = {}
            for ag in (a for gs in r.attn_groups for a in gs):
                if ag.kv_cache_group_id == g:
                    for name in ag.layer_names:
                        ag_of[name] = ag
            for name in names:
                layer = ctx_fwd.get(name)
                kv = getattr(layer, "kv_cache", None)
                ag = ag_of.get(name)
                if ag is not None and ag.kernel_block_stride and isinstance(kv, torch.Tensor):
                    kv = ag.map_kv_cache_to_manager_blocks(kv, nblocks)
                ts = list(_tensors(kv))
                if ts:
                    layers.append((name, ts, ids))
        assert len(bs_all) == 1, bs_all

        def order(item):
            parts = item[0].split(".")
            nums = [int(x) for x in parts if x.isdigit()]
            return (nums[0] if nums else 1 << 30, item[0])

        layers.sort(key=order)
        self._ship.start(plan, layers, nblocks, bs_all.pop())
        st.ship = self._ship
