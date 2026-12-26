# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prepared MoE provider: one model owner serializes its scratch, no tensor pointers
are rebound at execution, and the side stream joins before the tail."""

import os
from copy import copy

import torch

import vllm.envs as envs

from ..common.policy import batch_table, low_latency
from .experts_runtime import scratch as expert_scratch
from .shared import scratch as shared_scratch


class MoEScratch:
    def __init__(self, tp, device, batches):
        self.tp, self.device, self.batches = tp, torch.device(device), tuple(batches)
        cap, h = max(batches), 6144 // tp
        with torch.accelerator.device_index(self.device.index):
            self.stream = torch.cuda.Stream(device=self.device)
            # ``SharedFront.gated`` batches: their tail Lamport-polls the shared rows
            # instead of joining the side stream, so the shared expert runs at the
            # greatest priority (its CTAs take freed SMs first) and never trails.
            top = torch.cuda.Stream.priority_range()[1]
            self.urgent = torch.cuda.Stream(device=self.device, priority=top)
            self.pending = False  # ``urgent`` work the main stream has not joined
            self.begin, self.shared_done = torch.cuda.Event(), torch.cuda.Event()
            self.gate_done = torch.cuda.Event()  # the split shared expert's front half
            f32, i32, bf16 = torch.float32, torch.int32, torch.bfloat16
            empty = lambda s, t=bf16: torch.empty(s, dtype=t, device=self.device)
            self.latent = empty((cap, 3584))
            self.front: tuple = (empty((cap, 896), f32), empty((cap, 2 * h), f32))
            self.front += (empty((cap, 16), i32), empty((cap, 16)), empty((cap, h)))
            self.front += (empty((cap, 7168)), self.latent)
            self.expanded = empty((cap * 16, 3584))
            self.experts = expert_scratch(tp, self.device)
            self.verify_workspaces: dict[tuple[int, bool], torch.Tensor] = {}
            # The experts' plan (MXFP8 x), written by the routing kernel at B>8.
            self.plan = self.experts["plan"]
            self.shared = shared_scratch(self.device)  # fused shared-expert counters
            # W112 batches past 64 rows: the wide experts engine's own workspace,
            # plan and routing lists (never shared with the B <= 64 engines).
            self.wide_experts = None
            if any(b > 64 for b in batches):
                self.wide_experts = expert_scratch(tp, self.device, wide=True)
        self.views = {}
        for b in batches:
            experts = self.experts if b <= 64 else self.wide_experts
            self.views[b] = (self.latent[:b], self.expanded[: b * 16], experts)

    def join(self):
        """The main stream waits for the urgent side stream (once per step)."""
        if self.pending:
            torch.cuda.current_stream(self.device).wait_stream(self.urgent)
            self.pending = False


# TP8 B16: the experts start beside the split gate/up half (+1% E2E).
JOIN = {8: "9-16:0", 16: "", 32: ""}
# K31_S20J=1: TP8 verify batches of 17-32 rows (four to six requests at k = 4) also
# launch the routed experts beside the split gate/up half, so the claimed experts'
# release at the routing kernel's entry (experts_runtime.EXP8_EARLY) is not held
# behind the shared expert's gate/up kernel. Only the launch dependency changes:
# the tail still joins the side stream, and every kernel reads and writes the same
# data. Default on with VLLM_KIMI_K3_LOW_LATENCY_DECODE, else off.
if low_latency("K31_S20J") == "1":
    JOIN[8] += ",17-32:0"


# In-step bench only (VLLM_K31_FORCE_D=1, never in served runs; ported from k31gb/wide
# 162b73bea2 + 6fbb70fe02 for the HARNESS hot bench): after routing, every specialized
# MoE layer's top-k ids are replaced by a fixed set with D distinct experts
# (`set_force_d`, seeded per layer: identical on every rank), so arms can be timed at
# chosen expert diversities. D = 0: routing untouched. A capture records the copy only
# while D > 0; the set is read at replay.
FORCE_D = {"on": os.environ.get("VLLM_K31_FORCE_D") == "1", "d": 0, "bufs": {}}
# Cold-bench form (k31-gb300 DSA-5): VLLM_K31_FORCE_D_N=<D> sets D at import; buffers are filled as created.
if FORCE_D["on"]:
    FORCE_D["d"] = int(os.environ.get("VLLM_K31_FORCE_D_N", "0"))


def forced_ids(d, rows, layer_idx, experts=896, topk=16):
    """D distinct experts per layer: row t takes the 16 consecutive picks starting at start + 16 t of the
    layer's D-set, with ONE shared window start (as f1_bench), so the step's true distinct count is
    min(D, rows x 16) (d84 = true D 84). EXPK0 12-11: the old per-row random starts left nominal d84 at true
    D ~68 (47-84 per layer); VLLM_K31_FORCE_D_ROWWIN=1 restores that form for comparison with older numbers."""
    gen = torch.Generator().manual_seed(1000003 * (layer_idx or 0) + d)
    sel = torch.randperm(experts, generator=gen)[:d]
    out = torch.empty(rows, topk, dtype=torch.int32)
    rowwin = os.environ.get("VLLM_K31_FORCE_D_ROWWIN", "0") == "1"
    start = int(torch.randint(0, d, (1,), generator=gen))
    for t in range(rows):
        if rowwin:
            start = int(torch.randint(0, d, (1,), generator=gen))
        out[t] = sel[(start + torch.arange(topk) + t * topk) % d]
    return out


def set_force_d(d):
    """Fill every layer's forced ids for D distinct experts (0: off)."""
    FORCE_D["d"] = int(d)
    if d:
        assert d >= 16, d
        for (layer, rows), buf in FORCE_D["bufs"].items():
            buf.copy_(forced_ids(int(d), rows, layer))


class PreparedMoE:
    def __init__(self, front, experts, tail, state, *, prefetch=None, layer_idx=None):
        self.front, self.experts, self.tail, self.state = front, experts, tail, state
        self.prefetch, self.layer_idx = prefetch, layer_idx
        if FORCE_D["on"]:
            for b in state.batches:
                FORCE_D["bufs"][(layer_idx, b)] = torch.zeros(
                    b, 16, dtype=torch.int32, device=state.device
                )
                if FORCE_D["d"]:
                    FORCE_D["bufs"][(layer_idx, b)].copy_(forced_ids(FORCE_D["d"], b, layer_idx))
        self.small_batch = None  # optional small-batch chain
        # Split batches whose routed experts launch beside the shared expert's
        # gate/up half instead of after it.
        self.join = batch_table(JOIN[state.tp])
        self.sms = torch.cuda.get_device_properties(state.device).multi_processor_count
        for b, sms in front.split.items():  # the split's down CTAs take the SMs left
            experts.grids[b] = min(experts.grid_for(b), self.sms - sms)
        for b, sms in getattr(front, "sd_sms", {}).items():  # K31_SHARED_SD
            experts.grids[b] = min(experts.grid_for(b), self.sms - sms)
        if _GRID_CAP:  # K31_EXP_GRID_CAP (debug): cap the routed experts' grid (co-residency probe)
            for b in state.batches:
                experts.grids[b] = min(experts.grid_for(b), _GRID_CAP)
        if _DUMP_IDS[0] > 0 and layer_idx is not None and layer_idx <= 1:
            print(f"K31_DUMP_IDS layer {layer_idx} experts grids "
                  f"{ {b: experts.grid_for(b) for b in state.batches} } sms {self.sms} split "
                  f"{dict(front.split)} sd_sms {dict(getattr(front, 'sd_sms', {}))}", flush=True)
        # Batches whose experts prefetch the next layer's attention weights in-kernel
        # (runtime.prefetch.EXPERTS_AHEAD): their (address, bytes) table.
        self.ahead: dict[int, torch.Tensor] = {}
        if hasattr(experts, "attach_shared_down"):  # K31_TP16_EXPERTS
            experts.attach_shared_down(front.down.weight)
        for b in state.batches:
            _, expanded, buffers = state.views[b]
            publish, planned = tail.publish.get(b, ()), front.planned(b)
            twoshot = b in tail.twoshots
            table = None if prefetch is None else prefetch.ahead(layer_idx, b)
            args = (b, buffers, expanded, publish, planned, twoshot, True)
            # W112 batches past 64 rows: the wide engine over the routing lists.
            listed = b in front.listed
            experts.prepare(*args, ahead=table is not None, listed=listed)
            if table is not None and experts.ahead[b]:
                self.ahead[b] = table

    def direct_verify(self, b):
        """Pack per-unit route offsets once for selected TP8 k5 verify batches."""
        from .experts_runtime import EXP8, EXP8_GRID

        e = self.experts
        claims, grid = {
            12: (1, 140),
            18: (1, 144),
            24: (2, 146),
            30: (1, 146),
        }[b]
        if (
            self.sms != 152
            or _GRID_CAP
            or FORCE_D["on"]
            or e.tp != 8
            or e.experts != 896
            or e.grid_for(b) != grid
            or EXP8[8].get(b) != claims
            or b in EXP8_GRID[8]
            or not self.tail.publish.get(b)
            or b in self.tail.twoshots
            or (self.small_batch is not None and b in self.small_batch.batches)
        ):
            return self
        alt = copy(self)
        alt.front = self.front.verify_gate(b).verify_front(b)
        routed = alt.experts = copy(e)
        routed.prepared, routed.ahead = {}, {}
        _, expanded, buffers = self.state.views[b]
        routed.prepare(
            b, buffers, expanded, self.tail.publish[b], self.front.planned(b),
            False, early=True, ahead=b in self.ahead, direct=True,
        )
        return alt

    def single_verify(self):
        """Balance the FC2 tail with one tile pair per claim for TP8 k5 B1."""
        from .experts_runtime import EXP8, EXP8_GRID, streamed

        b = 6
        e = self.experts
        if (
            self.sms != 152
            or _GRID_CAP
            or FORCE_D["on"]
            or self.state.tp != 8
            or e.tp != 8
            or e.experts != 896
            or e.grid_for(b) != 128
            or EXP8[8].get(b)
            or b in EXP8_GRID[8]
            or not streamed(b)
            or not self.tail.publish.get(b)
            or b in self.tail.twoshots
            or (self.small_batch is not None and b in self.small_batch.batches)
        ):
            return self

        # Serialized graphs can reuse the same buffers. Keep the q=1 launch
        # and its ahead flag intact when it also has six rows.
        alt = copy(self)
        alt.front = self.front.verify_front(b)
        routed = alt.experts = copy(e)
        routed.prepared, routed.ahead = {}, {}
        _, expanded, buffers = self.state.views[b]
        routed.prepare(
            b, buffers, expanded, self.tail.publish[b], self.front.planned(b),
            False, early=True, ahead=b in self.ahead, claimed=1, single_verify=True,
        )
        return alt

    def claimed_verify(self, b, renorm, *, pair_index=False):
        """Prepare one TP16 k7 verification width on a 152-SM GB300."""
        from .front import STEP_CAP, compile_down, compile_route

        state, f, e = self.state, self.front, self.experts
        if b not in (16, 24, 32) or (pair_index and b != 16):
            return self
        cuts = 149 if b == 32 else 148
        if (
            self.sms != 152
            or _GRID_CAP
            or FORCE_D["on"]
            or not hasattr(e, "attach_shared_down")
            or e.q32
            or e.tp != 16
            or e.experts != 896
            or e.grid_for(b) != cuts
            or e.prepared[b][7] is None
            or f.split.get(b) != self.sms - cuts
            or not f.planned(b)
            or f.merged_batch(b)
            or f.gated(b)
            or b not in self.tail.publish
            or b in self.tail.twoshots
            or (self.small_batch is not None and b in self.small_batch.batches)
        ):
            return self

        # Graphs share the router plan but must never advance each other's
        # persistent FC2 counters, including the unindexed T16 fallback.
        key = (b, pair_index)
        if key not in state.verify_workspaces:
            state.verify_workspaces[key] = torch.full_like(
                state.experts["workspace"], 255
            )
        buffers = {"workspace": state.verify_workspaces[key], "plan": state.plan}
        alt = copy(self)
        alt.front, alt.experts = copy(f), copy(e)
        # Release the experts at route entry and overlap gate/up. The tail
        # still waits on shared_done before consuming either branch.
        alt.join = {b: 0}
        alt.front.split = {b: 7 if b == 16 else 4}
        views, pre, _, situ, args, extra, (gate, down) = f.plans[b]
        dev = state.device.index
        route = compile_route(
            b, f.shared, renorm, (True, True, False), dev, True, True, True, STEP_CAP
        )
        if f.split[b] != alt.front.split[b]:
            down = compile_down(state.tp, b, dev, alt.front.split[b])
        alt.front.plans = {b: (views, pre, route, situ, args, extra, (gate, down))}

        # Preserve the original FC1 cuts and thus FP32 reduction order,
        # even at 32 rows where 148 routed CTAs execute 149 cuts.
        routed = alt.experts
        routed.grids = {b: self.sms - alt.front.split[b]}
        routed.prepared, routed.finals, routed.ahead = {}, {}, {}
        routed.shpf_batches = set()
        routed.prepare(
            b,
            buffers,
            state.views[b][1],
            self.tail.publish[b],
            planned=True,
            early=True,
            ahead=b in self.ahead,
            claimed=4 if envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY else 2,
            fc1_cuts=cuts,
            pair_index=pair_index,
            lag=84 if envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY else 0,
        )
        return alt

    def force_ids(self, ids, rows):
        """VLLM_K31_FORCE_D (bench only): the routed experts read this layer's forced ids.
        Default: hand the experts the per-layer forced buffer itself (no device copy on the
        critical path; the router's own ids are written and left unread, as served decode
        pays nothing here). VLLM_K31_FORCE_D_COPY=1 (read at capture, so a hot-server env arm): the old in-place copy (+~2.1 us/layer).
        Returns the ids tensor the experts (group/run) must take."""
        if not FORCE_D["on"] or not FORCE_D["d"] or rows in self.front.listed:
            return ids
        buf = FORCE_D["bufs"].get((self.layer_idx, rows))
        if buf is None or not ids.is_contiguous() or ids.numel() < rows * 16:
            raise RuntimeError(f"VLLM_K31_FORCE_D: no forced ids for B{rows}")
        if os.environ.get("VLLM_K31_FORCE_D_COPY", "0") == "1":  # read per call (capture time): runtime arm
            ids.view(-1)[: rows * 16].copy_(buf.view(-1))
            return ids
        return buf

    def run(self, x, out, *, consume=None):
        state, b = self.state, x.shape[0]
        if self.small_batch is not None and b in self.small_batch.batches:
            return self.small_batch.run(out, consume)
        main = torch.cuda.current_stream(state.device)
        # The shared expert runs on the side stream beside the routed experts, or, when
        # the persistent expert grid spans every SM, beside the front only. Split: its
        # gate/up half beside the front, its down rows beside the experts.
        before = self.experts.grid_for(b) >= self.sms
        if self.front.merged_batch(b):
            # One kernel publishes the routing logits and leaves h; the down rows then
            # run beside the experts.
            ids, weights, latent = self.front.route(x)
            ids = self.force_ids(ids, b)
            state.begin.record(main)
            with torch.cuda.stream(state.stream):
                state.stream.wait_event(state.begin)
                shared, beside = self.front.shared_expert(x, self.tail)
                beside()
                state.shared_done.record(state.stream)
            if b not in self.front.listed:  # listed: `ids` are the routing lists
                self.experts.group(ids)
            return self.finish(b, out, latent, ids, weights, shared, consume)
        state.begin.record(main)
        side = state.urgent if self.front.gated(b) else state.stream
        with torch.cuda.stream(side):
            side.wait_event(state.begin)
            shared, beside = self.front.shared_expert(x, self.tail)
            if beside is not None:
                state.gate_done.record(side)
                beside()
            state.shared_done.record(side)
        ids, weights, latent = self.front.route(x)
        ids = self.force_ids(ids, b)
        self.experts.group(ids)  # pregrouped unit table, beside the shared expert
        if before or (beside is not None and self.join.get(b, 1)):
            main.wait_event(state.shared_done if before else state.gate_done)
        return self.finish(b, out, latent, ids, weights, shared, consume, before)

    def finish(self, b, out, latent, ids, weights, shared, consume, before=False):
        """The routed experts, the next layer's prefetch fork, then the tail once the
        shared expert's side stream is done. Early-released batches skip that join:
        their tail Lamport-polls the shared rows the side stream's last kernel pushes,
        which also orders the side stream's reads of x before the next layer rewrites
        it, so the tail keeps its single (programmatic) dependency on the experts and
        launches as their CTAs exit; the step joins the urgent stream at its end
        (`MoEScratch.join`)."""
        main = torch.cuda.current_stream(self.state.device)
        ahead = self.ahead.get(b)
        if _DUMP_IDS[0] > 0 and not torch.cuda.is_current_stream_capturing():
            _dump_ids(self.layer_idx, b, ids, weights)
        expanded = self.experts.run(latent, ids, weights, ahead)
        if ahead is None and self.prefetch is not None:
            self.prefetch.fork("next_attention", self.layer_idx, b)
        if self.front.gated(b):
            self.state.pending = True
        elif not before:
            main.wait_event(self.state.shared_done)
        return self.tail.run(expanded, weights, shared, out, consume=consume)


# K31_DUMP_IDS=N (debug, eager steps only): print the routing ids / weights of the first N
# MoE calls on ranks 0-1 (synchronizes before the experts launch).
_DUMP_IDS = [int(os.environ.get("K31_DUMP_IDS", "0"))]
_GRID_CAP = int(os.environ.get("K31_EXP_GRID_CAP", "0"))


def _dump_ids(layer, b, ids, weights):
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    _DUMP_IDS[0] -= 1
    if rank > 1:
        return
    torch.cuda.synchronize()
    print(f"K31_DUMP_IDS rank {rank} layer {layer} b {b} ids {tuple(ids.shape)} "
          f"{ids.reshape(ids.shape[0], -1)[:8].tolist()} weights "
          f"{weights.reshape(weights.shape[0], -1)[:2].float().tolist()}", flush=True)
