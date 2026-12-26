# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ring placement's host side (the policy and table layout are
`ergo.amd.ring_policy`), for any launch path that reads `ring_tables`.

Every rank keeps its routed experts and its copy slots in one allocation, per
MoE layer and expert tensor `[block + slots, ...]` (the caller's tensors, each
indexed by expert); they become views of the first `block` rows. A re-plan
(`install`, collective over the TP ranks):
1. rank 0 makes the plan (`RingSchedule`) and broadcasts it;
2. every rank copies the new experts of its own block into rank r + 1's slots
   on SDMA engines (no CU, no compute queue) and waits for them;
3. every rank writes the plan into the table half not in force, and all agree
   on a switch step past every rank's current one (`T_SWITCH`); a graph node
   before each step's first launch sets the step's half (`set_phase`), so all
   launches of a step, on every rank, read the same half.
Re-plans run in a background thread on every rank. It reads the launches' step
counter from host memory, and every rank enters a re-plan at the same step, so
an idle server holds no rank in a collective. The first re-plan comes `EVERY`
steps after load, past vLLM's graph capture."""

from __future__ import annotations

import ctypes
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

from vllm.logger import init_logger

from .. import ring_policy as RP
from .common import peer as P

logger = init_logger(__name__)
_BATCH = 16  # copies queued on the engines at a time
_MARGIN = 256  # steps from the agreed current step to the switch


def _alloc(nbytes: int) -> int:
    ptr = ctypes.c_void_p()
    P._check(
        P.hip_runtime().hipExtMallocWithFlags(ctypes.byref(ptr), nbytes, 0),
        "hipExtMallocWithFlags",
    )
    return int(ptr.value)  # ty: ignore[invalid-argument-type]


def _view(ptr: int, nbytes: int, device) -> torch.Tensor:
    return torch.as_tensor(P._DeviceBytes(ptr, nbytes), device=device)


def _pci(device) -> tuple[int, int, int]:
    p = torch.cuda.get_device_properties(device)
    return p.pci_domain_id, p.pci_bus_id, p.pci_device_id


class RingPool:
    """One rank's expert tensors with their copy slots, tables and re-plans.
    `tensors`: {layer: {name: tensor indexed by the rank's experts}}. The
    launches' step counter goes to `set_phase` once a step, or the caller keeps
    `mirror` (pinned host int, [0] = the step) current itself."""

    def __init__(
        self, tensors: dict[int, dict], tp, hot: int, device,
        mirror: torch.Tensor | None = None,
    ) -> None:  # fmt: skip
        from vllm.distributed.pp_transport.rocm_sdma import _ENGINES, _agent, _hsa

        self.rank, self.world = tp.rank_in_group, tp.world_size
        self.block = RP.EXPERTS // self.world
        self.sched = RP.RingSchedule(list(tensors), self.world, self.block, hot)
        self.slots, self.static = self.sched.pool, self.sched.full
        self.layers, self.device = self.sched.layers, device
        self.group = dist.new_group(tp.ranks, backend="gloo")
        n = self.block + self.slots
        self.names = list(tensors[self.layers[0]])
        self.bpe = {
            k: v.nbytes // self.block for k, v in tensors[self.layers[0]].items()
        }
        self.off, total = {}, 0
        for i in self.layers:
            for k in self.names:
                self.off[(i, k)] = total
                total += -(-n * self.bpe[k] // 256) * 256
        self.base = _alloc(total)
        region = _view(self.base, total, device)
        self.ext: dict[int, dict] = {}
        for i in self.layers:
            self.ext[i] = {}
            for k in self.names:
                own, o, b = tensors[i][k], self.off[(i, k)], self.bpe[k]
                ext = region[o : o + n * b]
                ext[: self.block * b].copy_(own.contiguous().view(torch.uint8).view(-1))
                own.data = ext[: self.block * b].view(own.dtype).view(own.shape)
                self.ext[i][k] = ext.view(own.dtype)
        # uncached, so every launch reads the host's latest words
        nb = RP.T_WORDS * 4
        self.tables = _view(P._alloc_uncached(nb), nb, device).view(torch.int32)
        self.tables[RP.T_SLOT : RP.T_COUNT].fill_(-1)
        torch.accelerator.synchronize()
        nxt = (self.rank + 1) % self.world
        peers: list = [None] * self.world
        dist.all_gather_object(
            peers, (P._handle(self.base), _pci(device)), group=self.group
        )
        self.peer = P._open(peers[nxt][0])
        self.hsa = _hsa()
        self.agent, self.peer_agent = _agent(_pci(device)), _agent(peers[nxt][1])
        free = self.hsa.free_engines(self.peer_agent, self.agent)
        self.engines = [e for e in _ENGINES if free & e]
        if not self.engines:
            raise RuntimeError(f"no free SDMA engine to rank {nxt} ({free:#x})")
        self.done = self.hsa.signal()
        self.phase, self.switch, self.moves = 0, 0, 0
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.stream = torch.cuda.Stream(device)
        self.own_mirror = mirror is None
        if mirror is None:
            mirror = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.mirror = mirror
        # the fused-EP launch's view of the placement (`ErgoMoE.prepare_fused_ep`):
        # per half and layer the copy of each expert (`ring_policy.copy_ids`), and
        # the [world * rows, hidden] norm scale tables it registers, whose copy rows
        # follow the slots
        self.copies = torch.full(
            (2, RP.LAYERS, RP.EXPERTS), -1, dtype=torch.int32, device=device
        )
        self.norm_tables: dict[int, torch.Tensor] = {}
        # the first placement, before any step is served
        self.install(self.sched.first() if self.rank == 0 else None, lambda: 0, 0)
        if not self.static:
            self._start()

    def set_phase(self, step: torch.Tensor) -> None:
        """Graph node before a step's first launch (`step`: the device step
        counter, [0] = the step): the table half in force for the whole step,
        and the step to host memory unless the caller keeps `mirror`. The full
        ring has neither."""
        if self.static:
            return
        if self.own_mirror:
            self.mirror.copy_(step[:1], non_blocking=True)
        # one read of the host-written word: the half and the switch step must
        # come from the same value
        w = self.tables[RP.T_SWITCH : RP.T_SWITCH + 1].clone()
        half = w & 1
        past = step[:1] >= (w >> 1)
        self.tables[RP.T_PHASE : RP.T_PHASE + 1].copy_(
            torch.where(past, half, 1 - half)
        )

    def _write(self, lo: int, words: np.ndarray) -> None:
        src = torch.from_numpy(np.ascontiguousarray(words, dtype=np.int32))
        with torch.cuda.stream(self.stream):
            self.tables[lo : lo + len(words)].copy_(src.pin_memory(), non_blocking=True)
        self.stream.synchronize()

    def _counts(self) -> dict[int, np.ndarray]:
        """Collective: each expert's picks so far, the ranks' runs summed."""
        with torch.cuda.stream(self.stream):
            c = self.tables[RP.T_COUNT :].to("cpu", non_blocking=True)
        self.stream.synchronize()
        c = c.long()
        dist.all_reduce(c, group=self.group)
        c = c.numpy().reshape(RP.LAYERS, -1)
        return {i: c[i] for i in self.layers}

    def install(self, plan: dict | None, step, margin: int) -> None:
        """Collective: rank 0's plan in force on every rank from a common step
        `margin` past every rank's current one (`switch`)."""
        box = [plan]
        dist.broadcast_object_list(box, src=0, group=self.group)
        plan = box[0]
        assert plan is not None
        r, nb, blk = self.rank, self.world, self.block
        jobs = [
            (self.peer + self.off[(i, k)] + (blk + s) * self.bpe[k],
             self.base + self.off[(i, k)] + e * self.bpe[k], self.bpe[k])
            for i in self.layers for e, s in plan[i][r][1] for k in self.names
        ]  # fmt: skip
        done = self.done
        for k0 in range(0, len(jobs), _BATCH):
            batch = jobs[k0 : k0 + _BATCH]
            self.hsa.store(done, len(batch))
            for k, (dst, src, n) in enumerate(batch):
                eng = self.engines[k % len(self.engines)]
                self.hsa.copy(dst, self.peer_agent, src, self.agent, n, [], done, eng)
            self.hsa.wait_zero(done)
        rows = blk + self.slots
        with torch.cuda.stream(self.stream):
            for i, table in self.norm_tables.items():
                for b in range(nb):
                    for e, s in plan[i][b][1]:
                        table[(b + 1) % nb * rows + blk + s].copy_(table[b * rows + e])
        self.stream.synchronize()
        dist.barrier(group=self.group)
        q = 1 - self.phase
        if not self.static:
            ids = np.full((RP.LAYERS, RP.EXPERTS), -1, np.int32)
            for i in self.layers:
                ids[i] = RP.copy_ids([p[0] for p in plan[i]], blk, rows)
            with torch.cuda.stream(self.stream):
                self.copies[q].copy_(
                    torch.from_numpy(ids).pin_memory(), non_blocking=True
                )
            self.stream.synchronize()
            masks = np.zeros((RP.LAYERS, nb), np.uint32)
            slots = np.full((RP.LAYERS, blk), -1, np.int32)
            for i in self.layers:
                for b in range(nb):
                    masks[i, b] = sum(1 << e for e in plan[i][b][0])
                for e, s in plan[i][(r - 1) % nb][0].items():
                    slots[i, e] = s
            self._write(RP.T_MASK + q * RP.LAYERS * nb, masks.view(np.int32).ravel())
            self._write(RP.T_SLOT + q * RP.LAYERS * blk, slots.ravel())
        now = torch.tensor([step()], dtype=torch.int64)
        dist.all_reduce(now, op=dist.ReduceOp.MAX, group=self.group)
        switch = int(now.item()) + margin
        if not self.static:
            # no rank may be at the switch before every rank has its word
            late = torch.tensor([int(margin > 0 and step() >= switch)])
            dist.all_reduce(late, op=dist.ReduceOp.MAX, group=self.group)
            if late.item():
                raise RuntimeError(f"ring: a rank reached step {switch} first")
            self._write(RP.T_SWITCH, np.array([switch << 1 | q], np.int32))
            if not margin:  # before serving: the half for the first step too
                self._write(RP.T_PHASE, np.array([q], np.int32))
        self.sched.commit(plan)
        self.phase, self.switch = q, switch
        self.moves = sum(len(c) for p in plan.values() for _, c in p)
        logger.debug("ring: %d experts copied, switch at step %d", self.moves, switch)

    def close(self) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=5.0)
            if self.thread.is_alive():  # in a collective with a peer
                return
        dist.destroy_process_group(self.group)

    def _start(self) -> None:
        def step() -> int:
            return int(self.mirror[0])

        def run():
            # every block still bringing in all it may: re-plan sooner
            full = (self.slots - self.sched.hot) * self.world * len(self.layers)
            gap, last = RP.EVERY, 0
            while not self.stop.is_set():
                if (e := step()) < last + gap or e <= self.switch:
                    time.sleep(0.5)
                    continue
                torch.accelerator.set_device_index(self.device)
                counts, plan = self._counts(), None
                if self.rank == 0:
                    plan = self.sched.replan(counts, step(), RP.WINDOW)
                self.install(plan, step, _MARGIN)
                last = self.switch - _MARGIN
                gap = RP.EVERY // 5 if self.moves >= full else RP.EVERY

        def guarded():
            try:
                run()
            except Exception:
                logger.exception("Ergo ring: re-plans stopped")

        self.thread = threading.Thread(target=guarded, daemon=True, name="ergo-ring")
        self.thread.start()
