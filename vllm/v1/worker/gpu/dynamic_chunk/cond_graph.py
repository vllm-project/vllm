# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-sync GPU-autonomous conditional macro-graphs via CUDA WHILE/IF nodes.

Captures a single `torch.cuda.CUDAGraph` per batch bucket that executes
`1..tau_max` local byte ticks inside a device-controlled `WHILE` loop and
dispatches the tightest global Transformer bucket (or skips global execution
when no slots are due) via mutually exclusive `IF` nodes. Supports single-GPU,
TP, and DP+EP execution using PyTorch symmetric memory for zero-event cross-rank
consensus inside conditional graph bodies.
"""

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist

from vllm.triton_utils import tl, triton


@triton.jit
def _init_cond_step_kernel(
    step_out_counts_ptr,
    iter_ptr,
    while_pred_ptr,
    branch_preds_ptr,
    B_BKT: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NUM_BRANCHES: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    offs_b = tl.arange(0, BLOCK_B)
    tl.store(step_out_counts_ptr + offs_b, 0, mask=offs_b < B_BKT)
    offs_m = tl.arange(0, BLOCK_M)
    tl.store(branch_preds_ptr + offs_m, False, mask=offs_m < NUM_BRANCHES)
    tl.store(iter_ptr, 0)
    tl.store(while_pred_ptr, True)


@triton.jit
def _summarize_due_kernel(
    active_slots_ptr,
    stalled_ptr,
    finished_ptr,
    wait_age_ptr,
    local_stats_ptr,
    B_BKT: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_B)
    in_b = offs < B_BKT
    slots = tl.load(active_slots_ptr + offs, mask=in_b, other=-1)
    valid = in_b & (slots >= 0)
    safe = tl.where(valid, slots, 0)

    is_fin = tl.load(finished_ptr + safe, mask=valid, other=True).to(tl.int1)
    is_stall = tl.load(stalled_ptr + safe, mask=valid, other=False).to(tl.int1)
    ages = tl.load(wait_age_ptr + safe, mask=valid, other=0)

    unfin_mask = valid & (~is_fin)
    due_mask = unfin_mask & is_stall

    u_local = tl.sum(due_mask.to(tl.int32), axis=0)
    unfin_local = tl.sum(unfin_mask.to(tl.int32), axis=0)
    max_age_local = tl.max(tl.where(due_mask, ages, 0), axis=0)

    tl.store(local_stats_ptr + 0, u_local)
    tl.store(local_stats_ptr + 1, unfin_local)
    tl.store(local_stats_ptr + 2, max_age_local)


@triton.jit
def _summarize_due_symm_kernel(
    active_slots_ptr,
    stalled_ptr,
    finished_ptr,
    wait_age_ptr,
    symm_in_ptr,
    B_BKT: tl.constexpr,
    BLOCK_B: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_B)
    in_b = offs < B_BKT
    slots = tl.load(active_slots_ptr + offs, mask=in_b, other=-1)
    valid = in_b & (slots >= 0)
    safe = tl.where(valid, slots, 0)

    is_fin = tl.load(finished_ptr + safe, mask=valid, other=True).to(tl.int1)
    is_stall = tl.load(stalled_ptr + safe, mask=valid, other=False).to(tl.int1)
    ages = tl.load(wait_age_ptr + safe, mask=valid, other=0)

    unfin_mask = valid & (~is_fin)
    due_mask = unfin_mask & is_stall

    u_local = tl.minimum(tl.sum(due_mask.to(tl.int32), axis=0), 255)
    unfin_local = tl.minimum(tl.sum(unfin_mask.to(tl.int32), axis=0), 255)
    max_age_local = tl.minimum(tl.max(tl.where(due_mask, ages, 0), axis=0), 255)

    out_offs = tl.arange(0, BLOCK_OUT)
    out_mask = out_offs < (WORLD_SIZE * 4)
    base = RANK * 4
    vals = tl.where(
        out_offs == base,
        u_local,
        tl.where(
            out_offs == base + 1,
            unfin_local,
            tl.where(out_offs == base + 2, max_age_local, 0),
        ),
    )
    tl.store(
        symm_in_ptr + out_offs, vals.to(symm_in_ptr.dtype.element_ty), mask=out_mask
    )


@triton.jit
def _eval_cond_step_kernel(
    active_slots_ptr,
    stalled_ptr,
    finished_ptr,
    wait_age_ptr,
    ctrl_ptr,
    iter_ptr,
    branch_caps_ptr,
    while_pred_ptr,
    branch_preds_ptr,
    all_stats_ptr,
    B_BKT: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NUM_BRANCHES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SUM_ACROSS_RANKS: tl.constexpr,
    STATS_STRIDE: tl.constexpr = 3,
):
    offs = tl.arange(0, BLOCK_B)
    in_b = offs < B_BKT
    slots = tl.load(active_slots_ptr + offs, mask=in_b, other=-1)
    valid = in_b & (slots >= 0)
    safe = tl.where(valid, slots, 0)

    is_fin = tl.load(finished_ptr + safe, mask=valid, other=True).to(tl.int1)
    is_stall = tl.load(stalled_ptr + safe, mask=valid, other=False).to(tl.int1)
    ages = tl.load(wait_age_ptr + safe, mask=valid, other=0)

    unfin_mask = valid & (~is_fin)
    due_mask = unfin_mask & is_stall

    if WORLD_SIZE == 1:
        u_trig = tl.sum(due_mask.to(tl.int32), axis=0)
        u_bkt = u_trig
        unfin_trig = tl.sum(unfin_mask.to(tl.int32), axis=0)
        age_trig = tl.max(tl.where(due_mask, ages, 0), axis=0)
    else:
        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < WORLD_SIZE
        u_vec = tl.load(
            all_stats_ptr + r_offs * STATS_STRIDE + 0, mask=r_mask, other=0
        ).to(tl.int32)
        unfin_vec = tl.load(
            all_stats_ptr + r_offs * STATS_STRIDE + 1, mask=r_mask, other=0
        ).to(tl.int32)
        age_vec = tl.load(
            all_stats_ptr + r_offs * STATS_STRIDE + 2, mask=r_mask, other=0
        ).to(tl.int32)
        u_bkt = tl.max(u_vec, axis=0)
        age_trig = tl.max(age_vec, axis=0)
        if SUM_ACROSS_RANKS:
            u_trig = tl.sum(u_vec, axis=0)
            unfin_trig = tl.sum(unfin_vec, axis=0)
        else:
            u_trig = u_bkt
            unfin_trig = tl.max(unfin_vec, axis=0)

    k_thr = tl.load(ctrl_ptr + 0)
    tau_max = tl.load(ctrl_ptr + 1)
    age_max = tl.load(ctrl_ptr + 2)
    cap_max = tl.load(ctrl_ptr + 3)
    flush_on_tau = tl.load(ctrl_ptr + 4)

    cur_iter = tl.load(iter_ptr) + 1

    hit_tau = cur_iter >= tau_max
    all_stalled = (unfin_trig > 0) & (u_trig >= unfin_trig)
    hit_k = u_trig >= k_thr
    hit_age = (u_trig > 0) & (age_trig >= age_max)
    hit_flush = (flush_on_tau != 0) & hit_tau
    should_fire = (u_trig > 0) & (hit_k | all_stalled | hit_age | hit_flush)

    done = should_fire | (unfin_trig == 0) | hit_tau
    tl.store(while_pred_ptr, ~done)

    # Increment wait_age on stalled slots whenever Global does not fire after this tick.
    inc_age_mask = due_mask & (~should_fire)
    tl.store(wait_age_ptr + safe, ages + 1, mask=inc_age_mask)

    # Select the smallest branch bucket E_k >= min(u_bkt, cap_max) iff should_fire.
    u_target = tl.minimum(u_bkt, cap_max)
    m_offs = tl.arange(0, BLOCK_M)
    m_valid = m_offs < NUM_BRANCHES
    caps = tl.load(branch_caps_ptr + m_offs, mask=m_valid, other=1 << 29)
    ge_mask = m_valid & (caps >= u_target)
    chosen_idx = tl.min(tl.where(ge_mask, m_offs, NUM_BRANCHES - 1), axis=0)
    branch_fire = should_fire & m_valid & (m_offs == chosen_idx)
    tl.store(branch_preds_ptr + m_offs, branch_fire, mask=m_valid)
    tl.store(iter_ptr, cur_iter)


class ConditionalMacroGraph:
    """Zero-sync CUDA 13 (`WHILE` +) compact `IF` graph for one batch bucket `B_bkt`."""

    def __init__(
        self,
        *,
        b_bkt: int,
        branch_caps: Sequence[int],
        active_slots_buf: torch.Tensor,
        step_out_counts: torch.Tensor,
        stalled: torch.Tensor,
        finished: torch.Tensor,
        wait_age: torch.Tensor,
        local_tick_fn: Callable[[], None],
        global_branch_fn: Callable[[int], None],
        graph_pool: Any,
        stream: torch.cuda.Stream,
        use_while: bool = True,
        unconditional_global: bool = False,
        sync_pynccl: Any = None,
        sync_symm_mem: Any = None,
        sync_group: dist.ProcessGroup | None = None,
        sync_world_size: int = 1,
        sync_rank: int = 0,
        sum_across_ranks: bool = False,
        barrier_fn: Callable[[], None] | None = None,
    ) -> None:
        self._barrier_fn = barrier_fn
        self.b_bkt = int(b_bkt)
        self.branch_caps: tuple[int, ...] = tuple(
            sorted({int(c) for c in branch_caps if 0 < int(c) <= self.b_bkt})
        )
        assert self.branch_caps and self.branch_caps[-1] <= self.b_bkt
        self.device = active_slots_buf.device
        self.use_while = bool(use_while)
        self.unconditional_global = bool(unconditional_global)
        self.sync_pynccl = sync_pynccl
        self.sync_symm_mem = sync_symm_mem
        self.sync_group = sync_group
        self.sync_world_size = max(1, int(sync_world_size))
        self.sync_rank = int(sync_rank)
        self.sum_across_ranks = bool(sum_across_ranks)

        num_b = len(self.branch_caps)
        self._block_b = triton.next_power_of_2(max(32, self.b_bkt))
        self._block_m = triton.next_power_of_2(max(2, num_b))
        self._block_r = triton.next_power_of_2(max(2, self.sync_world_size))
        self._block_symm_out = triton.next_power_of_2(max(16, self.sync_world_size * 4))
        self._use_symm_sync = bool(
            self.sync_world_size > 1
            and self.sync_symm_mem is not None
            and not getattr(self.sync_symm_mem, "disabled", True)
        )

        self._ctrl_gpu = torch.zeros((5,), device=self.device, dtype=torch.int32)
        self._ctrl_ring_depth = 8
        self._ctrl_ring_idx = 0
        self._ctrl_cpu_ring = torch.zeros(
            (self._ctrl_ring_depth, 5), dtype=torch.int32, device="cpu", pin_memory=True
        )
        self._iter_gpu = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._while_pred = torch.zeros((), device=self.device, dtype=torch.bool)
        self._branch_preds = torch.zeros((num_b,), device=self.device, dtype=torch.bool)
        self._branch_caps_gpu = torch.tensor(
            self.branch_caps, device=self.device, dtype=torch.int32
        )

        if self._use_symm_sync:
            self._symm_in = torch.zeros(
                (self.sync_world_size * 4,), device=self.device, dtype=torch.bfloat16
            )
            self._symm_out = torch.zeros_like(self._symm_in)
            self._local_stats_gpu = torch.empty(
                (0,), device=self.device, dtype=torch.int32
            )
            self._all_stats_gpu = self._symm_out
        elif self.sync_world_size > 1:
            self._symm_in = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
            self._symm_out = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
            self._local_stats_gpu = torch.zeros(
                (3,), device=self.device, dtype=torch.int32
            )
            self._all_stats_gpu = torch.zeros(
                (self.sync_world_size, 3), device=self.device, dtype=torch.int32
            )
        else:
            self._symm_in = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
            self._symm_out = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
            self._local_stats_gpu = torch.empty(
                (0,), device=self.device, dtype=torch.int32
            )
            self._all_stats_gpu = torch.empty(
                (1, 3), device=self.device, dtype=torch.int32
            )

        self._last_ctrl: tuple[int, int, int, int, int] = (-1, -1, -1, -1, -1)
        self.graph = torch.cuda.CUDAGraph()

        self._capture(
            active_slots_buf=active_slots_buf,
            step_out_counts=step_out_counts,
            stalled=stalled,
            finished=finished,
            wait_age=wait_age,
            local_tick_fn=local_tick_fn,
            global_branch_fn=global_branch_fn,
            graph_pool=graph_pool,
            stream=stream,
        )

    def _launch_init(self, step_out_counts: torch.Tensor) -> None:
        _init_cond_step_kernel[(1,)](
            step_out_counts,
            self._iter_gpu,
            self._while_pred,
            self._branch_preds,
            B_BKT=self.b_bkt,
            BLOCK_B=self._block_b,
            NUM_BRANCHES=len(self.branch_caps),
            BLOCK_M=self._block_m,
        )

    def _launch_eval(
        self,
        active_slots_buf: torch.Tensor,
        stalled: torch.Tensor,
        finished: torch.Tensor,
        wait_age: torch.Tensor,
    ) -> None:
        if self._use_symm_sync:
            _summarize_due_symm_kernel[(1,)](
                active_slots_buf,
                stalled,
                finished,
                wait_age,
                self._symm_in,
                B_BKT=self.b_bkt,
                BLOCK_B=self._block_b,
                RANK=self.sync_rank,
                WORLD_SIZE=self.sync_world_size,
                BLOCK_OUT=self._block_symm_out,
                num_warps=1,
            )
            res = self.sync_symm_mem.all_reduce(self._symm_in, out=self._symm_out)
            assert res is not None
        elif self.sync_world_size > 1:
            _summarize_due_kernel[(1,)](
                active_slots_buf,
                stalled,
                finished,
                wait_age,
                self._local_stats_gpu,
                B_BKT=self.b_bkt,
                BLOCK_B=self._block_b,
                num_warps=1,
            )
            if self.sync_pynccl is not None:
                self.sync_pynccl.all_gather(
                    self._all_stats_gpu,
                    self._local_stats_gpu,
                    stream=torch.cuda.current_stream(self.device),
                )
            else:
                assert self.sync_group is not None
                dist.all_gather_into_tensor(
                    self._all_stats_gpu, self._local_stats_gpu, group=self.sync_group
                )
        _eval_cond_step_kernel[(1,)](
            active_slots_buf,
            stalled,
            finished,
            wait_age,
            self._ctrl_gpu,
            self._iter_gpu,
            self._branch_caps_gpu,
            self._while_pred,
            self._branch_preds,
            self._all_stats_gpu,
            B_BKT=self.b_bkt,
            BLOCK_B=self._block_b,
            NUM_BRANCHES=len(self.branch_caps),
            BLOCK_M=self._block_m,
            WORLD_SIZE=self.sync_world_size,
            BLOCK_R=self._block_r,
            SUM_ACROSS_RANKS=self.sum_across_ranks,
            STATS_STRIDE=4 if self._use_symm_sync else 3,
            num_warps=1,
        )

    def _capture(
        self,
        *,
        active_slots_buf: torch.Tensor,
        step_out_counts: torch.Tensor,
        stalled: torch.Tensor,
        finished: torch.Tensor,
        wait_age: torch.Tensor,
        local_tick_fn: Callable[[], None],
        global_branch_fn: Callable[[int], None],
        graph_pool: Any,
        stream: torch.cuda.Stream,
    ) -> None:
        # Warm up every kernel and branch on the capture stream before recording.
        self._ctrl_gpu.copy_(
            torch.tensor(
                [1, 1, 1, self.branch_caps[-1], 1],
                device=self.device,
                dtype=torch.int32,
            )
        )
        with torch.cuda.stream(stream):
            self._launch_init(step_out_counts)
            local_tick_fn()
            self._launch_eval(active_slots_buf, stalled, finished, wait_age)
            for cap in self.branch_caps:
                global_branch_fn(cap)
        if self._barrier_fn is not None:
            self._barrier_fn()
        else:
            torch.accelerator.synchronize()

        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(self.graph, pool=graph_pool, stream=stream),
        ):
            self._launch_init(step_out_counts)
            cg = torch.cuda.CUDAGraph.get_currently_capturing_graph()

            if self.use_while:
                cg.begin_capture_to_while_node(self._while_pred)
                try:
                    local_tick_fn()
                    self._launch_eval(active_slots_buf, stalled, finished, wait_age)
                    cg.set_conditional_handle_for_current_node(self._while_pred)
                finally:
                    cg.end_capture_to_conditional_node()
            else:
                local_tick_fn()
                self._launch_eval(active_slots_buf, stalled, finished, wait_age)

            if self.unconditional_global:
                global_branch_fn(self.branch_caps[-1])
            else:
                for idx, cap in enumerate(self.branch_caps):
                    cg.begin_capture_to_if_node(self._branch_preds[idx])
                    try:
                        global_branch_fn(cap)
                    finally:
                        cg.end_capture_to_conditional_node()

        if self._barrier_fn is not None:
            self._barrier_fn()
        else:
            torch.accelerator.synchronize()

    def replay(
        self,
        k_thr: int,
        tau_max: int,
        age_max: int,
        cap_max: int,
        *,
        flush_on_tau: bool = False,
    ) -> None:
        """Asynchronously update control parameters and replay the graph."""
        ctrl = (
            int(k_thr),
            int(tau_max),
            int(age_max),
            int(cap_max),
            int(bool(flush_on_tau)),
        )
        if ctrl != self._last_ctrl:
            r_idx = self._ctrl_ring_idx
            self._ctrl_ring_idx = (r_idx + 1) & (self._ctrl_ring_depth - 1)
            buf = self._ctrl_cpu_ring[r_idx]
            arr = buf.numpy()
            arr[0] = ctrl[0]
            arr[1] = ctrl[1]
            arr[2] = ctrl[2]
            arr[3] = ctrl[3]
            arr[4] = ctrl[4]
            self._ctrl_gpu.copy_(buf, non_blocking=True)
            self._last_ctrl = ctrl
        self.graph.replay()
