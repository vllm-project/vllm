# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime of the Qwen4 MoE megakernel on one EP rank.

Per call: ``DispatchSort`` -> FC1 (gather + SwiGLU + NVFP4) -> FC2 (+ routed
pre-sum into ``acc``) -> ``Combine``. One ``Qwen4MegaMoEWorkspace`` per EP
group holds every buffer and compiled kernel and is shared by all MoE layers;
each layer only brings its weights. Launches never synchronize with the host
and are CUDA-graph capturable.
"""

import os
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from .layout import (
    HIDDEN,
    INTER,
    LOCAL_EXPERTS,
    NUM_RANKS,
    ROW_BYTES,
    SF_BYTES,
    SLOTS,
    TILE_M,
    X_BYTES,
    LocalLayout,
    SymmLayout,
)


@dataclass(frozen=True)
class GemmTactic:
    fc1_tile_n: int = 256
    fc1_cluster_n: int = 1
    fc2_tile_n: int = 256
    fc2_cluster_n: int = 2
    fc2_k_blocks: int = 4


_OFF = 1 << 30

# One TcGemm launch (FC1 + FC2 with the weights as the UMMA M) replaces FC1
# and FC2 up to this many tokens per rank: past about 20 rows per local
# expert its jobs of up to 32 tokens start reading the weights twice, hot
# experts much earlier. The bounds hold with skewed routing (max / mean expert
# load 19); with uniform routing it wins up to 448 on DEP2 and ties up to 208
# on DEP4.
_TC_MAX = {2: 384, 4: 176, 8: 96}[NUM_RANKS]

# Above TcGemm the FC1 N-tile 256 wins on every EP: it reads A half as often.
_FC1_N128_MAX = _TC_MAX

# The A-stationary FC2 pays only in these ranges; on DEP4 from 3584 on it
# loses whatever its reduce warps.
_FC2_ASTAT = {2: (1280, 14336), 4: (2560, 3072), 8: (12288, _OFF)}[NUM_RANKS]

# The streaming dispatch does not pay off with a single peer; below these
# sizes the non-streaming path (send counts, tile pairs, exact FC1 prefetch)
# wins.
_STREAM_MIN = {2: _OFF, 4: 7168, 8: 5120}[NUM_RANKS]

# Best FlashInfer cute_dsl tactics (upper bound on tokens per rank -> tactic).
GEMM_TACTICS: tuple[tuple[int, GemmTactic], ...] = (
    (20, GemmTactic(128, 1, 128, 2)),
    (_FC1_N128_MAX, GemmTactic(128, 1, 256, 2, 2)),
    (_OFF, GemmTactic(256, 1, 256, 2, 2)),
)

# Kernel variant switch points in tokens per rank; the Q4MOE_* environment
# variables of the same names override them.
_SWITCH_POINTS: dict[str, int] = {
    "SMALL_DISPATCH": {2: 1536, 4: 1536, 8: 1344}[NUM_RANKS],
    "SMALL_COMBINE": 48,
    "COMBINE_DYN_MIN": 1024,
    # Never together with TcGemm, so it starts right after TcGemm on every EP.
    "DIRECT_MIN": 97,
    "CHUNKED_MIN": {2: 3776, 4: 3456, 8: 2560}[NUM_RANKS],
    "STREAM_MIN": _STREAM_MIN,
    "EVICT_FIRST_MAX": {2: 12288, 4: 6144, 8: 12288}[NUM_RANKS],
    "FC2_PREFETCH_MAX": 2048,
    "FC2_WAVES_MIN": 24,
    "FC2_WAVES_MAX": 1024,
    "EARLY_TRIGGER_MIN": 64,
    "EARLY_TRIGGER_MAX": 256,
    "FC1_EARLY_ACC_MIN": 1,
    "FC1_PAIR_MIN": {2: 385, 4: 1536, 8: 1024}[NUM_RANKS],
    "FC2_ASTAT_MIN": _FC2_ASTAT[0],
    "FC2_ASTAT_MAX": _FC2_ASTAT[1],
    "FC2_ASTAT_SPLIT_MAX": 8192,
    "SEND_COUNTS_MIN": 1,
    "SEND_COUNTS_MAX": _OFF,
    "DISPATCH_PDL_MAX": _OFF,
    "PUSH_BIG_MIN": 12288,
    "TC_MAX": _TC_MAX,
    "TC_OWN_MAX": 128,
    "RED_SPLIT_MAX": 512,
}

# TcGemm is built for up to this many tokens per rank, its own tables for up
# to these many tokens per source.
TC_BUILD_MAX = 512
_TC_OWN_HINTS = (8, 16, 32, 64, 128)


TINY_SORT_RECV_TOKENS = 256
# FC1's first-tile prefetch runs while DispatchSort sorts the received tokens
# and takes M-tile m as local expert m. Below the first bound the sort is too
# short to pay for it; above the second the experts get a second M-tile
# (about 105 rows each on average) and the guess fails.
FC1_PREFETCH_RECV_TOKENS = (256, 5376)
# FC1's A-scale warp pays once the experts get about 140 rows each.
FC1_SFA_WARP_RECV_TOKENS = 7168


def _switch_point(name: str) -> int:
    return int(os.environ.get(f"Q4MOE_{name}", _SWITCH_POINTS[name]))


def gemm_tactic(num_tokens: int) -> GemmTactic:
    for bound, tac in GEMM_TACTICS:
        if num_tokens <= bound:
            return tac
    return GEMM_TACTICS[-1][1]


@dataclass
class Qwen4MegaMoEWeights:
    """One layer's local experts in kernel format.

    ``w13``/``w13_sf`` are the FlashInfer cute_dsl FC1 layout (up/gate rows
    interleaved in groups of 64, MMA-layout block scales); ``w2``/``w2_sf``
    likewise for FC2. ``fc{1,2}_alpha`` are per-local-expert GEMM scales,
    ``a1_gscale`` quantizes the layer input and ``a2_gscale`` the SwiGLU output.
    """

    w13: torch.Tensor
    w13_sf: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    fc1_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    a1_gscale: torch.Tensor
    a2_gscale: torch.Tensor


def _stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


class Qwen4MegaMoEWorkspace:
    """Symmetric buffer, scratch and compiled kernels of one EP group."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        cap: int,
        device: torch.device,
        dispatch_ctas: int = 148,
        combine_ctas: int = 148,
    ):
        from cutlass import Int32, Int64

        from .comm import Combine, DispatchSort
        from .tc_gemm import FLAG_WORDS as TC_FLAG_WORDS
        from .tc_gemm import job_flag_words

        assert group.size() == NUM_RANKS
        self.group = group
        self.rank = group.rank()
        self.device = device
        self.cap = (cap + TILE_M - 1) // TILE_M * TILE_M
        self.sl = SymmLayout(self.cap)
        self.ll = LocalLayout(self.cap)
        sl, ll = self.sl, self.ll

        self.buf = symm_mem.empty(sl.nbytes, dtype=torch.uint8, device=device)
        self.handle = symm_mem.rendezvous(self.buf, group)
        self.buf.zero_()
        self.peers = torch.tensor(
            [int(p) for p in self.handle.buffer_ptrs], dtype=torch.int64, device=device
        )
        self.lws = torch.zeros(ll.nbytes // 4, dtype=torch.int32, device=device)
        rows = NUM_RANKS * self.cap
        self.acc = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=device)
        b = self.buf
        self.recv_x = b[sl.x : sl.x + rows * X_BYTES].view(rows, X_BYTES)
        self.recv_sf = (
            b[sl.sf : sl.sf + rows * SF_BYTES]
            .view(torch.float8_e4m3fn)
            .view(rows, SF_BYTES, 1)
        )
        self.recv_w = (
            b[sl.w : sl.w + rows * SLOTS * 4].view(torch.float32).view(rows, SLOTS)
        )
        i32 = self.lws
        self.tile_expert = i32[ll.tile_expert // 4 : ll.tile_expert // 4 + ll.max_tiles]
        self.tile_limit = i32[ll.tile_limit // 4 : ll.tile_limit // 4 + ll.max_tiles]
        self.perm = i32[ll.perm // 4 : ll.perm // 4 + ll.max_perm]
        self.ntiles = i32[ll.ntiles // 4 : ll.ntiles // 4 + 1]
        self.trace_buf = (
            i32[ll.trace // 4 : ll.trace // 4 + 2 * 256 * 8 * 2]
            .view(torch.int64)
            .view(2, 256, 8)
        )
        self.inter = torch.empty(
            ll.max_perm, INTER // 2, dtype=torch.uint8, device=device
        )
        self.inter_sf = torch.empty(
            32,
            4,
            ll.max_perm // 128,
            4,
            (INTER + 63) // 64,
            1,
            dtype=torch.uint8,
            device=device,
        )
        torch.accelerator.synchronize(device)
        dist.barrier(group=group)

        trace = os.environ.get("Q4MOE_TRACE", "0") == "1"
        self.small_dispatch_tokens = _switch_point("SMALL_DISPATCH")
        self.small_combine_tokens = _switch_point("SMALL_COMBINE")
        # The 1-CTA sort scans the routing rows of every received token
        # (NUM_RANKS x hint) and wins up to about 256 of them.
        self.tiny_sort_tokens = int(
            os.environ.get("Q4MOE_TINY_SORT", TINY_SORT_RECV_TOKENS // NUM_RANKS)
        )
        small_ctas = int(os.environ.get("Q4MOE_SMALL_CTAS", "48"))
        # From this many tokens, Combine claims rows from an atomic cursor
        # instead of a fixed stride (the chunked combine always does).
        self.dyn = os.environ.get("Q4MOE_DYN", "1") == "1"
        self.combine_dyn_min_tokens = _switch_point("COMBINE_DYN_MIN")
        # From this many tokens, rows with a single local expert go from the
        # FC2 epilogue straight to the home rank's combine slot (skip acc and
        # the Combine push).
        self.direct_write_home_rank = os.environ.get("Q4MOE_DIRECT", "1") == "1"
        self.direct_min_tokens = _switch_point("DIRECT_MIN")
        # From this many tokens, the combine reduces token chunks while later
        # chunks are still being pushed.
        self.chunked = os.environ.get("Q4MOE_CHUNKED", "1") == "1"
        self.chunked_min_tokens = _switch_point("CHUNKED_MIN")
        self.num_chunks = int(os.environ.get("Q4MOE_NCH", "8"))
        self.red_warps = int(os.environ.get("Q4MOE_RED_WARPS", "3"))
        self.red_unit = int(os.environ.get("Q4MOE_RED_UNIT", "2"))
        # Up to this many tokens, the flat combine reduces each token on two
        # warps (column halves): one round of loads instead of two.
        self.red_split_max_tokens = _switch_point("RED_SPLIT_MAX")
        # From this many tokens, DispatchSort only exchanges routing and sorts
        # (and still sends the rows of the first stream_early local experts);
        # FC1's first push_ctas CTAs send the other rows (DispatchPush) and
        # then take GEMM tiles, which wait for their group of stream_group
        # local experts.
        self.stream_min_tokens = _switch_point("STREAM_MIN")
        # Up to this many tokens, the GEMMs load their weights L2 evict-first
        # so the weight stream does not push FC1's output out of L2.
        self.evict_first_max_tokens = _switch_point("EVICT_FIRST_MAX")
        # Up to this many tokens, FC2's CTAs L2-prefetch the weights of their
        # first tile while FC1 finishes; from fc2_waves_min_tokens to
        # fc2_waves_max_tokens those of their first fc2_prefetch_waves tiles.
        self.fc2_prefetch_max_tokens = _switch_point("FC2_PREFETCH_MAX")
        self.fc2_waves_min_tokens = _switch_point("FC2_WAVES_MIN")
        self.fc2_waves_max_tokens = _switch_point("FC2_WAVES_MAX")
        self.fc2_prefetch_waves = 2
        # From fc1_prefetch_min_tokens to fc1_prefetch_max_tokens, while
        # DispatchSort triggers FC1 before sorting (PDL), FC1's CTAs
        # L2-prefetch the weights of their first fc1_prefetch_tiles tiles
        # during the sort.
        self.fc1_prefetch_min_tokens, self.fc1_prefetch_max_tokens = (
            int(os.environ.get(f"Q4MOE_FC1_PREFETCH_{k}", recv // NUM_RANKS))
            for k, recv in zip(("MIN", "MAX"), FC1_PREFETCH_RECV_TOKENS)
        )
        self.fc1_prefetch_tiles = 2
        # In this range, DispatchSort (with PDL) launches FC1 right after its
        # own grid dependency wait instead of after the exchange.
        self.early_trigger_min_tokens = _switch_point("EARLY_TRIGGER_MIN")
        self.early_trigger_max_tokens = _switch_point("EARLY_TRIGGER_MAX")
        # From this many tokens (FC1 N-tile 256), FC1's epilogue frees the
        # overlapped accumulator after the first subtile pair it reads.
        self.fc1_early_acc_min_tokens = _switch_point("FC1_EARLY_ACC_MIN")
        # From this many tokens (without the streaming dispatch), FC1 runs on
        # (2, 1) clusters that take tile pairs (2i, 2i + 1) and share the
        # weight stages of same-expert pairs by TMA multicast; with
        # fc1_pair_order DispatchSort lists the experts with an even tile
        # count first.
        self.fc1_pair_min_tokens = _switch_point("FC1_PAIR_MIN")
        self.fc1_pair_order = 1
        # From this many tokens, one FC1 warp loads the A scales with 16 B
        # loads instead of 4 B LDGSTS per scale atom.
        self.fc1_sfa_warp_min_tokens = int(
            os.environ.get(
                "Q4MOE_FC1_SFA_WARP_MIN", FC1_SFA_WARP_RECV_TOKENS // NUM_RANKS
            )
        )
        # In this range, FC2 keeps each M tile's A rows in shared memory while
        # it walks the tile's N tiles (``gemm.api.fc2_astat``), loads A and B
        # L2 evict-first (bits 1 and 0 of fc2_astat_evict), and
        # fc2_astat_red_warps warps issue its bulk reduces and direct writes;
        # up to fc2_astat_split_max_tokens twice as many, one group per column
        # half of the tile, so both halves are reduced at once.
        self.fc2_astat_min_tokens = _switch_point("FC2_ASTAT_MIN")
        self.fc2_astat_max_tokens = _switch_point("FC2_ASTAT_MAX")
        self.fc2_astat_split_max_tokens = _switch_point("FC2_ASTAT_SPLIT_MAX")
        self.fc2_astat_evict = 3
        self.fc2_astat_red_warps = 4
        # In this range (without the 1-CTA sort, the early trigger and the
        # streaming dispatch), the sources send their pairs per expert with
        # the exchange, so DispatchSort writes the tile tables before it scans
        # the routing (no grid barrier), and FC1's first-tile prefetch waits
        # for them and takes the real experts instead of guessing:
        # fc1_exact_tiles 128-column tiles' worth of weights per CTA. Up to
        # dispatch_pdl_max_tokens the 148-CTA DispatchSort also uses PDL, so
        # that prefetch overlaps its sort too.
        self.send_counts_min_tokens = _switch_point("SEND_COUNTS_MIN")
        self.send_counts_max_tokens = _switch_point("SEND_COUNTS_MAX")
        self.fc1_exact_tiles = 2
        self.dispatch_pdl_max_tokens = _switch_point("DISPATCH_PDL_MAX")
        # Up to this many tokens one TcGemm launch replaces FC1 and FC2 (no
        # direct writes); up to tc_own_max_tokens (with the 1-CTA sort) it
        # builds its tables from the received routing and DispatchSort does
        # not sort.
        self.tc_max_tokens = min(_switch_point("TC_MAX"), TC_BUILD_MAX)
        self.tc_own_max_tokens = min(_switch_point("TC_OWN_MAX"), _TC_OWN_HINTS[-1])
        self._tc_recv = NUM_RANKS * min(self.cap, TC_BUILD_MAX)
        # With own tables DispatchSort launches TcGemm at its start, and
        # TcGemm waits for the exchange flags itself.
        self.tc_early = 1
        self.tc_flags = torch.zeros(TC_FLAG_WORDS, dtype=torch.int32, device=device)
        self.tc_job_flags = torch.zeros(
            job_flag_words(self._tc_recv), dtype=torch.int32, device=device
        )
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._tc_fns: dict = {}
        self._tc_tmaps: dict = {}
        self.stream_group = int(os.environ.get("Q4MOE_STREAM_GROUP", "8"))
        self.stream_early = int(os.environ.get("Q4MOE_STREAM_EARLY", "24"))
        self.push_ctas = int(os.environ.get("Q4MOE_PUSH_CTAS", "48"))
        # From push_big_min_tokens on, push_ctas_big CTAs push (0 = off).
        self.push_ctas_big = int(os.environ.get("Q4MOE_PUSH_CTAS_BIG", "32"))
        self.push_big_min_tokens = _switch_point("PUSH_BIG_MIN")
        self.push_warps = int(os.environ.get("Q4MOE_PUSH_WARPS", "11"))
        self._pushers: dict = {}
        ptrs = [int(p) for p in self.handle.buffer_ptrs]
        # Combine slot of this rank on each home rank: comb[rank][t].
        self._direct_bases = tuple(
            p + sl.comb + self.rank * self.cap * ROW_BYTES for p in ptrs
        ) + (0,) * (8 - NUM_RANKS)
        self._trace = trace
        self._small_ctas = small_ctas
        self._big_ctas = (dispatch_ctas, combine_ctas)
        # variant -> compiled kernel, compiled on first use (warmup
        # runs before CUDA-graph capture).
        self._dispatch_fns: dict = {}
        self._combine_fns: dict = {}
        self._dispatch = DispatchSort(self.cap, dispatch_ctas, trace=trace)
        self._combine = Combine(self.cap, combine_ctas, trace=trace)
        self._I32, self._I64 = Int32, Int64

    def destroy(self) -> None:
        self.handle = None
        self.buf = None

    def warmup_hints(self) -> list[int]:
        """One token-count hint per distinct (GEMM tactic, kernel variant)."""
        bounds = {b for b, _ in GEMM_TACTICS}
        bounds |= {
            self.tiny_sort_tokens,
            self.small_combine_tokens,
            self.combine_dyn_min_tokens,
            self.small_dispatch_tokens,
            self.small_dispatch_tokens + 1,
            self.direct_min_tokens,
            self.chunked_min_tokens,
            self.stream_min_tokens,
        }
        if self.push_big_min_tokens:
            bounds.add(self.push_big_min_tokens)
        if self.evict_first_max_tokens:
            bounds |= {self.evict_first_max_tokens, self.evict_first_max_tokens + 1}
        if self.fc2_prefetch_max_tokens:
            bounds |= {self.fc2_prefetch_max_tokens, self.fc2_prefetch_max_tokens + 1}
            for b in (self.fc2_waves_min_tokens, self.fc2_waves_max_tokens):
                bounds |= {max(b - 1, 1), b, b + 1}
        if self.fc1_prefetch_min_tokens <= self.fc1_prefetch_max_tokens:
            for b in (self.fc1_prefetch_min_tokens, self.fc1_prefetch_max_tokens):
                bounds |= {max(b - 1, 1), b, b + 1}
        if self.early_trigger_min_tokens <= self.early_trigger_max_tokens:
            for b in (self.early_trigger_min_tokens, self.early_trigger_max_tokens):
                bounds |= {max(b - 1, 1), b, b + 1}
        for b in (
            self.tiny_sort_tokens,
            self.send_counts_min_tokens,
            self.send_counts_max_tokens,
            self.dispatch_pdl_max_tokens,
        ):
            bounds |= {max(b - 1, 1), b, b + 1}
        bounds |= {
            self.fc1_early_acc_min_tokens,
            self.fc1_pair_min_tokens,
            self.fc1_sfa_warp_min_tokens,
            self.fc2_astat_min_tokens,
            self.fc2_astat_max_tokens + 1,
            self.fc2_astat_split_max_tokens,
            self.fc2_astat_split_max_tokens + 1,
        }
        bounds |= {self.tc_max_tokens, self.tc_max_tokens + 1}
        bounds |= {self.red_split_max_tokens, self.red_split_max_tokens + 1}
        bounds |= {b + d for b in _TC_OWN_HINTS for d in (0, 1)}
        return sorted({min(b, self.cap) for b in bounds})

    def _kernels(
        self,
        mode_d: int,
        small_c: bool,
        direct: bool,
        chunked: bool,
        stream_group: int = 0,
        combine_dyn: bool = False,
        early_trigger: bool = False,
        pair_order: bool = False,
        send_counts: bool = False,
        pdl: bool = False,
        sort: bool = True,
        red_split: bool = False,
    ):
        """mode_d: 0 = 148 CTAs, 1 = 16 CTAs, 2 = 16 CTAs with a 1-CTA sort."""
        import cutlass.cute as cute

        from .comm import Combine, DispatchSort

        z64, z32 = self._I64(0), self._I32(0)
        early = self.stream_early // stream_group if stream_group else 0
        early_trigger = early_trigger and mode_d > 0
        pdl = pdl or mode_d > 0
        kd = (
            mode_d,
            direct,
            stream_group,
            early,
            early_trigger,
            pair_order,
            send_counts,
            pdl,
            sort,
        )
        if kd not in self._dispatch_fns:
            d = DispatchSort(
                self.cap,
                self._small_ctas if mode_d else self._big_ctas[0],
                trace=self._trace,
                pdl=pdl,
                single_sort=mode_d == 2,
                direct_write_home_rank=direct,
                stream_group=stream_group,
                early_groups=early,
                early_trigger=early_trigger,
                pair_order=pair_order,
                send_counts=send_counts,
                sort=sort,
            )
            self._dispatch_fns[kd] = cute.compile(
                d, z64, z64, z64, z32, z64, z64, z32, z64, _stream()
            )
        chunked = chunked and self.dyn and not small_c
        red_split = red_split and not chunked
        c_dyn = combine_dyn or chunked
        kc = (
            small_c,
            c_dyn,
            direct,
            chunked,
            self.num_chunks,
            self.red_warps,
            self.red_unit,
            red_split,
        )
        if kc not in self._combine_fns:
            c = Combine(
                self.cap,
                self._small_ctas if small_c else self._big_ctas[1],
                trace=self._trace,
                pdl=True,
                dyn=c_dyn,
                direct_write_home_rank=direct,
                chunked=chunked,
                num_chunks=self.num_chunks,
                red_warps=self.red_warps,
                red_unit=self.red_unit,
                red_split=red_split,
            )
            self._combine_fns[kc] = cute.compile(
                c, z64, z64, z32, z64, z64, z32, z64, _stream()
            )
        return self._dispatch_fns[kd], self._combine_fns[kc]

    def _pusher(self, hint: int, stream_group: int, tac: GemmTactic):
        from .comm import DispatchPush

        big = self.push_big_min_tokens and hint >= self.push_big_min_tokens
        ctas = self.push_ctas_big if big else self.push_ctas
        # the push stages its rows in FC1's B stages, smaller with N-tile 128
        warps = self.push_warps if tac.fc1_tile_n == 256 else min(self.push_warps, 8)
        key = (ctas, stream_group, warps)
        if key not in self._pushers:
            self._pushers[key] = DispatchPush(self.cap, ctas, stream_group, warps)
        return self._pushers[key]

    def _fc1(
        self,
        w: Qwen4MegaMoEWeights,
        tac: GemmTactic,
        stream_group: int = 0,
        pusher=None,
        evict_first: bool = False,
        prefetch_tiles: int = 0,
        early_acc_release: bool = False,
        pair: bool = False,
        sfa_warp: bool = False,
        prefetch_tables: bool = False,
    ) -> None:
        from .gemm import api as gemm_api

        wait = (0, 0, 0)
        if pusher is not None:
            local = self.buf.data_ptr()
            wait = (
                local + self.sl.grp_flag,
                local + self.sl.disp_cnt,
                self.lws.data_ptr() + self.ll.epoch,
            )

        gemm_api.fc1(
            a=self.recv_x,
            b=w.w13,
            a_scale=self.recv_sf,
            b_scale=w.w13_sf,
            alpha=w.fc1_alpha,
            tile_idx_to_expert_idx=self.tile_expert,
            tile_idx_to_mn_limit=self.tile_limit,
            token_id_mapping=self.perm,
            num_non_exiting_tiles=self.ntiles,
            out=self.inter,
            out_scale=self.inter_sf,
            global_scale=w.a2_gscale,
            topk=SLOTS,
            mma_tiler_mn=(TILE_M, tac.fc1_tile_n),
            cluster_shape_mn=(2, 1) if pair else (1, tac.fc1_cluster_n),
            stream_group=stream_group,
            stream_wait=wait,
            pusher=pusher,
            push_args=(
                self.peers.data_ptr(),
                self.rank,
                self.lws.data_ptr() + self.ll.fc1_ctr,
            ),
            evict_first_b=evict_first,
            prefetch_first_tiles=prefetch_tiles,
            early_acc_release=early_acc_release,
            mcast_tiles=2 if pair else 0,
            sfa_warp=sfa_warp,
            prefetch_tables=(
                (
                    self.lws.data_ptr() + self.ll.tables_ready,
                    self.lws.data_ptr() + self.ll.epoch,
                )
                if prefetch_tables
                else None
            ),
        )

    def _fc2(
        self,
        w: Qwen4MegaMoEWeights,
        tac: GemmTactic,
        direct: bool,
        evict_first: bool = False,
        prefetch_waves: int = 0,
        astat: bool = False,
        astat_split: bool = False,
    ) -> None:
        from .gemm import api as gemm_api

        args = dict(
            a=self.inter,
            b=w.w2,
            a_scale=self.inter_sf,
            b_scale=w.w2_sf,
            alpha=w.fc2_alpha,
            tile_idx_to_expert_idx=self.tile_expert,
            num_non_exiting_tiles=self.ntiles,
            tile_idx_to_mn_limit=self.tile_limit,
            permuted_idx_to_expanded_idx=self.perm,
            token_final_scales=self.recv_w,
            out=self.acc,
            mma_tiler_mn=(TILE_M, tac.fc2_tile_n),
            cluster_shape_mn=(1, tac.fc2_cluster_n),
            k_blocks=tac.fc2_k_blocks,
            direct_write_home_rank=(
                (self.lws.data_ptr() + self.ll.rlocal, self._direct_bases, self.cap)
                if direct
                else None
            ),
        )
        if astat:
            gemm_api.fc2_astat(
                **args,
                evict_first=self.fc2_astat_evict,
                red_warps=self.fc2_astat_red_warps * (2 if astat_split else 1),
                red_groups=2 if astat_split else 1,
            )
        else:
            gemm_api.fc2(
                **args,
                prefetch_b=prefetch_waves > 0,
                evict_first_b=evict_first,
                prefetch_b_waves=max(prefetch_waves, 1),
            )

    def tc_tensor_maps(self, w: Qwen4MegaMoEWeights):
        """TMA descriptors of a layer's w13 and w2 for ``TcGemm``; build them
        before graph capture."""
        from .tc_gemm import tensor_maps

        maps = self._tc_tmaps.get(w.w13.data_ptr())
        if maps is None:
            maps = self._tc_tmaps[w.w13.data_ptr()] = tensor_maps(w.w13, w.w2)
        return maps

    def _tc(
        self,
        w: Qwen4MegaMoEWeights,
        evict_first: bool,
        hint: int,
        own: bool,
        early: bool,
    ) -> None:
        import cutlass.cute as cute

        from .tc_gemm import TcGemm

        I32, I64 = self._I32, self._I64
        tmap13, tmap2 = self.tc_tensor_maps(w)
        args = [
            I64(self.buf.data_ptr()),
            I32(self.rank),
            I64(self.lws.data_ptr()),
            I64(tmap13.data_ptr()),
            I64(w.w13_sf.data_ptr()),
            I64(tmap2.data_ptr()),
            I64(w.w2_sf.data_ptr()),
            I64(w.fc1_alpha.data_ptr()),
            I64(w.fc2_alpha.data_ptr()),
            I64(w.a2_gscale.data_ptr()),
            I64(self.acc.data_ptr()),
            I64(self.inter.data_ptr()),
            I64(self.inter_sf.data_ptr()),
            I64(self.tc_job_flags.data_ptr()),
            I64(self.tc_flags.data_ptr()),
        ]
        own_hint = next(b for b in _TC_OWN_HINTS if hint <= b) if own else 0
        key = (evict_first, own_hint, early)
        fn = self._tc_fns.get(key)
        if fn is None:
            k = TcGemm(
                self._num_sms,
                self.cap,
                self._tc_recv,
                own_hint=min(own_hint, self.cap),
                early=early,
                evict_first=evict_first,
            )
            fn = self._tc_fns[key] = cute.compile(k, *args, _stream())
        fn(*args, _stream())

    def _fc2_prefetch_waves(self, hint: int) -> int:
        if hint > self.fc2_prefetch_max_tokens:
            return 0
        if self.fc2_waves_min_tokens <= hint <= self.fc2_waves_max_tokens:
            return self.fc2_prefetch_waves
        return 1

    def run(
        self,
        w: Qwen4MegaMoEWeights,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        num_tokens_hint: int | None = None,
    ) -> torch.Tensor:
        """``num_tokens_hint``: the max token count over the EP ranks."""
        I32, I64 = self._I32, self._I64
        m = hidden_states.shape[0]
        assert m <= self.cap
        assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        assert output.is_contiguous()
        topk_weights = topk_weights.float().contiguous()
        hs = hidden_states.contiguous()
        hint = num_tokens_hint if num_tokens_hint is not None else m
        tac = gemm_tactic(hint)
        mode_d = (
            2
            if hint <= self.tiny_sort_tokens
            else (1 if hint <= self.small_dispatch_tokens else 0)
        )
        chunked = self.chunked and hint >= self.chunked_min_tokens
        sg = self.stream_group if mode_d == 0 and hint >= self.stream_min_tokens else 0
        # TcGemm does not push the streaming dispatch's rows.
        tc = sg == 0 and hint <= self.tc_max_tokens
        direct = (
            self.direct_write_home_rank and hint >= self.direct_min_tokens and not tc
        )
        pair = sg == 0 and hint >= self.fc1_pair_min_tokens
        early = self.early_trigger_min_tokens <= hint <= self.early_trigger_max_tokens
        # With the early trigger FC1's guessed prefetch already overlaps the
        # exchange, and the new sort does not pay without the exact one.
        send = (
            mode_d != 2
            and sg == 0
            and not early
            and self.send_counts_min_tokens <= hint <= self.send_counts_max_tokens
        )
        pdl = mode_d > 0 or (send and hint <= self.dispatch_pdl_max_tokens)
        own = tc and mode_d == 2 and hint <= self.tc_own_max_tokens
        tc_early = own and bool(self.tc_early)
        disp, comb = self._kernels(
            mode_d,
            hint <= self.small_combine_tokens,
            direct,
            chunked,
            sg,
            self.dyn and hint >= self.combine_dyn_min_tokens,
            early or tc_early,
            pair and bool(self.fc1_pair_order),
            send,
            pdl,
            not own,
            hint <= self.red_split_max_tokens,
        )
        s = _stream()
        disp(
            I64(hs.data_ptr()),
            I64(topk_ids.data_ptr()),
            I64(topk_weights.data_ptr()),
            I32(m),
            I64(w.a1_gscale.data_ptr()),
            I64(self.peers.data_ptr()),
            I32(self.rank),
            I64(self.lws.data_ptr()),
            s,
        )
        ef = hint <= self.evict_first_max_tokens
        if tc:
            self._tc(w, ef, hint, own, tc_early)
            return self._combine_into(comb, output, topk_ids, m)
        exact = send and pdl and hint >= self.fc1_prefetch_min_tokens
        fc1_pf = 0
        if exact:
            fc1_pf = max(self.fc1_exact_tiles * 128 // tac.fc1_tile_n, 1)
        elif mode_d > 0 and (
            self.fc1_prefetch_min_tokens <= hint <= self.fc1_prefetch_max_tokens
        ):
            fc1_pf = self.fc1_prefetch_tiles
        self._fc1(
            w,
            tac,
            sg,
            self._pusher(hint, sg, tac) if sg else None,
            ef,
            fc1_pf,
            tac.fc1_tile_n == 256 and hint >= self.fc1_early_acc_min_tokens,
            pair,
            hint >= self.fc1_sfa_warp_min_tokens,
            exact,
        )
        self._fc2(
            w,
            tac,
            direct,
            ef,
            self._fc2_prefetch_waves(hint),
            self.fc2_astat_min_tokens <= hint <= self.fc2_astat_max_tokens,
            hint <= self.fc2_astat_split_max_tokens,
        )
        return self._combine_into(comb, output, topk_ids, m)

    def _combine_into(self, comb, output, topk_ids, m: int) -> torch.Tensor:
        I32, I64 = self._I32, self._I64
        comb(
            I64(output.data_ptr()),
            I64(topk_ids.data_ptr()),
            I32(m),
            I64(self.acc.data_ptr()),
            I64(self.peers.data_ptr()),
            I32(self.rank),
            I64(self.lws.data_ptr()),
            _stream(),
        )
        return output


_WORKSPACES: dict[tuple[str, int, int], Qwen4MegaMoEWorkspace] = {}


def get_workspace(
    group: dist.ProcessGroup, cap: int, device: torch.device
) -> Qwen4MegaMoEWorkspace:
    """Shared workspace per (EP group, capacity); capacity only grows."""
    key = (str(group.group_name), device.index or 0, 0)
    ws = _WORKSPACES.get(key)
    if ws is None or ws.cap < cap:
        if ws is not None:
            ws.destroy()
        ws = Qwen4MegaMoEWorkspace(group, cap, device)
        _WORKSPACES[key] = ws
    return ws


class Qwen4MegaMoE:
    """One layer: shared workspace + this layer's weights."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        cap: int,
        w13: torch.Tensor,
        w13_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_alpha: torch.Tensor,
        a1_gscale: torch.Tensor,
        a2_gscale: torch.Tensor,
    ):
        assert w13.shape[0] == LOCAL_EXPERTS
        self.ws = get_workspace(group, cap, w13.device)
        self.weights = Qwen4MegaMoEWeights(
            w13=w13,
            w13_sf=w13_sf,
            w2=w2,
            w2_sf=w2_sf,
            fc1_alpha=fc1_alpha.float().contiguous(),
            fc2_alpha=fc2_alpha.float().contiguous(),
            a1_gscale=a1_gscale.float().reshape(1).contiguous(),
            a2_gscale=a2_gscale.float().reshape(1).contiguous(),
        )
        self.ws.tc_tensor_maps(self.weights)

    @property
    def trace_buf(self) -> torch.Tensor:
        return self.ws.trace_buf

    @property
    def _dispatch(self):
        return self.ws._dispatch

    @property
    def _combine(self):
        return self.ws._combine

    def destroy(self) -> None:
        pass

    def __call__(
        self, hidden_states, topk_ids, topk_weights, output, num_tokens_hint=None
    ):
        return self.ws.run(
            self.weights, hidden_states, topk_ids, topk_weights, output, num_tokens_hint
        )
