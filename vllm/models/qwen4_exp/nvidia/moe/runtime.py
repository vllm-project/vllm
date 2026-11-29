# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime of the Qwen4 MoE megakernel on one EP rank.

Per call: `DispatchSort` -> FC1 (gather + SwiGLU + NVFP4) -> FC2 (+ routed
pre-sum into `acc`) -> `Combine`. One `Qwen4MegaMoEWorkspace` per EP
group holds every buffer and compiled kernel and is shared by all MoE layers;
each layer only brings its weights. Launches never synchronize with the host
and are CUDA-graph capturable.

The kernel variants switch at token counts per rank (`_SWITCH_POINTS`). Tests
and benchmarks tune a workspace through its `overrides` at creation or by
setting its tuning attributes, never through the environment.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from .layout import (
    EP_SIZES,
    HIDDEN,
    INTER,
    ROW_BYTES,
    SF_BYTES,
    SLOTS,
    TILE_M,
    TRACE_CTAS,
    X_BYTES,
    EpGeometry,
    LocalLayout,
    SymmLayout,
)

_OFF = 1 << 30

# Above TcGemm the N-tile 256 wins on every EP: FC1 reads A half as often.
_TILE_N = 256

# Kernel variant switch points in tokens per rank, per EP size where they
# differ. A workspace's `overrides` replace them by name; a `*_MIN` of `_OFF`
# or a `*_MAX`, `SMALL_*` or TINY_SORT of 0 turns its variant off.
_SWITCH_POINTS: dict[str, int | dict[int, int]] = {
    # Up to 256 received tokens DispatchSort does not sort and TcGemm builds
    # its expert tables from the received routing.
    "TINY_SORT": {n: 256 // n for n in EP_SIZES},
    "SMALL_DISPATCH": {2: 2048, 4: 1920, 8: 1664},
    "SMALL_COMBINE": 112,
    # DEP8: with the direct writes
    "COMBINE_DYN_MIN": {2: 1280, 4: 1024, 8: 192},
    # Without the direct writes the flat combine up to LAMPORT_ROWS is Lamport,
    # which wins below these sizes; on DEP2 the direct writes never pay.
    "DIRECT_MIN": {2: _OFF, 4: 513, 8: 192},
    "CHUNKED_MIN": {2: 3584, 4: 3456, 8: 3072},
    # The streaming dispatch does not pay off with a single peer; below these
    # sizes the non-streaming path (tile pairs, exact FC1 prefetch) wins, also
    # with skewed routing.
    "STREAM_MIN": {2: _OFF, 4: 6400, 8: 5120},
    "EVICT_FIRST_MAX": 6144,
    # only with the 48-CTA DispatchSort (up to SMALL_DISPATCH)
    "EARLY_TRIGGER_MAX": {2: 768, 4: 1920, 8: 768},
    "FC1_PAIR_MIN": {2: 385, 4: 1536, 8: 736},
    # One TcGemm launch (FC1 + FC2 with the weights as the UMMA M) replaces FC1
    # and FC2 up to this many tokens per rank: past about 20 rows per local
    # expert its jobs of up to 32 tokens start reading the weights twice, hot
    # experts much earlier. The bounds must hold with skewed routing (max /
    # mean expert load 19); uniform routing alone would allow DEP2 448 and
    # DEP4 192.
    "TC_MAX": {2: 432, 4: 176, 8: 104},
    # DEP8: the whole flat combine (below CHUNKED_MIN)
    "REDUCE_SPLIT_MAX": {2: 640, 4: 512, 8: 3071},
    "FEW_CTAS_MAX": 16,
    # FC1's A-scale warp pays once the experts get about 140 rows each (7168
    # received tokens).
    "FC1_SFA_WARP_MIN": {n: 7168 // n for n in EP_SIZES},
}

# TcGemm's own tables are built for up to these many tokens per source.
_TC_OWN_HINTS = (8, 16, 32, 64, 128)

_NO_TINY_SORT = (
    "qwen4_mega_moe: up to TINY_SORT tokens per rank DispatchSort does not "
    "sort and TcGemm builds its own expert tables, so TINY_SORT must not "
    f"exceed TC_MAX nor the {_TC_OWN_HINTS[-1]} tokens TcGemm's own tables are "
    "built for; a one-CTA sort for these sizes is not implemented. Override "
    "TINY_SORT with 0 to sort them with all DispatchSort CTAs instead."
)


def _switch_points(num_ranks: int, overrides: Mapping[str, int]) -> dict[str, int]:
    unknown = overrides.keys() - _SWITCH_POINTS.keys()
    if unknown:
        raise ValueError(
            f"qwen4_mega_moe: unknown switch points {sorted(unknown)}; "
            f"known: {sorted(_SWITCH_POINTS)}"
        )
    points = {}
    for name, default in _SWITCH_POINTS.items():
        if isinstance(default, dict):
            default = default[num_ranks]
        points[name] = int(overrides.get(name, default))
    return points


@dataclass
class Qwen4MegaMoEWeights:
    """One layer's local experts in kernel format.

    `w13`/`w13_sf` are the FlashInfer cute_dsl FC1 layout (up/gate rows
    interleaved in groups of 64, MMA-layout block scales); `w2`/`w2_sf`
    likewise for FC2. `fc{1,2}_alpha` are per-local-expert GEMM scales,
    `a1_gscale` quantizes the layer input and `a2_gscale` the SwiGLU output.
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
    """Symmetric buffer, scratch and compiled kernels of one EP group; the
    group's size is the EP size the kernels are compiled for.

    `overrides` replace switch points of `_SWITCH_POINTS` by name. The
    `*_tokens` attributes, `small_ctas`, `few_ctas`, `num_chunks` and
    `reduce_warps` are tuning attributes: every call picks its kernel variants
    from them (compiled on first use), so tests and benchmarks may set them
    between calls. TcGemm's tables are sized at creation for `tc_max_tokens`
    and `tiny_sort_tokens`: raise those only through `overrides`.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        cap: int,
        device: torch.device,
        overrides: Mapping[str, int] | None = None,
    ):
        from cutlass import Int32, Int64

        from .tc_gemm import FLAG_WORDS as TC_FLAG_WORDS
        from .tc_gemm import job_flag_words
        from .tc_gemm import max_tokens as tc_limit

        self.geo = geo = EpGeometry(group.size())
        self.group = group
        self.rank = group.rank()
        self.device = device
        self.cap = (cap + TILE_M - 1) // TILE_M * TILE_M
        self.sl = SymmLayout(self.cap, geo)
        self.ll = LocalLayout(self.cap, geo)
        sl, ll = self.sl, self.ll

        self.buf = symm_mem.empty(sl.nbytes, dtype=torch.uint8, device=device)
        self.handle = symm_mem.rendezvous(self.buf, group)
        self.buf.zero_()
        self.buf[sl.lcomb :].fill_(255)
        self.peers = torch.tensor(
            [int(p) for p in self.handle.buffer_ptrs], dtype=torch.int64, device=device
        )
        self.lws = torch.zeros(ll.nbytes // 4, dtype=torch.int32, device=device)
        rows = geo.num_ranks * self.cap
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
            i32[ll.trace // 4 : ll.trace // 4 + 2 * TRACE_CTAS * 8 * 2]
            .view(torch.int64)
            .view(2, TRACE_CTAS, 8)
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
        self.overrides = dict(overrides or {})
        points = _switch_points(geo.num_ranks, self.overrides)
        self.small_dispatch_tokens = points["SMALL_DISPATCH"]
        self.small_combine_tokens = points["SMALL_COMBINE"]
        # Up to this many tokens (256 received, num_ranks x hint) TcGemm builds
        # its expert tables from the received routing and DispatchSort does
        # not sort.
        self.tiny_sort_tokens = points["TINY_SORT"]
        # CTAs of the small DispatchSort and Combine; up to
        # few_ctas_max_tokens they run on few_ctas CTAs: fewer arrivals to
        # count, more SMs free for TcGemm.
        self.small_ctas = 48
        self.few_ctas = 8
        self.few_ctas_max_tokens = points["FEW_CTAS_MAX"]
        # From this many tokens, Combine claims rows from an atomic cursor
        # instead of a fixed stride (the chunked combine always does).
        self.combine_dyn_min_tokens = points["COMBINE_DYN_MIN"]
        # From this many tokens, rows with a single local expert go from the
        # FC2 epilogue straight to the home rank's combine slot (skip acc and
        # the Combine push).
        self.direct_min_tokens = points["DIRECT_MIN"]
        # From this many tokens, the combine reduces num_chunks token chunks
        # on reduce_warps warps per CTA while later chunks are still being
        # pushed.
        self.chunked_min_tokens = points["CHUNKED_MIN"]
        self.num_chunks = 8
        self.reduce_warps = 3
        self.reduce_unit = 2
        # Up to this many tokens, the flat combine reduces each token on two
        # warps (column halves): one round of loads instead of two.
        self.reduce_split_max_tokens = points["REDUCE_SPLIT_MAX"]
        # Up to this many tokens the flat combine (TcGemm's sizes) stores the
        # rows into the home ranks' armed landing rows without completion
        # signals: as many as it has landing rows per source (LAMPORT_ROWS, at
        # most cap).
        self.lamport_max_tokens = sl.lrows
        # From this many tokens, DispatchSort only exchanges routing and sorts
        # (and still sends the rows of the first stream_early local experts);
        # FC1's first push_ctas CTAs send the other rows (DispatchPush) and
        # then take GEMM tiles, which wait for their group of stream_group
        # local experts.
        self.stream_min_tokens = points["STREAM_MIN"]
        # Up to this many tokens, the GEMMs load their weights L2 evict-first
        # so the weight stream does not push FC1's output out of L2.
        self.evict_first_max_tokens = points["EVICT_FIRST_MAX"]
        # While DispatchSort triggers FC1 before sorting (the early trigger),
        # FC1's CTAs L2-prefetch the weights of their first fc1_prefetch_tiles
        # tiles during the sort, taking M-tile m as local expert m. That holds
        # while the experts have one M-tile each (up to about 5376 received
        # tokens, 105 rows per expert); the DEP4 and DEP8 windows reach past
        # that.
        self.fc1_prefetch_tiles = 2
        # Up to this many tokens (above TcGemm, with the 48-CTA DispatchSort),
        # DispatchSort (with PDL) launches FC1 right after its own grid
        # dependency wait instead of after the exchange.
        self.early_trigger_max_tokens = points["EARLY_TRIGGER_MAX"]
        # From this many tokens (without the streaming dispatch), FC1 runs on
        # (2, 1) clusters that take tile pairs (2i, 2i + 1) and share the
        # weight stages of same-expert pairs by TMA multicast; with
        # fc1_pair_order DispatchSort lists the experts with an even tile
        # count first.
        self.fc1_pair_min_tokens = points["FC1_PAIR_MIN"]
        self.fc1_pair_order = 1
        # From this many tokens, one FC1 warp loads the A scales with 16 B
        # loads instead of 4 B LDGSTS per scale atom.
        self.fc1_sfa_warp_min_tokens = points["FC1_SFA_WARP_MIN"]
        # The sources send their pairs per expert with the exchange, so
        # DispatchSort writes the tile tables before it scans the routing (no
        # grid barrier). Outside the early-trigger window and the streaming
        # dispatch FC1's first-tile prefetch waits for them and takes the real
        # experts instead of guessing: the weights of fc1_exact_tiles tiles per
        # CTA. Outside the streaming dispatch DispatchSort always uses PDL, so
        # that prefetch overlaps its sort too.
        self.fc1_exact_tiles = 1
        # Up to this many tokens one TcGemm launch replaces FC1 and FC2 (no
        # direct writes); up to tiny_sort_tokens (where DispatchSort does not
        # sort) it builds its tables from the received routing. Its tables are
        # sized for tc_max_tokens here.
        self.tc_max_tokens = points["TC_MAX"]
        if self.tc_max_tokens > tc_limit(geo):
            raise ValueError(
                f"qwen4_mega_moe: TC_MAX={self.tc_max_tokens} is above "
                f"{tc_limit(geo)} tokens per rank, the most TcGemm's tables can "
                f"address ({geo.num_ranks} x that many received rows, 16-bit "
                "list positions)."
            )
        if self.tiny_sort_tokens > min(self.tc_max_tokens, _TC_OWN_HINTS[-1]):
            raise ValueError(_NO_TINY_SORT)
        self._tc_tokens = min(self.cap, self.tc_max_tokens)
        # With own tables DispatchSort launches TcGemm at its start, and
        # TcGemm waits for the exchange flags itself.
        self.tc_early = 1
        self.tc_flags = torch.zeros(TC_FLAG_WORDS, dtype=torch.int32, device=device)
        self.tc_job_flags = torch.zeros(
            job_flag_words(geo, geo.num_ranks * self._tc_tokens, _TC_OWN_HINTS[-1]),
            dtype=torch.int32,
            device=device,
        )
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._tc_fns: dict = {}
        self._tc_tmaps: dict = {}
        self.stream_group = 8
        self.stream_early = 24
        self.push_ctas = 48
        self._pushers: dict = {}
        ptrs = [int(p) for p in self.handle.buffer_ptrs]
        # Combine slot of this rank on each home rank: comb[rank][t].
        self._direct_bases = tuple(
            p + sl.comb + self.rank * self.cap * ROW_BYTES for p in ptrs
        ) + (0,) * (8 - geo.num_ranks)
        self._trace = trace
        # variant -> compiled kernel, compiled on first use (warmup
        # runs before CUDA-graph capture).
        self._dispatch_fns: dict = {}
        self._combine_fns: dict = {}
        self._I32, self._I64 = Int32, Int64

    def destroy(self) -> None:
        self.handle = None
        self.buf = None

    def warmup_hints(self) -> list[int]:
        """One token-count hint per distinct kernel variant."""
        bounds = {
            self.cap,
            self.tiny_sort_tokens,
            self.small_combine_tokens,
            self.combine_dyn_min_tokens,
            self.small_dispatch_tokens,
            self.small_dispatch_tokens + 1,
            self.direct_min_tokens,
            self.chunked_min_tokens,
            self.stream_min_tokens,
        }
        if self.evict_first_max_tokens:
            bounds |= {self.evict_first_max_tokens, self.evict_first_max_tokens + 1}
        b = self.early_trigger_max_tokens
        bounds |= {max(b - 1, 1), b, b + 1}
        b = self.tiny_sort_tokens
        bounds |= {max(b - 1, 1), b, b + 1}
        bounds |= {self.fc1_pair_min_tokens, self.fc1_sfa_warp_min_tokens}
        bounds |= {self.tc_max_tokens, self.tc_max_tokens + 1}
        bounds |= {self.reduce_split_max_tokens, self.reduce_split_max_tokens + 1}
        bounds |= {self.few_ctas_max_tokens, self.few_ctas_max_tokens + 1}
        bounds |= {self.lamport_max_tokens, self.lamport_max_tokens + 1}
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
        pdl: bool = False,
        sort: bool = True,
        reduce_split: bool = False,
        lamport: bool = False,
        few: bool = False,
    ):
        """mode_d: 0 = one CTA per SM, 1 = small_ctas CTAs, 2 = small_ctas
        CTAs without a sort; `few`: few_ctas CTAs instead of small_ctas."""
        import cutlass.cute as cute

        from .comm import Combine, DispatchSort

        z64, z32 = self._I64(0), self._I32(0)
        early = self.stream_early // stream_group if stream_group else 0
        early_trigger = early_trigger and mode_d > 0
        pdl = pdl or mode_d > 0
        small_ctas = self.few_ctas if few else self.small_ctas
        dispatch_ctas = small_ctas if mode_d else self._num_sms
        kd = (
            dispatch_ctas,
            direct,
            stream_group,
            early,
            early_trigger,
            pair_order,
            pdl,
            sort,
        )
        if kd not in self._dispatch_fns:
            d = DispatchSort(
                self.cap,
                self.geo,
                dispatch_ctas,
                trace=self._trace,
                pdl=pdl,
                direct_write_home_rank=direct,
                stream_group=stream_group,
                early_groups=early,
                early_trigger=early_trigger,
                pair_order=pair_order,
                sort=sort,
            )
            self._dispatch_fns[kd] = cute.compile(
                d, z64, z64, z64, z32, z64, z64, z32, z64, _stream()
            )
        chunked = chunked and not small_c
        reduce_split = reduce_split and not chunked
        c_dyn = combine_dyn or chunked
        lamport = lamport and not (chunked or direct or c_dyn)
        combine_ctas = small_ctas if small_c else self._num_sms
        kc = (
            combine_ctas,
            c_dyn,
            direct,
            chunked,
            self.num_chunks,
            self.reduce_warps,
            self.reduce_unit,
            reduce_split,
            lamport,
        )
        if kc not in self._combine_fns:
            c = Combine(
                self.cap,
                self.geo,
                combine_ctas,
                trace=self._trace,
                dyn=c_dyn,
                direct_write_home_rank=direct,
                chunked=chunked,
                num_chunks=self.num_chunks,
                reduce_warps=self.reduce_warps,
                reduce_unit=self.reduce_unit,
                reduce_split=reduce_split,
                lamport=lamport,
            )
            self._combine_fns[kc] = cute.compile(
                c, z64, z64, z32, z64, z64, z32, z64, _stream()
            )
        return self._dispatch_fns[kd], self._combine_fns[kc]

    def _pusher(self, stream_group: int):
        from .comm import DispatchPush

        if stream_group not in self._pushers:
            self._pushers[stream_group] = DispatchPush(
                self.cap, self.geo, self.push_ctas, stream_group
            )
        return self._pushers[stream_group]

    def _fc1(
        self,
        w: Qwen4MegaMoEWeights,
        stream_group: int = 0,
        pusher=None,
        evict_first: bool = False,
        prefetch_tiles: int = 0,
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
            mma_tiler_mn=(TILE_M, _TILE_N),
            cluster_shape_mn=(2, 1) if pair else (1, 1),
            stream_group=stream_group,
            stream_sources=self.geo.num_ranks,
            stream_wait=wait,
            pusher=pusher,
            push_args=(
                self.peers.data_ptr(),
                self.rank,
                self.lws.data_ptr() + self.ll.fc1_ctr,
            ),
            evict_first_b=evict_first,
            prefetch_first_tiles=prefetch_tiles,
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
        direct: bool,
        evict_first: bool = False,
    ) -> None:
        """FC2's CTAs L2-prefetch the weights of their first tile while FC1
        finishes."""
        from .gemm import api as gemm_api

        gemm_api.fc2(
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
            mma_tiler_mn=(TILE_M, _TILE_N),
            cluster_shape_mn=(1, 2),
            k_blocks=2,
            direct_write_home_rank=(
                (self.lws.data_ptr() + self.ll.rlocal, self._direct_bases, self.cap)
                if direct
                else None
            ),
            prefetch_b=True,
            evict_first_b=evict_first,
        )

    def tc_tensor_maps(self, w: Qwen4MegaMoEWeights):
        """TMA descriptors of a layer's w13 and w2 for `TcGemm`; build them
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

        if hint > self._tc_tokens:
            raise RuntimeError(
                f"qwen4_mega_moe: TcGemm's tables hold {self._tc_tokens} tokens "
                f"per rank (TC_MAX at workspace creation), got {hint}"
            )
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
                self.geo,
                self.geo.num_ranks * self._tc_tokens,
                own_hint=min(own_hint, self.cap),
                early=early,
                evict_first=evict_first,
            )
            fn = self._tc_fns[key] = cute.compile(k, *args, _stream())
        fn(*args, _stream())

    def run(
        self,
        w: Qwen4MegaMoEWeights,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        num_tokens_hint: int | None = None,
    ) -> torch.Tensor:
        """`num_tokens_hint`: the max token count over the EP ranks."""
        I32, I64 = self._I32, self._I64
        m = hidden_states.shape[0]
        assert m <= self.cap
        assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        assert output.is_contiguous()
        topk_weights = topk_weights.float().contiguous()
        hs = hidden_states.contiguous()
        hint = num_tokens_hint if num_tokens_hint is not None else m
        mode_d = (
            2
            if hint <= self.tiny_sort_tokens
            else (1 if hint <= self.small_dispatch_tokens else 0)
        )
        chunked = hint >= self.chunked_min_tokens
        sg = self.stream_group if mode_d == 0 and hint >= self.stream_min_tokens else 0
        # TcGemm does not push the streaming dispatch's rows.
        tc = sg == 0 and hint <= self.tc_max_tokens
        direct = hint >= self.direct_min_tokens and not tc
        pair = sg == 0 and hint >= self.fc1_pair_min_tokens
        # The early trigger pays only for FC1: launched before the exchange, its
        # guessed prefetch overlaps it (waiting for the tile tables would not).
        # TcGemm has no guessed prefetch.
        early = not tc and mode_d > 0 and hint <= self.early_trigger_max_tokens
        # DispatchSort does not sort: TcGemm (tc holds, tiny_sort_tokens <=
        # tc_max_tokens) builds its own tables
        own = mode_d == 2
        tc_early = own and bool(self.tc_early)
        disp, comb = self._kernels(
            mode_d,
            hint <= self.small_combine_tokens,
            direct,
            chunked,
            sg,
            hint >= self.combine_dyn_min_tokens,
            early or tc_early,
            pair and bool(self.fc1_pair_order),
            sg == 0,
            not own,
            hint <= self.reduce_split_max_tokens,
            hint <= self.lamport_max_tokens,
            hint <= self.few_ctas_max_tokens,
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
        exact = sg == 0 and not early
        fc1_pf = 0
        if exact:
            fc1_pf = self.fc1_exact_tiles
        elif mode_d > 0:
            fc1_pf = self.fc1_prefetch_tiles
        self._fc1(
            w,
            sg,
            self._pusher(sg) if sg else None,
            ef,
            fc1_pf,
            pair,
            hint >= self.fc1_sfa_warp_min_tokens,
            exact,
        )
        self._fc2(w, direct, ef)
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


_WORKSPACES: dict[tuple[str, int], Qwen4MegaMoEWorkspace] = {}


def get_workspace(
    group: dist.ProcessGroup,
    cap: int,
    device: torch.device,
    overrides: Mapping[str, int] | None = None,
) -> Qwen4MegaMoEWorkspace:
    """The EP group's shared workspace for at least `cap` tokens per rank.

    The workspace is replaced when it is too small (keeping its overrides) or
    when `overrides` differ from its own; tests and benchmarks create it with
    their overrides before the layers ask for it.
    """
    key = (str(group.group_name), device.index or 0)
    ws = _WORKSPACES.get(key)
    if ws is not None and overrides is None:
        overrides = ws.overrides
    if ws is None or ws.cap < cap or ws.overrides != dict(overrides or {}):
        if ws is not None:
            ws.destroy()
        ws = Qwen4MegaMoEWorkspace(group, cap, device, overrides)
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
        self.ws = get_workspace(group, cap, w13.device)
        assert w13.shape[0] == self.ws.geo.local_experts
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

    def __call__(
        self, hidden_states, topk_ids, topk_weights, output, num_tokens_hint=None
    ):
        return self.ws.run(
            self.weights, hidden_states, topk_ids, topk_weights, output, num_tokens_hint
        )
