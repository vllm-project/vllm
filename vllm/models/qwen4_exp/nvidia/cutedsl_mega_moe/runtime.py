# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime of the Qwen4 MoE megakernel on one EP rank.

Per call: `DispatchSort` -> FC1 (gather + SwiGLU + NVFP4) -> FC2 (+ routed
pre-sum into `acc`) -> `Combine`; for small batches one `TcGemm` launch
replaces FC1 and FC2. One `Qwen4MegaMoEWorkspace` per EP group holds every
buffer and compiled kernel and is shared by all MoE layers; each layer only
brings its weights. Launches never synchronize with the host and are
CUDA-graph capturable.

Which kernels a call runs is decided in `variants.py`.
"""

import weakref
from dataclasses import dataclass

import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import Int32, Int64

from vllm.utils.math_utils import round_up

from .combine import Combine
from .dispatch import DispatchPush, DispatchSort
from .gemm import api as gemm_api
from .gemm.api import current_cu_stream
from .layout import (
    DISPATCH_SENTINEL,
    EP_SIZES,
    HIDDEN,
    INTER,
    MAX_CAPACITY,
    NUM_EXPERTS,
    ROW_BYTES,
    SF_BYTES,
    SLOTS,
    TILE_M,
    TOPK,
    X_BYTES,
    EpGeometry,
    LocalLayout,
    SymmLayout,
)
from .tc_gemm import FLAG_WORDS as TC_FLAG_WORDS
from .tc_gemm import TcGemm, job_flag_words
from .tc_gemm import max_tokens as tc_limit
from .umma import sw64_tiles_
from .variants import TC_OWN_HINTS, Variants, default_tuning, select_variants

# Streaming dispatch: DispatchSort only exchanges the routing and sends the
# rows of the first _STREAM_EARLY local experts; FC1's first _PUSH_CTAS CTAs
# send the other rows (DispatchPush) and then take GEMM tiles, which wait for
# their group of _STREAM_GROUP local experts.
_STREAM_GROUP = 8
_STREAM_EARLY = 24
_PUSH_CTAS = 48

# FC1's CTAs L2-prefetch the weights of their first tiles before their grid
# dependency wait. Once DispatchSort's tile tables are ready (tables_ready)
# they take the tables' experts; in the early-trigger window FC1 starts
# before the tables exist and takes M-tile m as local expert m, true while
# the experts have one M-tile each (up to about 5376 received tokens, 105
# rows per expert; the DEP4 and DEP8 windows reach past that).
_FC1_PREFETCH_TILES = 1
_FC1_GUESSED_PREFETCH_TILES = 2


def prepare_weights_(
    w13: torch.Tensor, w2: torch.Tensor, inverse: bool = False
) -> None:
    """Puts a layer's w13 and w2 in place from the FlashInfer cute_dsl layout
    into `umma.sw64_tiles_`; `inverse` restores the FlashInfer layout."""
    sw64_tiles_(w13, inverse)
    sw64_tiles_(w2, inverse)


@dataclass
class Qwen4MegaMoEWeights:
    """One layer's local experts in kernel format.

    `w13`/`w13_sf` are the FlashInfer cute_dsl FC1 layout (up/gate rows
    interleaved in groups of 64, MMA-layout block scales) with the rows in
    SW64 tiles (`prepare_weights_`); `w2`/`w2_sf` likewise for FC2.
    `fc{1,2}_alpha` are per-local-expert GEMM scales, `a1_gscale` quantizes
    the layer input and `a2_gscale` the SwiGLU output.
    """

    w13: torch.Tensor
    w13_sf: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    fc1_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    a1_gscale: torch.Tensor
    a2_gscale: torch.Tensor


class Qwen4MegaMoEWorkspace:
    """Symmetric buffer, scratch and compiled kernels of one EP group; the
    group's size is the EP size the kernels are compiled for.

    Every call picks its kernel variants (compiled on first use) from
    `tuning`, the switch points of the EP size.
    """

    def __init__(self, group: dist.ProcessGroup, cap: int, device: torch.device):
        self.geo = geo = EpGeometry(group.size())
        self.group = group
        self.rank = group.rank()
        self.device = device
        self.cap = round_up(cap, TILE_M)
        if self.cap > MAX_CAPACITY:
            raise ValueError(
                f"qwen4_mega_moe: a capacity of {cap} tokens per rank is above "
                f"the {MAX_CAPACITY} the streaming dispatch indexes; lower "
                "--max-num-batched-tokens"
            )
        self.sl = SymmLayout(self.cap, geo)
        self.ll = LocalLayout(self.cap, geo)
        sl, ll = self.sl, self.ll

        self.buf = symm_mem.empty(sl.nbytes, dtype=torch.uint8, device=device)
        self.handle = symm_mem.rendezvous(self.buf, group)
        self.buf.zero_()
        self.buf[sl.lcomb :].fill_(255)
        self.buf[sl.lx :].fill_(DISPATCH_SENTINEL & 0xFF)
        ptrs = [int(p) for p in self.handle.buffer_ptrs]
        self.peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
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
        self.topk_ids = i32[ll.topk_ids // 4 :][: self.cap * TOPK].view(-1, TOPK)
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

        # Up to LAMPORT_ROWS (at most cap) tokens the flat combine stores the
        # rows into the home ranks' armed landing rows without completion
        # signals.
        tuning = default_tuning(geo.num_ranks, sl.lrows)
        if tuning.tc_max > tc_limit(geo):
            raise ValueError(
                f"qwen4_mega_moe: TC_MAX={tuning.tc_max} is above "
                f"{tc_limit(geo)} tokens per rank, the most TcGemm's tables can "
                f"address ({geo.num_ranks} x that many received rows, 16-bit "
                "list positions)."
            )
        self._tc_tokens = min(self.cap, tuning.tc_max)
        self.tuning = tuning
        # whether DispatchSort routes, per warmed-up set of kernels
        self.warmed_up: set[bool] = set()
        self._variants: dict[int, Variants] = {}
        self.tc_flags = torch.zeros(TC_FLAG_WORDS, dtype=torch.int32, device=device)
        self.tc_job_flags = torch.zeros(
            job_flag_words(geo, geo.num_ranks * self._tc_tokens, TC_OWN_HINTS[-1]),
            dtype=torch.int64,
            device=device,
        )
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        # the 48-CTA grids wait for all their CTAs: one CTA per SM must fit
        min_sms = max(_PUSH_CTAS, tuning.small_ctas)
        if self._num_sms < min_sms:
            raise ValueError(
                f"qwen4_mega_moe needs at least {min_sms} SMs per GPU, this "
                f"process has {self._num_sms} (e.g. under an MPS SM limit); use "
                "another --moe-backend"
            )
        self._pusher = DispatchPush(self.cap, geo, _PUSH_CTAS, _STREAM_GROUP)
        # Combine slot of this rank on each home rank: comb[rank][t]; FC2
        # takes one base per possible EP rank.
        self._direct_bases = tuple(
            p + sl.comb + self.rank * self.cap * ROW_BYTES for p in ptrs
        ) + (0,) * (max(EP_SIZES) - geo.num_ranks)
        # variant -> compiled kernel, compiled on first use (warmup
        # runs before CUDA-graph capture).
        self._dispatch_fns: dict = {}
        self._combine_fns: dict = {}
        self._tc_fns: dict = {}

    def variants(self, hint: int) -> Variants:
        """`select_variants` of the workspace's tuning, cached per hint."""
        v = self._variants.get(hint)
        if v is None:
            v = self._variants[hint] = select_variants(self.tuning, hint)
        return v

    def warmup_hints(self) -> list[int]:
        """The first token-count hint of each distinct set of kernel
        variants up to the capacity."""
        first: dict[Variants, int] = {}
        for hint in range(1, self.cap + 1):
            first.setdefault(self.variants(hint), hint)
        return sorted(first.values())

    def _ctas(self, small: bool, few: bool) -> int:
        """CTAs of DispatchSort or Combine: one per SM unless `small`."""
        if not small:
            return self._num_sms
        return self.tuning.few_ctas if few else self.tuning.small_ctas

    def _dispatch_kernel(self, num_ctas: int, **variant):
        key = (num_ctas, *sorted(variant.items()))
        fn = self._dispatch_fns.get(key)
        if fn is None:
            kernel = DispatchSort(self.cap, self.geo, num_ctas, **variant)
            z64, z32 = Int64(0), Int32(0)
            fn = cute.compile(
                kernel, z64, z64, z64, z32, z64, z64, z32, z64, current_cu_stream()
            )
            self._dispatch_fns[key] = fn
        return fn

    def _combine_kernel(self, num_ctas: int, **variant):
        key = (num_ctas, *sorted(variant.items()))
        fn = self._combine_fns.get(key)
        if fn is None:
            kernel = Combine(self.cap, self.geo, num_ctas, **variant)
            z64, z32 = Int64(0), Int32(0)
            fn = cute.compile(
                kernel, z64, z64, z32, z64, z64, z32, z64, current_cu_stream()
            )
            self._combine_fns[key] = fn
        return fn

    def _fc1(
        self,
        w: Qwen4MegaMoEWeights,
        stream: bool,
        evict_first: bool,
        pair: bool,
        sfa_warp: bool,
        early: bool,
    ) -> None:
        lws = self.lws.data_ptr()
        wait = (0, 0, 0)
        if stream:
            local = self.buf.data_ptr()
            wait = (
                local + self.sl.grp_flag,
                local + self.sl.disp_cnt,
                lws + self.ll.epoch,
            )
        prefetch_tables = None
        prefetch_tiles = 0
        if early:
            prefetch_tiles = _FC1_GUESSED_PREFETCH_TILES
        elif not stream:
            prefetch_tables = (lws + self.ll.tables_ready, lws + self.ll.epoch)
            prefetch_tiles = _FC1_PREFETCH_TILES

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
            stream_group=_STREAM_GROUP if stream else 0,
            stream_sources=self.geo.num_ranks,
            stream_wait=wait,
            pusher=self._pusher if stream else None,
            push_args=(self.peers.data_ptr(), self.rank, lws + self.ll.fc1_ctr),
            evict_first_b=evict_first,
            prefetch_first_tiles=prefetch_tiles,
            mcast_tiles=2 if pair else 0,
            sfa_warp=sfa_warp,
            prefetch_tables=prefetch_tables,
        )

    def _fc2(self, w: Qwen4MegaMoEWeights, v: Variants) -> None:
        """FC2's CTAs L2-prefetch the weights of their first tile while FC1
        finishes."""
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
            direct_write_home_rank=(
                (self.lws.data_ptr() + self.ll.rlocal, self._direct_bases, self.cap)
                if v.direct
                else None
            ),
            evict_first_b=v.evict_first,
            b_runs=v.fc2_b_runs,
        )

    def _tc(
        self,
        w: Qwen4MegaMoEWeights,
        evict_first: bool,
        own_hint: int,
        lamport: bool,
    ):
        """`own_hint` > 0: TcGemm builds its tables from the received routing
        of up to that many tokens per source; then DispatchSort launches it at
        its start and it waits for the exchange itself (`lamport`: polls the
        Lamport dispatch's landing rows)."""
        args = [
            Int64(self.buf.data_ptr()),
            Int32(self.rank),
            Int64(self.lws.data_ptr()),
            Int64(w.w13.data_ptr()),
            Int64(w.w13_sf.data_ptr()),
            Int64(w.w2.data_ptr()),
            Int64(w.w2_sf.data_ptr()),
            Int64(w.fc1_alpha.data_ptr()),
            Int64(w.fc2_alpha.data_ptr()),
            Int64(w.a2_gscale.data_ptr()),
            Int64(self.acc.data_ptr()),
            Int64(self.inter.data_ptr()),
            Int64(self.inter_sf.data_ptr()),
            Int64(self.tc_job_flags.data_ptr()),
            Int64(self.tc_flags.data_ptr()),
        ]
        key = (evict_first, own_hint, lamport)
        fn = self._tc_fns.get(key)
        if fn is None:
            k = TcGemm(
                self._num_sms,
                self.cap,
                self.geo,
                self.geo.num_ranks * self._tc_tokens,
                own_hint=own_hint,
                evict_first=evict_first,
                lamport=lamport,
            )
            fn = self._tc_fns[key] = cute.compile(k, *args, current_cu_stream())
        fn(*args, current_cu_stream())

    def run(
        self,
        w: Qwen4MegaMoEWeights,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor | None,
        topk_weights: torch.Tensor | None,
        output: torch.Tensor,
        num_tokens_hint: int | None = None,
        router_logits: torch.Tensor | None = None,
        padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`num_tokens_hint`: the max token count over the EP ranks (it picks
        the kernel variants, which all ranks must agree on). With the bf16
        `router_logits` instead of `topk_ids` and `topk_weights`, DispatchSort
        routes each token (softmax top-k, renormalized; no experts for the
        rows `padding` flags) and leaves the ids in `self.topk_ids`."""
        m = hidden_states.shape[0]
        hint = num_tokens_hint if num_tokens_hint is not None else m
        if not m <= hint <= self.cap:
            raise ValueError(
                f"qwen4_mega_moe: {m} tokens with a hint of {hint}; the hint "
                "must be the largest token count over the EP ranks and at most "
                f"the capacity {self.cap}"
            )
        assert hidden_states.shape == output.shape == (m, HIDDEN)
        assert hidden_states.dtype == output.dtype == torch.bfloat16
        assert output.is_contiguous()
        routes = router_logits is not None
        if routes:
            assert router_logits.dtype == torch.bfloat16
            assert router_logits.shape == (m, NUM_EXPERTS)
            assert router_logits.is_contiguous()
            assert padding is None or (
                padding.dtype == torch.bool and padding.is_contiguous()
            )
            disp_ids = router_logits.data_ptr()
            disp_w = 0 if padding is None else padding.data_ptr()
            comb_ids = self.lws.data_ptr() + self.ll.topk_ids
        else:
            assert topk_ids is not None and topk_weights is not None
            assert topk_ids.shape == topk_weights.shape == (m, TOPK)
            assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
            topk_weights = topk_weights.float().contiguous()
            disp_ids = comb_ids = topk_ids.data_ptr()
            disp_w = topk_weights.data_ptr()
        hs = hidden_states.contiguous()
        v = self.variants(hint)
        disp = self._dispatch_kernel(
            self._ctas(v.small_dispatch, v.few_ctas),
            pdl=not v.stream,
            direct_write_home_rank=v.direct,
            stream_group=_STREAM_GROUP if v.stream else 0,
            early_groups=_STREAM_EARLY // _STREAM_GROUP if v.stream else 0,
            early_trigger=v.early_trigger
            or (v.own_tables and not (routes and v.late_trigger)),
            pair_order=v.pair,
            sort=not v.own_tables,
            lamport_rows=v.lamport_rows,
            routes=routes,
        )
        comb = self._combine_kernel(
            self._ctas(v.small_combine, v.few_ctas),
            dyn=v.dyn,
            direct_write_home_rank=v.direct,
            chunked=v.chunked,
            num_chunks=self.tuning.num_chunks,
            reduce_warps=self.tuning.reduce_warps,
            reduce_split=v.reduce_split,
            lamport=v.lamport,
            lamport_rows=v.lamport_rows,
        )
        disp(
            Int64(hs.data_ptr()),
            Int64(disp_ids),
            Int64(disp_w),
            Int32(m),
            Int64(w.a1_gscale.data_ptr()),
            Int64(self.peers.data_ptr()),
            Int32(self.rank),
            Int64(self.lws.data_ptr()),
            current_cu_stream(),
        )
        if v.tc:
            self._tc(w, v.evict_first, v.tc_own_hint, v.lamport_rows > 0)
        else:
            self._fc1(w, v.stream, v.evict_first, v.pair, v.sfa_warp, v.early_trigger)
            self._fc2(w, v)
        comb(
            Int64(output.data_ptr()),
            Int64(comb_ids),
            Int32(m),
            Int64(self.acc.data_ptr()),
            Int64(self.peers.data_ptr()),
            Int32(self.rank),
            Int64(self.lws.data_ptr()),
            current_cu_stream(),
        )
        return output


# Keyed by the group's id, as torch reuses the names of destroyed groups; a
# workspace holds its group, so the id stays unique while the workspace lives.
_WORKSPACES = weakref.WeakValueDictionary[tuple[int, int], Qwen4MegaMoEWorkspace]()


def get_workspace(
    group: dist.ProcessGroup, cap: int, device: torch.device
) -> Qwen4MegaMoEWorkspace:
    """The EP group's shared workspace for at least `cap` tokens per rank,
    created by the first layer; the layers bound to it keep it."""
    key = (id(group), device.index or 0)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = _WORKSPACES[key] = Qwen4MegaMoEWorkspace(group, cap, device)
    elif ws.cap < cap:
        raise RuntimeError(
            f"qwen4_mega_moe: the EP group's workspace holds {ws.cap} tokens "
            f"per rank, fewer than the {cap} asked for"
        )
    return ws
