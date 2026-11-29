# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime of the Qwen4 MoE megakernel on one EP rank.

Per call: `DispatchSort` -> FC1 (gather + SwiGLU + NVFP4) -> FC2 (+ routed
pre-sum into `acc`) -> `Combine`; for small batches one `TcGemm` launch
replaces FC1 and FC2. One `Qwen4MegaMoEWorkspace` per EP group holds every
buffer and compiled kernel and is shared by all MoE layers; each layer only
brings its weights. Launches never synchronize with the host and are
CUDA-graph capturable.

Which kernels a call runs is decided in `variants.py`. Tests and benchmarks
tune a workspace through its `overrides` at creation or its `tuning`, never
through the environment.
"""

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import Int32, Int64

from vllm.utils.math_utils import round_up

from .combine import Combine
from .dispatch import DispatchPush, DispatchSort
from .gemm import api as gemm_api
from .gemm.api import current_stream
from .layout import (
    DISPATCH_SENTINEL,
    EP_SIZES,
    HIDDEN,
    INTER,
    MAX_CAPACITY,
    ROW_BYTES,
    SF_BYTES,
    SLOTS,
    TILE_M,
    X_BYTES,
    EpGeometry,
    LocalLayout,
    SymmLayout,
)
from .tc_gemm import FLAG_WORDS as TC_FLAG_WORDS
from .tc_gemm import TcGemm, job_flag_words, tensor_maps
from .tc_gemm import max_tokens as tc_limit
from .variants import (
    TC_OWN_HINTS,
    Tuning,
    Variants,
    check_landing_rows,
    default_tuning,
    select_variants,
)

# Above TcGemm the N-tile 256 wins on every EP: FC1 reads A half as often.
_TILE_N = 256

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


@dataclass(slots=True)
class _Layer:
    """A bound layer: its weights, TcGemm descriptors and launch plans by
    variant set id."""

    weights: Qwen4MegaMoEWeights
    tmaps: tuple[torch.Tensor, torch.Tensor]
    plans: dict[int, "_Plan"] = field(default_factory=dict)


@dataclass(slots=True)
class _Plan:
    """The launches of a layer's call with one variant set: every argument
    but the token tensors, their count and the stream is bound here."""

    dispatch: Callable
    dispatch_args: tuple
    compute: tuple[gemm_api.Launcher, ...]
    combine: Callable
    combine_args: tuple


class Qwen4MegaMoEWorkspace:
    """Symmetric buffer, scratch and compiled kernels of one EP group; the
    group's size is the EP size the kernels are compiled for.

    `overrides` replace switch points of `SWITCH_POINTS` by name. Every call
    picks its kernel variants (compiled on first use) from `tuning`, which
    tests and benchmarks may replace between calls; an assigned `Tuning` is
    checked against what the workspace was sized for (TcGemm's tables for
    TC_MAX at creation, the Lamport landing rows).
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        cap: int,
        device: torch.device,
        overrides: Mapping[str, int] | None = None,
    ):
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

        self.overrides = dict(overrides or {})
        # Up to LAMPORT_ROWS (at most cap) tokens the flat combine stores the
        # rows into the home ranks' armed landing rows without completion
        # signals.
        tuning = default_tuning(geo.num_ranks, self.overrides, sl.lrows)
        if tuning.tc_max > tc_limit(geo):
            raise ValueError(
                f"qwen4_mega_moe: TC_MAX={tuning.tc_max} is above "
                f"{tc_limit(geo)} tokens per rank, the most TcGemm's tables can "
                f"address ({geo.num_ranks} x that many received rows, 16-bit "
                "list positions)."
            )
        self._tc_tokens = min(self.cap, tuning.tc_max)
        self.tuning = tuning
        self.tc_flags = torch.zeros(TC_FLAG_WORDS, dtype=torch.int32, device=device)
        self.tc_job_flags = torch.zeros(
            job_flag_words(geo, geo.num_ranks * self._tc_tokens, TC_OWN_HINTS[-1]),
            dtype=torch.int32,
            device=device,
        )
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._pusher = DispatchPush(self.cap, geo, _PUSH_CTAS, _STREAM_GROUP)
        # Combine slot of this rank on each home rank: comb[rank][t]; FC2
        # takes one base per possible EP rank.
        self._direct_bases = tuple(
            p + sl.comb + self.rank * self.cap * ROW_BYTES for p in ptrs
        ) + (0,) * (max(EP_SIZES) - geo.num_ranks)
        self._device_index = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        # compiled kernels by constructor arguments, compiled on first use
        # (warmup runs before CUDA-graph capture)
        self._dispatch_fns: dict = {}
        self._combine_fns: dict = {}
        self._tc_fns: dict = {}
        # bound layers by id(weights)
        self._layers: dict[int, _Layer] = {}

    def destroy(self) -> None:
        self.handle = None
        self.buf = None

    @property
    def tuning(self) -> Tuning:
        return self._tuning

    @tuning.setter
    def tuning(self, tuning: Tuning) -> None:
        if min(tuning.tc_max, self.cap) > self._tc_tokens:
            raise ValueError(
                f"qwen4_mega_moe: TcGemm's tables hold {self._tc_tokens} tokens "
                f"per rank (TC_MAX at workspace creation), got tc_max "
                f"{tuning.tc_max}"
            )
        if tuning.lamport_max > self.sl.lrows:
            raise ValueError(
                f"qwen4_mega_moe: the Lamport combine has {self.sl.lrows} landing "
                f"rows per source, got lamport_max {tuning.lamport_max}"
            )
        check_landing_rows(tuning, self.geo.num_ranks)
        self._tuning = tuning
        # hint -> id of its variant set, the sets by id and by value
        self._variant_ids: dict[int, int] = {}
        self._variant_sets: list[Variants] = []
        self._variant_index: dict[Variants, int] = {}
        for layer in getattr(self, "_layers", {}).values():
            layer.plans.clear()

    def _variant_id(self, hint: int) -> int:
        vid = self._variant_ids.get(hint)
        if vid is None:
            v = select_variants(self._tuning, hint)
            vid = self._variant_index.setdefault(v, len(self._variant_sets))
            if vid == len(self._variant_sets):
                self._variant_sets.append(v)
            self._variant_ids[hint] = vid
        return vid

    def variants(self, hint: int) -> Variants:
        """`select_variants` of the workspace's tuning, cached per hint."""
        return self._variant_sets[self._variant_id(hint)]

    def warmup_hints(self) -> list[int]:
        """The first token-count hint of each distinct set of kernel
        variants up to the capacity."""
        first: dict[int, int] = {}
        for hint in range(1, self.cap + 1):
            first.setdefault(self._variant_id(hint), hint)
        return sorted(first.values())

    @property
    def num_layers(self) -> int:
        """Layers bound to the workspace."""
        return len(self._layers)

    def compiled_kernels(self) -> dict[str, frozenset]:
        """Keys of the kernels compiled so far: the workspace's DispatchSort,
        Combine and TcGemm variants and the process's FC1 and FC2 GEMMs."""
        return {
            "DispatchSort": frozenset(self._dispatch_fns),
            "Combine": frozenset(self._combine_fns),
            "TcGemm": frozenset(self._tc_fns),
            "FC1": frozenset(gemm_api._fc1_cache),
            "FC2": frozenset(gemm_api._fc2_cache),
        }

    def bind(self, w: Qwen4MegaMoEWeights) -> None:
        """Register a layer's weights before it runs: builds their TMA
        descriptors for `TcGemm` (a host-to-device copy, which graph capture
        does not allow). The descriptors and the layer's launch plans hold
        the weights' addresses, so their tensors must not be replaced."""
        if id(w) not in self._layers:
            self._layers[id(w)] = _Layer(w, tensor_maps(w.w13, w.w2))

    def _ctas(self, small: bool, few: bool) -> int:
        """CTAs of DispatchSort or Combine: one per SM unless `small`."""
        if not small:
            return self._num_sms
        return self._tuning.few_ctas if few else self._tuning.small_ctas

    def _dispatch_kernel(self, num_ctas: int, **variant):
        key = (num_ctas, *sorted(variant.items()))
        fn = self._dispatch_fns.get(key)
        if fn is None:
            kernel = DispatchSort(self.cap, self.geo, num_ctas, **variant)
            z64, z32 = Int64(0), Int32(0)
            args = (z64, z64, z64, z32, z64, z64, z32, z64)
            fn = self._dispatch_fns[key] = self._compile(kernel, args)
        return fn

    def _combine_kernel(self, num_ctas: int, **variant):
        key = (num_ctas, *sorted(variant.items()))
        fn = self._combine_fns.get(key)
        if fn is None:
            kernel = Combine(self.cap, self.geo, num_ctas, **variant)
            z64, z32 = Int64(0), Int32(0)
            args = (z64, z64, z32, z64, z64, z32, z64)
            fn = self._combine_fns[key] = self._compile(kernel, args)
        return fn

    def _compile(self, kernel, args: tuple):
        """`kernel` compiled for typed example `args` and a stream; the
        result takes plain ints and the stream."""
        return cute.compile(
            kernel,
            *args,
            current_stream(self._device_index),
            options="--enable-tvm-ffi",
        )

    def _fc1_launcher(self, w: Qwen4MegaMoEWeights, v: Variants):
        lws = self.lws.data_ptr()
        wait = (0, 0, 0)
        if v.stream:
            local = self.buf.data_ptr()
            wait = (
                local + self.sl.grp_flag,
                local + self.sl.disp_cnt,
                lws + self.ll.epoch,
            )
        prefetch_tables = None
        prefetch_tiles = 0
        if v.early_trigger:
            prefetch_tiles = _FC1_GUESSED_PREFETCH_TILES
        elif not v.stream:
            prefetch_tables = (lws + self.ll.tables_ready, lws + self.ll.epoch)
            prefetch_tiles = _FC1_PREFETCH_TILES

        return gemm_api.fc1_launcher(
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
            cluster_shape_mn=(2, 1) if v.pair else (1, 1),
            stream_group=_STREAM_GROUP if v.stream else 0,
            stream_sources=self.geo.num_ranks,
            stream_wait=wait,
            pusher=self._pusher if v.stream else None,
            push_args=(self.peers.data_ptr(), self.rank, lws + self.ll.fc1_ctr),
            evict_first_b=v.evict_first,
            prefetch_first_tiles=prefetch_tiles,
            mcast_tiles=2 if v.pair else 0,
            sfa_warp=v.sfa_warp,
            prefetch_tables=prefetch_tables,
        )

    def _fc2_launcher(self, w: Qwen4MegaMoEWeights, v: Variants):
        """FC2's CTAs L2-prefetch the weights of their first tile while FC1
        finishes."""
        return gemm_api.fc2_launcher(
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
            direct_write_home_rank=(
                (self.lws.data_ptr() + self.ll.rlocal, self._direct_bases, self.cap)
                if v.direct
                else None
            ),
            evict_first_b=v.evict_first,
        )

    def _tc_launcher(self, layer: "_Layer", v: Variants):
        """With own tables (`tc_own_hint` > 0) TcGemm builds its tables from
        the received routing; then DispatchSort launches it at its start and
        it waits for the exchange itself (with `lamport_rows`: polls the
        Lamport dispatch's landing rows)."""
        w = layer.weights
        tmap13, tmap2 = layer.tmaps
        addrs = (
            self.buf.data_ptr(),
            self.rank,
            self.lws.data_ptr(),
            tmap13.data_ptr(),
            w.w13_sf.data_ptr(),
            tmap2.data_ptr(),
            w.w2_sf.data_ptr(),
            w.fc1_alpha.data_ptr(),
            w.fc2_alpha.data_ptr(),
            w.a2_gscale.data_ptr(),
            self.acc.data_ptr(),
            self.inter.data_ptr(),
            self.inter_sf.data_ptr(),
            self.tc_job_flags.data_ptr(),
            self.tc_flags.data_ptr(),
        )
        lamport = v.lamport_rows > 0
        key = (v.evict_first, v.tc_own_hint, lamport)
        fn = self._tc_fns.get(key)
        if fn is None:
            k = TcGemm(
                self._num_sms,
                self.cap,
                self.geo,
                self.geo.num_ranks * self._tc_tokens,
                own_hint=min(v.tc_own_hint, self.cap),
                evict_first=v.evict_first,
                lamport=lamport,
            )
            args = tuple(Int32(a) if i == 1 else Int64(a) for i, a in enumerate(addrs))
            fn = self._tc_fns[key] = self._compile(k, args)
        return functools.partial(fn, *addrs)

    def _plan(self, layer: "_Layer", vid: int) -> "_Plan":
        """The launches of one layer's calls with one variant set."""
        v = self._variant_sets[vid]
        t = self._tuning
        w = layer.weights
        dispatch = self._dispatch_kernel(
            self._ctas(v.small_dispatch, v.few_ctas),
            pdl=not v.stream,
            direct_write_home_rank=v.direct,
            stream_group=_STREAM_GROUP if v.stream else 0,
            early_groups=_STREAM_EARLY // _STREAM_GROUP if v.stream else 0,
            early_trigger=v.early_trigger or v.own_tables,
            pair_order=v.pair,
            sort=not v.own_tables,
            lamport_rows=v.lamport_rows,
        )
        combine = self._combine_kernel(
            self._ctas(v.small_combine, v.few_ctas),
            dyn=v.dyn,
            direct_write_home_rank=v.direct,
            chunked=v.chunked,
            num_chunks=t.num_chunks,
            reduce_warps=t.reduce_warps,
            reduce_split=v.reduce_split,
            lamport=v.lamport,
            lamport_rows=v.lamport_rows,
        )
        compute: tuple[gemm_api.Launcher, ...]
        if v.tc:
            compute = (self._tc_launcher(layer, v),)
        else:
            compute = (self._fc1_launcher(w, v), self._fc2_launcher(w, v))
        shared = (self.peers.data_ptr(), self.rank, self.lws.data_ptr())
        plan = _Plan(
            dispatch,
            (w.a1_gscale.data_ptr(), *shared),
            compute,
            combine,
            (self.acc.data_ptr(), *shared),
        )
        layer.plans[vid] = plan
        return plan

    def run(
        self,
        w: Qwen4MegaMoEWeights,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        num_tokens_hint: int | None = None,
    ) -> torch.Tensor:
        """`num_tokens_hint`: the max token count over the EP ranks (it picks
        the kernel variants, which all ranks must agree on)."""
        m = hidden_states.shape[0]
        hint = num_tokens_hint if num_tokens_hint is not None else m
        if not m <= hint <= self.cap:
            raise ValueError(
                f"qwen4_mega_moe: {m} tokens with a hint of {hint}; the hint "
                "must be the largest token count over the EP ranks and at most "
                f"the capacity {self.cap}"
            )
        assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        assert output.is_contiguous()
        topk_weights = topk_weights.float().contiguous()
        hs = hidden_states.contiguous()
        layer = self._layers.get(id(w))
        if layer is None or layer.weights is not w:
            raise RuntimeError("qwen4_mega_moe: bind() a layer's weights first")
        vid = self._variant_id(hint)
        plan = layer.plans.get(vid) or self._plan(layer, vid)
        stream = current_stream(self._device_index)
        plan.dispatch(
            hs.data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            m,
            *plan.dispatch_args,
            stream,
        )
        self._compute(plan, stream)
        self._combine_into(plan, output, topk_ids, m, stream)
        return output

    def _compute(self, plan: "_Plan", stream: cuda.CUstream) -> None:
        for launch in plan.compute:
            launch(stream)

    def _combine_into(
        self,
        plan: "_Plan",
        output: torch.Tensor,
        topk_ids: torch.Tensor,
        m: int,
        stream: cuda.CUstream,
    ) -> None:
        plan.combine(
            output.data_ptr(), topk_ids.data_ptr(), m, *plan.combine_args, stream
        )


_WORKSPACES: dict[tuple[str, int], Qwen4MegaMoEWorkspace] = {}


def get_workspace(
    group: dist.ProcessGroup,
    cap: int,
    device: torch.device,
    overrides: Mapping[str, int] | None = None,
) -> Qwen4MegaMoEWorkspace:
    """The EP group's shared workspace for at least `cap` tokens per rank.

    A workspace that no layer is bound to yet is replaced when it is too
    small (keeping its overrides) or when `overrides` differ from its own;
    tests and benchmarks create it with their overrides before the layers ask
    for it. Bound layers keep their workspace, so then this raises instead.
    """
    key = (str(group.group_name), device.index or 0)
    ws = _WORKSPACES.get(key)
    if ws is not None and overrides is None:
        overrides = ws.overrides
    overrides = dict(overrides or {})
    if ws is not None and (ws.cap < cap or ws.overrides != overrides):
        if ws.num_layers:
            raise RuntimeError(
                f"qwen4_mega_moe: {ws.num_layers} layers are bound to the EP "
                f"group's workspace (capacity {ws.cap}, overrides "
                f"{ws.overrides}); it cannot be replaced for capacity {cap}, "
                f"overrides {overrides}"
            )
        ws.destroy()
        ws = None
    if ws is None:
        ws = Qwen4MegaMoEWorkspace(group, cap, device, overrides)
        _WORKSPACES[key] = ws
    return ws
