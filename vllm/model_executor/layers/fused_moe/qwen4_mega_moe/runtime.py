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


# Best FlashInfer cute_dsl tactics on the EP4 expert-rank workload
# (upper bound on tokens per rank -> tactic).
GEMM_TACTICS: tuple[tuple[int, GemmTactic], ...] = (
    (256, GemmTactic(128, 1, 128, 2)),
    (1152, GemmTactic(128, 1, 256, 2, 2)),
    (1 << 30, GemmTactic(256, 1, 256, 2, 2)),
)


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
        self.tile_order = i32[ll.tile_order // 4 : ll.tile_order // 4 + ll.max_tiles]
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
        self.small_dispatch_tokens = int(os.environ.get("Q4MOE_SMALL_DISPATCH", "704"))
        self.small_combine_tokens = int(os.environ.get("Q4MOE_SMALL_COMBINE", "256"))
        self.tiny_sort_tokens = int(os.environ.get("Q4MOE_TINY_SORT", "64"))
        small_ctas = int(os.environ.get("Q4MOE_SMALL_CTAS", "48"))
        self.dyn = os.environ.get("Q4MOE_DYN", "1") == "1"
        # Above the small-dispatch range, rows with a single local expert go
        # from the FC2 epilogue straight to the home rank (skip acc + push).
        self.direct = os.environ.get("Q4MOE_DIRECT", "1") == "1"
        # From this many tokens, the combine reduces token chunks while later
        # chunks are still being pushed.
        self.chunked = os.environ.get("Q4MOE_CHUNKED", "1") == "1"
        self.chunked_min_tokens = int(os.environ.get("Q4MOE_CHUNKED_MIN", "3328"))
        self.num_chunks = int(os.environ.get("Q4MOE_NCH", "8"))
        self.red_warps = int(os.environ.get("Q4MOE_RED_WARPS", "3"))
        self.red_unit = int(os.environ.get("Q4MOE_RED_UNIT", "2"))
        # From this many tokens, FC2 walks its tiles in row blocks (see
        # DispatchSort.order_blocks) so acc rows stay in L2.
        self.order_min_tokens = int(os.environ.get("Q4MOE_ORDER_MIN", "12288"))
        # From this many tokens, DispatchSort only exchanges routing and sorts;
        # DispatchPush sends the token rows on push_ctas SMs beside FC1, whose
        # tiles wait for their expert group (stream_group local experts).
        self.stream_min_tokens = int(os.environ.get("Q4MOE_STREAM_MIN", "12288"))
        self.stream_group = int(os.environ.get("Q4MOE_STREAM_GROUP", "4"))
        self.push_ctas = int(os.environ.get("Q4MOE_PUSH_CTAS", "16"))
        # Local experts whose rows DispatchSort still sends itself.
        self.stream_early = int(os.environ.get("Q4MOE_STREAM_EARLY", "24"))
        self.push_warps = int(os.environ.get("Q4MOE_PUSH_WARPS", "16"))
        self.push_ring = int(os.environ.get("Q4MOE_PUSH_RING", "2"))
        self._num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._side = torch.cuda.Stream(device=device)
        self._ev_disp = torch.cuda.Event()
        self._ev_push = torch.cuda.Event()
        self._push_fns: dict = {}
        ptrs = [int(p) for p in self.handle.buffer_ptrs]
        # Combine slot of this rank on each home rank: comb[rank][t].
        self._direct_bases = tuple(
            p + sl.comb + self.rank * self.cap * ROW_BYTES for p in ptrs
        )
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
            self.small_dispatch_tokens,
            self.small_dispatch_tokens + 1,
            self.chunked_min_tokens,
            self.order_min_tokens,
            self.stream_min_tokens,
            14336,
            16384,
        }
        return sorted({min(b, self.cap) for b in bounds})

    def order_blocks(self, hint: int) -> int:
        if hint < self.order_min_tokens:
            return 0
        return 2 if hint < 14336 else (3 if hint < 16384 else 4)

    def _kernels(
        self,
        mode_d: int,
        small_c: bool,
        direct: bool,
        chunked: bool,
        order: int = 0,
        stream_group: int = 0,
    ):
        """mode_d: 0 = 148 CTAs, 1 = 16 CTAs, 2 = 16 CTAs with a 1-CTA sort."""
        import cutlass.cute as cute

        from .comm import Combine, DispatchPush, DispatchSort

        z64, z32 = self._I64(0), self._I32(0)
        early = self.stream_early // stream_group if stream_group else 0
        kd = (mode_d, self.dyn, direct, order, stream_group, early)
        if kd not in self._dispatch_fns:
            d = DispatchSort(
                self.cap,
                self._small_ctas if mode_d else self._big_ctas[0],
                trace=self._trace,
                pdl=mode_d > 0,
                single_sort=mode_d == 2,
                dyn=self.dyn and mode_d == 0,
                direct=direct,
                order_blocks=order,
                stream_group=stream_group,
                early_groups=early,
            )
            self._dispatch_fns[kd] = cute.compile(
                d, z64, z64, z64, z32, z64, z64, z32, z64, _stream()
            )
        chunked = chunked and self.dyn and not small_c
        kc = (
            small_c,
            self.dyn,
            direct,
            chunked,
            self.num_chunks,
            self.red_warps,
            self.red_unit,
        )
        if kc not in self._combine_fns:
            c = Combine(
                self.cap,
                self._small_ctas if small_c else self._big_ctas[1],
                trace=self._trace,
                pdl=small_c,
                dyn=self.dyn and not small_c,
                direct=direct,
                chunked=chunked,
                num_chunks=self.num_chunks,
                red_warps=self.red_warps,
                red_unit=self.red_unit,
            )
            self._combine_fns[kc] = cute.compile(
                c, z64, z64, z32, z64, z64, z32, z64, _stream()
            )
        push = None
        if stream_group:
            kp = (self.push_ctas, stream_group, self.push_warps, self.push_ring)
            if kp not in self._push_fns:
                self._push_fns[kp] = cute.compile(
                    DispatchPush(
                        self.cap,
                        self.push_ctas,
                        stream_group,
                        self.push_warps,
                        self.push_ring,
                    ),
                    z64,
                    z32,
                    z64,
                    _stream(),
                )
            push = self._push_fns[kp]
        return self._dispatch_fns[kd], self._combine_fns[kc], push

    def _fc1(
        self, w: Qwen4MegaMoEWeights, tac: GemmTactic, stream_group: int = 0
    ) -> None:
        from .gemm import api as gemm_api

        wait = (0, 0, 0)
        if stream_group:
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
            cluster_shape_mn=(1, tac.fc1_cluster_n),
            sm_count=self._num_sms - self.push_ctas if stream_group else None,
            stream_group=stream_group,
            stream_wait=wait,
        )

    def _fc2(
        self,
        w: Qwen4MegaMoEWeights,
        tac: GemmTactic,
        direct: bool,
        order: int = 0,
        pdl: bool = True,
    ) -> None:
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
            mma_tiler_mn=(TILE_M, tac.fc2_tile_n),
            cluster_shape_mn=(1, tac.fc2_cluster_n),
            k_blocks=tac.fc2_k_blocks,
            enable_pdl=pdl,
            tile_order=self.tile_order if order else None,
            direct=(
                (self.lws.data_ptr() + self.ll.rlocal, self._direct_bases, self.cap)
                if direct
                else None
            ),
        )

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
        direct = self.direct and mode_d == 0
        chunked = self.chunked and hint >= self.chunked_min_tokens
        order = self.order_blocks(hint) if mode_d == 0 else 0
        sg = self.stream_group if mode_d == 0 and hint >= self.stream_min_tokens else 0
        disp, comb, push = self._kernels(
            mode_d, hint <= self.small_combine_tokens, direct, chunked, order, sg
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
        if sg:
            main = torch.cuda.current_stream()
            self._ev_disp.record(main)
            self._side.wait_event(self._ev_disp)
            with torch.cuda.stream(self._side):
                push(
                    I64(self.peers.data_ptr()),
                    I32(self.rank),
                    I64(self.lws.data_ptr()),
                    _stream(),
                )
                self._ev_push.record(self._side)
        self._fc1(w, tac, sg)
        # Streaming: FC2's persistent CTAs must not take DispatchPush's SMs
        # while waiting for FC1 (FC1 waits for the push), so no early launch.
        self._fc2(w, tac, direct, order, pdl=not sg)
        if sg:
            torch.cuda.current_stream().wait_event(self._ev_push)
        comb(
            I64(output.data_ptr()),
            I64(topk_ids.data_ptr()),
            I32(m),
            I64(self.acc.data_ptr()),
            I64(self.peers.data_ptr()),
            I32(self.rank),
            I64(self.lws.data_ptr()),
            s,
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
