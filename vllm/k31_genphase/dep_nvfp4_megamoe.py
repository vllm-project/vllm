# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 NVFP4 A4W4 MegaMoE CuteDSL kernel runner and symmetric workspace for Kimi K3.1 DEP.

Runs native NVFP4 (E2M1 x E4M3FN group-16) routed MoE weights and activations with BF16 combine,
one-round NVLink push dispatch for small decode buckets (<=160 tokens/rank, EP >= 16), FC1
weight L2 prefetch during dispatch for decode buckets up to 512 tokens/rank, and epilogue-push
combine without evict-first weight hints for prefill buckets (>512 tokens/rank).

Paired, exponent-only E4M3 weight scales use one byte per 64 K elements. Set
``TRTLLM_K31_NV_WSF_E4=0`` at load to keep the full E4M3 planes.

Decode-tactic environment knobs (buckets <= 512 tokens/rank):
* ``TRTLLM_K31_NV_ONE_ROUND_MAX_TOKENS`` (default 160, range [0, 256], 0 disables): largest decode
  bucket that runs one-round push dispatch at EP >= 16.
* ``TRTLLM_K31_NV_TOKEN_IN_FLAG_BATCH`` (``N`` or ``B:N[,B:N...]``, 1 <= N <= 32): overrides
  ``token_in_flag_batch`` for decode buckets.

Prefill environment knobs (buckets > 512 tokens/rank):
* ``TRTLLM_K31_NV_CTX_MOE_TACTIC`` (default ``1``: ``token_back=epi_warps,evict=0``; ``0`` selects
  ``token_back=reuse_dispatch_warps,evict=1``; or ``key=value[,key=value...]`` with keys
  ``token_back`` in ``epi_warps|reuse_dispatch_warps|standalone_warps``, ``evict`` in ``0|1``,
  ``tif`` in ``1..32``, ``fc2s`` in ``1..3``, ``mma_n`` in ``128|256``): overrides prefill tactic
  fields. ``epi_warps`` pushes BF16 FC2 rows directly from the epilogue warps and omits the local
  FC2 output scratch region from the per-launch tmp buffer (~4.2 GiB total workspace at EP32 and
  chunk 2048 vs ~11.2 GiB with ``reuse_dispatch_warps``).
* ``TRTLLM_K31_NV_CTX_MOE_CHUNK`` (multiple of 256 in [1024, 65536]): overrides the prefill chunk
  size. The regular cap is 2048 at EP >= 32 and 4096 otherwise. Under the default context tactic,
  the 28-expert DEP32 layout uses three 4096-row chunks for a 12,288-row step. Its 2048- and
  4096-row buckets share scratch and recycle the activation pools in a 32-block ring.
* ``TRTLLM_K31_NV_CTX_MOE_RING`` (``1`` or ``ROWS:BLOCKS``; default unset/``0`` = the above): on a
  context server with ``max_num_tokens >= 12288``, the ring for every EP layout of the K3.1 routed
  shape (DEP16/24/32, with or without online EPLB) on every bucket of 1024 rows or more, its widest
  bucket ``ROWS`` rows (a multiple of 256 in [4096, max_num_tokens]; ``1`` = 4096) with ``BLOCKS``
  ring blocks (``1`` = 32), and every
  step of more than ``chunk_tokens`` rows runs in chunks of that bucket. Chunking and ring size
  change no arithmetic: the outputs are bit-identical. (A one-chunk ``12288:N`` bucket was slower
  than 4096 x 32 under skewed routing on GB300; ``1`` is the measured setting.)
"""

from __future__ import annotations

import dataclasses
import inspect
import os
from vllm.k31_genphase import _environment
import weakref
from typing import Any, NamedTuple, Optional, Sequence

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from vllm.k31_genphase.support import IS_CUTLASS_DSL_AVAILABLE
from vllm.k31_genphase.support import (
    _SF_PADDING_BLOCK,
    _launch_cluster_configuration,
    _megamoe_barrier_reset_slices,
)
from vllm.k31_genphase.support import logger
from vllm.k31_genphase.support import ceil_div

if IS_CUTLASS_DSL_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm, nvvm
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync
    from cutlass.cutlass_dsl import Boolean, Int32, dsl_user_op, extract_mlir_attributes

    from vllm.k31_genphase.cutedsl_megamoe.api import ImplDesc, ProblemDesc
    from vllm.k31_genphase.cutedsl_megamoe.helpers.dsl_helpers import (
        tma_multicast_mask,
    )
    from vllm.k31_genphase.cutedsl_megamoe.helpers.ptx_helpers import (
        TmaCacheHintEvictFirst,
    )
    from vllm.k31_genphase.cutedsl_megamoe.helpers.utils import round_up
    from vllm.k31_genphase.cutedsl_megamoe.kernel_src.schedulers.fc12_mapping import (
        BlockPhase,
    )
    from vllm.k31_genphase.cutedsl_megamoe.quant_def import CombineFormat, QuantKind
    from vllm.k31_genphase.cutedsl_megamoe import BlackwellInferenceMegaMoE

_DECODE_RUNGS = (16, 40, 56, 80, 108, 120, 138, 160, 192, 256, 384, 512)
_PREFILL_RUNGS = (256, 384, 512, 1024, 2048, 4096)
# (EP, local experts, hidden, intermediate, top-k) -> (full step, first ring bucket, wide bucket).
_CTX_RING_PLANS = {
    (32, 28, 3584, 3072, 16): (12_288, 2048, 4096),
    (9, 100, 3584, 3072, 16): (8192, 8192, 8192),
}
# EP layouts whose shared dispatch/barrier addresses need the larger register budget at O2.
_EPLB_O2_LAYOUTS = {(9, 100), (24, 38)}
_SF_VEC_SIZE = 16
_REGION_ALIGN = 128

# One-round push dispatch: default largest decode bucket and K31Nvfp4MegaMoEKernel bound.
_ONE_ROUND_MAX_TOKENS_DEFAULT = 160
_ONE_ROUND_KERNEL_MAX_TOKENS = 256
_ONE_ROUND_MAX_TOKENS_ENV = "TRTLLM_K31_NV_ONE_ROUND_MAX_TOKENS"
_TOKEN_IN_FLAG_BATCH_ENV = "TRTLLM_K31_NV_TOKEN_IN_FLAG_BATCH"

# Prefill (> 512 tokens/rank) tactic and chunk knobs.
_CTX_MOE_TACTIC_ENV = "TRTLLM_K31_NV_CTX_MOE_TACTIC"
_CTX_MOE_CHUNK_ENV = "TRTLLM_K31_NV_CTX_MOE_CHUNK"
_CTX_MOE_RING_ENV = "TRTLLM_K31_NV_CTX_MOE_RING"
_GENPHASE_ENV = "TLLM_K31_MEGAMOE_GENPHASE"
_FUSED_RMSNORM_ENV = "TLLM_K31_MEGAMOE_FUSED_RMSNORM"
_M1_OPT_ENV = "TLLM_K31_MEGAMOE_M1_OPT"
_WEIGHT_2D_KW_ENV = "TLLM_K31_MEGAMOE_2D_WEIGHT_KW"
_GENPHASE_MAX_TOKENS = int(_environment.get("TLLM_K31_MEGAMOE_GENPHASE_MAX_TOKENS", "256"))
_GENPHASE_DECODE_RUNGS = (8, 16, 32, 40, 56, 80, 108, 120, 138, 160, 192, 256, 384, 512)


def weight_2d_kw(hidden: int, intermediate: int, *, wsf_e4: bool = True) -> int:
    raw = _environment.get(_WEIGHT_2D_KW_ENV, "0").strip()
    if raw in ("", "0"):
        return 0
    kw = int(raw)
    if kw not in (256, 512):
        raise ValueError(f"{_WEIGHT_2D_KW_ENV} must be 0, 256, or 512, got {raw!r}")
    if (
        not wsf_e4
        or hidden % kw != 0
        or intermediate % kw != 0
        or (2 * intermediate) % 256 != 0
        or hidden % 256 != 0
    ):
        return 0
    return kw


def repack_weight_2d_tile(weight: torch.Tensor, kw: int, m_tile: int = 256) -> torch.Tensor:
    if kw == 0:
        return weight
    e, m, k_bytes = weight.shape
    kb = kw // 2
    if m % m_tile != 0 or k_bytes % kb != 0:
        raise ValueError(f"2D weight tile ({m_tile}, {kw}) does not divide ({m}, {k_bytes * 2})")
    return (
        weight.reshape(e, m // m_tile, m_tile, k_bytes // kb, kb)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .reshape(e, m, k_bytes)
    )


def repack_weight_2d_tile_(weight: torch.Tensor, kw: int, m_tile: int = 256) -> torch.Tensor:
    if kw == 0:
        return weight
    e, m, k_bytes = weight.shape
    kb = kw // 2
    if m % m_tile != 0 or k_bytes % kb != 0:
        raise ValueError(f"2D weight tile ({m_tile}, {kw}) does not divide ({m}, {k_bytes * 2})")
    for i in range(e):
        slot = weight[i]
        packed = (
            slot.reshape(m // m_tile, m_tile, k_bytes // kb, kb)
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(m, k_bytes)
        )
        slot.copy_(packed)
    return weight


def weight_2d_view(weight: torch.Tensor, kw: int) -> torch.Tensor:
    if kw == 0:
        return weight
    e, m, k_bytes = weight.shape
    kb = kw // 2
    if k_bytes % kb != 0:
        raise ValueError(f"2D weight tile kw={kw} does not divide k={k_bytes * 2}")
    return weight.view(e, m * (k_bytes // kb), kb)


def genphase_enabled() -> bool:
    return _environment.get(_GENPHASE_ENV, "0").strip() == "1"


def fused_rmsnorm_enabled() -> bool:
    return _environment.get(_FUSED_RMSNORM_ENV, "0").strip() == "1"


def m1_opt_enabled() -> bool:
    return _environment.get(_M1_OPT_ENV, "0").strip() == "1"


def _use_genphase_for(max_tokens: int, ep_size: int) -> bool:
    if not genphase_enabled():
        return False
    if ep_size < 16 or max_tokens > _GENPHASE_MAX_TOKENS or max_tokens < 2:
        return False
    from vllm.k31_genphase.support import disagg_role

    return disagg_role() == "generation"


def _is_genphase_kernel(kernel: Any) -> bool:
    return type(kernel).__name__ == "K31GenphaseMegaMoEKernel"
_CTX_RING_CHUNK = 4096
_CTX_RING_BLOCKS = 32
_CTX_MOE_LEGACY_OVERRIDES = {
    "token_back_mode": "reuse_dispatch_warps",
    "weight_evict_first": True,
}
_CTX_MOE_TOKEN_BACK_MODES = ("epi_warps", "reuse_dispatch_warps", "standalone_warps")

_COMPILED_KERNELS: dict = {}
_DEFERRED_TR_FNS: dict = {}
_FENCED_KEYS: set = set()
_FENCED_REFS: dict = {}
_CAPTURED_SHARED: set = set()


def _pad_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _current_cu_stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


if IS_CUTLASS_DSL_AVAILABLE:

    @dsl_user_op
    def _store_e4_scales(dst, packed, *, loc=None, ip=None):
        """Expand four bytes to four E4M3 words in the blocked SFA stage."""
        llvm.inline_asm(
            None,
            [dst.toint().ir_value(loc=loc, ip=ip), packed.ir_value(loc=loc, ip=ip)],
            """{
            .reg .b32 lo, hi, s<4>;
            shl.b32 lo, $1, 3;
            shr.u32 hi, $1, 1;
            and.b32 lo, lo, 0x78787878;
            and.b32 hi, hi, 0x78787878;
            prmt.b32 s0, lo, hi, 0x4400;
            prmt.b32 s1, lo, hi, 0x5511;
            prmt.b32 s2, lo, hi, 0x6622;
            prmt.b32 s3, lo, hi, 0x7733;
            st.shared.v4.b32 [$0], {s0, s1, s2, s3};
            }""",
            "r,r",
            has_side_effects=True,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    class _E4Mainloop:
        """The weight producer expands SFA in its regular pipeline stage before publishing it."""

        def __init__(self, mainloop, scale_window: int, w2d_kw: int = 0) -> None:
            self.mainloop = mainloop
            self.scale_window = scale_window
            self.w2d_kw = int(w2d_kw)
            if self.w2d_kw > 0 and mainloop.mma_cta_count != 2:
                raise ValueError(
                    f"2D weight tiling requires 2-CTA MMA, got mma_cta_count={mainloop.mma_cta_count}"
                )

        def __getattr__(self, name: str):
            return getattr(self.mainloop, name)

        @cute.jit
        def prepare_tma_load_params(self, *, fc1_sfa, fc2_sfa, **operands):
            params = self.mainloop.prepare_tma_load_params(
                fc1_sfa=fc1_sfa, fc2_sfa=fc2_sfa, **operands
            )

            # The scale producer addresses these planes directly in packed 32-bit words.
            def words(sf):
                return cute.make_tensor(
                    cute.recast_ptr(sf.iterator, dtype=cutlass.Uint32), cute.make_layout(1)
                )

            return (
                *params[:2],
                words(fc1_sfa),
                None,
                *params[4:6],
                words(fc2_sfa),
                None,
                *params[8:],
            )

        @cute.jit
        def run_tma_a(
            self,
            *,
            fc1_tma_a_tensor,
            fc1_tma_a_atom,
            fc1_tma_sfa_tensor,
            fc2_tma_a_tensor,
            fc2_tma_a_atom,
            fc2_tma_sfa_tensor,
            ab_pipeline,
            ab_pipeline_state,
            sched_consumer,
            kernel_extension,
            **unused,
        ):
            mask = tma_multicast_mask(
                self.cluster_shape_mn,
                None,
                self.cta_coord_in_cluster,
                None,
                self.use_2cta_instrs,
                "a",
            )
            tile = sched_consumer.consume_work()
            while tile.is_valid_tile:
                if tile.phase == Int32(BlockPhase.Linear1):
                    ab_pipeline_state = self._load_tile(
                        tile,
                        fc1_tma_a_tensor,
                        fc1_tma_a_atom,
                        fc1_tma_sfa_tensor,
                        mask,
                        self.intermediate_gateup_size,
                        self.hidden_size,
                        ab_pipeline,
                        ab_pipeline_state,
                        kernel_extension,
                    )
                else:
                    ab_pipeline_state = self._load_tile(
                        tile,
                        fc2_tma_a_tensor,
                        fc2_tma_a_atom,
                        fc2_tma_sfa_tensor,
                        mask,
                        self.hidden_size,
                        self.intermediate_gateup_size // 2,
                        ab_pipeline,
                        ab_pipeline_state,
                        kernel_extension,
                    )
                tile = sched_consumer.consume_work()
            ab_pipeline.producer_tail(ab_pipeline_state)

        @cute.jit
        def _load_tile(
            self,
            tile,
            a_tensor,
            a_atom,
            scales,
            mask,
            rows: cutlass.Constexpr,
            k: cutlass.Constexpr,
            pipe,
            state,
            extension,
        ):
            weight, _ = extension.get_gmem_tensor("a", a_tensor, tile)
            tile_a = cute.local_tile(
                weight, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
            )
            global_a = self.tiled_mma.get_slice(self.mma_cta_index).partition_A(tile_a)
            smem_a, global_a = cpasync.tma_partition(
                a_atom,
                self.main_vmnk_coord[2],
                cute.make_layout(cute.slice_(self.cluster_layout_vmnk, (0, 0, None, 0)).shape),
                cute.group_modes(self.a_smem_tensor, 0, 3),
                cute.group_modes(global_a, 0, 3),
            )
            if cutlass.const_expr(self.w2d_kw > 0):
                k_sub = self.w2d_kw // self.mma_tile_k
                m_super_per_pair = ceil_div(k, self.mma_tile_k) // k_sub
                base_m_super = (tile.tile_m_idx // Int32(self.mma_cta_count)) * Int32(
                    m_super_per_pair
                )
            else:
                weight_slice = global_a[(None, tile.tile_m_idx // self.mma_cta_count, None, 0)]
            cache_kw = (
                {"cache_policy": cutlass.Int64(TmaCacheHintEvictFirst)}
                if cutlass.const_expr(self.weight_evict_first)
                else {}
            )
            # Each physical (128 rows, 64 K) block holds 32 packed words. One lane writes
            # four consecutive scale words in exactly the order consumed by tcgen05.cp.
            row_blocks, k_blocks = ceil_div(rows, 128), ceil_div(k, 64)
            groups = self.mma_tile_k // 64
            lane = cute.arch.lane_idx()
            src = cute.make_tensor(
                scales.iterator
                + ((tile.expert_idx * row_blocks + tile.tile_m_idx) * k_blocks * 32 + lane),
                cute.make_layout(k_blocks, stride=32),
            )
            stage_words = groups * 128
            dst = cute.recast_ptr(self.sfa_smem_tensor.iterator, dtype=cutlass.Uint32) + lane * 4
            expected = Int32(self.num_tma_load_bytes // 2 - stage_words * 4 * self.mma_cta_count)
            tiles = ceil_div(k, self.mma_tile_k)
            # Fetch independent scales ahead of the corresponding weight TMA stages. The
            # compact words stay in registers while the MMA frees each stage for reuse.
            for batch in cutlass.range_constexpr(ceil_div(tiles, self.scale_window)):
                first = batch * self.scale_window
                count = min(self.scale_window, tiles - first)
                packed = cute.make_rmem_tensor((groups, count), cutlass.Uint32)
                for j in cutlass.range_constexpr(count):
                    for g in cutlass.range_constexpr(groups):
                        index = (first + j) * groups + g
                        word = cutlass.Uint32(0)
                        if cutlass.const_expr(index < k_blocks):
                            if cutlass.const_expr(rows % self.mma_tiler_mnk[0]):
                                if tile.tile_m_idx < row_blocks:
                                    word = src[index]
                            else:
                                word = src[index]
                        packed[g, j] = word
                for j in cutlass.range_constexpr(count):
                    pipe.producer_acquire(state, expected_tx=expected)
                    barrier = pipe.producer_get_barrier(state)
                    stage = state.index
                    state.advance()
                    for g in cutlass.range_constexpr(groups):
                        _store_e4_scales(dst + stage * stage_words + g * 128, packed[g, j])
                    # Each CTA publishes its own SFA stores before its weight TMA credits
                    # arrive at the two-CTA MMA barrier.
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.w2d_kw > 0):
                        t_idx = first + j
                        src_tile = global_a[
                            (None, base_m_super + Int32(t_idx // k_sub), t_idx % k_sub, 0)
                        ]
                    else:
                        src_tile = weight_slice[(None, first + j)]
                    cute.copy(
                        a_atom,
                        src_tile,
                        smem_a[(None, stage)],
                        tma_bar_ptr=barrier,
                        mcast_mask=mask,
                        **cache_kw,
                    )
            return state

    class _WeightCopyWithPrefetch(cute.CopyAtom):
        """Wrap the FC1 weight TMA copy atom with raw GMEM pointers for dispatch-time L2 prefetch."""

        def __init__(self, copy, weights, scales, packed):
            super().__init__(copy.op, copy._trait)
            self.fields = (copy, weights, scales, packed)

        def __extract_mlir_values__(self):
            return cutlass.extract_mlir_values(self.fields)

        def __extract_mlir_attributes__(self):
            return extract_mlir_attributes(self.fields)

        def __new_from_mlir_values__(self, values):
            return type(self)(*cutlass.new_from_mlir_values(self.fields, values))

    class _PrefetchingMainloop:
        """Issue TMA bulk prefetch for the first ``pf_experts`` local experts before FC1 waits on dispatch."""

        def __init__(
            self,
            mainloop,
            gate_up: int,
            hidden: int,
            sf_vec_size: int,
            cluster_width: int,
            cta_count: int,
            pf_experts: int,
            wsf_e4: bool,
        ) -> None:
            self.mainloop = mainloop
            self.gate_up = gate_up
            self.hidden = hidden
            self.weight_bytes = gate_up * hidden // 2
            self.scale_bytes = round_up(gate_up, 128) * round_up(hidden // sf_vec_size, 4)
            if wsf_e4:
                self.scale_bytes //= 4
            self.cluster_width = cluster_width
            self.cta_count = cta_count
            self.pf_experts = pf_experts
            self.packed_scales = None

        def __getattr__(self, name: str):
            return getattr(self.mainloop, name)

        @cute.jit
        def prepare_tma_load_params(self, *, fc1_a, fc1_sfa, **operands):
            params = self.mainloop.prepare_tma_load_params(fc1_a=fc1_a, fc1_sfa=fc1_sfa, **operands)
            w2d_kw = getattr(self.mainloop, "w2d_kw", 0)
            row_stride = w2d_kw if w2d_kw > 0 else self.hidden
            packed = self.packed_scales & (
                (fc1_a.stride[0] == row_stride)
                & (fc1_a.stride[1] == 1)
                & (fc1_a.stride[2] == self.hidden * self.gate_up)
            )
            fc1_copy = _WeightCopyWithPrefetch(
                params[1], fc1_a.iterator, fc1_sfa.iterator, Boolean(packed)
            )
            return (params[0], fc1_copy, *params[2:])

        @cute.jit
        def run_tma_a(self, *, fc1_tma_a_atom, **operands):
            copy, weights, scales, packed = fc1_tma_a_atom.fields
            if packed:
                block = cute.arch.block_idx()
                cta = block[0] + block[2] * Int32(self.cluster_width)
                if cute.arch.lane_idx() == 0:
                    for pointer, expert_bytes in (
                        (weights, self.weight_bytes),
                        (scales, self.scale_bytes),
                    ):
                        total = self.pf_experts * expert_bytes
                        bytes_per_cta = round_up(ceil_div(total, self.cta_count), 256)
                        base = cute.recast_ptr(pointer, dtype=cutlass.Uint8)
                        for chunk in cutlass.range_constexpr(ceil_div(bytes_per_cta, 32768)):
                            offset = cta * bytes_per_cta + chunk * 32768
                            if offset < total:
                                length = min(32768, bytes_per_cta - chunk * 32768)
                                size = cutlass.min(Int32(length), total - offset)
                                nvvm.cp_async_bulk_prefetch(
                                    (base + offset).llvm_ptr, size.ir_value()
                                )
            self.mainloop.run_tma_a(fc1_tma_a_atom=copy, **operands)

    class K31Nvfp4MegaMoEKernel(BlackwellInferenceMegaMoE):
        """Blackwell MegaMoE specialized for Kimi K3.1 NVFP4 with one-round push dispatch."""

        def __init__(
            self,
            problem,
            impl,
            *,
            enable_one_round: bool = False,
            pf_experts: int = 0,
            wsf_e4: bool = False,
            rms_norm: bool = False,
            w2d_kw: int = 0,
        ) -> None:
            self._enable_one_round = enable_one_round
            self._pf_experts = pf_experts
            self._wsf_e4 = wsf_e4
            self._w2d_kw = int(w2d_kw)
            self._rms_norm = bool(rms_norm)
            super().__init__(problem, impl)
            if self._rms_norm and self._topk_reduce is not None:
                from vllm.k31_genphase.cutedsl_megamoe.helpers.topk_reduce import TopkReduce

                routed_ids = self.adaptive_route_experts or self.expert_count
                self._topk_reduce = TopkReduce(
                    self.hidden_size,
                    self.topk,
                    self.combine_format,
                    num_experts=routed_ids,
                    rms_norm=True,
                )

        def _validate_ring_workspace(self) -> None:
            if self.requested_ring_token_blocks:
                # The ring retires token blocks and resets shared counters after the peer drain.
                self.tail_parity = False
            super()._validate_ring_workspace()

        def _resolve_schedule_hint(self) -> None:
            super()._resolve_schedule_hint()
            if (
                self._enable_one_round
                and self.world_size >= 16
                and self.max_tokens_per_rank <= 256
                and not self.internode
                and not self.fc1_activation_per_token_scale
            ):
                self.one_round_dispatch = True
            else:
                self.one_round_dispatch = False

        def _build_mainloop_and_smem(self, problem_desc, resolved_impl_desc):
            mainloop, smem = super()._build_mainloop_and_smem(problem_desc, resolved_impl_desc)
            if self._wsf_e4:
                mainloop = _E4Mainloop(
                    mainloop,
                    8 if self.max_tokens_per_rank <= 512 else 4,
                    w2d_kw=self._w2d_kw,
                )
            if self._pf_experts > 0:
                mainloop = _PrefetchingMainloop(
                    mainloop,
                    self.intermediate_gateup_size,
                    self.hidden_size,
                    self.sf_vec_size,
                    self.cluster_shape_mn[0],
                    self.mixed_cga_config.total_cta_cnt,
                    self._pf_experts,
                    self._wsf_e4,
                )
            return mainloop, smem

        def name(self) -> str:
            n = super().name()
            if self._wsf_e4:
                n += "_wsfe4"
            if self._rms_norm:
                n += "_rmsnorm"
            if self._w2d_kw > 0:
                n += f"_w2dk{self._w2d_kw}"
            return f"{n}_k31pf{self._pf_experts}" if self._pf_experts > 0 else n

    _HAS_TMP_BUFFER = (
        "tmp_buffer" in inspect.signature(BlackwellInferenceMegaMoE.__call__).parameters
    )

    if _HAS_TMP_BUFFER:

        class K31Nvfp4PrefetchMegaMoEKernel(K31Nvfp4MegaMoEKernel):
            """Capture FC1 scale strides before the engine remaps them so prefetch runs only on packed weights."""

            @cute.jit
            def __call__(
                self,
                activation: cute.Tensor,
                activation_sf: cute.Tensor,
                topk_indices: cute.Tensor,
                topk_scores: cute.Tensor,
                fc1_weight: cute.Tensor,
                fc1_weight_sf: cute.Tensor,
                fc2_weight: cute.Tensor,
                fc2_weight_sf: cute.Tensor,
                output_activation: cute.Tensor,
                local_workspace: cute.Pointer,
                shared_workspace: cute.Pointer,
                tmp_buffer: Optional[cute.Pointer],
                peer_rank_ptr_mapper_host,
                stream: cuda.CUstream,
                fc1_alpha: Optional[cute.Tensor] = None,
                fc2_alpha: Optional[cute.Tensor] = None,
                fc1_norm_const: Optional[cute.Tensor] = None,
                rms_weight: Optional[cute.Tensor] = None,
                rms_eps: Optional[cutlass.Float32] = None,
            ) -> None:
                self._mainloop.packed_scales = (
                    fc1_weight_sf.stride[0] == self._mainloop.scale_bytes
                ) & (fc1_weight_sf.stride[1] == 1)
                orig_tr = self._topk_reduce
                if cutlass.const_expr(self._rms_norm and orig_tr is not None):
                    class _BoundTopkReduceRms:
                        def __call__(self_tr, pre_act, pre_sf, out_act, scores, st, **kw):
                            orig_tr(
                                pre_act,
                                pre_sf,
                                out_act,
                                scores,
                                st,
                                rms_weight=rms_weight,
                                rms_eps=rms_eps,
                                **kw,
                            )
                    self._topk_reduce = _BoundTopkReduceRms()
                super().__call__(
                    activation,
                    activation_sf,
                    topk_indices,
                    topk_scores,
                    fc1_weight,
                    fc1_weight_sf,
                    fc2_weight,
                    fc2_weight_sf,
                    output_activation,
                    local_workspace,
                    shared_workspace,
                    tmp_buffer,
                    peer_rank_ptr_mapper_host,
                    stream,
                    fc1_alpha=fc1_alpha,
                    fc2_alpha=fc2_alpha,
                    fc1_norm_const=fc1_norm_const,
                )
                self._topk_reduce = orig_tr
                self._mainloop.packed_scales = None

    else:

        class K31Nvfp4PrefetchMegaMoEKernel(K31Nvfp4MegaMoEKernel):
            """Capture FC1 scale strides before the engine remaps them so prefetch runs only on packed weights."""

            @cute.jit
            def __call__(
                self,
                activation: cute.Tensor,
                activation_sf: cute.Tensor,
                topk_indices: cute.Tensor,
                topk_scores: cute.Tensor,
                fc1_weight: cute.Tensor,
                fc1_weight_sf: cute.Tensor,
                fc2_weight: cute.Tensor,
                fc2_weight_sf: cute.Tensor,
                output_activation: cute.Tensor,
                local_workspace: cute.Pointer,
                shared_workspace: cute.Pointer,
                peer_rank_ptr_mapper_host,
                stream: cuda.CUstream,
                fc1_alpha: Optional[cute.Tensor] = None,
                fc2_alpha: Optional[cute.Tensor] = None,
                fc1_norm_const: Optional[cute.Tensor] = None,
            ) -> None:
                self._mainloop.packed_scales = (
                    fc1_weight_sf.stride[0] == self._mainloop.scale_bytes
                ) & (fc1_weight_sf.stride[1] == 1)
                super().__call__(
                    activation,
                    activation_sf,
                    topk_indices,
                    topk_scores,
                    fc1_weight,
                    fc1_weight_sf,
                    fc2_weight,
                    fc2_weight_sf,
                    output_activation,
                    local_workspace,
                    shared_workspace,
                    peer_rank_ptr_mapper_host,
                    stream,
                    fc1_alpha=fc1_alpha,
                    fc2_alpha=fc2_alpha,
                    fc1_norm_const=fc1_norm_const,
                )
                self._mainloop.packed_scales = None

else:
    _HAS_TMP_BUFFER = False


@dataclasses.dataclass(frozen=True)
class Nvfp4MegaMoeTactic:
    mma_tiler_mnk: tuple[int, int, int]
    cluster_shape_mn: tuple[int, int]
    schedule_policy: tuple[str, Optional[int]]
    work_id_mode: str
    token_back_mode: str
    fc2_tma_stages: int
    token_in_flag_batch: int
    epi_flag_batches: tuple[int, int]
    one_round: bool
    pf_experts: int
    weight_evict_first: bool = True
    non_epilogue_registers: Optional[int] = None
    ring_token_blocks: int = 0


def one_round_max_tokens() -> int:
    """Largest decode bucket (tokens per rank) using one-round push dispatch at EP >= 16.

    Controlled by ``TRTLLM_K31_NV_ONE_ROUND_MAX_TOKENS`` (default 160, 0 disables, max 256).
    """
    raw = _environment.get(_ONE_ROUND_MAX_TOKENS_ENV, "").strip()
    if not raw:
        return _ONE_ROUND_MAX_TOKENS_DEFAULT
    value = int(raw)
    if not 0 <= value <= _ONE_ROUND_KERNEL_MAX_TOKENS:
        raise ValueError(
            f"{_ONE_ROUND_MAX_TOKENS_ENV}={raw}: must be in [0, {_ONE_ROUND_KERNEL_MAX_TOKENS}]"
        )
    return value


def token_in_flag_batch_override(max_tokens: int) -> Optional[int]:
    """Return ``token_in_flag_batch`` set by ``TRTLLM_K31_NV_TOKEN_IN_FLAG_BATCH`` for decode
    bucket ``max_tokens`` (``N`` or ``B:N[,B:N...]``), or None to keep the tactic default."""
    raw = _environment.get(_TOKEN_IN_FLAG_BATCH_ENV, "").strip()
    if not raw:
        return None
    try:
        if ":" in raw:
            table = {}
            for item in raw.split(","):
                bucket, batch = item.split(":")
                table[int(bucket)] = int(batch)
            value = table.get(int(max_tokens))
        else:
            value = int(raw)
    except ValueError as e:
        raise ValueError(f"{_TOKEN_IN_FLAG_BATCH_ENV}={raw}: expected N or B:N[,B:N...]") from e
    if value is not None and not 1 <= value <= 32:
        raise ValueError(f"{_TOKEN_IN_FLAG_BATCH_ENV}={raw}: a flag batch must be in [1, 32]")
    return value


def prefill_tactic_overrides() -> dict:
    """Return prefill tactic field overrides from ``TRTLLM_K31_NV_CTX_MOE_TACTIC``.

    Unset, empty, or ``1`` keeps the default prefill tactic (``token_back_mode="epi_warps"``,
    ``weight_evict_first=False``); ``0`` selects ``reuse_dispatch_warps`` with evict-first weight
    hints; ``key=value[,...]`` overrides named fields on top of the default prefill tactic.
    """
    raw = _environment.get(_CTX_MOE_TACTIC_ENV, "").strip()
    if raw in ("", "1"):
        return {}
    if raw == "0":
        return dict(_CTX_MOE_LEGACY_OVERRIDES)
    out: dict = {}
    for item in raw.split(","):
        key, sep, val = (part.strip() for part in item.partition("="))
        try:
            if not sep:
                raise ValueError(item)
            if key == "token_back" and val in _CTX_MOE_TOKEN_BACK_MODES:
                out["token_back_mode"] = val
            elif key == "evict" and val in ("0", "1"):
                out["weight_evict_first"] = val == "1"
            elif key == "tif" and 1 <= int(val) <= 32:
                out["token_in_flag_batch"] = int(val)
            elif key == "fc2s" and 1 <= int(val) <= 3:
                out["fc2_tma_stages"] = int(val)
            elif key == "mma_n" and int(val) in (128, 256):
                out["mma_tiler_mnk"] = (256, int(val), 256)
            else:
                raise ValueError(item)
        except ValueError as e:
            raise ValueError(
                f"{_CTX_MOE_TACTIC_ENV}={_environment.get(_CTX_MOE_TACTIC_ENV)!r}: expected 0, 1 or "
                f"key=value[,...] with token_back in {_CTX_MOE_TOKEN_BACK_MODES}, evict 0|1, "
                f"tif 1..32, fc2s 1..3, mma_n 128|256"
            ) from e
    return out


def prefill_chunk_override() -> Optional[int]:
    """Return the prefill chunk size set by ``TRTLLM_K31_NV_CTX_MOE_CHUNK``, or None for default."""
    raw = _environment.get(_CTX_MOE_CHUNK_ENV, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 1024 or value > 65536 or value % 256 != 0:
        raise ValueError(f"{_CTX_MOE_CHUNK_ENV}={raw}: must be a multiple of 256 in [1024, 65536]")
    return value


def ctx_ring_override() -> Optional[tuple[int, int]]:
    """``(rows, blocks)`` of the widened context ring set by ``TRTLLM_K31_NV_CTX_MOE_RING``: ``1`` is
    c119's ring (4096 rows x 32 blocks) on every EP layout, ``ROWS:BLOCKS`` an explicit widest bucket
    and ring size; unset or ``0`` is None (c119: the ring on the DEP32 layout without a balancer only)."""
    raw = _environment.get(_CTX_MOE_RING_ENV, "").strip()
    if raw in ("", "0"):
        return None
    if raw == "1":
        return _CTX_RING_CHUNK, _CTX_RING_BLOCKS
    rows_s, sep, blocks_s = raw.partition(":")
    try:
        rows, blocks = (int(rows_s), int(blocks_s)) if sep else (-1, -1)
    except ValueError:
        rows = blocks = -1
    if rows < _CTX_RING_CHUNK or rows > 65536 or rows % 256 or not 1 <= blocks <= 1024:
        raise ValueError(
            f"{_CTX_MOE_RING_ENV}={raw}: expected 0, 1 or ROWS:BLOCKS with ROWS a multiple of 256 "
            f"in [{_CTX_RING_CHUNK}, 65536] and BLOCKS in [1, 1024]"
        )
    return rows, blocks


def select_tactic(
    max_tokens: int, world_size: int, local_experts: int, top_k: int = 16
) -> Nvfp4MegaMoeTactic:
    """Return the SM103 GB300 NVFP4 A4W4 tactic for this token bucket and EP layout."""
    if max_tokens <= 512:
        one_rd = world_size >= 16 and max_tokens <= one_round_max_tokens()
        tpe = (max_tokens * top_k) / max(local_experts, 1)
        if tpe <= 60.0:
            mma_n = 64
        elif tpe <= 110.0:
            mma_n = 128
        else:
            mma_n = 256
        fb = 2 if (mma_n == 128 and 108 <= max_tokens <= 160) else 1
        token_in_fb = token_in_flag_batch_override(max_tokens)
        token_in_fb = fb if token_in_fb is None else token_in_fb
        wide_prefetch = (world_size, local_experts, max_tokens, one_rd) in (
            (32, 28, 160, True),
            (32, 28, 192, False),
            (24, 38, 192, False),
            (24, 38, 216, False),
        ) or (
            _environment.get("TLLM_K31_L5_DEP64_MEGAMOE_PF", "0").strip() == "1"
            and world_size == 64
            and local_experts in (14, 15, 16)
            and max_tokens <= 128
            and one_rd
        ) or (
            _environment.get("TLLM_K31_L5_DEP32_MEGAMOE_PF", "0").strip() == "1"
            and world_size == 32
            and local_experts in (28, 29)
            and max_tokens in (80, 108, 120, 138)
            and one_rd
        )
        replica_decode = (
            (world_size, local_experts) in ((4, 240), (32, 30))
            and max_tokens <= 192
            and one_rd == (world_size == 32 and max_tokens <= _ONE_ROUND_MAX_TOKENS_DEFAULT)
        )
        registers = None
        if (wide_prefetch or replica_decode) and top_k == 16 and token_in_fb == fb:
            from vllm.k31_genphase.support import disagg_role

            if disagg_role() == "generation":
                registers = 104
        epi_fb = (fb, fb)
        pf_exp = min(16, local_experts) if wide_prefetch and registers is not None else min(8, local_experts)
        if m1_opt_enabled() and world_size >= 16 and max_tokens <= 256:
            if (max_tokens >= 32 or (world_size >= 64 and max_tokens >= 8)) and mma_n == 64:
                mma_n = 128
            epi_fb = (2, 4)
            pf_exp = min(16, local_experts)
            registers = 104
        return Nvfp4MegaMoeTactic(
            mma_tiler_mnk=(256, mma_n, 256),
            cluster_shape_mn=(2, 1),
            schedule_policy=("phase_interleave", None),
            work_id_mode="atomic_counter",
            token_back_mode="epi_warps",
            fc2_tma_stages=1,
            token_in_flag_batch=token_in_fb,
            epi_flag_batches=epi_fb,
            one_round=one_rd,
            pf_experts=pf_exp,
            non_epilogue_registers=registers,
        )
    tactic = Nvfp4MegaMoeTactic(
        mma_tiler_mnk=(256, 256, 256),
        cluster_shape_mn=(2, 1),
        schedule_policy=("phase_interleave", None),
        work_id_mode="atomic_counter",
        token_back_mode="epi_warps",
        fc2_tma_stages=2,
        token_in_flag_batch=4,
        epi_flag_batches=(2, 4),
        one_round=False,
        pf_experts=0,
        weight_evict_first=False,
    )
    overrides = prefill_tactic_overrides()
    return dataclasses.replace(tactic, **overrides) if overrides else tactic


def _wsf_e4_tactic(max_tokens: int, tactic: Nvfp4MegaMoeTactic) -> Nvfp4MegaMoeTactic:
    if max_tokens >= 2048 and not tactic.ring_token_blocks and not prefill_tactic_overrides():
        # Publish each finished output tile and reserve one FC2 store stage. Neither
        # setting changes the shared workspace layout or the order of the MMA K steps.
        return dataclasses.replace(tactic, epi_flag_batches=(1, 1), fc2_tma_stages=1)
    return tactic


def _build_kernel(
    world_size: int,
    local_experts: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    max_tokens: int,
    situ: tuple[float, float],
    tactic: Nvfp4MegaMoeTactic,
    *,
    wsf_e4: bool = False,
    rms_norm: bool = False,
    attn_pf_shifted: bool = False,
    t3b_mcast: bool = False,
):
    if not IS_CUTLASS_DSL_AVAILABLE:
        raise RuntimeError("K31 NVFP4 MegaMoE requires CUTLASS CuTe DSL.")
    if _use_genphase_for(max_tokens, world_size):
        from .dep_nvfp4_genphase import build_k31_genphase_kernel

        logger.info_once(
            f"Kimi K3.1 NVFP4 MegaMoE ({_GENPHASE_ENV}=1): using Blackwell Gen-Phase kernel "
            f"(EP{world_size}, local_e={local_experts}, bucket={max_tokens}, wsf_e4={wsf_e4}, rms_norm={rms_norm}, pf_shifted={attn_pf_shifted})",
            key=("k31_genphase_engaged", world_size, max_tokens, wsf_e4, rms_norm, bool(attn_pf_shifted)),
        )
        return build_k31_genphase_kernel(
            world_size,
            local_experts,
            hidden,
            intermediate,
            top_k,
            max_tokens,
            situ,
            wsf_e4=wsf_e4,
            rms_norm=rms_norm,
            blind_pf_shifted=attn_pf_shifted,
            t3b_mcast=t3b_mcast,
        )
    cluster3 = (tactic.cluster_shape_mn[0], tactic.cluster_shape_mn[1], 1)
    launch_clusters, pref_clusters, fb_clusters, _ = _launch_cluster_configuration(
        cluster3, None, 103
    )
    problem = ProblemDesc(
        dict(
            expert_count=world_size * local_experts,
            intermediate_gateup_size=2 * intermediate,
            hidden_size=hidden,
            quant_kind=QuantKind.nvfp4.value,
            a_major_mode=OperandMajorMode.K,
            b_major_mode=OperandMajorMode.K,
            combine_format=CombineFormat.parse("bf16"),
            gate_up_clamp=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            situ_beta=situ[0],
            situ_linear_beta=situ[1],
            world_size=world_size,
            topk=top_k,
            topk_index_dtype=cutlass.Int64,
            max_tokens_per_rank=max_tokens,
            apply_topk_at_fc1=False,
        )
    )
    impl = ImplDesc(
        dict(
            mma_tiler_mnk=tactic.mma_tiler_mnk,
            cluster_shape_mn=tactic.cluster_shape_mn,
            use_2cta_instrs=bool(tactic.mma_tiler_mnk[0] == 256),
            schedule_policy=tactic.schedule_policy,
            token_padding_block=64,
            sf_padding_block=_SF_PADDING_BLOCK,
            work_id_mode=tactic.work_id_mode,
            fc2_use_bulk=True,
            epi_async_release=bool(m1_opt_enabled() and world_size >= 16 and max_tokens <= 256),
            epi_flag_batches=tactic.epi_flag_batches,
            helper_expert_count=0,
            launch_cluster_count=launch_clusters,
            fallback_cluster_shape_mn=None,
            preferred_cluster_count=pref_clusters,
            fallback_cluster_count=fb_clusters,
            token_in_flag_batch=tactic.token_in_flag_batch,
            token_back_mode=tactic.token_back_mode,
            token_back_ready_granularity="expert",
            reduce_topk_in_kernel=False,
            fc2_tma_stages=tactic.fc2_tma_stages,
            weight_evict_first=tactic.weight_evict_first,
            ring_token_blocks=tactic.ring_token_blocks,
        )
    )
    cls = K31Nvfp4PrefetchMegaMoEKernel if tactic.pf_experts > 0 else K31Nvfp4MegaMoEKernel
    kernel = cls(
        problem,
        impl,
        enable_one_round=tactic.one_round,
        pf_experts=tactic.pf_experts,
        wsf_e4=wsf_e4,
        rms_norm=rms_norm,
        w2d_kw=weight_2d_kw(hidden, intermediate, wsf_e4=wsf_e4),
    )
    registers = tactic.non_epilogue_registers
    if registers is None and (wsf_e4 or (world_size, local_experts) in _EPLB_O2_LAYOUTS):
        registers = 104
    if registers is not None:
        # The scheduler shares a warpgroup with the MMA and TMA warps. Give the whole group
        # the same register budget so dispatch addresses stay in registers.
        kernel.scheduler_register_count = kernel.other_warp_register_count = registers
    return kernel


class Nvfp4MegaMoeBucket(NamedTuple):
    max_tokens: int
    base_buf: torch.Tensor
    symm_handle: Any
    activation: torch.Tensor  # [max_tokens, hidden // 2] uint8 (E2M1 packed)
    activation_sf: torch.Tensor  # [max_tokens, sf_cols] uint8 (E4M3FN)
    topk_idx: torch.Tensor  # [max_tokens, top_k] int64 (local)
    topk_weights: torch.Tensor  # [max_tokens, top_k] float32 (symmetric)
    combine_output: torch.Tensor  # [max_tokens, hidden] bfloat16 (symmetric)
    shared_workspace: torch.Tensor  # [shared_ws_bytes] uint8 (symmetric)
    local_workspace: torch.Tensor  # [local_ws_bytes] uint8 (local persistent state)
    tmp_buffer: Optional[torch.Tensor]  # [max_tmp_bytes] uint8 (shared per-launch scratch)
    peer_offsets: tuple[int, ...]
    kernel: Any
    tactic: Nvfp4MegaMoeTactic
    cute_views: dict
    wsf_e4_tactic: Nvfp4MegaMoeTactic


class Nvfp4MegaMoeWorkspace(NamedTuple):
    buckets: tuple[Nvfp4MegaMoeBucket, ...]
    ep_rank: int
    ep_size: int
    num_local_experts: int
    hidden: int
    intermediate: int
    top_k: int
    chunk_tokens: int
    situ: tuple[float, float]
    group: Any = None
    wide_step_tokens: int = 0
    #: TRTLLM_K31_NV_CTX_MOE_RING: steps over chunk_tokens rows run in chunks of the widest bucket.
    wide_steps: bool = False


def build_nvfp4_megamoe_workspace(
    group: Any,
    ep_rank: int,
    ep_size: int,
    num_local_experts: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    max_num_tokens: int,
    device: torch.device,
    *,
    situ: tuple[float, float] = (4.0, 25.0),
    rungs: Optional[Sequence[int]] = None,
    zero_eplb: bool = False,
) -> Nvfp4MegaMoeWorkspace:
    """Collectively allocate symmetric NVFP4 MegaMoE buckets in ladder order."""
    is_prefill = max_num_tokens > 512
    max_chunk = 2048 if ep_size >= 32 else 4096
    chunk_override = prefill_chunk_override() if is_prefill else None
    if chunk_override is not None:
        max_chunk = chunk_override
    chunk_tokens = min(max_num_tokens, max_chunk) if is_prefill else max_num_tokens
    ring_plan = None
    ctx_ring = False
    ring_over = None
    if rungs is None:
        if is_prefill:
            from vllm.k31_genphase.support import disagg_role

            if disagg_role() == "context":
                base_rungs: Sequence[int] = _PREFILL_RUNGS
                plan = _CTX_RING_PLANS.get(
                    (ep_size, num_local_experts, hidden, intermediate, top_k)
                )
                ring_over = ctx_ring_override()
                if ring_over is not None and ring_over[0] > max_num_tokens:
                    logger.warning(
                        f"{_CTX_MOE_RING_ENV}={_environment.get(_CTX_MOE_RING_ENV)!r} ignored: its "
                        f"{ring_over[0]}-row bucket exceeds max_num_tokens={max_num_tokens}"
                    )
                    ring_over = None
                can_ring = (
                    chunk_override is None
                    and not prefill_tactic_overrides()
                    and _HAS_TMP_BUFFER
                    and hasattr(BlackwellInferenceMegaMoE, "minimum_ring_token_blocks")
                )
                if ring_over is not None:
                    # TRTLLM_K31_NV_CTX_MOE_RING opens every EP layout of the K3.1 routed shape.
                    ctx_ring = (
                        ep_size > 1
                        and (hidden, intermediate, top_k) == (3584, 3072, 16)
                        and max_num_tokens >= ring_over[0]
                        and can_ring
                    )
                elif plan is not None and max_num_tokens >= plan[0] and can_ring:
                    ring_plan = plan
                    ctx_ring = True
            else:
                base_rungs = (40, 80, 120, *_PREFILL_RUNGS)
        else:
            base_rungs = _GENPHASE_DECODE_RUNGS if genphase_enabled() else _DECODE_RUNGS
        ladder = tuple(sorted({b for b in base_rungs if b < chunk_tokens} | {chunk_tokens}))
    else:
        ladder = tuple(sorted({int(b) for b in rungs if int(b) <= chunk_tokens} | {chunk_tokens}))

    if ring_over is not None:
        ring_rows, ring_blocks = ring_over
    elif ring_plan is not None:
        ring_rows, ring_blocks = ring_plan[2], _CTX_RING_BLOCKS
    else:
        ring_rows, ring_blocks = chunk_tokens, _CTX_RING_BLOCKS
    if ctx_ring and ring_rows > chunk_tokens:
        # Keep the small-step ladder. Only a full context step (any step over chunk_tokens rows with
        # TRTLLM_K31_NV_CTX_MOE_RING or a ring plan) uses this wider bucket.
        ladder += (ring_rows,)
    wide_steps = bool(ctx_ring and ring_over is not None)

    planned = []
    max_tmp_bytes = 0
    # c119 rings the buckets from ring_plan[1] up; TRTLLM_K31_NV_CTX_MOE_RING rings every prefill-tactic bucket
    # (> 512 rows), so on a DEP16/24 ctx (chunk_tokens 4096) the 1024- and 2048-row buckets do not size the shared
    # tmp buffer for their worst case either (the kernel keeps a bucket ringless where a ring would not save rows).
    ring_from = 1024 if wide_steps else (ring_plan[1] if ring_plan is not None else chunk_tokens)
    for max_t in ladder:
        tactic = select_tactic(max_t, ep_size, num_local_experts, top_k=top_k)
        if zero_eplb and (ep_size, num_local_experts) in ((20, 45), (24, 38), (28, 32)):
            tactic = dataclasses.replace(tactic, non_epilogue_registers=104)
        if ctx_ring and max_t >= ring_from:
            blocks = ring_blocks if wide_steps and max_t == ladder[-1] else _CTX_RING_BLOCKS
            tactic = dataclasses.replace(
                tactic, ring_token_blocks=blocks, non_epilogue_registers=104
            )
        kernel = _build_kernel(
            ep_size, num_local_experts, hidden, intermediate, top_k, max_t, situ, tactic
        )
        local_ws_bytes, shared_ws_bytes = kernel.get_workspace_sizes()
        tmp_bytes = (
            int(kernel.get_tmp_buffer_bytes()) if hasattr(kernel, "get_tmp_buffer_bytes") else 0
        )
        max_tmp_bytes = max(max_tmp_bytes, tmp_bytes)
        planned.append((max_t, tactic, kernel, local_ws_bytes, shared_ws_bytes, tmp_bytes))

    shared_tmp_buf: Optional[torch.Tensor] = None
    if max_tmp_bytes > 0:
        shared_tmp_buf = torch.empty(max_tmp_bytes, dtype=torch.uint8, device=device)
        if shared_tmp_buf.data_ptr() % _REGION_ALIGN != 0:
            raise RuntimeError("K31 NVFP4 MegaMoE: tmp_buffer must be 128-byte aligned.")

    act_row_bytes = hidden // 2
    sf_cols = _pad_up(ceil_div(hidden, _SF_VEC_SIZE), 4)
    topkw_row_bytes = top_k * 4
    combine_row_bytes = hidden * 2

    buckets = []
    symmetric_bytes = local_bytes = 0
    for max_t, tactic, kernel, local_ws_bytes, shared_ws_bytes, tmp_bytes in planned:
        act_sz = _pad_up(max_t * act_row_bytes, _REGION_ALIGN)
        sf_sz = _pad_up(max_t * sf_cols, _REGION_ALIGN)
        tw_sz = _pad_up(max_t * topkw_row_bytes, _REGION_ALIGN)
        comb_sz = _pad_up(max_t * combine_row_bytes, _REGION_ALIGN)
        sh_sz = _pad_up(shared_ws_bytes, _REGION_ALIGN)
        total = act_sz + sf_sz + tw_sz + comb_sz + sh_sz
        symmetric_bytes += total
        local_bytes += local_ws_bytes

        if ep_size > 1:
            base = symm_mem.empty(total, dtype=torch.uint8, device=device)
            base.zero_()
            handle = symm_mem.rendezvous(base, group=group)
            local_ptr = int(base.data_ptr())
            peer_offsets = tuple(int(p) - local_ptr for p in handle.buffer_ptrs)
        else:
            base = torch.zeros(total, dtype=torch.uint8, device=device)
            handle = None
            peer_offsets = (0,)

        off = 0
        act_t = base[off : off + max_t * act_row_bytes].view(max_t, act_row_bytes)
        off += act_sz
        sf_t = base[off : off + max_t * sf_cols].view(max_t, sf_cols)
        off += sf_sz
        tw_t = base[off : off + max_t * topkw_row_bytes].view(torch.float32).view(max_t, top_k)
        off += tw_sz
        comb_t = (
            base[off : off + max_t * combine_row_bytes].view(torch.bfloat16).view(max_t, hidden)
        )
        off += comb_sz
        sh_t = base[off : off + shared_ws_bytes]

        topk_idx = torch.full((max_t, top_k), -1, dtype=torch.int64, device=device)
        local_ws = torch.zeros(local_ws_bytes, dtype=torch.uint8, device=device)
        buckets.append(
            Nvfp4MegaMoeBucket(
                max_tokens=max_t,
                base_buf=base,
                symm_handle=handle,
                activation=act_t,
                activation_sf=sf_t,
                topk_idx=topk_idx,
                topk_weights=tw_t,
                combine_output=comb_t,
                shared_workspace=sh_t,
                local_workspace=local_ws,
                tmp_buffer=shared_tmp_buf if tmp_bytes > 0 else None,
                peer_offsets=peer_offsets,
                kernel=kernel,
                tactic=tactic,
                cute_views={},
                wsf_e4_tactic=_wsf_e4_tactic(max_t, tactic),
            )
        )
    logger.info_once(
        f"Kimi K3.1 NVFP4 MegaMoE: EP{ep_size} ({num_local_experts} experts/rank), "
        f"buckets={ladder}, chunk_tokens={chunk_tokens}",
        key=("k31_nvfp4_megamoe_ws", ep_size, ladder),
    )
    if (
        _environment.get(_ONE_ROUND_MAX_TOKENS_ENV, "").strip()
        or _environment.get(_TOKEN_IN_FLAG_BATCH_ENV, "").strip()
    ):
        knobs = ", ".join(
            f"{max_t}:{'1r' if tactic.one_round else '3r'}/tif{tactic.token_in_flag_batch}"
            for max_t, tactic, *_ in planned
        )
        logger.info_once(
            f"Kimi K3.1 NVFP4 MegaMoE decode tactic knobs: {_ONE_ROUND_MAX_TOKENS_ENV}="
            f"{_environment.get(_ONE_ROUND_MAX_TOKENS_ENV, '')!r}, {_TOKEN_IN_FLAG_BATCH_ENV}="
            f"{_environment.get(_TOKEN_IN_FLAG_BATCH_ENV, '')!r}; bucket:dispatch/token-in flag batch "
            f"= {knobs}",
            key=("k31_nvfp4_megamoe_knobs", ep_size, ladder),
        )
    if wide_steps:
        logger.info_once(
            f"Kimi K3.1 NVFP4 MegaMoE ctx ring ({_CTX_MOE_RING_ENV}={_environment.get(_CTX_MOE_RING_ENV)!r}): "
            f"EP{ep_size} ({num_local_experts} experts/rank), widest bucket {ladder[-1]} rows x "
            f"{ring_blocks} ring blocks; steps over {chunk_tokens} rows run in {ladder[-1]}-row chunks",
            key=("k31_nvfp4_megamoe_ctx_ring", ep_size, ladder),
        )
    if is_prefill:
        prefill = ", ".join(
            f"{max_t}:{tactic.token_back_mode}/evict{int(tactic.weight_evict_first)}/tif{tactic.token_in_flag_batch}"
            f"/fc2s{tactic.fc2_tma_stages}/n{tactic.mma_tiler_mnk[1]}/ring{tactic.ring_token_blocks}"
            for max_t, tactic, *_ in planned
            if max_t > 512
        )
        logger.info_once(
            f"Kimi K3.1 NVFP4 MegaMoE prefill knobs: {_CTX_MOE_TACTIC_ENV}="
            f"{_environment.get(_CTX_MOE_TACTIC_ENV, '1')!r}, {_CTX_MOE_CHUNK_ENV}="
            f"{_environment.get(_CTX_MOE_CHUNK_ENV, '')!r}; EP{ep_size} chunk_tokens={chunk_tokens}, "
            f"buckets>512 = {prefill}; workspace MiB: symmetric {symmetric_bytes / 2**20:.0f} + tmp "
            f"{max_tmp_bytes / 2**20:.0f} + local {local_bytes / 2**20:.0f}",
            key=("k31_nvfp4_megamoe_prefill_knobs", ep_size, ladder),
        )
    return Nvfp4MegaMoeWorkspace(
        buckets=tuple(buckets),
        ep_rank=ep_rank,
        ep_size=ep_size,
        num_local_experts=num_local_experts,
        hidden=hidden,
        intermediate=intermediate,
        top_k=top_k,
        chunk_tokens=chunk_tokens,
        situ=situ,
        group=group,
        wide_step_tokens=ring_plan[0] if ring_plan is not None else 0,
        wide_steps=wide_steps,
    )


def select_bucket(ws: Nvfp4MegaMoeWorkspace, chunk_max_tokens: int) -> Nvfp4MegaMoeBucket:
    if chunk_max_tokens <= 0:
        return ws.buckets[0]
    for b in ws.buckets:
        if chunk_max_tokens <= b.max_tokens:
            return b
    raise RuntimeError(
        f"K31 NVFP4 MegaMoE: chunk_max_tokens={chunk_max_tokens} > max bucket {ws.buckets[-1].max_tokens}"
    )


def _fence_if_needed(bucket: Nvfp4MegaMoeBucket, ep_size: int, group: Any = None) -> None:
    if _is_genphase_kernel(bucket.kernel):
        return
    bc_off, bc_n, sig_off, sig_n, proto = _megamoe_barrier_reset_slices(bucket.kernel)
    fkey = (
        int(bucket.local_workspace.data_ptr()),
        int(bucket.shared_workspace.data_ptr()),
        ep_size,
        proto,
    )
    refs = _FENCED_REFS.get(fkey)
    live = (
        fkey in _FENCED_KEYS
        and refs is not None
        and refs[0]() is bucket.local_workspace.untyped_storage()
        and refs[1]() is bucket.shared_workspace.untyped_storage()
    )
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        if not live:
            raise RuntimeError("K31 NVFP4 MegaMoE: CUDA-graph capture reached an unfenced bucket")
        _CAPTURED_SHARED.add(fkey[1])
        return
    if live:
        return
    if fkey[1] in _CAPTURED_SHARED:
        raise RuntimeError("K31 NVFP4 MegaMoE: eager fence attempted on captured shared workspace")
    torch.cuda.current_stream().synchronize()
    if dist.is_available() and dist.is_initialized():
        dist.barrier(group=group)
    bucket.local_workspace[bc_off : bc_off + bc_n].zero_()
    bucket.shared_workspace[sig_off : sig_off + sig_n].zero_()
    torch.cuda.current_stream().synchronize()
    if dist.is_available() and dist.is_initialized():
        dist.barrier(group=group)
    _FENCED_KEYS.add(fkey)
    _FENCED_REFS[fkey] = (
        weakref.ref(bucket.local_workspace.untyped_storage()),
        weakref.ref(bucket.shared_workspace.untyped_storage()),
    )


def _load_cute_launch_helpers():
    from vllm.k31_genphase.support import _cute_launch_helpers

    return _cute_launch_helpers()


def _uses_wsf_e4(ws: Nvfp4MegaMoeWorkspace, fc1_sf: torch.Tensor, fc2_sf: torch.Tensor) -> bool:
    full_fc1 = _pad_up(2 * ws.intermediate, 128) * _pad_up(ws.hidden // _SF_VEC_SIZE, 4)
    full_fc2 = _pad_up(ws.hidden, 128) * _pad_up(ws.intermediate // _SF_VEC_SIZE, 4)
    widths = (fc1_sf.shape[1], fc2_sf.shape[1])
    if widths == (full_fc1, full_fc2):
        return False
    if (
        widths == (full_fc1 // 4, full_fc2 // 4)
        and fc1_sf.is_contiguous()
        and fc2_sf.is_contiguous()
    ):
        return True
    raise ValueError(f"Incompatible MegaMoE weight scale planes: {widths}")


def _compile_key(
    ws: Nvfp4MegaMoeWorkspace,
    bucket: Nvfp4MegaMoeBucket,
    wsf_e4: bool,
    rms_norm: bool = False,
    attn_pf_shifted: bool = False,
    t3b_mcast: bool = False,
) -> tuple:
    is_gp = _is_genphase_kernel(bucket.kernel)
    w2d = weight_2d_kw(ws.hidden, ws.intermediate, wsf_e4=wsf_e4)
    return (
        (("w2d", w2d),) if w2d else ()
    ) + (
        "nvfp4_gp" if is_gp else "nvfp4",
        wsf_e4,
        bool(rms_norm),
        bool(attn_pf_shifted) if is_gp else False,
        bool(t3b_mcast) if is_gp else False,
        ws.ep_size,
        ws.num_local_experts,
        ws.hidden,
        ws.intermediate,
        ws.top_k,
        bucket.max_tokens,
        ws.situ,
        bucket.wsf_e4_tactic if wsf_e4 else bucket.tactic,
        int(bucket.activation.device.index),
    ) + (("astra_gp8",) if (
        is_gp and wsf_e4 and rms_norm and ws.ep_size == 64 and ws.num_local_experts == 14
        and bucket.max_tokens == 8 and not attn_pf_shifted
        and _environment.get("TLLM_K31_ASTRA_GP8", "0") == "1"
    ) else ()) + ((
        "t4_dep_mm",
        _environment.get("TLLM_K31_T4_DEP_MEGAMOE_OPT", "0").strip(),
        _environment.get("TLLM_K31_T4_DEP_TC_OPT", "0").strip(),
        _environment.get("TLLM_K31_T4_DEP_LC", "").strip(),
        _environment.get("TLLM_K31_T4_DEP_PUSHERS", "").strip(),
        _environment.get("TLLM_K31_T4_DEP_SF_PUSHERS", "").strip(),
        _environment.get("TLLM_K31_T4_DEP_EX_PEERS", "").strip(),
        _environment.get("TLLM_K31_T4_GP_WIDE_PIPE", "0").strip(),
        _environment.get("TLLM_K31_T4_GP_FC1_SF64", "0").strip(),
        _environment.get("TLLM_K31_T4_GP_SKIP_STALE_PF", "0").strip(),
        _environment.get("TLLM_K31_T4_GP_N256", "0").strip(),
    ) if (
        is_gp and any(
            _environment.get(k, "0").strip() == "1"
            for k in (
                "TLLM_K31_T4_DEP_MEGAMOE_OPT",
                "TLLM_K31_T4_DEP_TC_OPT",
                "TLLM_K31_T4_GP_WIDE_PIPE",
                "TLLM_K31_T4_GP_FC1_SF64",
                "TLLM_K31_T4_GP_SKIP_STALE_PF",
                "TLLM_K31_T4_GP_N256",
            )
        )
    ) else ()) + (
        ("l6_defer_tr",)
        if (t3b_mcast and is_gp and _environment.get("TLLM_K31_L6_SHARED_COL_DEFER_TO_TR", "0").strip() == "1")
        else ()
    ) + ((
        "l6_p1",
        _environment.get("TLLM_K31_L6_GP_DECODE_LEAD", "0").strip(),
        _environment.get("TLLM_K31_L6_GP_EPI_FB1", "2").strip(),
        _environment.get("TLLM_K31_L6_GP_CLAIM_GATE", "").strip(),
    ) if (is_gp and (
        _environment.get("TLLM_K31_L6_GP_DECODE_LEAD", "0").strip() not in ("", "0")
        or _environment.get("TLLM_K31_L6_GP_EPI_FB1", "2").strip() != "2"
        or _environment.get("TLLM_K31_L6_GP_CLAIM_GATE", "").strip() in ("0", "1")
    )) else ())


def _compile_bucket(
    cute_mod,
    ws,
    bucket: Nvfp4MegaMoeBucket,
    args: dict,
    wsf_e4: bool,
    rms_norm: bool = False,
    attn_pf_shifted: bool = False,
    t3b_mcast: bool = False,
    ckey=None,
):
    kernel = bucket.kernel
    if wsf_e4 or rms_norm or ((attn_pf_shifted or t3b_mcast) and _is_genphase_kernel(kernel)):
        kernel = _build_kernel(
            ws.ep_size,
            ws.num_local_experts,
            ws.hidden,
            ws.intermediate,
            ws.top_k,
            bucket.max_tokens,
            ws.situ,
            bucket.wsf_e4_tactic if wsf_e4 else bucket.tactic,
            wsf_e4=wsf_e4,
            rms_norm=rms_norm,
            attn_pf_shifted=attn_pf_shifted,
            t3b_mcast=t3b_mcast,
        )
    if (
        wsf_e4
        or _is_genphase_kernel(kernel)
        or bucket.tactic.ring_token_blocks
        or (ws.ep_size, ws.num_local_experts) in _EPLB_O2_LAYOUTS
        or (bucket.max_tokens >= 256 and bucket.tactic.non_epilogue_registers is not None)
    ):
        # O2 keeps the communication addresses in registers in the wide/ring/genphase buckets.
        if _environment.get("TLLM_K31_L6_INMEM_PTX_O2", "0").strip() == "1":
            logger.info_once(
                "[K31-L6] INMEM_PTX_O2 engaged on MegaMoE (--opt-level 2 --ptxas-options=-O2, zero-disk)",
                key="k31_l6_inmem_ptx_o2_megamoe",
            )
            compiled = cute_mod.compile(kernel, **args, options="--opt-level 2 --ptxas-options=-O2")
        else:
            compiled = cute_mod.compile(kernel, **args, options="--opt-level 2")
    else:
        compiled = cute_mod.compile(kernel, **args)
    if t3b_mcast and getattr(kernel, "_defer_tr", False) and ckey is not None:
        _DEFERRED_TR_FNS[ckey] = cute_mod.compile(
            kernel.launch_deferred_t3b_reduce,
            args["local_workspace"],
            args["shared_workspace"],
            args["topk_indices"],
            args["topk_scores"],
            args["rms_weight"],
            args["rms_eps"],
            args["t3b_lat_mc"],
            args["t3b_m_own"],
            args["t3b_tp_rank"],
            args["stream"],
        )
    return compiled


def precompile_workspace(
    ws: Nvfp4MegaMoeWorkspace,
    fc1_weight: torch.Tensor,
    fc1_weight_sf: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_weight_sf: torch.Tensor,
    fc1_alpha: torch.Tensor,
    fc2_alpha: torch.Tensor,
    fc1_norm_const: Optional[torch.Tensor] = None,
) -> None:
    """Compile every bucket in ``ws`` eagerly at model load so no JIT stalls occur during serving."""
    if fc1_norm_const is None:
        fc1_norm_const = torch.ones_like(fc1_alpha)
    to_cute, to_cute_ptr, SymBufferHost, cute_mod = _load_cute_launch_helpers()
    wsf_e4 = _uses_wsf_e4(ws, fc1_weight_sf, fc2_weight_sf)
    w2d = weight_2d_kw(ws.hidden, ws.intermediate, wsf_e4=wsf_e4)
    fc1_c = to_cute(weight_2d_view(fc1_weight, w2d).view(torch.float4_e2m1fn_x2).transpose(1, 2), 16)
    fc1_sf_c = to_cute(fc1_weight_sf.view(torch.float8_e4m3fn), 16)
    fc2_c = to_cute(weight_2d_view(fc2_weight, w2d).view(torch.float4_e2m1fn_x2).transpose(1, 2), 16)
    fc2_sf_c = to_cute(fc2_weight_sf.view(torch.float8_e4m3fn), 16)
    fc1_alpha_c = to_cute(fc1_alpha, 4)
    fc2_alpha_c = to_cute(fc2_alpha, 4)
    fc1_norm_c = to_cute(fc1_norm_const, 4)
    stream = _current_cu_stream()
    use_rms = fused_rmsnorm_enabled()
    dummy_rms_w = (
        to_cute(torch.ones((ws.hidden,), dtype=torch.bfloat16, device=fc1_weight.device), 16)
        if use_rms
        else None
    )
    _pf_en = _environment.get("TLLM_K31_MEGAMOE_ATTN_TAIL_PF", "0").strip() == "1"
    _t3b_en = _environment.get("TLLM_K31_T3B_TAIL_FUSE", "0").strip() == "1"
    for bucket in ws.buckets:
        is_gp = _is_genphase_kernel(bucket.kernel)
        b_rms = bool(use_rms and bucket.max_tokens <= ws.chunk_tokens)
        _pf_modes = (False, True) if (is_gp and _pf_en) else (False,)
        _t3b_modes = (False, True) if (is_gp and b_rms and _t3b_en) else (False,)
        for _pf_sh in _pf_modes:
            for _t3b_mc in _t3b_modes:
                ckey = _compile_key(ws, bucket, wsf_e4, b_rms, _pf_sh, _t3b_mc)
                if ckey in _COMPILED_KERNELS:
                    continue
                rkwargs = dict(
                    activation=to_cute(bucket.activation.view(torch.float4_e2m1fn_x2), 16),
                    activation_sf=to_cute(bucket.activation_sf.view(torch.float8_e4m3fn), 16),
                    fc1_weight=fc1_c,
                    fc1_weight_sf=fc1_sf_c,
                    fc2_weight=fc2_c,
                    fc2_weight_sf=fc2_sf_c,
                    fc1_alpha=fc1_alpha_c,
                    fc2_alpha=fc2_alpha_c,
                    fc1_norm_const=fc1_norm_c,
                    output_activation=to_cute(bucket.combine_output, 32),
                    local_workspace=to_cute_ptr(bucket.local_workspace, 128),
                    shared_workspace=to_cute_ptr(bucket.shared_workspace, 128),
                    stream=stream,
                    topk_indices=to_cute(bucket.topk_idx, 16),
                    topk_scores=to_cute(bucket.topk_weights, 16),
                    peer_rank_ptr_mapper_host=SymBufferHost(
                        base_address=int(bucket.activation.untyped_storage().data_ptr()),
                        offsets=bucket.peer_offsets,
                        rank=ws.ep_rank,
                        max_ranks=ws.ep_size,
                    ),
                )
                if _HAS_TMP_BUFFER and not is_gp:
                    rkwargs["tmp_buffer"] = (
                        to_cute_ptr(bucket.tmp_buffer, 128) if bucket.tmp_buffer is not None else None
                    )
                if b_rms:
                    rkwargs["rms_weight"] = dummy_rms_w
                    rkwargs["rms_eps"] = cutlass.Float32(1e-5)
                if _t3b_mc:
                    rkwargs["t3b_lat_mc"] = cutlass.Int64(0)
                    rkwargs["t3b_m_own"] = cutlass.Int32(bucket.max_tokens)
                    rkwargs["t3b_tp_rank"] = cutlass.Int32(0)
                _COMPILED_KERNELS[ckey] = _compile_bucket(
                    cute_mod, ws, bucket, rkwargs, wsf_e4, b_rms, _pf_sh, _t3b_mc, ckey=ckey
                )


def run_bucket(
    ws: Nvfp4MegaMoeWorkspace,
    bucket: Nvfp4MegaMoeBucket,
    fc1_weight: torch.Tensor,
    fc1_weight_sf: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_weight_sf: torch.Tensor,
    fc1_alpha: torch.Tensor,
    fc2_alpha: torch.Tensor,
    fc1_norm_const: Optional[torch.Tensor],
    weight_cache: dict,
    num_tokens: int,
    output: Optional[torch.Tensor] = None,
    rms_weight: Optional[torch.Tensor] = None,
    rms_eps: Optional[float] = None,
    attn_pf_shifted: bool = False,
    t3b_lat_mc: Optional[int] = None,
    t3b_tp_rank: int = 0,
    post_genphase_cb=None,
) -> torch.Tensor:
    """Reduce into the symmetric bucket output or directly into a complete, caller-owned chunk."""
    if output is not None and (
        output.shape != bucket.combine_output.shape
        or output.shape[0] != num_tokens
        or output.dtype != torch.bfloat16
        or output.device != bucket.combine_output.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            "MegaMoE output must be a complete contiguous BF16 chunk on the bucket device"
        )
    _fence_if_needed(bucket, ws.ep_size, ws.group)
    to_cute, to_cute_ptr, SymBufferHost, cute_mod = _load_cute_launch_helpers()

    bv = bucket.cute_views
    if not bv:
        bv["activation"] = to_cute(bucket.activation.view(torch.float4_e2m1fn_x2), 16)
        bv["activation_sf"] = to_cute(bucket.activation_sf.view(torch.float8_e4m3fn), 16)
        bv["topk_indices"] = to_cute(bucket.topk_idx, 16)
        bv["topk_scores"] = to_cute(bucket.topk_weights, 16)
        bv["output_activation"] = to_cute(bucket.combine_output, 32)
        bv["local_workspace"] = to_cute_ptr(bucket.local_workspace, 128)
        bv["shared_workspace"] = to_cute_ptr(bucket.shared_workspace, 128)
        bv["tmp_buffer"] = (
            to_cute_ptr(bucket.tmp_buffer, 128) if bucket.tmp_buffer is not None else None
        )
        bv["peer_mapper"] = SymBufferHost(
            base_address=int(bucket.activation.untyped_storage().data_ptr()),
            offsets=bucket.peer_offsets,
            rank=ws.ep_rank,
            max_ranks=ws.ep_size,
        )

    if "wsf_e4" not in weight_cache:
        wsf_e4 = _uses_wsf_e4(ws, fc1_weight_sf, fc2_weight_sf)
        w2d = weight_2d_kw(ws.hidden, ws.intermediate, wsf_e4=wsf_e4)
        norm_const = torch.ones_like(fc1_alpha) if fc1_norm_const is None else fc1_norm_const
        weight_cache["fc1_weight"] = to_cute(
            weight_2d_view(fc1_weight, w2d).view(torch.float4_e2m1fn_x2).transpose(1, 2), 16
        )
        weight_cache["fc1_weight_sf"] = to_cute(fc1_weight_sf.view(torch.float8_e4m3fn), 16)
        weight_cache["fc2_weight"] = to_cute(
            weight_2d_view(fc2_weight, w2d).view(torch.float4_e2m1fn_x2).transpose(1, 2), 16
        )
        weight_cache["fc2_weight_sf"] = to_cute(fc2_weight_sf.view(torch.float8_e4m3fn), 16)
        weight_cache["fc1_alpha"] = to_cute(fc1_alpha, 4)
        weight_cache["fc2_alpha"] = to_cute(fc2_alpha, 4)
        weight_cache["fc1_norm_const"] = to_cute(norm_const, 4)
        weight_cache["wsf_e4"] = wsf_e4

    wsf_e4 = weight_cache["wsf_e4"]
    use_rms = rms_weight is not None
    is_gp = _is_genphase_kernel(bucket.kernel)
    use_t3b_mcast = bool(t3b_lat_mc is not None and use_rms and is_gp)
    ckey = _compile_key(ws, bucket, wsf_e4, use_rms, attn_pf_shifted, use_t3b_mcast)
    rkwargs = dict(
        activation=bv["activation"],
        activation_sf=bv["activation_sf"],
        fc1_weight=weight_cache["fc1_weight"],
        fc1_weight_sf=weight_cache["fc1_weight_sf"],
        fc2_weight=weight_cache["fc2_weight"],
        fc2_weight_sf=weight_cache["fc2_weight_sf"],
        fc1_alpha=weight_cache["fc1_alpha"],
        fc2_alpha=weight_cache["fc2_alpha"],
        fc1_norm_const=weight_cache["fc1_norm_const"],
        output_activation=bv["output_activation"] if output is None else to_cute(output, 32),
        local_workspace=bv["local_workspace"],
        shared_workspace=bv["shared_workspace"],
        stream=_current_cu_stream(),
        topk_indices=bv["topk_indices"],
        topk_scores=bv["topk_scores"],
        peer_rank_ptr_mapper_host=bv["peer_mapper"],
    )
    if _HAS_TMP_BUFFER and not is_gp:
        rkwargs["tmp_buffer"] = bv["tmp_buffer"]
    if use_rms:
        if "rms_weight" not in weight_cache or weight_cache.get("_rms_src") is not rms_weight:
            weight_cache["_rms_src"] = rms_weight
            weight_cache["rms_weight"] = to_cute(rms_weight.detach().contiguous(), 16)
        rkwargs["rms_weight"] = weight_cache["rms_weight"]
        rkwargs["rms_eps"] = cutlass.Float32(1e-5 if rms_eps is None else float(rms_eps))
    if use_t3b_mcast:
        rkwargs["t3b_lat_mc"] = cutlass.Int64(int(t3b_lat_mc))
        rkwargs["t3b_m_own"] = cutlass.Int32(int(num_tokens))
        rkwargs["t3b_tp_rank"] = cutlass.Int32(int(t3b_tp_rank))
    compiled = _COMPILED_KERNELS.get(ckey)
    if compiled is None:
        compiled = _compile_bucket(
            cute_mod, ws, bucket, rkwargs, wsf_e4, use_rms, attn_pf_shifted, use_t3b_mcast, ckey=ckey
        )
        _COMPILED_KERNELS[ckey] = compiled
    compiled(**rkwargs)
    _tr_fn = _DEFERRED_TR_FNS.get(ckey) if use_t3b_mcast else None
    if _tr_fn is not None:
        if post_genphase_cb is not None:
            post_genphase_cb()
        _tr_fn(
            rkwargs["local_workspace"],
            rkwargs["shared_workspace"],
            rkwargs["topk_indices"],
            rkwargs["topk_scores"],
            rkwargs["rms_weight"],
            rkwargs["rms_eps"],
            rkwargs["t3b_lat_mc"],
            rkwargs["t3b_m_own"],
            rkwargs["t3b_tp_rank"],
            rkwargs["stream"],
        )
    return bucket.combine_output[:num_tokens] if output is None else output
