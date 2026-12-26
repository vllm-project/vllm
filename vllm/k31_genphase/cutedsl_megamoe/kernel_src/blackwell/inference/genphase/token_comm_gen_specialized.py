# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Genphase MegaMoE token communication.

The design target is a single cross-rank round trip on the critical path. Both
outbound transfers leave at kernel entry with no routing dependency:

  exchange CTA b   sends this rank's top-k plane to peer b
  pusher CTA p     sends a slice of this rank's tokens to every peer that wants them

Everything after that is local: each exchange CTA turns into a counting-sort
worker for the peer it just talked to and then leaves, one helper CTA folds the W
count rows into per-expert sizes and prefixes, and the helper and the pushers
converge on rewriting the received scale factors into the layout the block-scaled
MMA wants.

The exchange CTAs leave instead of joining that last phase because the dependent
main kernel sizes its grid to fill the device: whatever this component holds comes
out of the main kernel's resident cluster count, so a role releases its SM as soon
as nothing depends on it.

Contrast with ``communication/nvlink_domain/token_comm.py``, which pays three
round trips (size broadcast, metadata push, activation pull) and cannot start the
bulk activation transfer until the second one lands.

Row spaces
----------
Two per-expert row spaces coexist and must not be merged:

  data rows   padded to ``token_padding_block`` (64), indexes gather_index,
              token metadata, the FC1 output pool and therefore FC2's B operand
  sf rows     padded to ``sf_padding_block``, indexes the canonical scale factor
              pool; it is pinned to 128, the row count of one block-scaled SF
              atom, because the refine block and its readiness counter are one
              padding block tall

The main kernel derives both cumulative bases from ``expert_sizes`` alone, so the
bases this component writes must reproduce the scheduler's formula bit for bit.

Payload representations
-----------------------
Activation scale factors exist twice:

  plain_sf_ll            the per-token rows pushed over NVLink as LL words (four
                         SF bytes + call tag each), so no fence or flag gates them
  fc1_sf_ready[expert]   the canonical atom-major pool the MMA reads, counted in
                         refine items so one expert opens without the others

Adaptive route
--------------
Built with ``adaptive_route_experts`` > 0, the caller's plane holds expert ids and the
sending rank maps each to a slot through the layer's route table
(``communication/nvlink_domain/adaptive_route.py``). Both outbound transfers depend on
the slot: the exchange CTAs put slots and per-slot counts on the wire, the pushers pick
their peers by the slot's owner. Each CTA copies the table's leading entries to shared
memory once and maps from there. The exchange and pusher CTAs read the table at different
times and agree on a pick's slot only because the caller never writes the table while a
launch runs (the contract in adaptive_route.py). The exchange CTA that talks to rank 0 also counts the
picks of the forward's live rows; the other W - 1 walk the same plane and count nothing.
Everything behind the wire sees slots only.
"""

import dataclasses
import os
from vllm.k31_genphase import _environment
from typing import ClassVar, Optional, Tuple

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass import pipeline
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64, T
from cutlass.utils.blockscaled_layout import tile_atom_to_shape_SF

from .....api import ImplDesc, KernelComponent, OptionalRequirement, ProblemDesc
from .....communication.nvlink_domain.adaptive_route import AdaptiveRouteMixin
from .....communication.nvlink_domain.symmetric_buffer import SymmetricBufferDevice
from .....communication.token_protocol import TokenSrcMetadata
from .....helpers.expert_operands import check_narrow_token_width
from .....helpers.device_workspace import DeviceWorkspace
from .....helpers.dsl_helpers import smem_exclusive_prefix, spin_wait
from .....helpers.iket_compat import iket
from .....helpers.ptx_helpers import (
    cp_async_bulk_s2g,
    exit,
    red_add_relaxed_sys_s32,
    red_async_add_release_gpu_s32,
    tma_load_1d,
)
from .....helpers.smem_workspace import SmemWorkspace
from .....helpers.utils import ceil_div, padded_expert_rows, round_up
from .....quant_def import QuantKind

from cutlass._mlir.dialects import llvm
from .genphase_tail import GenphaseTail


@cute.jit
def st_relaxed_sys_b64(address: Int64, value: Int64) -> None:
    """Single-copy-atomic 8-byte store: one LL word (value in the low half, call tag in the high half)."""
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.relaxed.sys.global.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def st_relaxed_gpu_b64(address: Int64, value: Int64) -> None:
    """Single-copy-atomic local 8-byte store of one LL word."""
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.relaxed.gpu.global.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def read_globaltimer() -> Int64:
    """Read GPU 64-bit nanosecond global timer (diagnostic only when phase_prof=True)."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=0,
        )
    )


@cute.jit
def st_relaxed_sys_v2_b64(address: Int64, low: Int64, high: Int64) -> None:
    """Two LL words in one 16-byte store; each 8-byte half stays single-copy atomic and carries its own tag."""
    llvm.inline_asm(
        None,
        [address.ir_value(), low.ir_value(), high.ir_value()],
        "st.relaxed.sys.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )


@cute.jit
def _int32_bits_to_float32(bits: Int32) -> cutlass.Float32:
    return cutlass.Float32(llvm.bitcast(T.f32(), bits.ir_value()))


@cute.jit
def poll_ll_word(address: Int64, tag: Int32) -> Int32:
    """Spin until the LL word at ``address`` carries ``tag``; return its value half."""
    pointer = cute.make_ptr(Int64, address, AddressSpace.gmem, assumed_align=8)
    word = cute.arch.load(pointer, Int64, sem="relaxed", scope="sys")
    while Int32(word >> Int64(32)) != tag:
        word = cute.arch.load(pointer, Int64, sem="relaxed", scope="sys")
    return Int32(word & Int64(0xFFFFFFFF))


@cute.jit
def load_ll_word(address: Int64) -> Int64:
    """One strong load of a whole LL word (tag and value), without waiting on the tag."""
    pointer = cute.make_ptr(Int64, address, AddressSpace.gmem, assumed_align=8)
    return cute.arch.load(pointer, Int64, sem="relaxed", scope="sys")


@cute.jit
def poll_ll_words(words: cute.Tensor, addresses: cute.Tensor, count: int, tag: Int32) -> None:
    """Batched ``poll_ll_word``: ``words[i]`` already holds a first load of ``addresses[i]``
    (or a word carrying ``tag`` for slots that need no load). Every word whose tag is
    still stale is reloaded together, round after round, so words that are already
    present cost one shared round trip instead of one each."""
    stale = cutlass.Boolean(False)
    for i in cutlass.range_constexpr(count):
        stale = stale | (Int32(words[i] >> Int64(32)) != tag)
    while stale:
        for i in cutlass.range_constexpr(count):
            if Int32(words[i] >> Int64(32)) != tag:
                words[i] = load_ll_word(addresses[i])
        stale = cutlass.Boolean(False)
        for i in cutlass.range_constexpr(count):
            stale = stale | (Int32(words[i] >> Int64(32)) != tag)


@cute.jit
def _first_matching_lane(predicate: cutlass.Boolean) -> Int32:
    """Lowest lane whose predicate holds, or -1 when none does.

    A local copy of the scheduler's primitive; it belongs beside the other warp
    helpers rather than in either caller, but moving it is a separate change.
    """
    ballot = Int32(cute.arch.vote_ballot_sync(predicate))
    first_lane = Int32(-1)
    if ballot != Int32(0):
        lowest_set_bit = ballot & (-ballot)
        first_lane = Int32(cute.arch.popc(lowest_set_bit - Int32(1)))
    return first_lane


@cute.jit
def _warp_inclusive_sum(value: Int32, lane_idx: Int32) -> Int32:
    """Inclusive prefix sum of one value per lane, across a whole warp.

    The out-of-range shuffle on the first steps is harmless: a lane below the
    step does not add what it read. Another local copy of a scheduler primitive,
    for the same reason as ``_first_matching_lane``.
    """
    inclusive = value
    for step_log in cutlass.range_constexpr(5):
        step = Int32(1 << step_log)
        previous = Int32(cute.arch.shuffle_sync(inclusive, lane_idx - step))
        if lane_idx >= step:
            inclusive = inclusive + previous
    return inclusive


@dataclasses.dataclass(frozen=True)
class GenphaseTokenCommArgs:
    """Caller-owned tensors the communication kernel reads.

    These are inputs only. Everything the component produces lives in the
    ``DeviceWorkspace`` so that the dependent main kernel can find it by region
    name without threading extra pointers through its launch.

    ``activation`` and ``activation_sf`` must already carry the padded row stride
    the component advertises (``plain_activation_row_elements`` and
    ``plain_activation_sf_row_elements``). Bulk copies move whole padded rows, so
    a tightly packed caller tensor would be read past its last row.
    """

    topk_indices: cute.Tensor  # (max_tokens_per_rank, topk), Int32 or Int64
    topk_scores: Optional[cute.Tensor]  # (max_tokens_per_rank, topk), Float32
    activation: cute.Tensor  # (max_tokens_per_rank, hidden), padded row stride
    activation_sf: cute.Tensor  # (max_tokens_per_rank, hidden / sf_vec_size), padded row stride
    # iff adaptive_route_experts > 0: the device addresses of the layer's packed route table row, its statistics row
    # (float32 per expert), forward count (int64), recording flag (int32) and live-row word (int32), then the forward's
    # token rows and whether this is the forward's first call (Int32 each); communication/nvlink_domain/adaptive_route.py
    adaptive_route: Optional[tuple] = None


class GenphaseTokenComm(AdaptiveRouteMixin, KernelComponent):
    """One-round-trip token dispatch for generation-phase MegaMoE.

    Owns a standalone kernel launch. ``griddepcontrol_launch_dependents`` fires at
    entry so the dependent main kernel becomes eligible immediately and streams
    weights while the payload is still in flight; the two kernels are expected to
    be co-resident, which the host must budget SMs for.
    """

    threads_per_cta: ClassVar[int] = 256
    # Route rounds whose LL words one sort thread loads before testing any tag
    # (bounds the registers the batched poll holds for very large route planes).
    sort_poll_chunk: ClassVar[int] = 8
    # CTA-cluster width of the launch. No role here needs cluster-scoped anything;
    # this only changes placement, so the grid is padded up to a whole cluster and
    # the surplus CTAs leave at entry.
    launch_cluster_width: ClassVar[int] = 2
    refine_warps_per_group: ClassVar[int] = 4
    gather_index_tail_slack: ClassVar[int] = 256
    default_smem_limit_bytes: ClassVar[int] = 227 * 1024
    # highest bit 1 -> invalid
    load_bin_count: ClassVar[int] = 32
    # Per-warp payload staging depth. Two slots keep a second row in flight while
    # the first is being read out of SMEM, which matters because the wire is the
    # long pole; the slot index and mbarrier phase stay compile-time constants
    # because the token loop is fully unrolled.
    pusher_pipeline_depth: ClassVar[int] = 2
    # Set by a kernel built with the adaptive route and the standalone top-k reduce: the region of its self-validating
    # combine plane. A pick the route drops for a malformed table entry gets no producer, so the exchange that counts
    # the picks stores that pick's cell as the encoded zero the reduce reads as a finished zero term.
    dropped_pick_cells_region: ClassVar[Optional[str]] = None
    # Named barrier ids the refine groups synchronize on. Barrier 0 belongs to the
    # block-wide `sync_threads`, so the groups start at 1.
    refine_barrier_base: ClassVar[int] = 1
    # Row-stride padding for the two linear payload planes and the top-k inbox
    # slabs. Sixteen bytes is `cp.async.bulk`'s address and length granularity,
    # which is the only reason this padding exists, so it is a constant rather
    # than a knob: nothing here benefits from a wider stride (the bank-conflict
    # skew in `refine_staging_row_stride` uses its own 128), and at sixteen the
    # padding is a no-op for any hidden extent that already fills whole atoms.
    # It must be known at construction because `register_device_workspace` sizes
    # the symmetric payload regions from it, before any caller tensor exists --
    # which is why it cannot simply be read off `args.activation`. If a caller
    # ever needs a wider stride, relax the equality check in `launch` to "a
    # multiple of sixteen, no smaller than the logical extent" rather than
    # reintroducing a descriptor field the two sides have to agree on.
    plain_row_byte_alignment: ClassVar[int] = 16

    # Symmetric regions: peers write into these through the peer pointer mapper.
    topk_index_inbox_region: ClassVar[str] = "genphase.token_comm.topk_index_inbox"
    topk_score_inbox_region: ClassVar[str] = "genphase.token_comm.topk_score_inbox"
    plain_activation_region: ClassVar[str] = "genphase.token_comm.plain_activation"
    plain_activation_sf_region: ClassVar[str] = "genphase.token_comm.plain_activation_sf"
    token_data_ready_region: ClassVar[str] = "genphase.token_comm.token_data_ready"
    token_sf_plain_ready_region: ClassVar[str] = "genphase.token_comm.token_sf_plain_ready"
    count_ll_inbox_region: ClassVar[str] = "genphase.token_comm.count_ll_inbox"
    plain_sf_ll_region: ClassVar[str] = "genphase.token_comm.plain_sf_ll"
    refine_row_source_ll_region: ClassVar[str] = "genphase.token_comm.refine_row_source_ll"

    # Local regions: produced and consumed on this rank only.
    expert_sizes_region: ClassVar[str] = "genphase.token_comm.expert_sizes"
    sizes_ready_region: ClassVar[str] = "genphase.token_comm.sizes_ready"
    source_expert_base_region: ClassVar[str] = "genphase.token_comm.source_expert_base"
    slot_to_expert_region: ClassVar[str] = "genphase.token_comm.slot_to_expert"
    expert_sizes_by_slot_region: ClassVar[str] = "genphase.token_comm.expert_sizes_by_slot"
    data_expert_base_region: ClassVar[str] = "genphase.token_comm.data_expert_base"
    sf_expert_base_region: ClassVar[str] = "genphase.token_comm.sf_expert_base"
    refine_block_base_region: ClassVar[str] = "genphase.token_comm.refine_block_base"
    refine_block_total_region: ClassVar[str] = "genphase.token_comm.refine_block_total"
    prefix_ready_region: ClassVar[str] = "genphase.token_comm.prefix_ready"
    token_src_metadata_region: ClassVar[str] = "genphase.token_comm.token_src_metadata"
    gather_index_region: ClassVar[str] = "genphase.token_comm.gather_index"
    fc1_topk_scores_region: ClassVar[str] = "genphase.token_comm.fc1_topk_scores"
    metadata_ready_region: ClassVar[str] = "genphase.token_comm.metadata_ready"
    canonical_activation_sf_region: ClassVar[str] = "genphase.token_comm.canonical_activation_sf"
    fc1_sf_ready_region: ClassVar[str] = "genphase.token_comm.fc1_sf_ready"
    refine_work_counter_region: ClassVar[str] = "genphase.token_comm.refine_work_counter"
    # [0] calls of this kernel completed, [1] CTA arrivals of the running one. Each call waits at
    # entry until the main kernel's tail of the previous call has run (epoch == [0]).
    call_sync_region: ClassVar[str] = "genphase.token_comm.call_sync"
    # Data-pusher CTAs whose bulk writes have completed; the single publisher waits for all.
    pushers_done_region: ClassVar[str] = "genphase.token_comm.pushers_done"

    # SMEM regions, grouped into mutually exclusive role lifetimes.
    exchange_mbarrier_region: ClassVar[str] = "genphase.token_comm.smem.exchange_mbarrier"
    pusher_mbarrier_region: ClassVar[str] = "genphase.token_comm.smem.pusher_mbarrier"
    exchange_topk_stage_region: ClassVar[str] = "genphase.token_comm.smem.exchange_topk"
    exchange_score_stage_region: ClassVar[str] = "genphase.token_comm.smem.exchange_score"
    sort_histogram_region: ClassVar[str] = "genphase.token_comm.smem.sort_histogram"
    sort_prefix_region: ClassVar[str] = "genphase.token_comm.smem.sort_prefix"
    sort_warp_totals_region: ClassVar[str] = "genphase.token_comm.smem.sort_warp_totals"
    exchange_histogram_region: ClassVar[str] = "genphase.token_comm.smem.exchange_histogram"
    exchange_route_table_region: ClassVar[str] = "genphase.token_comm.smem.exchange_route_table"
    pusher_route_table_region: ClassVar[str] = "genphase.token_comm.smem.pusher_route_table"
    # Route words carry (local expert << 16 | offset in the source segment); this
    # marker, above any packed word, is a route the destination does not own.
    route_word_invalid: ClassVar[int] = 0x7FFFFFFF
    helper_count_matrix_region: ClassVar[str] = "genphase.token_comm.smem.helper_count_matrix"
    helper_totals_region: ClassVar[str] = "genphase.token_comm.smem.helper_totals"
    helper_scan_input_region: ClassVar[str] = "genphase.token_comm.smem.helper_scan_input"
    helper_prefix_region: ClassVar[str] = "genphase.token_comm.smem.helper_prefix"
    helper_warp_totals_region: ClassVar[str] = "genphase.token_comm.smem.helper_warp_totals"
    helper_slot_to_expert_region: ClassVar[str] = "genphase.token_comm.smem.helper_slot_to_expert"
    helper_totals_by_slot_region: ClassVar[str] = "genphase.token_comm.smem.helper_totals_by_slot"
    helper_load_bin_region: ClassVar[str] = "genphase.token_comm.smem.helper_load_bin"
    pusher_data_stage_region: ClassVar[str] = "genphase.token_comm.smem.pusher_data"
    pusher_sf_stage_region: ClassVar[str] = "genphase.token_comm.smem.pusher_sf"
    refine_mbarrier_region: ClassVar[str] = "genphase.token_comm.smem.refine_mbarrier"
    refine_claim_region: ClassVar[str] = "genphase.token_comm.smem.refine_claim"
    refine_expert_table_region: ClassVar[str] = "genphase.token_comm.smem.refine_expert_table"
    refine_staging_region: ClassVar[str] = "genphase.token_comm.smem.refine_staging"
    refine_row_source_region: ClassVar[str] = "genphase.token_comm.smem.refine_row_source"
    refine_output_region: ClassVar[str] = "genphase.token_comm.smem.refine_output"

    # Fields of `refine_claim`. A claim carries everything its block implies, so
    # the block body never re-derives which expert it landed in.
    refine_claim_block: ClassVar[int] = 0
    refine_claim_data_row: ClassVar[int] = 1
    refine_claim_sf_row: ClassVar[int] = 2
    refine_claim_live_rows: ClassVar[int] = 3
    refine_claim_fields: ClassVar[int] = 4

    # Rows of `refine_expert_table`, staged once per CTA before the claim loop.
    refine_table_block_base: ClassVar[int] = 0
    refine_table_expert_size: ClassVar[int] = 1
    refine_table_data_base: ClassVar[int] = 2
    refine_table_sf_base: ClassVar[int] = 3
    refine_table_rows: ClassVar[int] = 4

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "world_size": int,
            "expert_count": int,
            "topk": int,
            "max_tokens_per_rank": int,
            "hidden_size": int,
            "quant_kind": str,
            "topk_index_dtype": type,
            "apply_topk_at_fc1": bool,
            "batch_invariant": OptionalRequirement(bool),
            # Columns of one input token row, when the tokens are narrower than hidden_size. The scale transport
            # keeps the weight's width: the scales of the columns the tokens do not have are the padding of the
            # caller's 16-byte scale rows, which must hold finite scales.
            "activation_hidden_size": OptionalRequirement(int),
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            "token_padding_block": int,
            "sf_padding_block": int,
            "pusher_cta_count": int,
            "refine_participant_groups": int,
            "refine_output_stages": int,
            "smem_limit_bytes": OptionalRequirement(int),
            "sf_plain_transport": OptionalRequirement(bool),
            # > 0: the caller's ids are this many experts' ids, mapped to slots (and counted) on the sending rank by
            # the adaptive route (communication/nvlink_domain/adaptive_route.py). 0 (the default) reads them as slot ids.
            "adaptive_route_experts": OptionalRequirement(int),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)

        self.adaptive_route_experts = int(impl_desc.get("adaptive_route_experts", 0) or 0)
        self.world_size = problem_desc["world_size"]
        # Reads (never registers) the kernel tail's epoch and done-signal regions.
        self._tail = GenphaseTail(world_size=self.world_size)
        self.expert_count = problem_desc["expert_count"]
        self.topk = problem_desc["topk"]
        self.max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        self.hidden_size = problem_desc["hidden_size"]
        # hidden_size is the K extent of the FC1 weight. The input tokens may be narrower: they are pushed and held
        # by their own width, and the FC1 gather reads the missing columns as zeros.
        self.activation_hidden_size = problem_desc.get("activation_hidden_size", self.hidden_size)
        self.quant_kind = QuantKind(problem_desc["quant_kind"])
        self.topk_index_dtype = problem_desc["topk_index_dtype"]
        self.apply_topk_at_fc1 = problem_desc["apply_topk_at_fc1"]
        self.batch_invariant = problem_desc.get("batch_invariant", False)

        self.token_padding_block = impl_desc["token_padding_block"]
        self.sf_padding_block = impl_desc["sf_padding_block"]
        self.pusher_cta_count = impl_desc["pusher_cta_count"]
        if not 0 < self.sf_pusher_cta_count < self.pusher_cta_count:
            # The first sf_pusher_cta_count pushers carry the scale factors and the rest the data: with either
            # role empty its ready flag never reaches its target (or, at zero, is not waited on at all).
            raise ValueError(
                f"GenPhase needs 0 < sf_pusher_cta_count < pusher_cta_count, got {self.sf_pusher_cta_count} "
                f"scale-factor pushers of {self.pusher_cta_count}."
            )
        self.refine_participant_groups = impl_desc["refine_participant_groups"]
        self.refine_output_stages = impl_desc["refine_output_stages"]
        self.smem_limit_bytes = impl_desc.get("smem_limit_bytes", self.default_smem_limit_bytes)
        # Scale factors as a bulk-copied plane gated by a flag (the refine then waits for the metadata
        # and the flag) instead of tagged LL words; faster where the SF rows are wide and the token count high.
        self.sf_plain_transport = impl_desc.get("sf_plain_transport", False)
        self.ready_counters_never_reset = (
            bool(self.no_tail_sync)
            and (not impl_desc.get("reduce_topk_in_kernel", False))
            and (not self.batch_invariant)
        )

        self._validate_configuration()
        # The exchange stages the caller's whole top-k plane (and scores) in SMEM next
        # to its per-expert count tables. When a large `max_tokens_per_rank * topk`
        # does not leave room for the tables too, it reads the scores, then also the
        # indices, straight from global memory instead of rejecting the problem --
        # but only where the plan without the tables (the plain staged exchange)
        # fits, so the envelope grows to exactly what the staged plan alone accepts.
        self.exchange_stages_topk_indices = True
        self.exchange_stages_topk_scores = self.apply_topk_at_fc1
        self.exchange_count_tables_in_plan = False
        self.adaptive_stages_shares = False
        self._build_smem_workspace()
        self.exchange_count_tables_in_plan = True
        # Batch-invariant callers may pass slices with only element alignment. Read
        # exactly T * topk entries with the direct plan, including for a one-token
        # batch where either plane can end inside a 16-byte bulk-copy granule.
        plans = ((False, False),) if self.batch_invariant else ((True, True), (True, False), (False, False))
        for stage_indices, stage_scores in plans:
            self.exchange_stages_topk_indices = stage_indices
            self.exchange_stages_topk_scores = stage_scores and self.apply_topk_at_fc1
            try:
                self.adaptive_stages_shares = False
                base_ws = self._build_smem_workspace()
                if self.adaptive_route_experts > 0:
                    # Also stage cumulative_shares in SMEM whenever it does not raise peak SMEM above the base layout.
                    self.adaptive_stages_shares = True
                    try:
                        shares_ws = self._build_smem_workspace()
                    except ValueError:
                        shares_ws = None
                    if shares_ws is not None and shares_ws.total_bytes <= base_ws.total_bytes:
                        self._smem_workspace = shares_ws
                    else:
                        self.adaptive_stages_shares = False
                        self._smem_workspace = base_ws
                else:
                    self._smem_workspace = base_ws
                break
            except ValueError:
                if not stage_indices:
                    raise

    def _validate_configuration(self) -> None:
        positive_fields = (
            "world_size",
            "expert_count",
            "topk",
            "max_tokens_per_rank",
            "hidden_size",
            "token_padding_block",
            "sf_padding_block",
            "pusher_cta_count",
            "refine_participant_groups",
            "refine_output_stages",
            "smem_limit_bytes",
        )
        for field_name in positive_fields:
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive, got {getattr(self, field_name)}.")

        if self.expert_count % self.world_size != 0:
            raise ValueError(
                f"expert_count must be divisible by world_size, got {self.expert_count} and {self.world_size}."
            )
        if self.expert_count > 16384:
            raise NotImplementedError("Genphase token comm supports at most 16384 global experts.")
        if self.topk > self.expert_count:
            raise ValueError(f"topk must not exceed expert_count, got {self.topk} and {self.expert_count}.")
        if not 0 <= self.adaptive_route_experts <= self.expert_count:
            raise ValueError("An adaptive route maps at most as many experts as there are slots.")
        TokenSrcMetadata.validate_routing_capacity(
            world_size=self.world_size, topk=self.topk, max_tokens_per_rank=self.max_tokens_per_rank
        )
        if self.max_tokens_per_rank > 1024:
            raise ValueError(
                f"Genphase token comm requires max_tokens_per_rank <= 1024, got {self.max_tokens_per_rank}."
            )
        if self.topk_index_dtype not in (cutlass.Int32, cutlass.Int64):
            raise ValueError(f"topk_index_dtype must be Int32 or Int64, got {self.topk_index_dtype}.")

        if self.sf_padding_block != 128:
            raise ValueError(f"sf_padding_block must be the 128-row SF atom, got {self.sf_padding_block}.")
        if self.sf_padding_block % self.token_padding_block != 0:
            raise ValueError("sf_padding_block must be divisible by token_padding_block.")

        # One SF value covers sf_vec_size activation elements and one atom spans
        # four of them along K, so the hidden extent has to fill whole atoms.
        elements_per_sf_atom = self.quant_kind.sf_vec_size * 4
        if self.hidden_size % elements_per_sf_atom != 0:
            raise ValueError(f"{self.quant_kind} requires hidden_size divisible by {elements_per_sf_atom}.")
        if not 0 < self.activation_hidden_size <= self.hidden_size:
            raise ValueError(
                f"activation_hidden_size must be in (0, hidden_size={self.hidden_size}], got "
                f"{self.activation_hidden_size}."
            )
        # A token row holds whole scale vectors and, like the fused kernels' rows, whole 64-element blocks.
        activation_element_block = max(64, self.quant_kind.sf_vec_size)
        if self.activation_hidden_size % activation_element_block != 0:
            raise ValueError(
                f"{self.quant_kind} requires an activation row divisible by {activation_element_block}."
            )
        # The caller's scale rows are read at the weight's padded width.
        check_narrow_token_width(
            activation_hidden_size=self.activation_hidden_size,
            hidden_size=self.hidden_size,
            sf_vec_size=self.quant_kind.sf_vec_size,
        )

        # The caller's top-k plane is exactly `routes_per_rank` elements with no
        # slack, so the bulk copy that stages it has to land on that boundary
        # rather than rounding up into memory we do not own.
        topk_plane_bytes = self.routes_per_rank * int(self.topk_index_dtype.width) // 8
        if not self.batch_invariant and topk_plane_bytes % 16 != 0:
            raise ValueError(
                f"max_tokens_per_rank * topk * sizeof({self.topk_index_dtype}) must be a multiple of 16 bytes, "
                f"got {topk_plane_bytes}."
            )
        if self.routes_per_rank > 65536:
            raise ValueError(
                f"{self.routes_per_rank} routes per rank exceed the 16-bit offset field of the route words."
            )
        if not self.batch_invariant and self.apply_topk_at_fc1 and (self.routes_per_rank * 4) % 16 != 0:
            raise ValueError(
                f"max_tokens_per_rank * topk * 4 must be a multiple of 16 bytes for the score plane, "
                f"got {self.routes_per_rank * 4}."
            )
        # Each refine group claims and finishes blocks on its own, so it must own
        # whole warps: the group's named barrier id is warp-uniform only if no warp
        # straddles two groups, and `bar.sync` is implicitly aligned.
        refine_threads = self.refine_participant_groups * self.refine_warps_per_group * 32
        if refine_threads != self.threads_per_cta:
            raise ValueError(
                f"{self.refine_participant_groups} refine groups of "
                f"{self.refine_warps_per_group} warps cover {refine_threads} threads, "
                f"which must equal the {self.threads_per_cta}-thread block."
            )
        # One thread stages one row of a 128-row block.
        if self.refine_warps_per_group * 32 != 128:
            raise ValueError("A refine group must be exactly four warps so one thread owns one row.")
        # The staging load reads a run-aligned row straight out of the linear
        # plane, so the plane's row has to be at least that wide. Both extents
        # round the same value up to sixteen, from a payload alignment and from an
        # atom count respectively; this catches the two drifting apart.
        if self.plain_activation_sf_row_elements < self.refine_row_columns:
            raise ValueError(
                f"the linear scale-factor row covers {self.plain_activation_sf_row_elements} columns, "
                f"short of the {self.refine_row_columns} the staging load reads."
            )
        if self.refine_staging_row_stride < self.refine_staging_row_bytes:
            raise ValueError(
                f"the staging row stride {self.refine_staging_row_stride} is short of the "
                f"{self.refine_staging_row_bytes} bytes one refine item stages."
            )
        if self.refine_barrier_base + self.refine_participant_groups > 16:
            raise ValueError(
                f"{self.refine_participant_groups} refine groups starting at barrier "
                f"{self.refine_barrier_base} exceed the 16 CTA barriers."
            )

    # ------------------------------------------------------------------
    # Static geometry
    # ------------------------------------------------------------------

    @property
    def experts_per_rank(self) -> int:
        return self.expert_count // self.world_size

    @property
    def local_expert_bucket_count(self) -> int:
        """Histogram bucket count, padded because the CTA-wide scan reads four at a time."""
        return round_up(self.experts_per_rank, 4)

    @property
    def invalid_expert_marker(self) -> int:
        """Wire value for a route no rank owns.

        ``expert_count`` is outside every rank's local range, so the receiver's
        "is this mine" test sends it to the trash bucket without a second rule.
        """
        return self.expert_count

    @property
    def trash_bucket_index(self) -> int:
        return self.local_expert_bucket_count

    @property
    def histogram_bucket_count(self) -> int:
        return self.local_expert_bucket_count + 1

    @property
    def ranks_experts_in_warp(self) -> bool:
        """Whether the load ranking fits one warp at one lane per expert."""
        return self.local_expert_bucket_count <= 32

    @property
    def routes_per_rank(self) -> int:
        return self.max_tokens_per_rank * self.topk

    @property
    def topk_slab_elements(self) -> int:
        """Per-source-rank inbox slab, padded so every slab base is bulk-copy aligned."""
        return int(round_up(self.routes_per_rank, self.plain_row_byte_alignment // 4))

    @property
    def activation_dtype(self) -> type:
        return self.quant_kind.activation_dtype

    @property
    def activation_sf_dtype(self) -> type:
        return self.quant_kind.sf_dtype

    @property
    def hidden_sf(self) -> int:
        return self.hidden_size // self.quant_kind.sf_vec_size

    def _padded_row_elements(self, elements: int, dtype: type) -> int:
        elements_per_alignment = self.plain_row_byte_alignment * 8 // int(dtype.width)
        return int(round_up(elements, elements_per_alignment))

    @property
    def plain_activation_row_elements(self) -> int:
        return self._padded_row_elements(self.activation_hidden_size, self.activation_dtype)

    @property
    def plain_activation_sf_row_elements(self) -> int:
        """``Pg``: the linear SF plane's row stride."""
        return self._padded_row_elements(self.hidden_sf, self.activation_sf_dtype)

    @property
    def pusher_warp_count(self) -> int:
        return self.threads_per_cta // 32

    @property
    def pusher_global_warp_count(self) -> int:
        return self.pusher_cta_count * self.pusher_warp_count

    @property
    def pusher_tokens_per_warp(self) -> int:
        """Tokens one warp is responsible for pushing, across both payload passes."""
        return int(ceil_div(self.max_tokens_per_rank, self.pusher_global_warp_count))

    @property
    def destination_mask_words(self) -> int:
        """Words one token's destination bitmask occupies, at one bit per peer."""
        return int(ceil_div(self.world_size, 32))

    @property
    def topk_lane_rounds(self) -> int:
        """Passes a warp needs for one token's top-k slots, at one slot per lane."""
        return int(ceil_div(self.topk, 32))

    @property
    def refine_staging_row_stride(self) -> int:
        """Byte stride between staging rows.

        128 bytes is exactly the 32 shared-memory banks, so the skew rotates each
        successive row by four banks. A lane reads sixteen bytes, the warp is
        served in four phases of eight lanes, and eight lanes four banks apart
        cover all thirty-two -- conflict-free.
        """
        if self.sf_plain_transport:
            return int(round_up(self.hidden_sf, 128)) + 16
        return int(round_up(self.refine_staging_row_bytes, 128)) + 16

    @property
    def refine_staging_group_stride(self) -> int:
        return 128 * self.refine_staging_row_stride

    @property
    def refine_atoms_per_stage(self) -> int:
        """Atoms flushed per bulk store; four keeps the 16-byte value mode whole."""
        return 4

    @property
    def refine_output_stage_elements(self) -> int:
        return self.refine_atoms_per_stage * 512

    @property
    def refine_run_columns(self) -> int:
        """Scale-factor columns one run covers: four per atom, four atoms."""
        return 4 * self.refine_atoms_per_stage

    @property
    def refine_total_atoms(self) -> int:
        """Atoms along one row. One atom spans four columns, and the hidden extent
        is required to fill whole atoms, so this is always exact."""
        return self.hidden_sf // 4

    @property
    def refine_run_count(self) -> int:
        """Runs per row, rounded up.

        The atom count need not be a multiple of the four atoms a run builds, so
        the last run is partial. It still reads and builds a whole run -- the extra
        columns live in the staging row's padding -- and only its live atoms are
        stored.
        """
        return int(ceil_div(self.refine_total_atoms, self.refine_atoms_per_stage))

    @property
    def refine_row_columns(self) -> int:
        """Padded column extent the runs traverse, so runs tile the row exactly."""
        return self.refine_run_count * self.refine_run_columns

    # Runs one refine work item covers. A block is split into column parts so that
    # the otherwise idle groups share its serial run loop (see profiles/NOTES.md).
    refine_item_runs: ClassVar[int] = 7

    @property
    def refine_parts_per_block(self) -> int:
        """Column parts per 128-row block; ``fc1_sf_ready`` counts parts (one per block on the plain plane)."""
        if self.sf_plain_transport:
            return 1
        return int(ceil_div(self.refine_run_count, self.refine_item_runs))

    @property
    def refine_staging_row_bytes(self) -> int:
        """Bytes of one staging row: a whole plain row, or one item's LL words."""
        if self.sf_plain_transport:
            return self.refine_row_columns * int(self.activation_sf_dtype.width) // 8
        return self.refine_ll_item_bytes

    # Scale factors travel as LL words: four SF bytes (one atom's word of one row)
    # in the low half, the call tag in the high half. A row's live words are its
    # atoms; the inbox row is padded to whole runs so a run-granular staging load
    # stays inside it, and the padding words are never written or checked.
    @property
    def sf_ll_live_words(self) -> int:
        return self.refine_total_atoms

    @property
    def sf_ll_row_words(self) -> int:
        return self.refine_run_count * self.refine_atoms_per_stage

    @property
    def sf_ll_words_per_lane(self) -> int:
        return int(ceil_div(self.sf_ll_live_words, 32))

    @property
    def sf_ll_live_pairs(self) -> int:
        """16-byte (two-word) units of a row's live words; the atom count is even."""
        return int(ceil_div(self.sf_ll_live_words, 2))

    @property
    def sf_ll_pairs_per_lane(self) -> int:
        return int(ceil_div(self.sf_ll_live_pairs, 32))

    @property
    def refine_ll_item_bytes(self) -> int:
        """LL bytes one work item stages per row: its runs' words."""
        return min(self.refine_item_runs, self.refine_run_count) * self.refine_atoms_per_stage * 8

    def worst_case_padded_rows(self, block: int) -> int:
        """Tight bound on ``sum_e round_up(size_e, block)`` for this rank's experts.

        Two bounds apply and the smaller wins: every expert wastes at most one
        block beyond its own routes, and no expert can hold more routes than the
        whole source token population.
        """
        source_token_capacity = self.world_size * self.max_tokens_per_rank
        routes_per_source_token = min(self.topk, self.experts_per_rank)
        route_capacity = source_token_capacity * routes_per_source_token
        active_expert_capacity = min(self.experts_per_rank, route_capacity)
        route_budget_blocks = active_expert_capacity + (route_capacity - active_expert_capacity) // block
        expert_bound_blocks = active_expert_capacity * int(ceil_div(source_token_capacity, block))
        return min(route_budget_blocks, expert_bound_blocks) * block

    @property
    def worst_case_data_rows(self) -> int:
        return self.worst_case_padded_rows(self.token_padding_block)

    @property
    def worst_case_sf_rows(self) -> int:
        return self.worst_case_padded_rows(self.sf_padding_block)

    @property
    def worst_case_refine_blocks(self) -> int:
        return self.worst_case_sf_rows // self.sf_padding_block

    # ------------------------------------------------------------------
    # Grid layout
    # ------------------------------------------------------------------

    @property
    def use_compact_exchange(self) -> bool:
        return (
            bool(self.compact_exchange)
            and not self.batch_invariant
            and self.adaptive_route_experts == 0
            and not self.apply_topk_at_fc1
            and self.max_tokens_per_rank <= 255
            and self.routes_per_rank <= 4095
            and self.experts_per_rank <= 32
        )

    @property
    def use_par_sort(self) -> bool:
        return bool(self.par_sort) and self.use_compact_exchange

    @property
    def packed_count_words(self) -> int:
        return ceil_div(self.local_expert_bucket_count, 4)

    @property
    def effective_peers_per_exchange_cta(self) -> int:
        return max(1, min(int(self.peers_per_exchange_cta), self.world_size, self.threads_per_cta))

    @property
    def exchange_cta_count(self) -> int:
        return ceil_div(self.world_size, self.effective_peers_per_exchange_cta)

    @property
    def helper_cta_index(self) -> int:
        return self.exchange_cta_count

    @property
    def pusher_cta_begin(self) -> int:
        return self.exchange_cta_count + 1

    @property
    def grid_cta_count(self) -> int:
        return self.exchange_cta_count + 1 + self.pusher_cta_count

    @property
    def launch_cluster_count(self) -> int:
        return ceil_div(self.grid_cta_count, self.launch_cluster_width)

    @property
    def sizes_ready_target(self) -> int:
        """Publishers of ``sizes_ready``, each adding one: a single helper CTA folds the per-rank counts."""
        return 1

    @property
    def metadata_ready_target(self) -> int:
        return self.world_size

    # Pusher CTAs that carry only the scale-factor plane. Their system fence then
    # covers a few hundred KB instead of the whole activation payload, so the SF
    # flag -- which gates the refine -- lands well before the data flag.
    sf_pusher_cta_count: ClassVar[int] = int(_environment.get("MEGA_GENPHASE_SF_PUSHERS", "8"))

    # MEGA_GENPHASE_PDL_FIRST >= 1: this kernel (the first kernel of a call) is launched as a programmatic
    # dependent of whatever precedes it on the stream and waits for that kernel at entry, so back-to-back calls
    # pay no stream-serialization gap between one call's last kernel and the next call's first.
    pdl_first: ClassVar[bool] = int(_environment.get("MEGA_GENPHASE_PDL_FIRST", "0")) >= 1
    # 2D-parallel helper count-inbox polling across all 256 threads (avoids 256-reg spill at world_size=64).
    helper_2d_poll: ClassVar[bool] = _environment.get("MEGA_GENPHASE_HELPER_2D", "0") == "1"
    # Number of peer ranks handled by each exchange+sort CTA (1=default; 4 cuts EP64 grid 78 -> 29 CTAs!).
    peers_per_exchange_cta: ClassVar[int] = int(_environment.get("MEGA_GENPHASE_EXCHANGE_PEERS", "1"))
    # Compact MNNVL route exchange + 4x-packed uint8 count inbox (default-off; 64x fewer MNNVL route packets!).
    compact_exchange: ClassVar[bool] = _environment.get("MEGA_GENPHASE_COMPACT_EXCHANGE", "0") == "1"
    # Pre-prefix parallel multi-peer compact sort (polls counts+routes into regs behind helper; default-off).
    par_sort: ClassVar[bool] = _environment.get("MEGA_GENPHASE_PAR_SORT", "0") == "1"
    # 3-warp parallel helper prefix + 256-thread warp-shuffle source_segment_bases (default-off).
    fast_helper: ClassVar[bool] = _environment.get("MEGA_GENPHASE_FAST_HELPER", "0") == "1"
    # Opt-in: let first K idle exchange CTAs assist _run_refine after sort (default 0 = off).
    ex_refine_ctas: ClassVar[int] = int(_environment.get("MEGA_GENPHASE_EX_REFINE", "0"))
    sort_peer_counts_region: ClassVar[str] = "genphase.token_comm.smem.sort_peer_counts"
    sort_multi_base_region: ClassVar[str] = "genphase.token_comm.smem.sort_multi_base"
    # Stripe tokens across pusher CTAs so M=8/16 uses all pusher SM TMA engines in parallel (default-off).
    pusher_stripe_ctas: ClassVar[bool] = _environment.get("MEGA_GENPHASE_PUSHER_STRIPE", "0") == "1"
    # Diagnostic %globaltimer phase profiler (compile-time const_expr; 0 instructions when False).
    phase_prof: ClassVar[bool] = _environment.get("MEGA_GENPHASE_PHASE_PROF", "0") == "1"
    # Opt-in (default-off): publish token_data_ready from data pusher 0 instead of waiting on SF pusher 0.
    early_payload_publish: ClassVar[bool] = (
        _environment.get("MEGA_GENPHASE_EARLY_PUB", _environment.get("TLLM_K31_L6_TC_EARLY_PUB", "0")).strip() == "1"
    )
    no_tail_sync: ClassVar[bool] = _environment.get("MEGA_GENPHASE_NO_TAIL_SYNC", "0").strip() == "1"
    active_peer_bitscan: ClassVar[bool] = _environment.get("MEGA_GENPHASE_PEER_BITSCAN", "0").strip() == "1"
    ring_rotate_peers: ClassVar[bool] = _environment.get("MEGA_GENPHASE_RING_ROTATE", "0").strip() == "1"
    single_pass_exchange: ClassVar[bool] = _environment.get("MEGA_GENPHASE_SINGLE_PASS_EXCH", "0").strip() == "1"
    peer_split_pushers: ClassVar[bool] = _environment.get("MEGA_GENPHASE_PEER_SPLIT", "0").strip() == "1"
    sf_plain_single_publish: ClassVar[bool] = _environment.get("MEGA_GENPHASE_SF_AGG", "0").strip() == "1"
    sf_plain_early_refine: ClassVar[bool] = _environment.get("MEGA_GENPHASE_SF_EARLY_REFINE", "0").strip() == "1"
    pushers_first: ClassVar[bool] = _environment.get("MEGA_GENPHASE_PUSHERS_FIRST", "0").strip() == "1"
    sf_pushers_done_region: ClassVar[str] = "genphase.token_comm.sf_pushers_done"
    source_route_totals_region: ClassVar[str] = "genphase.token_comm.local.source_route_totals"
    phase_prof_region: ClassVar[str] = "genphase.token_comm.local.phase_prof"
    exchange_compact_count_region: ClassVar[str] = "genphase.token_comm.smem.exchange_compact_count"
    exchange_compact_buf_region: ClassVar[str] = "genphase.token_comm.smem.exchange_compact_buf"


    @property
    def data_pusher_cta_count(self) -> int:
        return self.pusher_cta_count - self.sf_pusher_cta_count

    @property
    def use_single_pass_exchange(self) -> bool:
        p_ex = self.effective_peers_per_exchange_cta
        return (
            bool(self.single_pass_exchange)
            and self.use_compact_exchange
            and p_ex > 1
            and (p_ex * self.routes_per_rank * 4 <= 65536)
        )

    @property
    def sf_ready_target(self) -> int:
        if self.sf_plain_single_publish:
            return self.world_size
        return self.sf_pusher_cta_count * self.world_size

    @cute.jit
    def ready_counter_slot(self, epoch: Int32) -> Int32:
        if cutlass.const_expr(not self.ready_counters_never_reset):
            return Int32(0)
        return epoch & Int32(1)

    @cute.jit
    def ready_counter_delta(self, epoch: Int32) -> Int32:
        delta = Int32(1)
        if cutlass.const_expr(self.ready_counters_never_reset):
            if ((epoch >> Int32(1)) & Int32(1)) != Int32(0):
                delta = Int32(-1)
        return delta

    @cute.jit
    def ready_counter_target(self, epoch: Int32, publications: int) -> Int32:
        if cutlass.const_expr(not self.ready_counters_never_reset):
            return Int32(publications)
        return Int32(publications) * ((self.ready_counter_delta(epoch) + Int32(1)) >> Int32(1))

    @property
    def payload_ready_target(self) -> int:
        """One publication per source rank: its single publisher covers all its data pushers."""
        return self.world_size

    # ------------------------------------------------------------------
    # GMEM workspace
    # ------------------------------------------------------------------

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        """Declare every region this component reads or writes.

        Ready counters are ``tail_reset`` so exactly the leading span can be
        zeroed between launches. This component never resets from inside: it exits
        while the dependent main kernel is still consuming ``token_data_ready``,
        so clearing counters here would strand any CTA that had not yet observed
        them. The reset therefore belongs to whoever outlives it -- normally the
        main kernel's tail: its last arriving CTA zeroes the span once every local
        CTA has arrived, then advances the epoch and signals every rank; the next
        call's communication kernel waits for the epoch at entry and its pushers
        for every rank's signal before writing into a peer, so no rank's next
        dispatch can touch a half-cleared workspace. A launch without that main
        kernel (a standalone test) has to zero on the host instead.
        """
        self._register_symmetric_regions(workspace)
        self._register_local_regions(workspace)

    def _register_symmetric_regions(self, workspace: DeviceWorkspace) -> None:
        # LL inboxes: one 8-byte word per route, value in the low half and the call
        # tag (epoch + 1) in the high half, written with single-copy-atomic stores so a
        # word is its own readiness flag. Zeroed once at allocation and never reset:
        # the per-call tag already tells this call's words from any earlier one.
        workspace.register(
            self.topk_index_inbox_region,
            cutlass.Int64,
            (self.world_size, self.routes_per_rank),
            buffer_space="shared",
            stride=(self.routes_per_rank, 1),
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )
        if self.apply_topk_at_fc1:
            workspace.register(
                self.topk_score_inbox_region,
                cutlass.Int64,
                (self.world_size, self.routes_per_rank),
                buffer_space="shared",
                stride=(self.routes_per_rank, 1),
                byte_alignment=16,
                reset="zero_on_first_allocate",
            )
        # The shape is the logical column extent and the row padding is a stride.
        # Bulk copies move whole padded rows, so the trailing row's padding has to
        # be inside the region even though no index reaches it; the workspace sizes
        # a region by what its strides occupy for exactly this reason.
        for region_name, dtype, columns, row_elements in (
            (
                self.plain_activation_region,
                self.activation_dtype,
                self.activation_hidden_size,
                self.plain_activation_row_elements,
            ),
            (
                self.plain_activation_sf_region,
                self.activation_sf_dtype,
                self.hidden_sf,
                self.plain_activation_sf_row_elements,
            ),
        ):
            workspace.register(
                region_name,
                dtype,
                (self.world_size, self.max_tokens_per_rank, columns),
                buffer_space="shared",
                stride=(self.max_tokens_per_rank * row_elements, row_elements, 1),
                byte_alignment=128,
            )
        for region_name in (self.token_data_ready_region, self.token_sf_plain_ready_region):
            if self.ready_counters_never_reset:
                workspace.register(
                    region_name,
                    cutlass.Int32,
                    (2,),
                    buffer_space="shared",
                    byte_alignment=16,
                    reset="zero_on_first_allocate",
                )
            else:
                workspace.register(region_name, cutlass.Int32, (1,), buffer_space="shared", reset="tail_reset")
        # Scale-factor rows as LL words, indexed like the plain planes.
        if not self.sf_plain_transport:
            workspace.register(
                self.plain_sf_ll_region,
                cutlass.Int64,
                (self.world_size, self.max_tokens_per_rank, self.sf_ll_row_words),
                buffer_space="shared",
                stride=(self.max_tokens_per_rank * self.sf_ll_row_words, self.sf_ll_row_words, 1),
                byte_alignment=128,
                reset="zero_on_first_allocate",
            )
        # Per-source routes-per-local-expert vectors, as LL words like the routes.
        workspace.register(
            self.count_ll_inbox_region,
            cutlass.Int64,
            (self.world_size, self.local_expert_bucket_count),
            buffer_space="shared",
            stride=(self.local_expert_bucket_count, 1),
            byte_alignment=16,
            reset="zero_on_first_allocate",
        )

    def _register_local_regions(self, workspace: DeviceWorkspace) -> None:
        workspace.register(
            self.call_sync_region, cutlass.Int32, (2,), buffer_space="local", byte_alignment=16, reset="zero_on_first_allocate"
        )
        workspace.register(
            self.expert_sizes_region, cutlass.Int32, (self.experts_per_rank,), buffer_space="local", reset="tail_reset"
        )
        workspace.register(
            self.source_expert_base_region,
            cutlass.Int32,
            (self.world_size, self.local_expert_bucket_count),
            buffer_space="local",
            stride=(self.local_expert_bucket_count, 1),
            byte_alignment=16,
        )
        workspace.register(
            self.slot_to_expert_region,
            cutlass.Int32,
            (self.local_expert_bucket_count,),
            buffer_space="local",
            byte_alignment=16,
        )
        workspace.register(
            self.expert_sizes_by_slot_region,
            cutlass.Int32,
            (self.experts_per_rank,),
            buffer_space="local",
            byte_alignment=16,
        )
        # Sized to the padded bucket count rather than the live expert count: the
        # scan that fills them runs over padded buckets, and letting the tail
        # entries exist removes every boundary special case downstream.
        for region_name in (self.data_expert_base_region, self.sf_expert_base_region, self.refine_block_base_region):
            workspace.register(
                region_name, cutlass.Int32, (self.local_expert_bucket_count,), buffer_space="local", byte_alignment=16
            )
        workspace.register(
            self.token_src_metadata_region,
            cutlass.Int64,
            (self.worst_case_data_rows,),
            buffer_space="local",
            byte_alignment=16,
        )
        # The FC1 gather window reaches up to a whole token tile past a tile base,
        # so the index array needs readable slack beyond the last expert -- unlike a
        # descriptor coordinate, an index is read before any bounds check. The
        # values there are irrelevant: a wild index is zero-filled by the TMA
        # descriptor bounds, and a valid-but-wrong one only lands on an N column the
        # dynamic instruction extent already excludes.
        #
        # 32-byte alignment, not 16: the gather warps read eight identifiers per
        # 256-bit access, and every run they address sits on an eight-row boundary,
        # so the base has to carry that alignment for the access to be legal.
        workspace.register(
            self.gather_index_region,
            cutlass.Int32,
            (self.worst_case_data_rows + self.gather_index_tail_slack,),
            buffer_space="local",
            byte_alignment=32,
        )
        # The same pool-row -> dense-row map as LL words (call tag high, row low), so
        # the refine polls its block's rows directly instead of the metadata counter.
        if (not self.sf_plain_transport) or self.sf_plain_early_refine:
            workspace.register(
                self.refine_row_source_ll_region,
                cutlass.Int64,
                (self.worst_case_data_rows,),
                buffer_space="local",
                byte_alignment=16,
                reset="zero_on_first_allocate",
            )
        if self.apply_topk_at_fc1:
            workspace.register(
                self.fc1_topk_scores_region,
                cutlass.Float32,
                (self.worst_case_data_rows,),
                buffer_space="local",
                byte_alignment=16,
            )
        workspace.register(
            self.canonical_activation_sf_region,
            self.activation_sf_dtype,
            (self.worst_case_sf_rows * self.hidden_sf,),
            buffer_space="local",
            byte_alignment=128,
        )
        for region_name in (
            self.sizes_ready_region,
            self.metadata_ready_region,
            self.refine_block_total_region,
            self.pushers_done_region,
            self.sf_pushers_done_region,
        ):
            workspace.register(region_name, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset")
        workspace.register(
            self.prefix_ready_region,
            cutlass.Int32,
            (1,),
            buffer_space="local",
            reset=("zero_on_first_allocate" if self.use_par_sort else "tail_reset"),
        )
        # Owned by the helper, not the tail reset: a refine group's last (losing) claim is ordered
        # after nothing the main kernel waits for, so a tail-time reset could race it; the helper
        # zeroes it before publishing prefix_ready, which every claim acquires first. This leaves
        # one whole call of margin for the previous call's stragglers (see the TODO at the
        # exchange's LL write for the assumption behind that margin).
        workspace.register(
            self.refine_work_counter_region, cutlass.Int32, (1,), buffer_space="local", reset="zero_on_first_allocate"
        )
        # One slot per local expert
        workspace.register(
            self.fc1_sf_ready_region, cutlass.Int32, (self.experts_per_rank,), buffer_space="local", reset="tail_reset"
        )
        if self.use_compact_exchange:
            workspace.register(
                self.source_route_totals_region,
                cutlass.Int32,
                (self.world_size,),
                buffer_space="local",
                byte_alignment=16,
            )
        if self.phase_prof:
            workspace.register(
                self.phase_prof_region,
                cutlass.Int64,
                (16,),
                buffer_space="local",
                byte_alignment=16,
                reset="zero_on_first_allocate",
            )

    # ------------------------------------------------------------------
    # SMEM plan
    # ------------------------------------------------------------------

    def _build_smem_workspace(self) -> SmemWorkspace:
        """Place the five role lifetimes on one overlay.

        Every CTA walks a strict subset of the roles in time order (exchange then
        sort then refine, or pusher then refine), and no two roles are live at
        once, so the physical footprint is the largest single role rather than
        their sum.
        """
        warp_count = self.threads_per_cta // 32
        workspace = SmemWorkspace()
        workspace.register_mbarrier(self.exchange_mbarrier_region, 1)
        workspace.register_mbarrier(self.pusher_mbarrier_region, warp_count * self.pusher_pipeline_depth)
        workspace.register_mbarrier(self.refine_mbarrier_region, self.refine_participant_groups)
        overlay = workspace.create_overlay("genphase.token_comm.smem.role")

        # Staged at slab rather than route granularity: the wire transfer moves a
        # whole padded slab so that its byte count is bulk-copy aligned even when
        # `max_tokens_per_rank * topk` is not, and the staging buffer has to cover
        # what the transfer reads.
        exchange = overlay.add_lifetime("exchange")
        if self.exchange_stages_topk_indices:
            exchange.register_tensor(
                self.exchange_topk_stage_region, self.topk_index_dtype, (self.topk_slab_elements,), byte_alignment=16
            )
        if self.exchange_stages_topk_scores:
            exchange.register_tensor(
                self.exchange_score_stage_region, cutlass.Float32, (self.topk_slab_elements,), byte_alignment=16
            )
        if self.exchange_count_tables_in_plan:
            p_ex = self.effective_peers_per_exchange_cta
            hist_elems = (
                p_ex * self.local_expert_bucket_count
                if self.use_single_pass_exchange
                else self.local_expert_bucket_count
            )
            for region_name in (self.exchange_histogram_region,):
                exchange.register_tensor(region_name, cutlass.Int32, (hist_elems,), byte_alignment=16)
            if self.use_compact_exchange:
                if self.use_single_pass_exchange:
                    exchange.register_tensor(self.exchange_compact_count_region, cutlass.Int32, (p_ex,), byte_alignment=16)
                    exchange.register_tensor(
                        self.exchange_compact_buf_region,
                        cutlass.Int32,
                        (p_ex * self.routes_per_rank,),
                        byte_alignment=16,
                    )
                else:
                    exchange.register_tensor(self.exchange_compact_count_region, cutlass.Int32, (1,), byte_alignment=16)
                    exchange.register_tensor(
                        self.exchange_compact_buf_region, cutlass.Int32, (self.routes_per_rank,), byte_alignment=16
                    )
        if self.adaptive_route_experts > 0:
            # The route table's leading entries (AdaptiveRouteMixin._adaptive_table_load): every exchange CTA maps
            # the whole plane, so a pick reads them here instead of chaining dependent global loads.
            exchange.register_tensor(
                self.exchange_route_table_region, cutlass.Int32, (self.adaptive_table_entries,), byte_alignment=16
            )

        sort = overlay.add_lifetime("sort")
        sort.register_tensor(
            self.sort_histogram_region, cutlass.Int32, (self.histogram_bucket_count,), byte_alignment=16
        )
        sort.register_tensor(
            self.sort_prefix_region, cutlass.Int32, (self.local_expert_bucket_count,), byte_alignment=16
        )
        sort.register_tensor(
            self.sort_warp_totals_region, cutlass.Int32, (self.threads_per_cta // 32,), byte_alignment=16
        )
        if self.use_par_sort:
            p_cnt = self.effective_peers_per_exchange_cta
            sort.register_tensor(self.sort_peer_counts_region, cutlass.Int32, (p_cnt,), byte_alignment=16)
            sort.register_tensor(
                self.sort_multi_base_region,
                cutlass.Int32,
                (p_cnt, self.local_expert_bucket_count),
                stride=(self.local_expert_bucket_count, 1),
                byte_alignment=16,
            )

        helper = overlay.add_lifetime("helper")
        helper.register_tensor(
            self.helper_count_matrix_region,
            cutlass.Int32,
            (self.world_size, self.local_expert_bucket_count),
            stride=(self.local_expert_bucket_count, 1),
            byte_alignment=16,
        )
        for region_name in (self.helper_totals_region, self.helper_scan_input_region, self.helper_prefix_region):
            helper.register_tensor(region_name, cutlass.Int32, (self.local_expert_bucket_count,), byte_alignment=16)
        helper.register_tensor(
            self.helper_warp_totals_region, cutlass.Int32, (self.threads_per_cta // 32,), byte_alignment=16
        )
        for region_name in (self.helper_slot_to_expert_region, self.helper_totals_by_slot_region):
            helper.register_tensor(region_name, cutlass.Int32, (self.local_expert_bucket_count,), byte_alignment=16)
        if not self.ranks_experts_in_warp:
            helper.register_tensor(
                self.helper_load_bin_region, cutlass.Int32, (self.load_bin_count,), byte_alignment=16
            )

        pusher = overlay.add_lifetime("pusher")
        for region_name, dtype, row_elements in (
            (self.pusher_data_stage_region, self.activation_dtype, self.plain_activation_row_elements),
            (self.pusher_sf_stage_region, self.activation_sf_dtype, self.plain_activation_sf_row_elements),
        ):
            pusher.register_tensor(
                region_name,
                dtype,
                (warp_count, self.pusher_pipeline_depth, row_elements),
                stride=(self.pusher_pipeline_depth * row_elements, row_elements, 1),
                byte_alignment=16,
            )
        if self.adaptive_route_experts > 0:
            pusher.register_tensor(
                self.pusher_route_table_region, cutlass.Int32, (self.adaptive_table_entries,), byte_alignment=16
            )

        refine = overlay.add_lifetime("refine")
        refine.register_tensor(
            self.refine_claim_region,
            cutlass.Int32,
            (self.refine_participant_groups, self.refine_claim_fields),
            stride=(self.refine_claim_fields, 1),
            byte_alignment=16,
        )
        refine.register_tensor(
            self.refine_expert_table_region,
            cutlass.Int32,
            (self.refine_table_rows, self.local_expert_bucket_count),
            stride=(self.local_expert_bucket_count, 1),
            byte_alignment=16,
        )
        # The column extent is what the runs traverse rather than `hidden_sf`: a
        # staging row is written and read at that width, and `hidden_sf` is only
        # the live prefix of it.
        refine.register_tensor(
            self.refine_staging_region,
            self.activation_sf_dtype,
            (self.refine_participant_groups, 128, self.refine_staging_row_bytes),
            stride=(self.refine_staging_group_stride, self.refine_staging_row_stride, 1),
            byte_alignment=16,
        )
        # Dense source row of each staging row, for re-polling an LL word whose tag
        # was stale when the row was staged.
        if not self.sf_plain_transport:
            refine.register_tensor(
                self.refine_row_source_region,
                cutlass.Int32,
                (self.refine_participant_groups, 128),
                stride=(128, 1),
                byte_alignment=16,
            )
        refine.register_tensor(
            self.refine_output_region,
            self.activation_sf_dtype,
            (self.refine_participant_groups, self.refine_output_stages, self.refine_output_stage_elements),
            stride=(
                self.refine_output_stages * self.refine_output_stage_elements,
                self.refine_output_stage_elements,
                1,
            ),
            byte_alignment=16,
        )

        workspace.finalize(max_bytes=self.smem_limit_bytes)
        return workspace

    @property
    def smem_workspace(self) -> SmemWorkspace:
        return self._smem_workspace

    @property
    def smem_bytes(self) -> int:
        return self._smem_workspace.total_bytes

    # ------------------------------------------------------------------
    # Typed views on workspace regions
    # ------------------------------------------------------------------

    @cute.jit
    def topk_index_inbox_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.topk_index_inbox_region)

    @cute.jit
    def topk_score_inbox_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.apply_topk_at_fc1):
            return None
        return device_workspace.tensor(self.topk_score_inbox_region)

    @cute.jit
    def _payload_plane_by_dense_row(self, device_workspace: DeviceWorkspace, region_name: str) -> cute.Tensor:
        """``(world * tokens, columns)`` view of a payload plane.

        The registered shape keeps the source rank as its own mode, which is how
        the push side addresses a row. The gather side wants the opposite: one flat
        row per (source rank, source token) pair, because that is what
        ``gather_index`` stores and what the FC1 gather4 descriptor indexes. Those
        two leading modes are contiguous, so merging them is a reshape rather than
        a reinterpretation, and both the column extent and the padded row stride
        are read back off the region so they stay stated only at its registration.
        """
        _, _, columns = device_workspace.region(region_name).shape
        row_elements = device_workspace.stride(region_name)[1]
        return cute.make_tensor(
            device_workspace.ptr(region_name),
            cute.make_layout((self.world_size * self.max_tokens_per_rank, columns), stride=(row_elements, 1)),
        )

    @cute.jit
    def plain_activation_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.plain_activation_region)

    @cute.jit
    def plain_activation_sf_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.plain_activation_sf_region)

    @cute.jit
    def dense_activation_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return self._payload_plane_by_dense_row(device_workspace, self.plain_activation_region)

    @cute.jit
    def dense_activation_sf_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return self._payload_plane_by_dense_row(device_workspace, self.plain_activation_sf_region)

    @cute.jit
    def dense_sf_ll_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return self._payload_plane_by_dense_row(device_workspace, self.plain_sf_ll_region)

    @cute.jit
    def canonical_activation_sf_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        """The SF pool in the layout the block-scaled MMA reads.

        ``tile_atom_to_shape_SF`` takes the *data* shape, not the SF shape: the
        broadcast mode it inserts already absorbs ``sf_vec_size``.
        """
        layout = tile_atom_to_shape_SF((self.worst_case_sf_rows, self.hidden_size, 1), self.quant_kind.sf_vec_size)
        return cute.make_tensor(
            device_workspace.ptr(self.canonical_activation_sf_region), cute.select(layout, mode=[0, 1])
        )

    @cute.jit
    def expert_sizes_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.expert_sizes_region)

    @cute.jit
    def slot_to_expert_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        """The processing order: which expert holds each slot the main kernel walks."""
        return device_workspace.tensor(self.slot_to_expert_region)

    @cute.jit
    def scheduler_expert_sizes_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        """Per-expert sizes in the order the FC12 scheduler must walk them.

        The scheduler rebuilds every pool base by scanning this array in index
        order, so handing it the sizes already permuted is what makes the whole
        remap invisible to it: its running prefix reproduces the layout this
        component wrote, unchanged. ``expert_sizes`` stays in expert order for
        the readers that address an expert -- the refine table and the main
        kernel's per-expert scale-factor gate.
        """
        return device_workspace.tensor(self.expert_sizes_by_slot_region)

    @cute.jit
    def token_src_metadata_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.token_src_metadata_region)

    @cute.jit
    def gather_index_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.gather_index_region)

    @cute.jit
    def fc1_topk_scores_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.apply_topk_at_fc1):
            return None
        return device_workspace.tensor(self.fc1_topk_scores_region)

    # ------------------------------------------------------------------
    # Launch
    # ------------------------------------------------------------------

    @cute.jit
    def launch(
        self,
        args: GenphaseTokenCommArgs,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        device_workspace: DeviceWorkspace,
        stream: cuda.CUstream,
    ) -> None:
        """Launch the communication kernel ahead of the dependent main kernel."""
        if cutlass.const_expr(self.apply_topk_at_fc1 and args.topk_scores is None):
            raise ValueError("apply_topk_at_fc1 requires topk_scores.")
        if cutlass.const_expr(args.topk_indices.element_type is not self.topk_index_dtype):
            raise TypeError(
                f"topk_indices must be the declared {self.topk_index_dtype}, got {args.topk_indices.element_type}."
            )
        if cutlass.const_expr(args.activation.element_type is not self.activation_dtype):
            raise TypeError(f"activation must be {self.activation_dtype}, got {args.activation.element_type}.")
        if cutlass.const_expr(args.activation_sf.element_type is not self.activation_sf_dtype):
            raise TypeError(f"activation_sf must be {self.activation_sf_dtype}, got {args.activation_sf.element_type}.")
        # Row addressing uses each plane's own layout, so the padded stride is a
        # requirement rather than something this component can paper over: a whole
        # padded row is bulk-copied, and a tighter caller stride would be read past
        # its last row. `from_dlpack` unpacks sub-byte tensors, so both strides are
        # already in logical elements and comparable.
        for plane_name, plane, row_elements in (
            ("activation", args.activation, self.plain_activation_row_elements),
            ("activation_sf", args.activation_sf, self.plain_activation_sf_row_elements),
        ):
            if cutlass.const_expr(isinstance(plane.stride[0], int)):
                if cutlass.const_expr(plane.stride[0] != row_elements):
                    raise ValueError(f"{plane_name} needs the padded row stride {row_elements}, got {plane.stride[0]}.")

        if cutlass.const_expr((args.adaptive_route is not None) != (self.adaptive_route_experts > 0)):
            raise ValueError("adaptive_route is passed iff the component is built with adaptive_route_experts")
        adaptive_route = args.adaptive_route
        if cutlass.const_expr(adaptive_route is None):
            adaptive_route = (None,) * 7

        self._kernel(
            args.topk_indices,
            args.topk_scores,
            args.activation,
            args.activation_sf,
            local_rank,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host.make_device_object(),
            device_workspace,
            *adaptive_route,
        ).launch(
            grid=[self.launch_cluster_width, 1, self.launch_cluster_count],
            cluster=(self.launch_cluster_width, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.pdl_first,
        )

    @cute.kernel
    def _kernel(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        device_workspace: DeviceWorkspace,
        adaptive_tables: Optional[Int64],
        adaptive_stats: Optional[Int64],
        adaptive_forwards: Optional[Int64],
        adaptive_stats_enabled: Optional[Int64],
        adaptive_live_word: Optional[Int64],
        adaptive_stats_tokens: Optional[Int32],
        adaptive_stats_first: Optional[Int32],
    ) -> None:
        """Dispatch CTA roles.

        The dependent main kernel is released before anything else so its weight
        streaming overlaps the whole payload transfer.

        Every role takes the launch context explicitly rather than through
        instance attributes: the component is shared by all CTAs, and stashing
        per-CTA values on it makes the data flow invisible at the call site.
        """
        cta_idx_in_cluster, _, cluster_idx = cute.arch.block_idx()
        linear_cta_idx = cluster_idx * Int32(self.launch_cluster_width) + cta_idx_in_cluster
        thread_idx, _, _ = cute.arch.thread_idx()

        # Cluster padding: these CTAs hold no role and are counted by no readiness
        # target, so they leave before allocating anything rather than falling
        # through the whole body. The predicate is CTA-uniform and no barrier here
        # is cluster-scoped, so the cluster peer is unaffected; the dependent grid
        # was released above.
        if linear_cta_idx >= Int32(self.grid_cta_count):
            exit()
        if cutlass.const_expr(self.pushers_first):
            if linear_cta_idx == Int32(0):
                linear_cta_idx = Int32(self.helper_cta_index)
            elif linear_cta_idx <= Int32(self.pusher_cta_count):
                linear_cta_idx = Int32(self.pusher_cta_begin) + linear_cta_idx - Int32(1)
            else:
                linear_cta_idx = linear_cta_idx - Int32(self.pusher_cta_count + 1)


        storage = cutlass.utils.SmemAllocator().allocate(self._smem_workspace.storage_class())
        smem_base = storage.buffer.data_ptr()

        device_workspace.assign_device_members(local_workspace, shared_workspace)
        if cutlass.const_expr(self.pdl_first):
            cute.arch.griddepcontrol_wait()
        if thread_idx == Int32(0):
            calls_done = cute.arch.load(device_workspace.ptr(self.call_sync_region), Int32, sem="relaxed", scope="gpu")
            spin_wait(
                device_workspace.ptr(GenphaseTail.epoch_region),
                lambda value: value == calls_done,
                scope="gpu",
                sleep_cycles=64,
            )
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.phase_prof):
            prof_addr_0 = device_workspace.ptr(self.phase_prof_region).toint()
            if (linear_cta_idx == Int32(self.helper_cta_index)) & (thread_idx == Int32(0)):
                st_relaxed_gpu_b64(prof_addr_0, read_globaltimer())

        adaptive = None
        if cutlass.const_expr(self.adaptive_route_experts > 0):
            adaptive = (
                adaptive_tables,
                adaptive_stats,
                adaptive_forwards,
                adaptive_stats_enabled,
                adaptive_live_word,
                adaptive_stats_tokens,
                adaptive_stats_first,
            )

        if linear_cta_idx < Int32(self.exchange_cta_count):
            if cutlass.const_expr(self.effective_peers_per_exchange_cta <= 1):
                self._run_exchange(
                    device_workspace,
                    peer_rank_ptr_mapper,
                    local_rank,
                    topk_indices,
                    topk_scores,
                    smem_base,
                    linear_cta_idx,
                    thread_idx,
                    adaptive,
                )
                if cutlass.const_expr(self.use_par_sort):
                    self._run_sort_compact_preprefix(device_workspace, local_rank, smem_base, linear_cta_idx, thread_idx)
                else:
                    if cutlass.const_expr(self.use_compact_exchange):
                        self._run_sort_compact(device_workspace, local_rank, smem_base, linear_cta_idx, thread_idx)
                    else:
                        self._run_sort(device_workspace, local_rank, smem_base, linear_cta_idx, thread_idx)
            else:
                self._run_exchange_multi(
                    device_workspace,
                    peer_rank_ptr_mapper,
                    local_rank,
                    topk_indices,
                    topk_scores,
                    smem_base,
                    linear_cta_idx,
                    thread_idx,
                    adaptive,
                )
                if cutlass.const_expr(self.use_par_sort):
                    self._run_sort_compact_preprefix(
                        device_workspace,
                        local_rank,
                        smem_base,
                        linear_cta_idx * Int32(self.effective_peers_per_exchange_cta),
                        thread_idx,
                    )
                else:
                    for p_idx in cutlass.range_constexpr(self.effective_peers_per_exchange_cta):
                        peer = linear_cta_idx * Int32(self.effective_peers_per_exchange_cta) + Int32(p_idx)
                        if peer < Int32(self.world_size):
                            if cutlass.const_expr(self.use_compact_exchange):
                                self._run_sort_compact(device_workspace, local_rank, smem_base, peer, thread_idx)
                            else:
                                self._run_sort(device_workspace, local_rank, smem_base, peer, thread_idx)
            if cutlass.const_expr(self.ex_refine_ctas <= 0):
                self._leave(device_workspace, thread_idx)
                exit()
            else:
                if linear_cta_idx >= Int32(self.ex_refine_ctas):
                    self._leave(device_workspace, thread_idx)
                    exit()
        elif linear_cta_idx == Int32(self.helper_cta_index):
            self._run_helper(device_workspace, local_rank, smem_base, thread_idx)
        else:
            self._run_pusher(
                device_workspace,
                peer_rank_ptr_mapper,
                local_rank,
                topk_indices,
                activation,
                activation_sf,
                smem_base,
                linear_cta_idx - Int32(self.pusher_cta_begin),
                thread_idx,
                adaptive,
            )

        self._run_refine(device_workspace, smem_base, thread_idx)
        if cutlass.const_expr(self.phase_prof):
            prof_addr_8 = device_workspace.ptr(self.phase_prof_region).toint() + Int64(8 * 8)
            if (linear_cta_idx == Int32(self.helper_cta_index)) & (thread_idx == Int32(0)):
                st_relaxed_gpu_b64(prof_addr_8, read_globaltimer())
        self._leave(device_workspace, thread_idx)

        device_workspace.remove_device_members()

    @cute.jit
    def _leave(self, device_workspace: DeviceWorkspace, thread_idx: Int32) -> None:
        """Last of the ``grid_cta_count`` role CTAs to leave counts the call complete.

        Every CTA read the call count at entry before any CTA can get here, so the count
        advances only once all of them have taken this call's target.
        """
        cute.arch.sync_threads()
        if thread_idx == Int32(0):
            sync = device_workspace.ptr(self.call_sync_region)
            arrived = cute.arch.atomic_add(sync + Int32(1), Int32(1), sem="acq_rel", scope="gpu")
            if arrived == Int32(self.grid_cta_count - 1):
                cute.arch.store(sync + Int32(1), Int32(0), sem="relaxed", scope="gpu")
                calls_done = cute.arch.load(sync, Int32, sem="relaxed", scope="gpu")
                cute.arch.store(sync, calls_done + Int32(1), sem="release", scope="gpu")

    # ------------------------------------------------------------------
    # Roles
    # ------------------------------------------------------------------

    @cute.jit
    def _run_exchange_multi(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        smem_base: cute.Pointer,
        exchange_cta_idx: Int32,
        thread_idx: Int32,
        adaptive: Optional[tuple] = None,
    ) -> None:
        """Stage this rank's top-k plane into SMEM once and unicast to ``peers_per_exchange_cta`` peers."""
        iket.range_push("exchange_multi")
        load_mbarrier = self._smem_workspace.ptr(self.exchange_mbarrier_region, smem_base)
        index_plane_bytes = self.routes_per_rank * int(self.topk_index_dtype.width) // 8
        score_plane_bytes = self.routes_per_rank * 4
        staged_bytes = 0
        if cutlass.const_expr(self.exchange_stages_topk_indices):
            staged_bytes += index_plane_bytes
        if cutlass.const_expr(self.exchange_stages_topk_scores):
            staged_bytes += score_plane_bytes

        if cutlass.const_expr(staged_bytes > 0):
            if thread_idx == Int32(0):
                cute.arch.mbarrier_init(load_mbarrier, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            if thread_idx == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(load_mbarrier, Int32(staged_bytes))
                if cutlass.const_expr(self.exchange_stages_topk_indices):
                    index_stage = self._smem_workspace.tensor(self.exchange_topk_stage_region, smem_base)
                    tma_load_1d(index_stage.iterator, topk_indices.iterator, load_mbarrier, Int32(index_plane_bytes))
                if cutlass.const_expr(self.exchange_stages_topk_scores):
                    score_stage = self._smem_workspace.tensor(self.exchange_score_stage_region, smem_base)
                    tma_load_1d(score_stage.iterator, topk_scores.iterator, load_mbarrier, Int32(score_plane_bytes))

        first_peer = exchange_cta_idx * Int32(self.effective_peers_per_exchange_cta)
        route_table = None
        counted_rows = None
        drop_cells = None
        if cutlass.const_expr(adaptive is not None):
            route_table = self._stage_route_table(adaptive, self.exchange_route_table_region, smem_base, thread_idx)
            counted_rows = self._adaptive_counted_rows(adaptive, first_peer, thread_idx)
            if first_peer != Int32(0):
                counted_rows = Int32(0)
            if cutlass.const_expr(self.dropped_pick_cells_region is not None):
                drop_cells = (
                    device_workspace.ptr(self.dropped_pick_cells_region).toint(),
                    first_peer == Int32(0),
                )
        if cutlass.const_expr(staged_bytes > 0):
            cute.arch.mbarrier_wait(load_mbarrier, 0)

        if cutlass.const_expr(self.exchange_stages_topk_indices):
            index_stage = self._smem_workspace.tensor(self.exchange_topk_stage_region, smem_base)
            self._canonicalize_wire_indices(
                index_stage, thread_idx, local_rank, adaptive, counted_rows, route_table, drop_cells
            )
            cute.arch.sync_threads()
            wire_indices = self._wire_index_view(index_stage)
        else:
            raw_indices = cute.make_tensor(topk_indices.iterator, cute.make_layout((self.routes_per_rank,)))
            wire_indices = cute.make_rmem_tensor((1,), cutlass.Int32)

        histogram = self._smem_workspace.tensor(self.exchange_histogram_region, smem_base)
        route_rounds = ceil_div(self.routes_per_rank, self.threads_per_cta)
        call_tag = self._call_tag(device_workspace)
        tag_high = Int64(call_tag) << Int64(32)
        if cutlass.const_expr(self.apply_topk_at_fc1):
            if cutlass.const_expr(self.exchange_stages_topk_scores):
                score_bits = cute.make_tensor(
                    cute.recast_ptr(
                        self._smem_workspace.tensor(self.exchange_score_stage_region, smem_base).iterator,
                        dtype=cutlass.Int32,
                    ),
                    cute.make_layout((self.topk_slab_elements,)),
                )
            else:
                score_bits = cute.make_tensor(
                    cute.recast_ptr(topk_scores.iterator, dtype=cutlass.Int32), cute.make_layout((self.routes_per_rank,))
                )

        if cutlass.const_expr(self.use_single_pass_exchange):
            p_ex = self.effective_peers_per_exchange_cta
            bkt_cnt = self.local_expert_bucket_count
            e_per_r = self.experts_per_rank
            compact_count = self._smem_workspace.tensor(self.exchange_compact_count_region, smem_base)
            compact_buf = self._smem_workspace.tensor(self.exchange_compact_buf_region, smem_base)
            total_hist = p_ex * bkt_cnt
            for h_round in cutlass.range_constexpr(ceil_div(total_hist, self.threads_per_cta)):
                h_idx = Int32(h_round * self.threads_per_cta) + thread_idx
                if h_idx < Int32(total_hist):
                    histogram[h_idx] = Int32(0)
            if thread_idx < Int32(p_ex):
                compact_count[thread_idx] = Int32(0)
            cute.arch.sync_threads()

            group_expert_begin = first_peer * Int32(e_per_r)
            valid_peers = Int32(self.world_size) - first_peer
            if valid_peers > Int32(p_ex):
                valid_peers = Int32(p_ex)
            group_expert_span = valid_peers * Int32(e_per_r)

            for route_round in cutlass.range_constexpr(route_rounds):
                route = Int32(route_round * self.threads_per_cta) + thread_idx
                if route < Int32(self.routes_per_rank):
                    if cutlass.const_expr(self.exchange_stages_topk_indices):
                        rel_e = wire_indices[route] - group_expert_begin
                    else:
                        raw_index = raw_indices[route]
                        rel_e = self._validate_raw_expert_id(raw_index) - group_expert_begin
                    if cutlass.Uint32(rel_e) < cutlass.Uint32(group_expert_span):
                        p_local = rel_e // Int32(e_per_r)
                        local_expert = rel_e - p_local * Int32(e_per_r)
                        offset = Int32(
                            cute.arch.atomic_add(
                                histogram.iterator + p_local * Int32(bkt_cnt) + local_expert,
                                Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                        )
                        pos = Int32(
                            cute.arch.atomic_add(
                                compact_count.iterator + p_local, Int32(1), sem="relaxed", scope="cta"
                            )
                        )
                        compact_buf[p_local * Int32(self.routes_per_rank) + pos] = (
                            (local_expert << Int32(20)) | (offset << Int32(12)) | route
                        )
            cute.arch.sync_threads()

            # Blast ALL P peers' packed count words in ONE single parallel wave (zero loop over P!)
            total_pw = p_ex * self.packed_count_words
            base_count_slab = device_workspace.tensor(self.count_ll_inbox_region)[local_rank, None].iterator.toint()
            for pw_round in cutlass.range_constexpr(ceil_div(total_pw, self.threads_per_cta)):
                pw_idx = Int32(pw_round * self.threads_per_cta) + thread_idx
                if pw_idx < Int32(total_pw):
                    p_local = pw_idx // Int32(self.packed_count_words)
                    w_local = pw_idx - p_local * Int32(self.packed_count_words)
                    dst_r = first_peer + p_local
                    if dst_r < Int32(self.world_size):
                        h_base = p_local * Int32(bkt_cnt) + w_local * Int32(4)
                        c0 = histogram[h_base] & Int32(0xFF)
                        c1 = Int32(0)
                        c2 = Int32(0)
                        c3 = Int32(0)
                        if w_local * Int32(4) + Int32(1) < Int32(bkt_cnt):
                            c1 = histogram[h_base + Int32(1)] & Int32(0xFF)
                        if w_local * Int32(4) + Int32(2) < Int32(bkt_cnt):
                            c2 = histogram[h_base + Int32(2)] & Int32(0xFF)
                        if w_local * Int32(4) + Int32(3) < Int32(bkt_cnt):
                            c3 = histogram[h_base + Int32(3)] & Int32(0xFF)
                        packed_c = c0 | (c1 << Int32(8)) | (c2 << Int32(16)) | (c3 << Int32(24))
                        peer_off_c = peer_rank_ptr_mapper.map(Int64(0), dst_r, Int64(0))
                        st_relaxed_sys_b64(
                            base_count_slab + peer_off_c + Int64(w_local) * Int64(8),
                            tag_high | (Int64(packed_c) & Int64(0xFFFFFFFF)),
                        )

            # Blast compact route words for each peer with ZERO barriers between peers!
            base_idx_slab = device_workspace.tensor(self.topk_index_inbox_region)[local_rank, None].iterator.toint()
            for p_idx in cutlass.range_constexpr(self.effective_peers_per_exchange_cta):
                destination_rank = first_peer + Int32(p_idx)
                if destination_rank < Int32(self.world_size):
                    n_valid = compact_count[Int32(p_idx)]
                    if n_valid > Int32(0):
                        peer_offset = peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                        index_slab_address = base_idx_slab + peer_offset
                        buf_off = Int32(p_idx * self.routes_per_rank)
                        for route_round in cutlass.range_constexpr(route_rounds):
                            pos = Int32(route_round * self.threads_per_cta) + thread_idx
                            if pos < n_valid:
                                val = Int64(compact_buf[buf_off + pos]) & Int64(0xFFFFFFFF)
                                st_relaxed_sys_b64(index_slab_address + Int64(pos) * Int64(8), tag_high | val)
            cute.arch.sync_threads()
        elif cutlass.const_expr(self.use_compact_exchange):
            compact_count = self._smem_workspace.tensor(self.exchange_compact_count_region, smem_base)
            compact_buf = self._smem_workspace.tensor(self.exchange_compact_buf_region, smem_base)
            for p_idx in cutlass.range_constexpr(self.effective_peers_per_exchange_cta):
                destination_rank = first_peer + Int32(p_idx)
                if destination_rank < Int32(self.world_size):
                    for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
                        bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                        if bucket < Int32(self.local_expert_bucket_count):
                            histogram[bucket] = Int32(0)
                    if thread_idx == Int32(0):
                        compact_count[0] = Int32(0)
                    cute.arch.sync_threads()

                    destination_expert_begin = destination_rank * Int32(self.experts_per_rank)
                    for route_round in cutlass.range_constexpr(route_rounds):
                        route = Int32(route_round * self.threads_per_cta) + thread_idx
                        if route < Int32(self.routes_per_rank):
                            if cutlass.const_expr(self.exchange_stages_topk_indices):
                                local_expert = wire_indices[route] - destination_expert_begin
                            else:
                                raw_index = raw_indices[route]
                                local_expert = self._validate_raw_expert_id(raw_index) - destination_expert_begin
                            if cutlass.Uint32(local_expert) < cutlass.Uint32(self.experts_per_rank):
                                offset = Int32(
                                    cute.arch.atomic_add(histogram.iterator + local_expert, Int32(1), sem="relaxed", scope="cta")
                                )
                                pos = Int32(
                                    cute.arch.atomic_add(compact_count.iterator, Int32(1), sem="relaxed", scope="cta")
                                )
                                compact_buf[pos] = (local_expert << Int32(20)) | (offset << Int32(12)) | route
                    cute.arch.sync_threads()

                    peer_offset = peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                    index_slab_address = (
                        device_workspace.tensor(self.topk_index_inbox_region)[local_rank, None].iterator.toint() + peer_offset
                    )
                    count_slab_address = (
                        device_workspace.tensor(self.count_ll_inbox_region)[local_rank, None].iterator.toint() + peer_offset
                    )
                    if thread_idx < Int32(self.packed_count_words):
                        b0 = thread_idx * Int32(4)
                        c0 = histogram[b0] & Int32(0xFF)
                        c1 = Int32(0)
                        c2 = Int32(0)
                        c3 = Int32(0)
                        if b0 + Int32(1) < Int32(self.local_expert_bucket_count):
                            c1 = histogram[b0 + Int32(1)] & Int32(0xFF)
                        if b0 + Int32(2) < Int32(self.local_expert_bucket_count):
                            c2 = histogram[b0 + Int32(2)] & Int32(0xFF)
                        if b0 + Int32(3) < Int32(self.local_expert_bucket_count):
                            c3 = histogram[b0 + Int32(3)] & Int32(0xFF)
                        packed_c = c0 | (c1 << Int32(8)) | (c2 << Int32(16)) | (c3 << Int32(24))
                        st_relaxed_sys_b64(
                            count_slab_address + Int64(thread_idx) * Int64(8),
                            tag_high | (Int64(packed_c) & Int64(0xFFFFFFFF)),
                        )
                    n_valid = compact_count[0]
                    if n_valid > Int32(0):
                        for route_round in cutlass.range_constexpr(route_rounds):
                            pos = Int32(route_round * self.threads_per_cta) + thread_idx
                            if pos < n_valid:
                                val = Int64(compact_buf[pos]) & Int64(0xFFFFFFFF)
                                st_relaxed_sys_b64(index_slab_address + Int64(pos) * Int64(8), tag_high | val)
                    cute.arch.sync_threads()
        else:
            for p_idx in cutlass.range_constexpr(self.effective_peers_per_exchange_cta):
                destination_rank = first_peer + Int32(p_idx)
                if destination_rank < Int32(self.world_size):
                    for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
                        bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                        if bucket < Int32(self.local_expert_bucket_count):
                            histogram[bucket] = Int32(0)
                    cute.arch.sync_threads()

                    destination_expert_begin = destination_rank * Int32(self.experts_per_rank)
                    route_words = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)
                    for route_round in cutlass.range_constexpr(route_rounds):
                        route = Int32(route_round * self.threads_per_cta) + thread_idx
                        route_words[route_round] = Int32(self.route_word_invalid)
                        if route < Int32(self.routes_per_rank):
                            if cutlass.const_expr(self.exchange_stages_topk_indices):
                                local_expert = wire_indices[route] - destination_expert_begin
                            else:
                                raw_index = raw_indices[route]
                                if cutlass.const_expr(adaptive is not None):
                                    idx_v = self._routed_slot(
                                        raw_index,
                                        route // Int32(self.topk),
                                        local_rank,
                                        adaptive,
                                        route_table,
                                        counted_rows if p_idx == 0 else None,
                                        route,
                                        drop_cells if p_idx == 0 else None,
                                    )
                                else:
                                    idx_v = self._validate_raw_expert_id(raw_index)
                                local_expert = idx_v - destination_expert_begin
                            if cutlass.Uint32(local_expert) < cutlass.Uint32(self.experts_per_rank):
                                offset = Int32(
                                    cute.arch.atomic_add(histogram.iterator + local_expert, Int32(1), sem="relaxed", scope="cta")
                                )
                                route_words[route_round] = (local_expert << Int32(16)) | offset
                    cute.arch.sync_threads()

                    peer_offset = peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                    index_slab_address = (
                        device_workspace.tensor(self.topk_index_inbox_region)[local_rank, None].iterator.toint() + peer_offset
                    )
                    count_slab_address = (
                        device_workspace.tensor(self.count_ll_inbox_region)[local_rank, None].iterator.toint() + peer_offset
                    )
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        score_slab_address = (
                            device_workspace.tensor(self.topk_score_inbox_region)[local_rank, None].iterator.toint() + peer_offset
                        )
                    for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
                        bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                        if bucket < Int32(self.local_expert_bucket_count):
                            count_value = Int64(histogram[bucket]) & Int64(0xFFFFFFFF)
                            st_relaxed_sys_b64(count_slab_address + Int64(bucket) * Int64(8), tag_high | count_value)
                    for route_round in cutlass.range_constexpr(route_rounds):
                        route = Int32(route_round * self.threads_per_cta) + thread_idx
                        if route < Int32(self.routes_per_rank):
                            value = Int64(route_words[route_round]) & Int64(0xFFFFFFFF)
                            st_relaxed_sys_b64(index_slab_address + Int64(route) * Int64(8), tag_high | value)
                            if cutlass.const_expr(self.apply_topk_at_fc1):
                                score_value = Int64(score_bits[route]) & Int64(0xFFFFFFFF)
                                st_relaxed_sys_b64(score_slab_address + Int64(route) * Int64(8), tag_high | score_value)
                    cute.arch.sync_threads()
        if cutlass.const_expr(self.phase_prof):
            prof_addr_1m = device_workspace.ptr(self.phase_prof_region).toint() + Int64(1 * 8)
            if (exchange_cta_idx == Int32(0)) & (thread_idx == Int32(0)):
                st_relaxed_gpu_b64(prof_addr_1m, read_globaltimer())
        iket.range_pop()

    @cute.jit
    def _run_exchange(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        smem_base: cute.Pointer,
        destination_rank: Int32,
        thread_idx: Int32,
        adaptive: Optional[tuple] = None,
    ) -> None:
        """Send this rank's whole top-k plane to one peer.

        This is the only cross-rank round trip on the critical path, and it has no
        routing dependency, so it leaves at kernel entry. The plane is tiny
        (``max_tokens_per_rank * topk`` indices) and every peer needs all of it,
        so each of the W exchange CTAs stages the same source plane and unicasts
        it once. There is no cross-rank multicast to amortize that with.

        With the adaptive route (``adaptive``, the seven operands) the plane holds expert ids. The destination
        and the per-expert counts are fixed here, on the sender, so this is where each id becomes its slot; every
        exchange CTA maps the whole plane, and the one that talks to rank 0 also counts the picks, so a pick is
        counted once.
        """
        iket.range_push("exchange")
        load_mbarrier = self._smem_workspace.ptr(self.exchange_mbarrier_region, smem_base)

        index_plane_bytes = self.routes_per_rank * int(self.topk_index_dtype.width) // 8
        score_plane_bytes = self.routes_per_rank * 4
        staged_bytes = 0
        if cutlass.const_expr(self.exchange_stages_topk_indices):
            staged_bytes += index_plane_bytes
        if cutlass.const_expr(self.exchange_stages_topk_scores):
            staged_bytes += score_plane_bytes

        if cutlass.const_expr(staged_bytes > 0):
            if thread_idx == Int32(0):
                cute.arch.mbarrier_init(load_mbarrier, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

            if thread_idx == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(load_mbarrier, Int32(staged_bytes))
                if cutlass.const_expr(self.exchange_stages_topk_indices):
                    index_stage = self._smem_workspace.tensor(self.exchange_topk_stage_region, smem_base)
                    tma_load_1d(index_stage.iterator, topk_indices.iterator, load_mbarrier, Int32(index_plane_bytes))
                if cutlass.const_expr(self.exchange_stages_topk_scores):
                    score_stage = self._smem_workspace.tensor(self.exchange_score_stage_region, smem_base)
                    tma_load_1d(score_stage.iterator, topk_scores.iterator, load_mbarrier, Int32(score_plane_bytes))
        route_table = None
        counted_rows = None
        drop_cells = None
        if cutlass.const_expr(adaptive is not None):
            # Issued behind the plane's bulk copy and ahead of the wait for it, so the two overlap.
            route_table = self._stage_route_table(adaptive, self.exchange_route_table_region, smem_base, thread_idx)
            counted_rows = self._adaptive_counted_rows(adaptive, destination_rank, thread_idx)
            if destination_rank != Int32(0):
                counted_rows = Int32(0)
            if cutlass.const_expr(self.dropped_pick_cells_region is not None):
                # The CTA that counts the picks also completes the cells of the picks a malformed entry drops.
                drop_cells = (
                    device_workspace.ptr(self.dropped_pick_cells_region).toint(),
                    destination_rank == Int32(0),
                )
        if cutlass.const_expr(staged_bytes > 0):
            cute.arch.mbarrier_wait(load_mbarrier, 0)

        if cutlass.const_expr(self.exchange_stages_topk_indices):
            index_stage = self._smem_workspace.tensor(self.exchange_topk_stage_region, smem_base)
            self._canonicalize_wire_indices(
                index_stage, thread_idx, local_rank, adaptive, counted_rows, route_table, drop_cells
            )
            # Every thread rewrote its own share of the staged plane; the single thread
            # that copies the plane out reads all of it.
            cute.arch.sync_threads()

        # The sender is the single authority for the order of its own routes inside
        # every (destination, expert) segment: it counts them here and sends the
        # counts, so the receiver's helper needs no count pass of its own.
        histogram = self._smem_workspace.tensor(self.exchange_histogram_region, smem_base)
        for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.local_expert_bucket_count):
                histogram[bucket] = Int32(0)
        cute.arch.sync_threads()

        if cutlass.const_expr(self.exchange_stages_topk_indices):
            wire_indices = self._wire_index_view(self._smem_workspace.tensor(self.exchange_topk_stage_region, smem_base))
        else:
            raw_indices = cute.make_tensor(topk_indices.iterator, cute.make_layout((self.routes_per_rank,)))
            wire_indices = cute.make_rmem_tensor((1,), cutlass.Int32)
        destination_expert_begin = destination_rank * Int32(self.experts_per_rank)
        route_rounds = ceil_div(self.routes_per_rank, self.threads_per_cta)
        peer_offset = peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
        index_slab_address = (
            device_workspace.tensor(self.topk_index_inbox_region)[local_rank, None].iterator.toint() + peer_offset
        )
        count_slab_address = (
            device_workspace.tensor(self.count_ll_inbox_region)[local_rank, None].iterator.toint() + peer_offset
        )
        call_tag = self._call_tag(device_workspace)
        tag_high = Int64(call_tag) << Int64(32)

        if cutlass.const_expr(self.use_compact_exchange):
            compact_count = self._smem_workspace.tensor(self.exchange_compact_count_region, smem_base)
            compact_buf = self._smem_workspace.tensor(self.exchange_compact_buf_region, smem_base)
            if thread_idx == Int32(0):
                compact_count[0] = Int32(0)
            cute.arch.sync_threads()
            for route_round in cutlass.range_constexpr(route_rounds):
                route = Int32(route_round * self.threads_per_cta) + thread_idx
                if route < Int32(self.routes_per_rank):
                    if cutlass.const_expr(self.exchange_stages_topk_indices):
                        local_expert = wire_indices[route] - destination_expert_begin
                    else:
                        raw_index = raw_indices[route]
                        local_expert = self._validate_raw_expert_id(raw_index) - destination_expert_begin
                    if cutlass.Uint32(local_expert) < cutlass.Uint32(self.experts_per_rank):
                        offset = Int32(
                            cute.arch.atomic_add(histogram.iterator + local_expert, Int32(1), sem="relaxed", scope="cta")
                        )
                        pos = Int32(
                            cute.arch.atomic_add(compact_count.iterator, Int32(1), sem="relaxed", scope="cta")
                        )
                        compact_buf[pos] = (local_expert << Int32(20)) | (offset << Int32(12)) | route
            cute.arch.sync_threads()
            if thread_idx < Int32(self.packed_count_words):
                b0 = thread_idx * Int32(4)
                c0 = histogram[b0] & Int32(0xFF)
                c1 = Int32(0)
                c2 = Int32(0)
                c3 = Int32(0)
                if b0 + Int32(1) < Int32(self.local_expert_bucket_count):
                    c1 = histogram[b0 + Int32(1)] & Int32(0xFF)
                if b0 + Int32(2) < Int32(self.local_expert_bucket_count):
                    c2 = histogram[b0 + Int32(2)] & Int32(0xFF)
                if b0 + Int32(3) < Int32(self.local_expert_bucket_count):
                    c3 = histogram[b0 + Int32(3)] & Int32(0xFF)
                packed_c = c0 | (c1 << Int32(8)) | (c2 << Int32(16)) | (c3 << Int32(24))
                st_relaxed_sys_b64(
                    count_slab_address + Int64(thread_idx) * Int64(8),
                    tag_high | (Int64(packed_c) & Int64(0xFFFFFFFF)),
                )
            n_valid = compact_count[0]
            if n_valid > Int32(0):
                for route_round in cutlass.range_constexpr(route_rounds):
                    pos = Int32(route_round * self.threads_per_cta) + thread_idx
                    if pos < n_valid:
                        val = Int64(compact_buf[pos]) & Int64(0xFFFFFFFF)
                        st_relaxed_sys_b64(index_slab_address + Int64(pos) * Int64(8), tag_high | val)
            cute.arch.sync_threads()
        else:
            route_words = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)
            for route_round in cutlass.range_constexpr(route_rounds):
                route = Int32(route_round * self.threads_per_cta) + thread_idx
                route_words[route_round] = Int32(self.route_word_invalid)
                if route < Int32(self.routes_per_rank):
                    if cutlass.const_expr(self.exchange_stages_topk_indices):
                        local_expert = wire_indices[route] - destination_expert_begin
                    else:
                        raw_index = raw_indices[route]
                        if cutlass.const_expr(adaptive is not None):
                            wire_indices[0] = self._routed_slot(
                                raw_index, route // Int32(self.topk), local_rank, adaptive, route_table, counted_rows,
                                route, drop_cells,
                            )
                        else:
                            wire_indices[0] = Int32(self.invalid_expert_marker)
                            if not self._is_unowned_expert(raw_index):
                                wire_indices[0] = Int32(raw_index)
                        local_expert = wire_indices[0] - destination_expert_begin
                    if cutlass.Uint32(local_expert) < cutlass.Uint32(self.experts_per_rank):
                        offset = Int32(
                            cute.arch.atomic_add(histogram.iterator + local_expert, Int32(1), sem="relaxed", scope="cta")
                        )
                        route_words[route_round] = (local_expert << Int32(16)) | offset
            cute.arch.sync_threads()
            if cutlass.const_expr(self.apply_topk_at_fc1):
                if cutlass.const_expr(self.exchange_stages_topk_scores):
                    score_bits = cute.make_tensor(
                        cute.recast_ptr(
                            self._smem_workspace.tensor(self.exchange_score_stage_region, smem_base).iterator,
                            dtype=cutlass.Int32,
                        ),
                        cute.make_layout((self.topk_slab_elements,)),
                    )
                else:
                    score_bits = cute.make_tensor(
                        cute.recast_ptr(topk_scores.iterator, dtype=cutlass.Int32), cute.make_layout((self.routes_per_rank,))
                    )
                score_slab_address = (
                    device_workspace.tensor(self.topk_score_inbox_region)[local_rank, None].iterator.toint() + peer_offset
                )
            for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
                bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if bucket < Int32(self.local_expert_bucket_count):
                    count_value = Int64(histogram[bucket]) & Int64(0xFFFFFFFF)
                    st_relaxed_sys_b64(count_slab_address + Int64(bucket) * Int64(8), tag_high | count_value)
            for route_round in cutlass.range_constexpr(route_rounds):
                route = Int32(route_round * self.threads_per_cta) + thread_idx
                if route < Int32(self.routes_per_rank):
                    value = Int64(route_words[route_round]) & Int64(0xFFFFFFFF)
                    st_relaxed_sys_b64(index_slab_address + Int64(route) * Int64(8), tag_high | value)
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        score_value = Int64(score_bits[route]) & Int64(0xFFFFFFFF)
                        st_relaxed_sys_b64(score_slab_address + Int64(route) * Int64(8), tag_high | score_value)
            cute.arch.sync_threads()
        if cutlass.const_expr(self.phase_prof):
            prof_addr_1 = device_workspace.ptr(self.phase_prof_region).toint() + Int64(1 * 8)
            if (destination_rank == Int32(0)) & (thread_idx == Int32(0)):
                st_relaxed_gpu_b64(prof_addr_1, read_globaltimer())
        iket.range_pop()

    @cute.jit
    def _validate_raw_expert_id(self, raw_index) -> Int32:
        """Validate an unstaged caller expert id with width-matched unsigned range check."""
        idx_v = Int32(self.invalid_expert_marker)
        if cutlass.const_expr(self.topk_index_dtype is cutlass.Int32):
            if cutlass.Uint32(raw_index) < cutlass.Uint32(self.expert_count):
                idx_v = Int32(raw_index)
        else:
            if cutlass.Uint64(raw_index) < cutlass.Uint64(self.expert_count):
                idx_v = Int32(raw_index)
        return idx_v

    @cute.jit
    def _call_tag(self, device_workspace: DeviceWorkspace) -> Int32:
        """Nonzero per-call LL tag: the kernel tail's epoch (calls completed so far) plus one.

        Every rank runs the same sequence of calls, so every rank derives the same tag;
        the epoch only advances after this call's tail barrier, and the next call reads
        it after the main kernel has completed.
        """
        epoch = cute.arch.load(device_workspace.ptr(self.call_sync_region), Int32, sem="relaxed", scope="gpu")
        tag = epoch + Int32(1)
        # A zero tag would make a never-written (zero-initialized) word look present, so the one
        # call at the 32-bit wrap (epoch 0xFFFFFFFF) needs another tag, and any choice repeats some
        # other call's. `plain_sf_ll` and `refine_row_source_ll` are written only for the rows a
        # call uses, so a word there can outlive many calls; with 2, the wrap call's words would
        # match the tag of the call two later, whose reader can take them before its own writer
        # lands. 0x80000000 is the tag of the call 2^31 away on both sides, the farthest possible.
        if tag == Int32(0):
            tag = Int32(-(1 << 31))
        return tag

    @cute.jit
    def _wire_index_view(self, index_stage: cute.Tensor) -> cute.Tensor:
        """Int32 view of the staged plane.

        For Int64 input this aliases the front half of the same bytes, which is
        where ``_canonicalize_wire_indices`` compacted the narrowed values.
        """
        if cutlass.const_expr(self.topk_index_dtype is cutlass.Int32):
            return index_stage
        return cute.make_tensor(
            cute.recast_ptr(index_stage.iterator, dtype=cutlass.Int32), cute.make_layout((self.topk_slab_elements,))
        )

    @cute.jit
    def _stage_route_table(
        self, adaptive: tuple, region_name: str, smem_base: cute.Pointer, thread_idx: Int32
    ) -> cute.Tensor:
        """Copy the adaptive route table's leading entries to shared memory: the CTA's threads split the loads,
        and every pick that follows reads the copy (AdaptiveRouteMixin._adaptive_slot's ``staged``)."""
        staged = self._smem_workspace.tensor(region_name, smem_base)
        entries = self._adaptive_table_load(adaptive[0], thread_idx, self.threads_per_cta)
        self._adaptive_table_store(entries, staged, thread_idx, self.threads_per_cta)
        cute.arch.sync_threads()
        return staged

    @cute.jit
    def _routed_slot(
        self,
        raw_index,
        token: Int32,
        local_rank: Int32,
        adaptive: tuple,
        route_table: cute.Tensor,
        counted_rows: Optional[Int32] = None,
        route: Optional[Int32] = None,
        drop_cells: Optional[tuple] = None,
    ) -> Int32:
        """The slot the adaptive route gives one caller-supplied expert id in token row ``token``, or
        ``invalid_expert_marker`` for an id outside the routed experts or a malformed table entry.
        ``drop_cells`` (the exchange, with ``route``): the combine plane's address and whether this CTA is the one
        that completes the cell of a pick a malformed entry drops (:meth:`_complete_dropped_pick`).

        The exchange and the pushers both call this with the same row and rank, so they agree on the pick's
        destination. ``counted_rows`` (the exchange only) also counts the pick into the statistics row when its
        row is below it.
        """
        slot = Int32(self.invalid_expert_marker)
        if cutlass.const_expr(self.topk_index_dtype is cutlass.Int32):
            in_range = cutlass.Uint32(raw_index) < cutlass.Uint32(self.adaptive_route_experts)
        else:
            in_range = cutlass.Uint64(raw_index) < cutlass.Uint64(self.adaptive_route_experts)
        if in_range:
            if cutlass.const_expr(counted_rows is not None):
                slot = self._adaptive_pick(adaptive, counted_rows, Int32(raw_index), token, local_rank, route_table)
            else:
                slot = self._adaptive_slot(adaptive[0], Int32(raw_index), token, local_rank, route_table)
            if cutlass.Uint32(slot) >= cutlass.Uint32(self.expert_count):
                slot = Int32(self.invalid_expert_marker)
                if cutlass.const_expr(drop_cells is not None):
                    if drop_cells[1]:
                        self._complete_dropped_pick(drop_cells[0], route)
        return slot

    @cute.jit
    def _complete_dropped_pick(self, plane: Int64, route: Int32) -> None:
        """Store the combine cell of pick ``route`` (token row ``route // topk``, top-k slot ``route % topk``) as
        the encoded zero: every 16-bit half reads 0xFFFF, which the polled reduce decodes as +0.0 and treats as
        arrived. Only a dropped pick, which no FC2 epilogue writes, comes here.

        The previous call's standalone reduce reads this cell and then clears it (a dropped pick's id is in range,
        so the reduce waits for its cell), and this store must land after that clear. Stream order provides it:
        the reduce clears inside its own grid and never fires ``launch_dependents``, and this kernel is a plain
        launch, so it starts only once the reduce grid has completed and its stores are visible (with
        ``pdl_first`` it is a programmatic dependent and runs ``griddepcontrol_wait`` at entry, before any role).
        The tail epoch this kernel waits for at entry and the done signals its pushers wait for do not order it:
        the main kernel's tail advances the epoch and sends the done signals (``GenphaseTail.signal_done``) while
        the reduce may still be clearing. The caller keeps the next call behind the previous call's reduce on one
        stream (or behind an event), as for any reader of the reduce's output."""
        row_bytes = self.hidden_size * 2
        self._fill_dropped_pick_cell(plane + Int64(route) * Int64(row_bytes), row_bytes, Int64(-1))

    @cute.jit
    def _canonicalize_wire_indices(
        self,
        index_stage: cute.Tensor,
        thread_idx: Int32,
        local_rank: Optional[Int32] = None,
        adaptive: Optional[tuple] = None,
        counted_rows: Optional[Int32] = None,
        route_table: Optional[cute.Tensor] = None,
        drop_cells: Optional[tuple] = None,
    ) -> None:
        """Rewrite the staged plane into the Int32 wire form (slot ids; ``adaptive``: mapped from expert ids)."""
        wire_indices = self._wire_index_view(index_stage)
        narrow_rounds = ceil_div(self.routes_per_rank, self.threads_per_cta)
        narrowed = cute.make_rmem_tensor((narrow_rounds,), cutlass.Int32)

        for narrow_round in cutlass.range_constexpr(narrow_rounds):
            route = Int32(narrow_round * self.threads_per_cta) + thread_idx
            narrowed[narrow_round] = Int32(self.invalid_expert_marker)
            if route < Int32(self.routes_per_rank):
                raw_index = index_stage[route]
                if cutlass.const_expr(adaptive is not None):
                    narrowed[narrow_round] = self._routed_slot(
                        raw_index, route // Int32(self.topk), local_rank, adaptive, route_table, counted_rows,
                        route, drop_cells,
                    )
                elif not self._is_unowned_expert(raw_index):
                    narrowed[narrow_round] = Int32(raw_index)

        cute.arch.sync_threads()

        for narrow_round in cutlass.range_constexpr(narrow_rounds):
            route = Int32(narrow_round * self.threads_per_cta) + thread_idx
            if route < Int32(self.routes_per_rank):
                wire_indices[route] = narrowed[narrow_round]

    @cute.jit
    def _is_unowned_expert(self, raw_index) -> cutlass.Boolean:
        """Whether a caller-supplied index falls outside the global expert range."""
        if cutlass.const_expr(self.topk_index_dtype is cutlass.Int32):
            return cutlass.Uint32(raw_index) >= cutlass.Uint32(self.expert_count)
        return cutlass.Uint64(raw_index) >= cutlass.Uint64(self.expert_count)

    @cute.jit
    def _classify_tokens(
        self,
        topk_indices: cute.Tensor,
        global_warp_idx: Int32,
        lane_idx: Int32,
        role_warp_count: int,
        local_rank: Optional[Int32] = None,
        adaptive: Optional[tuple] = None,
        route_table: Optional[cute.Tensor] = None,
    ) -> cute.Tensor:
        """One bit per (token, peer): does this warp owe that peer this token?

        Both payload passes need the same answer from the same input, so deriving
        it twice is not just wasted work, it is a silent invariant that the two
        derivations agree. Derived once, what the passes are left with is a bit
        test against a warp-uniform word, which keeps their store predicate a
        uniform branch just as the ballot it replaces did.

        A lane owns one top-k slot and contributes the bit of that slot's owning
        rank; the warp-wide OR of those contributions is the token's mask. That
        turns one ballot per peer into one reduction per mask word, and it is what
        lets the slot count exceed a warp: further rounds only OR more bits into
        the same accumulator.

        The loads all issue before any reduction. A reduction is warp-synchronous,
        so a fused loop would put one in front of every load but the first, and the
        loads would stop overlapping.
        """
        tokens_per_warp = int(ceil_div(self.max_tokens_per_rank, role_warp_count))
        mask_words = self.destination_mask_words
        # Holds each lane's own contributions until the second loop reduces them
        # in place, so the two phases share one set of registers.
        masks = cute.make_rmem_tensor((tokens_per_warp, mask_words), cutlass.Uint32)

        for token_round in cutlass.range_constexpr(tokens_per_warp):
            token = global_warp_idx + Int32(token_round * role_warp_count)
            for word in cutlass.range_constexpr(mask_words):
                masks[token_round, word] = cutlass.Uint32(0)

            for slot_round in cutlass.range_constexpr(self.topk_lane_rounds):
                slot = Int32(slot_round * 32) + lane_idx
                lane_owns_slot = token < Int32(self.max_tokens_per_rank)
                # Only a trailing partial round can run off the top-k width, and
                # only when the width is not a whole number of warps.
                if cutlass.const_expr((slot_round + 1) * 32 > self.topk):
                    lane_owns_slot = lane_owns_slot & (slot < Int32(self.topk))

                if lane_owns_slot:
                    raw_index = topk_indices[token, slot]
                    if cutlass.const_expr(adaptive is not None):
                        # The exchange's mapping of the same pick (no counting here), so both name one destination.
                        raw_index = self._routed_slot(raw_index, token, local_rank, adaptive, route_table)
                        owned = raw_index != Int32(self.invalid_expert_marker)
                    else:
                        owned = not self._is_unowned_expert(raw_index)
                    if owned:
                        lane_rank = cutlass.Uint32(raw_index) // cutlass.Uint32(self.experts_per_rank)
                        if cutlass.const_expr(mask_words == 1):
                            masks[token_round, 0] = masks[token_round, 0] | (cutlass.Uint32(1) << lane_rank)
                        else:
                            lane_word = lane_rank // cutlass.Uint32(32)
                            lane_bit = cutlass.Uint32(1) << (lane_rank % cutlass.Uint32(32))
                            for word in cutlass.range_constexpr(mask_words):
                                if lane_word == cutlass.Uint32(word):
                                    masks[token_round, word] = masks[token_round, word] | lane_bit

        for token_round in cutlass.range_constexpr(tokens_per_warp):
            for word in cutlass.range_constexpr(mask_words):
                masks[token_round, word] = cutlass.Uint32(cute.arch.warp_redux_sync(masks[token_round, word], "or"))
        return masks

    @cute.jit
    def _run_pusher(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        topk_indices: cute.Tensor,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        smem_base: cute.Pointer,
        pusher_idx: Int32,
        thread_idx: Int32,
        adaptive: Optional[tuple] = None,
    ) -> None:
        """Push this rank's tokens to every peer that routed to them.

        Both planes go out before either flag does. Publishing the scale factors
        early -- so that a peer's rewrite could start while the activation was
        still on the wire -- cost a full ``cp_async_bulk_wait_group(0)`` and a
        block-wide barrier between the two passes, which held the activation pass
        behind the last scale-factor store. With a single publication point the
        pass order no longer reaches the consumer and the staging pipeline runs
        straight through.
        """
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        lane_idx = thread_idx % Int32(32)
        mbarriers = self._smem_workspace.ptr(self.pusher_mbarrier_region, smem_base)
        global_warp_idx = pusher_idx * Int32(self.pusher_warp_count) + warp_idx
        sf_stage = self._smem_workspace.tensor(self.pusher_sf_stage_region, smem_base)
        data_stage = self._smem_workspace.tensor(self.pusher_data_stage_region, smem_base)

        # Initialized once for both passes. The barriers used to be reset on entry
        # to each pass because the phase was a compile-time function of the round
        # index, which is only true of a pass that starts from a known phase; the
        # state below carries the real phase across both instead.
        if thread_idx < Int32(self.pusher_warp_count * self.pusher_pipeline_depth):
            cute.arch.mbarrier_init(mbarriers + thread_idx, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        stage_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.pusher_pipeline_depth)
        if pusher_idx < Int32(self.sf_pusher_cta_count):
            role_warp_count = self.sf_pusher_cta_count * self.pusher_warp_count
            sf_warp_idx = global_warp_idx
            if cutlass.const_expr(self.pusher_stripe_ctas):
                sf_warp_idx = warp_idx * Int32(self.sf_pusher_cta_count) + pusher_idx
            sf_split = self._peer_split_factor(role_warp_count)
            sf_eff_warps = role_warp_count // sf_split
            sf_tok_warp = sf_warp_idx // Int32(sf_split) if sf_split > 1 else sf_warp_idx
            sf_split_lane = sf_warp_idx % Int32(sf_split) if sf_split > 1 else Int32(0)
            if cutlass.const_expr(self.sf_plain_transport):
                sf_row_bytes = self.plain_activation_sf_row_elements * int(self.activation_sf_dtype.width) // 8
                self._preload_first_row(activation_sf, sf_stage, mbarriers, stage_state, sf_row_bytes, sf_tok_warp, warp_idx)
            iket.range_push("pusher.classify")
            route_table = None
            if cutlass.const_expr(adaptive is not None):
                route_table = self._stage_route_table(adaptive, self.pusher_route_table_region, smem_base, thread_idx)
            destination_masks = self._classify_tokens(
                topk_indices, sf_tok_warp, lane_idx, sf_eff_warps, local_rank, adaptive, route_table
            )
            if cutlass.const_expr(sf_split > 1):
                self._mask_peer_split(destination_masks, sf_split, sf_split_lane)
            iket.range_pop()
            iket.range_push("pusher.sf")
            if cutlass.const_expr(self.sf_plain_transport):
                stage_state = self._push_one_plane(
                    peer_rank_ptr_mapper,
                    local_rank,
                    destination_masks,
                    stage_state,
                    activation_sf,
                    self.plain_activation_sf_tensor(device_workspace),
                    sf_stage,
                    mbarriers,
                    self.plain_activation_sf_row_elements * int(self.activation_sf_dtype.width) // 8,
                    sf_tok_warp,
                    warp_idx,
                    lane_idx,
                    sf_eff_warps,
                )
            else:
                self._push_sf_ll(
                    device_workspace,
                    peer_rank_ptr_mapper,
                    local_rank,
                    destination_masks,
                    activation_sf,
                    sf_tok_warp,
                    lane_idx,
                    sf_eff_warps,
                )
            if cutlass.const_expr(self.phase_prof):
                cute.arch.sync_threads()
                prof_addr_7 = device_workspace.ptr(self.phase_prof_region).toint() + Int64(7 * 8)
                if (pusher_idx == Int32(0)) & (thread_idx == Int32(0)):
                    st_relaxed_gpu_b64(prof_addr_7, read_globaltimer())
            iket.range_pop()
            if cutlass.const_expr(self.sf_plain_transport):
                iket.range_push("pusher.publish")
                if cutlass.const_expr(self.sf_plain_single_publish):
                    cute.arch.cp_async_bulk_wait_group(0)
                    cute.arch.sync_threads()
                    if thread_idx == Int32(0):
                        cute.arch.atomic_add(
                            device_workspace.ptr(self.sf_pushers_done_region), Int32(1), sem="release", scope="gpu"
                        )
                    if pusher_idx == Int32(0):
                        if warp_idx == Int32(0):
                            self._publish_sf_once(device_workspace, peer_rank_ptr_mapper, lane_idx)
                        cute.arch.sync_threads()
                else:
                    prev_done_sf = Int32(0)
                    if cutlass.const_expr(not self.ready_counters_never_reset):
                        prev_done_sf = self._tail.previous_done_observation(device_workspace)
                    self._publish_payload_flags(
                        device_workspace,
                        peer_rank_ptr_mapper,
                        thread_idx,
                        self.token_sf_plain_ready_region,
                        prev_done_sf,
                    )
                iket.range_pop()
            if cutlass.const_expr(not self.early_payload_publish):
                if pusher_idx == Int32(0):
                    if warp_idx == Int32(0):
                        self._publish_payload_once(device_workspace, peer_rank_ptr_mapper, lane_idx)
                    cute.arch.sync_threads()
        else:
            role_warp_count = self.data_pusher_cta_count * self.pusher_warp_count
            data_cta_idx = pusher_idx - Int32(self.sf_pusher_cta_count)
            data_warp_idx = global_warp_idx - Int32(self.sf_pusher_cta_count * self.pusher_warp_count)
            if cutlass.const_expr(self.pusher_stripe_ctas):
                data_warp_idx = warp_idx * Int32(self.data_pusher_cta_count) + data_cta_idx
            data_split = self._peer_split_factor(role_warp_count)
            data_eff_warps = role_warp_count // data_split
            data_tok_warp = data_warp_idx // Int32(data_split) if data_split > 1 else data_warp_idx
            data_split_lane = data_warp_idx % Int32(data_split) if data_split > 1 else Int32(0)
            data_row_bytes = self.plain_activation_row_elements * int(self.activation_dtype.width) // 8
            self._preload_first_row(activation, data_stage, mbarriers, stage_state, data_row_bytes, data_tok_warp, warp_idx)
            iket.range_push("pusher.classify")
            route_table = None
            if cutlass.const_expr(adaptive is not None):
                route_table = self._stage_route_table(adaptive, self.pusher_route_table_region, smem_base, thread_idx)
            destination_masks = self._classify_tokens(
                topk_indices, data_tok_warp, lane_idx, data_eff_warps, local_rank, adaptive, route_table
            )
            if cutlass.const_expr(data_split > 1):
                self._mask_peer_split(destination_masks, data_split, data_split_lane)
            iket.range_pop()
            iket.range_push("pusher.data")
            stage_state = self._push_one_plane(
                peer_rank_ptr_mapper,
                local_rank,
                destination_masks,
                stage_state,
                activation,
                self.plain_activation_tensor(device_workspace),
                data_stage,
                mbarriers,
                self.plain_activation_row_elements * int(self.activation_dtype.width) // 8,
                data_tok_warp,
                warp_idx,
                lane_idx,
                data_eff_warps,
            )
            iket.range_pop()
            # Writes complete, then one local release: the system fence runs once per
            # rank, in the publisher, instead of in every data-pusher CTA.
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.sync_threads()
            if thread_idx == Int32(0):
                cute.arch.atomic_add(
                    device_workspace.ptr(self.pushers_done_region), Int32(1), sem="release", scope="gpu"
                )
            if cutlass.const_expr(self.early_payload_publish):
                if data_cta_idx == Int32(0):
                    if warp_idx == Int32(0):
                        self._publish_payload_once(device_workspace, peer_rank_ptr_mapper, lane_idx)
                    cute.arch.sync_threads()

    def _peer_split_factor(self, role_warp_count: int) -> int:
        if not self.peer_split_pushers:
            return 1
        if self.destination_mask_words == 2 and role_warp_count >= 4 * self.max_tokens_per_rank and role_warp_count % 4 == 0:
            return 4
        if role_warp_count >= 2 * self.max_tokens_per_rank and role_warp_count % 2 == 0 and self.world_size >= 32:
            return 2
        return 1

    @cute.jit
    def _mask_peer_split(self, destination_masks: cute.Tensor, split: int, split_lane: Int32) -> None:
        if cutlass.const_expr(self.destination_mask_words >= 3 and split == 2):
            half_words = self.destination_mask_words // 2
            for w in cutlass.range_constexpr(self.destination_mask_words):
                if w < half_words:
                    if split_lane != Int32(0):
                        destination_masks[0, w] = cutlass.Uint32(0)
                else:
                    if split_lane == Int32(0):
                        destination_masks[0, w] = cutlass.Uint32(0)
        elif cutlass.const_expr(self.destination_mask_words == 2 and split == 2):
            if split_lane == Int32(0):
                destination_masks[0, 1] = cutlass.Uint32(0)
            else:
                destination_masks[0, 0] = cutlass.Uint32(0)
        elif cutlass.const_expr(self.destination_mask_words == 2 and split == 4):
            if split_lane == Int32(0):
                destination_masks[0, 0] = destination_masks[0, 0] & cutlass.Uint32(0x0000FFFF)
                destination_masks[0, 1] = cutlass.Uint32(0)
            elif split_lane == Int32(1):
                destination_masks[0, 0] = destination_masks[0, 0] & cutlass.Uint32(0xFFFF0000)
                destination_masks[0, 1] = cutlass.Uint32(0)
            elif split_lane == Int32(2):
                destination_masks[0, 0] = cutlass.Uint32(0)
                destination_masks[0, 1] = destination_masks[0, 1] & cutlass.Uint32(0x0000FFFF)
            else:
                destination_masks[0, 0] = cutlass.Uint32(0)
                destination_masks[0, 1] = destination_masks[0, 1] & cutlass.Uint32(0xFFFF0000)
        elif cutlass.const_expr(self.destination_mask_words == 1 and split == 2):
            if split_lane == Int32(0):
                destination_masks[0, 0] = destination_masks[0, 0] & cutlass.Uint32(0x0000FFFF)
            else:
                destination_masks[0, 0] = destination_masks[0, 0] & cutlass.Uint32(0xFFFF0000)

    @cute.jit
    def _publish_sf_once(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        lane_idx: Int32,
    ) -> None:
        previous_done = Int32(0)
        if cutlass.const_expr(not self.ready_counters_never_reset):
            previous_done = self._tail.previous_done_observation(device_workspace)
        if lane_idx == Int32(0):
            spin_wait(
                device_workspace.ptr(self.sf_pushers_done_region),
                lambda value: value == Int32(self.sf_pusher_cta_count),
                scope="gpu",
            )
        cute.arch.sync_warp()
        cute.arch.fence_acq_rel_sys()
        if lane_idx < Int32(self.world_size):
            epoch = Int32(0)
            if cutlass.const_expr(self.ready_counters_never_reset):
                epoch = cute.arch.load(device_workspace.ptr(self.call_sync_region), Int32, sem="relaxed", scope="gpu")
            else:
                self._tail.wait_previous_done(device_workspace, previous_done)
            counter_address = device_workspace.ptr(self.token_sf_plain_ready_region).toint()
            slot_offset = Int64(self.ready_counter_slot(epoch) * Int32(4))
            delta = self.ready_counter_delta(epoch)
            for peer_round in cutlass.range_constexpr(self.destination_mask_words):
                peer = lane_idx + Int32(peer_round * 32)
                if peer < Int32(self.world_size):
                    red_add_relaxed_sys_s32(peer_rank_ptr_mapper.map(counter_address, peer, slot_offset), delta)

    @cute.jit
    def _push_sf_ll(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        destination_masks: cute.Tensor,
        activation_sf: cute.Tensor,
        role_warp_idx: Int32,
        lane_idx: Int32,
        role_warp_count: int,
    ) -> None:
        """Send one warp's tokens of the scale-factor plane as LL words.

        A lane owns every 32nd word of a row: it reads four SF bytes straight from
        the caller's plane and writes them with the call tag to each rank that
        routed the token. Each word is single-copy atomic and carries the tag, so
        the receiver needs neither a fence here nor a flag: these few hundred
        bytes per token no longer wait behind the activation traffic's system
        fence, and the refine is gated by the routing metadata alone.
        """
        pairs = self.sf_ll_live_pairs
        tag_high = Int64(self._call_tag(device_workspace)) << Int64(32)
        own_plane_address = device_workspace.ptr(self.plain_sf_ll_region).toint()
        values = cute.make_rmem_tensor((self.sf_ll_pairs_per_lane,), cutlass.Int64)

        for token_round in cutlass.range_constexpr(int(ceil_div(self.max_tokens_per_rank, role_warp_count))):
            token = role_warp_idx + Int32(token_round * role_warp_count)
            any_destination = destination_masks[token_round, 0]
            for word in cutlass.range_constexpr(1, self.destination_mask_words):
                any_destination = any_destination | destination_masks[token_round, word]

            if any_destination != cutlass.Uint32(0):
                # The caller's row stride is the padded one `launch` checks, a
                # multiple of sixteen bytes, so every word read is aligned.
                source_row_address = activation_sf[token, None].iterator.toint()
                for pair_round in cutlass.range_constexpr(self.sf_ll_pairs_per_lane):
                    pair_idx = Int32(pair_round * 32) + lane_idx
                    values[pair_round] = Int64(0)
                    if pair_idx < Int32(pairs):
                        values[pair_round] = cute.arch.load(
                            cute.make_ptr(
                                Int64, source_row_address + Int64(pair_idx) * Int64(8), AddressSpace.gmem, assumed_align=8
                            ),
                            Int64,
                        )
                row_address = own_plane_address + Int64(local_rank * Int32(self.max_tokens_per_rank) + token) * Int64(
                    self.sf_ll_row_words * 8
                )
                if cutlass.const_expr(self.active_peer_bitscan):
                    rot = local_rank & Int32(31)
                    w_start = (local_rank >> Int32(5)) % Int32(self.destination_mask_words)
                    for w_step in cutlass.range_constexpr(self.destination_mask_words):
                        w = (w_start + Int32(w_step)) % Int32(self.destination_mask_words)
                        mask_w = destination_masks[token_round, 0]
                        for mw in cutlass.range_constexpr(1, self.destination_mask_words):
                            if w == Int32(mw):
                                mask_w = destination_masks[token_round, mw]
                        if mask_w != cutlass.Uint32(0):
                            rot_mask = mask_w
                            if cutlass.const_expr(self.ring_rotate_peers):
                                if rot != Int32(0):
                                    rot_mask = (mask_w >> cutlass.Uint32(rot)) | (
                                        mask_w << cutlass.Uint32(Int32(32) - rot)
                                    )
                            while rot_mask != cutlass.Uint32(0):
                                low_bit = rot_mask & (cutlass.Uint32(0) - rot_mask)
                                bit_pos = Int32(cute.arch.popc(Int32(low_bit - cutlass.Uint32(1))))
                                peer_in_word = ((bit_pos + rot) & Int32(31)) if self.ring_rotate_peers else bit_pos
                                dst_rank = (w << Int32(5)) | peer_in_word
                                peer_row_address = peer_rank_ptr_mapper.map(row_address, dst_rank, Int64(0))
                                for pair_round in cutlass.range_constexpr(self.sf_ll_pairs_per_lane):
                                    pair_idx = Int32(pair_round * 32) + lane_idx
                                    if pair_idx < Int32(pairs):
                                        st_relaxed_sys_v2_b64(
                                            peer_row_address + Int64(pair_idx) * Int64(16),
                                            tag_high | (values[pair_round] & Int64(0xFFFFFFFF)),
                                            tag_high | ((values[pair_round] >> Int64(32)) & Int64(0xFFFFFFFF)),
                                        )
                                rot_mask = rot_mask & (rot_mask - cutlass.Uint32(1))
                else:
                    for destination_rank in cutlass.range_constexpr(self.world_size):
                        mask_word = destination_rank // 32
                        peer_bit = cutlass.Uint32(1 << (destination_rank % 32))
                        if (destination_masks[token_round, mask_word] & peer_bit) != cutlass.Uint32(0):
                            peer_row_address = peer_rank_ptr_mapper.map(row_address, Int32(destination_rank), Int64(0))
                            for pair_round in cutlass.range_constexpr(self.sf_ll_pairs_per_lane):
                                pair_idx = Int32(pair_round * 32) + lane_idx
                                if pair_idx < Int32(pairs):
                                    st_relaxed_sys_v2_b64(
                                        peer_row_address + Int64(pair_idx) * Int64(16),
                                        tag_high | (values[pair_round] & Int64(0xFFFFFFFF)),
                                        tag_high | ((values[pair_round] >> Int64(32)) & Int64(0xFFFFFFFF)),
                                    )

    @cute.jit
    def _preload_first_row(
        self,
        source_plane: cute.Tensor,
        stage: cute.Tensor,
        mbarriers: cute.Pointer,
        stage_state: pipeline.PipelineState,
        row_bytes: int,
        role_warp_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        """Start loading the warp's first row into its staging slot before the token is classified.

        The load depends only on the token index, so issuing it first takes one
        global round trip off every pusher's path to its first bulk store.
        ``_push_one_plane`` waits on it, and advances past it, whether or not the
        token turns out to have a destination.
        """
        if role_warp_idx < Int32(self.max_tokens_per_rank):
            slot_mbarrier = mbarriers + (warp_idx * Int32(self.pusher_pipeline_depth) + stage_state.index)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(slot_mbarrier, Int32(row_bytes))
                tma_load_1d(
                    stage[warp_idx, stage_state.index, None].iterator,
                    source_plane[role_warp_idx, None].iterator,
                    slot_mbarrier,
                    Int32(row_bytes),
                )

    @cute.jit
    def _push_one_plane(
        self,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        destination_masks: cute.Tensor,
        stage_state: pipeline.PipelineState,
        source_plane: cute.Tensor,
        destination_plane: cute.Tensor,
        stage: cute.Tensor,
        mbarriers: cute.Pointer,
        row_bytes: int,
        global_warp_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        role_warp_count: int,
    ) -> pipeline.PipelineState:
        """Send one warp's tokens of one payload plane to their destination ranks.

        A token nobody asked for is skipped outright rather than staged, which
        covers both a round past the token count and a token whose whole top-k is
        invalid. The staging slot and barrier phase come from ``stage_state``,
        which advances only on the rounds that used a slot, so they stay in step
        with the barriers whichever rounds were skipped. It is returned rather than
        advanced in place: the state is a value, so the caller's copy would not see
        an advance made here, and the other pass shares these barriers.

        Every lane sees the same mask, so the skip and the advance are both
        warp-uniform and the state cannot diverge within a warp.
        """
        depth = self.pusher_pipeline_depth

        for token_round in cutlass.range_constexpr(int(ceil_div(self.max_tokens_per_rank, role_warp_count))):
            token = global_warp_idx + Int32(token_round * role_warp_count)
            any_destination = destination_masks[token_round, 0]
            for word in cutlass.range_constexpr(1, self.destination_mask_words):
                any_destination = any_destination | destination_masks[token_round, word]

            # Round 0's row was preloaded by `_preload_first_row` for every in-range
            # token, so that round consumes its slot whatever the destinations.
            uses_slot = any_destination != cutlass.Uint32(0)
            if cutlass.const_expr(token_round == 0):
                uses_slot = token < Int32(self.max_tokens_per_rank)
            if uses_slot:
                slot_mbarrier = mbarriers + (warp_idx * Int32(depth) + stage_state.index)
                slot_stage = stage[warp_idx, stage_state.index, None]

                iket.range_push("pusher.into_smem")
                if cutlass.const_expr(token_round != 0):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(slot_mbarrier, Int32(row_bytes))
                        tma_load_1d(
                            slot_stage.iterator, source_plane[token, None].iterator, slot_mbarrier, Int32(row_bytes)
                        )
                cute.arch.mbarrier_wait(slot_mbarrier, stage_state.phase)
                iket.range_pop()

                iket.range_push("pusher.out_of_smem")
                dst_row_base = destination_plane[local_rank, token, None].iterator.toint()
                if cutlass.const_expr(self.active_peer_bitscan):
                    rot = local_rank & Int32(31)
                    w_start = (local_rank >> Int32(5)) % Int32(self.destination_mask_words)
                    for w_step in cutlass.range_constexpr(self.destination_mask_words):
                        w = (w_start + Int32(w_step)) % Int32(self.destination_mask_words)
                        mask_w = destination_masks[token_round, 0]
                        for mw in cutlass.range_constexpr(1, self.destination_mask_words):
                            if w == Int32(mw):
                                mask_w = destination_masks[token_round, mw]
                        if mask_w != cutlass.Uint32(0):
                            rot_mask = mask_w
                            if cutlass.const_expr(self.ring_rotate_peers):
                                if rot != Int32(0):
                                    rot_mask = (mask_w >> cutlass.Uint32(rot)) | (
                                        mask_w << cutlass.Uint32(Int32(32) - rot)
                                    )
                            while rot_mask != cutlass.Uint32(0):
                                low_bit = rot_mask & (cutlass.Uint32(0) - rot_mask)
                                bit_pos = Int32(cute.arch.popc(Int32(low_bit - cutlass.Uint32(1))))
                                peer_in_word = ((bit_pos + rot) & Int32(31)) if self.ring_rotate_peers else bit_pos
                                dst_rank = (w << Int32(5)) | peer_in_word
                                peer_offset = peer_rank_ptr_mapper.map(Int64(0), dst_rank, Int64(0))
                                with cute.arch.elect_one():
                                    cp_async_bulk_s2g(
                                        cute.make_ptr(
                                            destination_plane.element_type,
                                            dst_row_base + peer_offset,
                                            AddressSpace.gmem,
                                            assumed_align=16,
                                        ),
                                        slot_stage.iterator,
                                        Int32(row_bytes),
                                    )
                                rot_mask = rot_mask & (rot_mask - cutlass.Uint32(1))
                else:
                    for destination_rank in cutlass.range_constexpr(self.world_size):
                        mask_word = destination_rank // 32
                        peer_bit = cutlass.Uint32(1 << (destination_rank % 32))
                        if (destination_masks[token_round, mask_word] & peer_bit) != cutlass.Uint32(0):
                            peer_offset = peer_rank_ptr_mapper.map(Int64(0), Int32(destination_rank), Int64(0))
                            with cute.arch.elect_one():
                                cp_async_bulk_s2g(
                                    cute.make_ptr(
                                        destination_plane.element_type,
                                        dst_row_base + peer_offset,
                                        AddressSpace.gmem,
                                        assumed_align=16,
                                    ),
                                    slot_stage.iterator,
                                    Int32(row_bytes),
                                )
                cute.arch.cp_async_bulk_commit_group()
                stage_state.advance()
                iket.range_pop()
            cute.arch.sync_warp()
            cute.arch.cp_async_bulk_wait_group(depth - 1, read=True)
        return stage_state

    @cute.jit
    def _publish_payload_once(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        lane_idx: Int32,
    ) -> None:
        """One warp: wait for every data pusher's completed writes, one system fence, one flag per peer.

        Causality: bulk writes -> wait_group -> release.gpu (pusher) -> acquire.gpu
        (here) -> fence.sys -> flag, so a peer that acquires the flag sees the rows.
        """
        previous_done = Int32(0)
        if cutlass.const_expr(not self.ready_counters_never_reset):
            previous_done = self._tail.previous_done_observation(device_workspace)
        if cutlass.const_expr(self.phase_prof):
            prof_addr_6 = device_workspace.ptr(self.phase_prof_region).toint() + Int64(6 * 8)
            pd_ptr = device_workspace.ptr(self.pushers_done_region)
            if lane_idx == Int32(0):
                spin_wait(pd_ptr, lambda value: value == Int32(self.data_pusher_cta_count), scope="gpu")
        else:
            if lane_idx == Int32(0):
                spin_wait(
                    device_workspace.ptr(self.pushers_done_region),
                    lambda value: value == Int32(self.data_pusher_cta_count),
                    scope="gpu",
                )
        cute.arch.sync_warp()
        cute.arch.fence_acq_rel_sys()
        if cutlass.const_expr(self.phase_prof):
            if lane_idx == Int32(0):
                st_relaxed_gpu_b64(prof_addr_6, read_globaltimer())
        if lane_idx < Int32(self.world_size):
            epoch = Int32(0)
            if cutlass.const_expr(self.ready_counters_never_reset):
                epoch = cute.arch.load(device_workspace.ptr(self.call_sync_region), Int32, sem="relaxed", scope="gpu")
            else:
                self._tail.wait_previous_done(device_workspace, previous_done)
            counter_address = device_workspace.ptr(self.token_data_ready_region).toint()
            slot_offset = Int64(self.ready_counter_slot(epoch) * Int32(4))
            delta = self.ready_counter_delta(epoch)
            # Lane l signals peers l, l + 32, ...: one warp covers every rank of a world larger than 32.
            for peer_round in cutlass.range_constexpr(self.destination_mask_words):
                peer = lane_idx + Int32(peer_round * 32)
                if peer < Int32(self.world_size):
                    red_add_relaxed_sys_s32(peer_rank_ptr_mapper.map(counter_address, peer, slot_offset), delta)

    @cute.jit
    def _publish_payload_flags(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        thread_idx: Int32,
        region_name: str,
        previous_done: Int32,
    ) -> None:
        """Drain both payload passes, then tell every peer this pusher is finished.

        The flags go to all peers, including ones this CTA sent nothing to: a peer
        counts publications, so a silent pusher would leave it short.

        The fan-out gives each lane a different peer, so the address is not
        warp-uniform and the asynchronous release reduction -- whose operands come
        from uniform registers -- cannot be used here. One system fence covering
        both counters is what replaces it, and covering both is why the two passes
        share this publication point.
        """
        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_threads()
        cute.arch.fence_acq_rel_sys()
        if thread_idx < Int32(self.world_size):
            epoch = Int32(0)
            if cutlass.const_expr(self.ready_counters_never_reset):
                epoch = cute.arch.load(device_workspace.ptr(self.call_sync_region), Int32, sem="relaxed", scope="gpu")
            else:
                self._tail.wait_previous_done(device_workspace, previous_done)
            counter_address = device_workspace.ptr(region_name).toint()
            red_add_relaxed_sys_s32(
                peer_rank_ptr_mapper.map(counter_address, thread_idx, Int64(self.ready_counter_slot(epoch) * Int32(4))),
                self.ready_counter_delta(epoch),
            )

    @cute.jit
    def _run_sort_compact_preprefix(
        self,
        device_workspace: DeviceWorkspace,
        local_rank: Int32,
        smem_base: cute.Pointer,
        first_peer: Int32,
        thread_idx: Int32,
    ) -> None:
        """Poll all P peers' packed counts + compact route words into registers in parallel
        while helper runs fold+rank+prefix, then scatter straight from registers once prefix_ready fires."""
        p_cnt = self.effective_peers_per_exchange_cta
        pw = self.packed_count_words
        peer_counts = self._smem_workspace.tensor(self.sort_peer_counts_region, smem_base)
        multi_base = self._smem_workspace.tensor(self.sort_multi_base_region, smem_base)
        call_tag_p = self._call_tag(device_workspace)
        present_zero_p = Int64(call_tag_p) << Int64(32)

        if thread_idx < Int32(p_cnt):
            peer_counts[thread_idx] = Int32(0)
        cute.arch.sync_threads()

        # Phase 1a: Poll all P * pw packed count words in ONE single poll_ll_words call (before prefix_ready!)
        count_inbox_addr = device_workspace.ptr(self.count_ll_inbox_region).toint()
        total_cw = p_cnt * pw
        cw_rounds = ceil_div(total_cw, self.threads_per_cta)
        cw_words = cute.make_rmem_tensor((cw_rounds,), Int64)
        cw_addrs = cute.make_rmem_tensor((cw_rounds,), Int64)
        for cr in cutlass.range_constexpr(cw_rounds):
            c_idx = Int32(cr * self.threads_per_cta) + thread_idx
            cw_addrs[cr] = count_inbox_addr
            cw_words[cr] = present_zero_p
            if c_idx < Int32(total_cw):
                p_i = c_idx // Int32(pw)
                w_i = c_idx - p_i * Int32(pw)
                src_p = first_peer + p_i
                if src_p < Int32(self.world_size):
                    addr_cw = (
                        count_inbox_addr
                        + Int64(src_p * Int32(self.local_expert_bucket_count) + w_i) * Int64(8)
                    )
                    cw_addrs[cr] = addr_cw
                    cw_words[cr] = load_ll_word(addr_cw)
        poll_ll_words(cw_words, cw_addrs, cw_rounds, call_tag_p)
        for cr in cutlass.range_constexpr(cw_rounds):
            c_idx = Int32(cr * self.threads_per_cta) + thread_idx
            if c_idx < Int32(total_cw):
                p_i = c_idx // Int32(pw)
                src_p = first_peer + p_i
                if src_p < Int32(self.world_size):
                    pv = Int32(cw_words[cr] & Int64(0xFFFFFFFF))
                    s4 = (
                        (pv & Int32(0xFF))
                        + ((pv >> Int32(8)) & Int32(0xFF))
                        + ((pv >> Int32(16)) & Int32(0xFF))
                        + ((pv >> Int32(24)) & Int32(0xFF))
                    )
                    if s4 > Int32(0):
                        cute.arch.atomic_add(peer_counts.iterator + p_i, s4, sem="relaxed", scope="cta")
        cute.arch.sync_threads()

        # Prefix-sum peer_counts across p_cnt (compile-time tiny loop, P=1..2)
        p_offs = cute.make_rmem_tensor((p_cnt,), cutlass.Int32)
        n_total = Int32(0)
        for p_i in cutlass.range_constexpr(p_cnt):
            p_offs[p_i] = n_total
            n_total = n_total + peer_counts[Int32(p_i)]

        # Phase 1b: Poll ALL n_total compact route words across ALL P peers simultaneously into REGISTERS!
        max_rounds = ceil_div(p_cnt * self.routes_per_rank, self.threads_per_cta)
        reg_vals = cute.make_rmem_tensor((max_rounds,), cutlass.Int32)
        reg_pidx = cute.make_rmem_tensor((max_rounds,), cutlass.Int32)
        topk_inbox_base = device_workspace.ptr(self.topk_index_inbox_region).toint()
        slab_stride_elems = Int32(self.routes_per_rank)

        if n_total > Int32(0):
            for r_round in cutlass.range_constexpr(max_rounds):
                base_pos = Int32(r_round * self.threads_per_cta)
                reg_vals[r_round] = Int32(0)
                reg_pidx[r_round] = Int32(0)
                if base_pos < n_total:
                    pos = base_pos + thread_idx
                    w1 = cute.make_rmem_tensor((1,), Int64)
                    a1 = cute.make_rmem_tensor((1,), Int64)
                    a1[0] = topk_inbox_base
                    w1[0] = present_zero_p
                    if pos < n_total:
                        sel_p = Int32(0)
                        sel_loc = pos
                        for p_i in cutlass.range_constexpr(p_cnt):
                            if pos >= p_offs[p_i]:
                                sel_p = Int32(p_i)
                                sel_loc = pos - p_offs[p_i]
                        reg_pidx[r_round] = sel_p
                        src_r = first_peer + sel_p
                        addr_r = topk_inbox_base + Int64(src_r * slab_stride_elems + sel_loc) * Int64(8)
                        a1[0] = addr_r
                        w1[0] = load_ll_word(addr_r)
                    poll_ll_words(w1, a1, 1, call_tag_p)
                    if pos < n_total:
                        reg_vals[r_round] = Int32(w1[0] & Int64(0xFFFFFFFF))

        # Phase 2: UNCONDITIONALLY wait prefix_ready == my_prefix_tag (EVEN when n_total == 0!) BEFORE publishing metadata_ready!
        # Restores causal invariant: helper finishes prefix -> ALL exchange CTAs observe prefix_ready -> metadata_ready -> MegaMoE tail_reset.
        if thread_idx == Int32(0):
            my_prefix_tag = (
                cute.arch.load(device_workspace.ptr(self.call_sync_region), Int32, sem="relaxed", scope="gpu")
                + Int32(1)
            )
            spin_wait(device_workspace.ptr(self.prefix_ready_region), lambda value: value == my_prefix_tag, scope="gpu")
        cute.arch.sync_threads()

        if n_total > Int32(0):
            source_expert_base_p = device_workspace.tensor(self.source_expert_base_region)
            total_bases = p_cnt * self.local_expert_bucket_count
            for br in cutlass.range_constexpr(ceil_div(total_bases, self.threads_per_cta)):
                bi = Int32(br * self.threads_per_cta) + thread_idx
                if bi < Int32(total_bases):
                    p_i = bi // Int32(self.local_expert_bucket_count)
                    bkt = bi - p_i * Int32(self.local_expert_bucket_count)
                    src_r = first_peer + p_i
                    if src_r < Int32(self.world_size):
                        multi_base[p_i, bkt] = source_expert_base_p[src_r, bkt]
            cute.arch.sync_threads()

            gather_index_p = device_workspace.tensor(self.gather_index_region)
            if cutlass.const_expr((not self.sf_plain_transport) or self.sf_plain_early_refine):
                row_source_ll_addr_p = device_workspace.ptr(self.refine_row_source_ll_region).toint()
            token_metadata_p = device_workspace.tensor(self.token_src_metadata_region)

            for r_round in cutlass.range_constexpr(max_rounds):
                base_pos = Int32(r_round * self.threads_per_cta)
                if base_pos < n_total:
                    pos = base_pos + thread_idx
                    if pos < n_total:
                        pw_v = reg_vals[r_round]
                        p_i = reg_pidx[r_round]
                        src_r = first_peer + p_i
                        bkt_p = pw_v >> Int32(20)
                        off_p = (pw_v >> Int32(12)) & Int32(0xFF)
                        rt_p = pw_v & Int32(0xFFF)
                        src_tok_p = rt_p // Int32(self.topk)
                        src_slot_p = rt_p % Int32(self.topk)
                        pool_row_p = multi_base[p_i, bkt_p] + off_p
                        dense_row_p = src_r * Int32(self.max_tokens_per_rank) + src_tok_p
                        gather_index_p[pool_row_p] = dense_row_p
                        if cutlass.const_expr((not self.sf_plain_transport) or self.sf_plain_early_refine):
                            st_relaxed_gpu_b64(
                                row_source_ll_addr_p + Int64(pool_row_p) * Int64(8),
                                (Int64(call_tag_p) << Int64(32)) | Int64(dense_row_p),
                            )
                        token_metadata_p[pool_row_p] = TokenSrcMetadata(
                            src_rank=src_r, src_token=src_tok_p, src_topk=src_slot_p
                        ).pack()

        cute.arch.sync_threads()
        valid_peers = Int32(self.world_size) - first_peer
        if valid_peers > Int32(p_cnt):
            valid_peers = Int32(p_cnt)
        if cutlass.const_expr(self.phase_prof):
            prof_addr_5p = device_workspace.ptr(self.phase_prof_region).toint() + Int64(5 * 8)
            meta_ptr_5p = device_workspace.ptr(self.metadata_ready_region)
            if thread_idx == Int32(0):
                prev_m = cute.arch.atomic_add(meta_ptr_5p, valid_peers, sem="release", scope="gpu")
                if prev_m + valid_peers == Int32(self.metadata_ready_target):
                    st_relaxed_gpu_b64(prof_addr_5p, read_globaltimer())
        else:
            if thread_idx == Int32(0):
                red_async_add_release_gpu_s32(device_workspace.ptr(self.metadata_ready_region), valid_peers)

    @cute.jit
    def _run_sort_compact(
        self,
        device_workspace: DeviceWorkspace,
        local_rank: Int32,
        smem_base: cute.Pointer,
        source_rank: Int32,
        thread_idx: Int32,
    ) -> None:
        base_row_c = self._smem_workspace.tensor(self.sort_prefix_region, smem_base)
        call_tag_c = self._call_tag(device_workspace)
        if thread_idx == Int32(0):
            spin_wait(device_workspace.ptr(self.prefix_ready_region), lambda value: value == Int32(1), scope="gpu")
        cute.arch.sync_threads()

        n_routes = device_workspace.tensor(self.source_route_totals_region)[source_rank]
        if n_routes > Int32(0):
            source_expert_base_c = device_workspace.tensor(self.source_expert_base_region)
            for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
                bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if bucket < Int32(self.local_expert_bucket_count):
                    base_row_c[bucket] = source_expert_base_c[source_rank, bucket]
            cute.arch.sync_threads()

            index_slab_address_c = device_workspace.tensor(self.topk_index_inbox_region)[source_rank, None].iterator.toint()
            gather_index_c = device_workspace.tensor(self.gather_index_region)
            if cutlass.const_expr((not self.sf_plain_transport) or self.sf_plain_early_refine):
                row_source_ll_address_c = device_workspace.ptr(self.refine_row_source_ll_region).toint()
            token_metadata_c = device_workspace.tensor(self.token_src_metadata_region)
            dense_row_begin_c = source_rank * Int32(self.max_tokens_per_rank)
            present_zero_s = Int64(call_tag_c) << Int64(32)
            route_rounds_c = ceil_div(self.routes_per_rank, self.threads_per_cta)
            for r_round in cutlass.range_constexpr(route_rounds_c):
                base_pos = Int32(r_round * self.threads_per_cta)
                if base_pos < n_routes:
                    pos = base_pos + thread_idx
                    words_1 = cute.make_rmem_tensor((1,), Int64)
                    addrs_1 = cute.make_rmem_tensor((1,), Int64)
                    if pos < n_routes:
                        addr_p = index_slab_address_c + Int64(pos) * Int64(8)
                        addrs_1[0] = addr_p
                        words_1[0] = load_ll_word(addr_p)
                    else:
                        addrs_1[0] = index_slab_address_c
                        words_1[0] = present_zero_s
                    poll_ll_words(words_1, addrs_1, 1, call_tag_c)
                    if pos < n_routes:
                        pw_val = Int32(words_1[0] & Int64(0xFFFFFFFF))
                        bkt_c = pw_val >> Int32(20)
                        off_c = (pw_val >> Int32(12)) & Int32(0xFF)
                        rt_c = pw_val & Int32(0xFFF)
                        src_tok_c = rt_c // Int32(self.topk)
                        src_slot_c = rt_c % Int32(self.topk)
                        pool_row_c = base_row_c[bkt_c] + off_c
                        gather_index_c[pool_row_c] = dense_row_begin_c + src_tok_c
                        if cutlass.const_expr((not self.sf_plain_transport) or self.sf_plain_early_refine):
                            st_relaxed_gpu_b64(
                                row_source_ll_address_c + Int64(pool_row_c) * Int64(8),
                                (Int64(call_tag_c) << Int64(32)) | Int64(dense_row_begin_c + src_tok_c),
                            )
                        token_metadata_c[pool_row_c] = TokenSrcMetadata(
                            src_rank=source_rank, src_token=src_tok_c, src_topk=src_slot_c
                        ).pack()
        cute.arch.sync_threads()
        if cutlass.const_expr(self.phase_prof):
            prof_addr_5c = device_workspace.ptr(self.phase_prof_region).toint() + Int64(5 * 8)
            meta_ptr_5c = device_workspace.ptr(self.metadata_ready_region)
            if thread_idx == Int32(0):
                prev_m = cute.arch.atomic_add(meta_ptr_5c, Int32(1), sem="release", scope="gpu")
                if prev_m == Int32(self.metadata_ready_target - 1):
                    st_relaxed_gpu_b64(prof_addr_5c, read_globaltimer())
        else:
            if thread_idx == Int32(0):
                red_async_add_release_gpu_s32(device_workspace.ptr(self.metadata_ready_region), Int32(1))

    @cute.jit
    def _run_sort(
        self,
        device_workspace: DeviceWorkspace,
        local_rank: Int32,
        smem_base: cute.Pointer,
        source_rank: Int32,
        thread_idx: Int32,
    ) -> None:
        """Bucket one source rank's routes by local expert, then place them.

        Waiting on one source's slot rather than on all of them means an
        early-arriving peer gets counted while the last one is still on the wire.

        The bucket index and within-bucket offset stay in registers across the wait
        for the global prefix. Staging the sorted routes in SMEM instead would cost
        a round trip to save registers that are not scarce here.
        """
        histogram = self._smem_workspace.tensor(self.sort_histogram_region, smem_base)
        base_row = self._smem_workspace.tensor(self.sort_prefix_region, smem_base)

        for bucket_round in cutlass.range_constexpr(ceil_div(self.histogram_bucket_count, self.threads_per_cta)):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.histogram_bucket_count):
                histogram[bucket] = Int32(0)

        # The histogram is zeroed by other threads than the ones that count into it.
        cute.arch.sync_threads()
        call_tag = self._call_tag(device_workspace)

        iket.range_push("sort.count")
        route_rounds = ceil_div(self.routes_per_rank, self.threads_per_cta)
        buckets = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)
        offsets = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)

        # Indexed with the (token, slot) pair rather than a flat route number. A
        # single integer coordinate into a rank-2 layout walks it leftmost-mode
        # fastest, which would classify one route while labelling another; the pair
        # is both the address and the route identity, so the two cannot drift.
        index_slab_address = device_workspace.tensor(self.topk_index_inbox_region)[source_rank, None].iterator.toint()
        local_expert_begin = local_rank * Int32(self.experts_per_rank)

        # All of a chunk's route words are loaded before any tag is tested: polling them
        # one at a time costs one dependent round trip per route round (8 for 2048
        # routes), even when every word has already landed.
        present_invalid = (Int64(call_tag) << Int64(32)) | Int64(self.route_word_invalid)
        for chunk_begin in cutlass.range_constexpr(0, route_rounds, self.sort_poll_chunk):
            chunk_rounds = min(self.sort_poll_chunk, route_rounds - chunk_begin)
            words = cute.make_rmem_tensor((chunk_rounds,), Int64)
            addresses = cute.make_rmem_tensor((chunk_rounds,), Int64)
            for j in cutlass.range_constexpr(chunk_rounds):
                route = Int32((chunk_begin + j) * self.threads_per_cta) + thread_idx
                addresses[j] = index_slab_address + Int64(route) * Int64(8)
                # A route past the plane reads as a present, unrouted word.
                words[j] = present_invalid
                if route < Int32(self.routes_per_rank):
                    words[j] = load_ll_word(addresses[j])
            poll_ll_words(words, addresses, chunk_rounds, call_tag)
            for j in cutlass.range_constexpr(chunk_rounds):
                # The sender packed (local expert, offset in this source's segment).
                route_word = Int32(words[j] & Int64(0xFFFFFFFF))
                buckets[chunk_begin + j] = Int32(self.trash_bucket_index)
                offsets[chunk_begin + j] = Int32(0)
                if route_word != Int32(self.route_word_invalid):
                    buckets[chunk_begin + j] = route_word >> Int32(16)
                    offsets[chunk_begin + j] = route_word & Int32(0xFFFF)
        iket.range_pop()

        iket.range_push("sort.wait_prefix")
        if thread_idx == Int32(0):
            spin_wait(device_workspace.ptr(self.prefix_ready_region), lambda value: value == Int32(1), scope="gpu")
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("sort.scatter")
        # This source's segment start inside each expert, staged once: every thread
        # needs it for up to `route_rounds` unrelated buckets.
        source_expert_base = device_workspace.tensor(self.source_expert_base_region)
        for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.local_expert_bucket_count):
                base_row[bucket] = source_expert_base[source_rank, bucket]
        cute.arch.sync_threads()

        gather_index = device_workspace.tensor(self.gather_index_region)
        if cutlass.const_expr((not self.sf_plain_transport) or self.sf_plain_early_refine):
            row_source_ll_address = device_workspace.ptr(self.refine_row_source_ll_region).toint()
        token_metadata = device_workspace.tensor(self.token_src_metadata_region)
        routed_scores = self.fc1_topk_scores_tensor(device_workspace)
        if cutlass.const_expr(self.apply_topk_at_fc1):
            score_slab_address = device_workspace.tensor(self.topk_score_inbox_region)[source_rank, None].iterator.toint()
        dense_row_begin = source_rank * Int32(self.max_tokens_per_rank)

        present_zero = Int64(call_tag) << Int64(32)
        for chunk_begin in cutlass.range_constexpr(0, route_rounds, self.sort_poll_chunk):
            chunk_rounds = min(self.sort_poll_chunk, route_rounds - chunk_begin)
            if cutlass.const_expr(self.apply_topk_at_fc1):
                # The scores travel right behind their route words; load the chunk's
                # together, as for the routes.
                score_words = cute.make_rmem_tensor((chunk_rounds,), Int64)
                score_addresses = cute.make_rmem_tensor((chunk_rounds,), Int64)
                for j in cutlass.range_constexpr(chunk_rounds):
                    route = Int32((chunk_begin + j) * self.threads_per_cta) + thread_idx
                    score_addresses[j] = score_slab_address + Int64(route) * Int64(8)
                    score_words[j] = present_zero
                    if buckets[chunk_begin + j] != Int32(self.trash_bucket_index):
                        score_words[j] = load_ll_word(score_addresses[j])
                poll_ll_words(score_words, score_addresses, chunk_rounds, call_tag)
            for j in cutlass.range_constexpr(chunk_rounds):
                route_round = chunk_begin + j
                route = Int32(route_round * self.threads_per_cta) + thread_idx
                if buckets[route_round] != Int32(self.trash_bucket_index):
                    source_token = route // Int32(self.topk)
                    source_slot = route % Int32(self.topk)
                    pool_row = base_row[buckets[route_round]] + offsets[route_round]
                    gather_index[pool_row] = dense_row_begin + source_token
                    if cutlass.const_expr((not self.sf_plain_transport) or self.sf_plain_early_refine):
                        st_relaxed_gpu_b64(
                            row_source_ll_address + Int64(pool_row) * Int64(8),
                            (Int64(call_tag) << Int64(32)) | Int64(dense_row_begin + source_token),
                        )
                    token_metadata[pool_row] = TokenSrcMetadata(
                        src_rank=source_rank, src_token=source_token, src_topk=source_slot
                    ).pack()
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        routed_scores[pool_row] = _int32_bits_to_float32(Int32(score_words[j] & Int64(0xFFFFFFFF)))

        cute.arch.sync_threads()
        if cutlass.const_expr(self.phase_prof):
            prof_addr_5 = device_workspace.ptr(self.phase_prof_region).toint() + Int64(5 * 8)
            meta_ptr_5 = device_workspace.ptr(self.metadata_ready_region)
            if thread_idx == Int32(0):
                prev_m = cute.arch.atomic_add(meta_ptr_5, Int32(1), sem="release", scope="gpu")
                if prev_m == Int32(self.metadata_ready_target - 1):
                    st_relaxed_gpu_b64(prof_addr_5, read_globaltimer())
        else:
            if thread_idx == Int32(0):
                red_async_add_release_gpu_s32(device_workspace.ptr(self.metadata_ready_region), Int32(1))
        iket.range_pop()

    @cute.jit
    def _run_helper(
        self, device_workspace: DeviceWorkspace, local_rank: Int32, smem_base: cute.Pointer, thread_idx: Int32
    ) -> None:
        """Fold the W count rows into per-expert sizes and both row-space prefixes.

        ``expert_sizes`` and its flag go out before the prefixes: the main kernel's
        scheduler only needs the sizes to lay out work and start streaming weights,
        so it should not wait for tables that only the sort workers read.

        The processing order is settled here as well, between the fold and that
        flag, because it is the earliest point at which every expert's load is
        known and the latest at which the per-slot sizes the flag releases can
        still be written. Everything the phase produces is covered by the flag's
        release, and the only reader of the order -- the main kernel's scheduler
        warp -- is also the only waiter on the flag, so the order needs no
        counter of its own.
        """
        lane_idx = thread_idx % Int32(32)
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        count_matrix = self._smem_workspace.tensor(self.helper_count_matrix_region, smem_base)
        totals = self._smem_workspace.tensor(self.helper_totals_region, smem_base)
        scan_input = self._smem_workspace.tensor(self.helper_scan_input_region, smem_base)
        prefix = self._smem_workspace.tensor(self.helper_prefix_region, smem_base)
        warp_totals = self._smem_workspace.tensor(self.helper_warp_totals_region, smem_base)

        iket.range_push("helper.wait_counts")
        call_tag = self._call_tag(device_workspace)
        count_inbox_address = device_workspace.ptr(self.count_ll_inbox_region).toint()
        iket.range_pop()

        iket.range_push("helper.fold")
        bucket_rounds = ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
        if cutlass.const_expr(self.use_compact_exchange):
            pw = self.packed_count_words
            total_pcells = self.world_size * pw
            pcell_rounds = ceil_div(total_pcells, self.threads_per_cta)
            pcell_words = cute.make_rmem_tensor((pcell_rounds,), Int64)
            pcell_addrs = cute.make_rmem_tensor((pcell_rounds,), Int64)
            present_zero_c = Int64(call_tag) << Int64(32)
            for pcell_round in cutlass.range_constexpr(pcell_rounds):
                pcell = Int32(pcell_round * self.threads_per_cta) + thread_idx
                if pcell < Int32(total_pcells):
                    src_r = pcell // Int32(pw)
                    w_i = pcell - src_r * Int32(pw)
                    addr_c = (
                        count_inbox_address
                        + Int64(src_r * Int32(self.local_expert_bucket_count) + w_i) * Int64(8)
                    )
                    pcell_addrs[pcell_round] = addr_c
                    pcell_words[pcell_round] = load_ll_word(addr_c)
                else:
                    pcell_addrs[pcell_round] = count_inbox_address
                    pcell_words[pcell_round] = present_zero_c
            poll_ll_words(pcell_words, pcell_addrs, pcell_rounds, call_tag)
            if cutlass.const_expr(self.phase_prof):
                cute.arch.sync_threads()
                prof_addr_2a = device_workspace.ptr(self.phase_prof_region).toint() + Int64(2 * 8)
                if thread_idx == Int32(0):
                    st_relaxed_gpu_b64(prof_addr_2a, read_globaltimer())
            for pcell_round in cutlass.range_constexpr(pcell_rounds):
                pcell = Int32(pcell_round * self.threads_per_cta) + thread_idx
                if pcell < Int32(total_pcells):
                    src_r = pcell // Int32(pw)
                    w_i = pcell - src_r * Int32(pw)
                    packed_v = Int32(pcell_words[pcell_round] & Int64(0xFFFFFFFF))
                    b_base = w_i * Int32(4)
                    count_matrix[src_r, b_base] = packed_v & Int32(0xFF)
                    if b_base + Int32(1) < Int32(self.local_expert_bucket_count):
                        count_matrix[src_r, b_base + Int32(1)] = (packed_v >> Int32(8)) & Int32(0xFF)
                    if b_base + Int32(2) < Int32(self.local_expert_bucket_count):
                        count_matrix[src_r, b_base + Int32(2)] = (packed_v >> Int32(16)) & Int32(0xFF)
                    if b_base + Int32(3) < Int32(self.local_expert_bucket_count):
                        count_matrix[src_r, b_base + Int32(3)] = (packed_v >> Int32(24)) & Int32(0xFF)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.fast_helper and self.use_par_sort):
                num_warps_h = self.threads_per_cta // 32
                rank_chunks_h = ceil_div(self.world_size, 32)
                for b_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, num_warps_h)):
                    bkt_h = Int32(b_round * num_warps_h) + warp_idx
                    if bkt_h < Int32(self.local_expert_bucket_count):
                        acc_h = Int32(0)
                        for rc_h in cutlass.range_constexpr(rank_chunks_h):
                            sr_h = Int32(rc_h * 32) + lane_idx
                            if sr_h < Int32(self.world_size):
                                acc_h = acc_h + count_matrix[sr_h, bkt_h]
                        for sh in cutlass.range_constexpr(5):
                            acc_h = acc_h + Int32(cute.arch.shuffle_sync(acc_h, lane_idx ^ Int32(16 >> sh)))
                        if lane_idx == Int32(0):
                            totals[bkt_h] = acc_h
                cute.arch.sync_threads()
            else:
                for bucket_round in cutlass.range_constexpr(bucket_rounds):
                    bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                    if bucket < Int32(self.local_expert_bucket_count):
                        expert_total = Int32(0)
                        for source_rank in cutlass.range_constexpr(self.world_size):
                            expert_total = expert_total + count_matrix[Int32(source_rank), bucket]
                        totals[bucket] = expert_total
                src_totals = device_workspace.tensor(self.source_route_totals_region)
                for s_round in cutlass.range_constexpr(ceil_div(self.world_size, self.threads_per_cta)):
                    sr = Int32(s_round * self.threads_per_cta) + thread_idx
                    if sr < Int32(self.world_size):
                        st_tot = Int32(0)
                        for bkt_i in cutlass.range_constexpr(self.local_expert_bucket_count):
                            st_tot = st_tot + count_matrix[sr, Int32(bkt_i)]
                        src_totals[sr] = st_tot
                cute.arch.sync_threads()
        else:
            if cutlass.const_expr(self.helper_2d_poll):
                total_cells = self.world_size * self.local_expert_bucket_count
                cell_rounds = ceil_div(total_cells, self.threads_per_cta)
                cell_words = cute.make_rmem_tensor((cell_rounds,), Int64)
                cell_addrs = cute.make_rmem_tensor((cell_rounds,), Int64)
                present_zero = Int64(call_tag) << Int64(32)
                for cell_round in cutlass.range_constexpr(cell_rounds):
                    cell = Int32(cell_round * self.threads_per_cta) + thread_idx
                    if cell < Int32(total_cells):
                        addr = count_inbox_address + Int64(cell) * Int64(8)
                        cell_addrs[cell_round] = addr
                        cell_words[cell_round] = load_ll_word(addr)
                    else:
                        cell_addrs[cell_round] = count_inbox_address
                        cell_words[cell_round] = present_zero
                poll_ll_words(cell_words, cell_addrs, cell_rounds, call_tag)
                if cutlass.const_expr(self.phase_prof):
                    cute.arch.sync_threads()
                    if thread_idx == Int32(0):
                        device_workspace.tensor(self.phase_prof_region)[2] = read_globaltimer()
                for cell_round in cutlass.range_constexpr(cell_rounds):
                    cell = Int32(cell_round * self.threads_per_cta) + thread_idx
                    if cell < Int32(total_cells):
                        src_rank = cell // Int32(self.local_expert_bucket_count)
                        bkt = cell - src_rank * Int32(self.local_expert_bucket_count)
                        count_matrix[src_rank, bkt] = Int32(cell_words[cell_round] & Int64(0xFFFFFFFF))
                cute.arch.sync_threads()
                for bucket_round in cutlass.range_constexpr(bucket_rounds):
                    bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                    if bucket < Int32(self.local_expert_bucket_count):
                        expert_total = Int32(0)
                        for source_rank in cutlass.range_constexpr(self.world_size):
                            expert_total = expert_total + count_matrix[Int32(source_rank), bucket]
                        totals[bucket] = expert_total
                cute.arch.sync_threads()
            else:
                for bucket_round in cutlass.range_constexpr(bucket_rounds):
                    bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                    if bucket < Int32(self.local_expert_bucket_count):
                        count_words = cute.make_rmem_tensor((self.world_size,), Int64)
                        count_addresses = cute.make_rmem_tensor((self.world_size,), Int64)
                        for source_rank in cutlass.range_constexpr(self.world_size):
                            count_addresses[source_rank] = (
                                count_inbox_address
                                + Int64(source_rank * self.local_expert_bucket_count) * Int64(8)
                                + Int64(bucket) * Int64(8)
                            )
                            count_words[source_rank] = load_ll_word(count_addresses[source_rank])
                        poll_ll_words(count_words, count_addresses, self.world_size, call_tag)
                        expert_total = Int32(0)
                        for source_rank in cutlass.range_constexpr(self.world_size):
                            source_count = Int32(count_words[source_rank] & Int64(0xFFFFFFFF))
                            count_matrix[Int32(source_rank), bucket] = source_count
                            expert_total = expert_total + source_count
                        totals[bucket] = expert_total
                cute.arch.sync_threads()

        iket.range_push("helper.rank_by_load")
        self._rank_experts_by_load(device_workspace, smem_base, thread_idx, lane_idx, warp_idx)
        iket.range_pop()

        expert_sizes = device_workspace.tensor(self.expert_sizes_region)
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.experts_per_rank):
                expert_sizes[bucket] = totals[bucket]
        cute.arch.sync_threads()
        if cutlass.const_expr(self.phase_prof):
            prof_addr_3 = device_workspace.ptr(self.phase_prof_region).toint() + Int64(3 * 8)
            if thread_idx == Int32(0):
                red_async_add_release_gpu_s32(device_workspace.ptr(self.sizes_ready_region), Int32(1))
                st_relaxed_gpu_b64(prof_addr_3, read_globaltimer())
        else:
            if thread_idx == Int32(0):
                red_async_add_release_gpu_s32(device_workspace.ptr(self.sizes_ready_region), Int32(1))
        iket.range_pop()

        iket.range_push("helper.prefix")
        # Every prefix below walks the order the pool is physically laid out in,
        # which is the slot order rather than the expert order. The bases
        # themselves stay keyed by expert, because every reader of them -- the
        # source segment bases, the refine expert table, and the main kernel's
        # gather -- addresses an expert rather than a slot.
        loads_in_scan_order = self._smem_workspace.tensor(self.helper_totals_by_slot_region, smem_base)
        scan_order_experts = self._smem_workspace.tensor(self.helper_slot_to_expert_region, smem_base)

        if cutlass.const_expr(self.fast_helper and self.local_expert_bucket_count <= 32):
            # Run all 3 <=32-element prefix sums in parallel across Warps 0, 1, 2 (1 barrier instead of 9).
            if warp_idx == Int32(0):
                val0 = Int32(0)
                if lane_idx < Int32(self.local_expert_bucket_count):
                    val0 = padded_expert_rows(loads_in_scan_order[lane_idx], self.token_padding_block)
                exc0 = _warp_inclusive_sum(val0, lane_idx) - val0
                if lane_idx < Int32(self.local_expert_bucket_count):
                    device_workspace.tensor(self.data_expert_base_region)[scan_order_experts[lane_idx]] = exc0
            if warp_idx == Int32(1):
                val1 = Int32(0)
                if lane_idx < Int32(self.local_expert_bucket_count):
                    val1 = padded_expert_rows(loads_in_scan_order[lane_idx], self.sf_padding_block)
                exc1 = _warp_inclusive_sum(val1, lane_idx) - val1
                if lane_idx < Int32(self.local_expert_bucket_count):
                    device_workspace.tensor(self.sf_expert_base_region)[scan_order_experts[lane_idx]] = exc1
            if warp_idx == Int32(2):
                val2 = Int32(0)
                if lane_idx < Int32(self.local_expert_bucket_count):
                    val2 = ceil_div(loads_in_scan_order[lane_idx], Int32(self.sf_padding_block))
                inc2 = _warp_inclusive_sum(val2, lane_idx)
                exc2 = inc2 - val2
                if lane_idx < Int32(self.local_expert_bucket_count):
                    device_workspace.tensor(self.refine_block_base_region)[scan_order_experts[lane_idx]] = exc2
                if lane_idx == Int32(self.local_expert_bucket_count - 1):
                    device_workspace.tensor(self.refine_block_total_region)[0] = inc2
            cute.arch.sync_threads()

            # Parallelize source_segment_bases across all 8 warps (256 threads, 32-lane warp prefix).
            data_expert_base_f = device_workspace.tensor(self.data_expert_base_region)
            source_expert_base_f = device_workspace.tensor(self.source_expert_base_region)
            num_warps_f = self.threads_per_cta // 32
            rank_chunks_f = ceil_div(self.world_size, 32)
            for er in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, num_warps_f)):
                bkt_f = Int32(er * num_warps_f) + warp_idx
                if bkt_f < Int32(self.local_expert_bucket_count):
                    carry_f = data_expert_base_f[bkt_f]
                    for rc in cutlass.range_constexpr(rank_chunks_f):
                        rp_f = Int32(rc * 32) + lane_idx
                        cv_f = Int32(0)
                        sr_f = Int32(0)
                        if rp_f < Int32(self.world_size):
                            sr_f = (local_rank + rp_f) % Int32(self.world_size)
                            cv_f = count_matrix[sr_f, bkt_f]
                        inc_f = _warp_inclusive_sum(cv_f, lane_idx)
                        exc_f = inc_f - cv_f
                        if rp_f < Int32(self.world_size):
                            source_expert_base_f[sr_f, bkt_f] = carry_f + exc_f
                        if cutlass.const_expr(rc + 1 < rank_chunks_f):
                            carry_f = carry_f + Int32(cute.arch.shuffle_sync(inc_f, Int32(31)))
        else:
            for padding_block, region_name in (
                (self.token_padding_block, self.data_expert_base_region),
                (self.sf_padding_block, self.sf_expert_base_region),
            ):
                self._publish_padded_prefix(
                    device_workspace,
                    loads_in_scan_order,
                    scan_order_experts,
                    scan_input,
                    prefix,
                    warp_totals,
                    padding_block,
                    region_name,
                    thread_idx,
                    lane_idx,
                    warp_idx,
                )
            self._publish_refine_block_prefix(
                device_workspace,
                loads_in_scan_order,
                scan_order_experts,
                scan_input,
                prefix,
                warp_totals,
                thread_idx,
                lane_idx,
                warp_idx,
            )
            self._publish_source_segment_bases(device_workspace, count_matrix, local_rank, thread_idx)

        cute.arch.sync_threads()
        if cutlass.const_expr(self.phase_prof):
            prof_addr_4 = device_workspace.ptr(self.phase_prof_region).toint() + Int64(4 * 8)
            if thread_idx == Int32(0):
                cute.arch.store(device_workspace.ptr(self.refine_work_counter_region), Int32(0), sem="relaxed", scope="gpu")
                red_async_add_release_gpu_s32(device_workspace.ptr(self.prefix_ready_region), Int32(1))
                st_relaxed_gpu_b64(prof_addr_4, read_globaltimer())
        else:
            if thread_idx == Int32(0):
                cute.arch.store(device_workspace.ptr(self.refine_work_counter_region), Int32(0), sem="relaxed", scope="gpu")
                red_async_add_release_gpu_s32(device_workspace.ptr(self.prefix_ready_region), Int32(1))
        iket.range_pop()

    @cute.jit
    def _rank_experts_by_load(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        thread_idx: Int32,
        lane_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        """Settle the order the main kernel processes this rank's experts in.

        Descending routed load, because the FC2 tiles of a token block cannot
        start until every FC1 tile of that block has finished. Leaving the biggest
        expert for last therefore ends the kernel on a long FC1 stretch followed
        by an FC2 stretch with nothing left to overlap it; taking it first moves
        that pair into the pipeline fill, and the tail becomes a run of small
        experts whose FC1-to-FC2 waits are short and cover each other.

        Two implementations, chosen by whether the expert count fits one warp.
        Both write the same four outputs through ``_place_expert_at_slot``, so
        nothing downstream can tell which one ran.
        """
        if cutlass.const_expr(self.ranks_experts_in_warp):
            self._rank_by_counting_in_warp(device_workspace, smem_base, lane_idx, warp_idx)
        else:
            self._rank_by_load_histogram(device_workspace, smem_base, thread_idx, lane_idx, warp_idx)

    @cute.jit
    def _place_expert_at_slot(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        slot: Int32,
        expert: Int32,
        routed_count: Int32,
    ) -> None:
        """Record one expert's position in the processing order.

        Four destinations, all built from values the caller already holds, which
        is why neither ranking implementation ever reads a load back through the
        permutation it just produced.

        A slot below ``experts_per_rank`` can name a padded bucket, and that is
        harmless rather than merely unlikely: descending order puts every expert
        holding at least one route ahead of every empty one, so such a slot always
        carries a zero size, the scheduler emits no tile for it, and the main
        kernel never translates it.
        """
        self._smem_workspace.tensor(self.helper_slot_to_expert_region, smem_base)[slot] = expert
        self._smem_workspace.tensor(self.helper_totals_by_slot_region, smem_base)[slot] = routed_count
        device_workspace.tensor(self.slot_to_expert_region)[slot] = expert
        if slot < Int32(self.experts_per_rank):
            device_workspace.tensor(self.expert_sizes_by_slot_region)[slot] = routed_count

    @cute.jit
    def _rank_by_counting_in_warp(
        self, device_workspace: DeviceWorkspace, smem_base: cute.Pointer, lane_idx: Int32, warp_idx: Int32
    ) -> None:
        """Rank the experts inside one warp by counting how many outrank each.

        Lane ``e`` carries expert ``e``'s load and each round broadcasts one
        lane's load to all of them, so a lane accumulates its own position. The
        rounds share no state and pipeline; a selection loop over the same values
        would instead serialize on masking out each round's winner, which costs a
        full cross-lane latency per round.

        The comparison is on the exact load rather than on its binade because
        exactness is free here -- the round count is the expert count either way
        -- so this branch resolves orderings the histogram branch leaves tied.
        """
        totals = self._smem_workspace.tensor(self.helper_totals_region, smem_base)
        if warp_idx == Int32(0):
            own_load = Int32(0)
            if lane_idx < Int32(self.local_expert_bucket_count):
                own_load = totals[lane_idx]
            slot = Int32(0)
            for other in cutlass.range_constexpr(self.local_expert_bucket_count):
                other_load = Int32(cute.arch.shuffle_sync(own_load, Int32(other)))
                if (other_load > own_load) | ((other_load == own_load) & (Int32(other) < lane_idx)):
                    slot = slot + Int32(1)
            if lane_idx < Int32(self.local_expert_bucket_count):
                self._place_expert_at_slot(device_workspace, smem_base, slot, lane_idx, own_load)
        cute.arch.sync_threads()

    @cute.jit
    def _rank_by_load_histogram(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        thread_idx: Int32,
        lane_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        """Bucket-sort the experts by descending load binade, at one thread per expert.

        Used once the expert count outgrows a warp, where counting how many
        experts outrank each would be quadratic. Cost here is instead linear in
        the expert count plus the bin count, so it barely moves as the expert
        count grows.

        A single pass, because the atomic does double duty: what it returns is
        this expert's index inside its own bin and what it leaves behind is that
        bin's population. ``_run_sort`` already carries the same trick; only the
        bucket definition differs.
        """
        totals = self._smem_workspace.tensor(self.helper_totals_region, smem_base)
        load_bins = self._smem_workspace.tensor(self.helper_load_bin_region, smem_base)

        bucket_rounds = ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
        keys = cute.make_rmem_tensor((bucket_rounds,), cutlass.Int32)
        offsets_in_bin = cute.make_rmem_tensor((bucket_rounds,), cutlass.Int32)

        if warp_idx == Int32(0):
            load_bins[lane_idx] = Int32(0)
        cute.arch.sync_threads()

        # Key and within-bin index stay in registers across the scan rather than
        # being recomputed after it. Rounds past the bucket count still get a
        # defined key so that no register is read on a path that never wrote it.
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            keys[bucket_round] = Int32(0)
            offsets_in_bin[bucket_round] = Int32(0)
            if bucket < Int32(self.local_expert_bucket_count):
                # No histogram spans the exact counts, so the bin is the binade;
                # inverting it is what makes the prefix below descend.
                binade = Int32(32) - Int32(cute.arch.clz(totals[bucket]))
                keys[bucket_round] = Int32(self.load_bin_count - 1) - binade
                offsets_in_bin[bucket_round] = Int32(
                    cute.arch.atomic_add(load_bins.iterator + keys[bucket_round], Int32(1), sem="relaxed", scope="cta")
                )
        cute.arch.sync_threads()

        # The bin count is exactly a warp, so the populations become slot bases in
        # five shuffles instead of through the CTA-wide shared-memory scan: no
        # warp-total round trip and no barrier inside. In place, because every
        # lane holds its own population in a register before any lane stores.
        if warp_idx == Int32(0):
            population = load_bins[lane_idx]
            load_bins[lane_idx] = _warp_inclusive_sum(population, lane_idx) - population
        cute.arch.sync_threads()

        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.local_expert_bucket_count):
                slot = load_bins[keys[bucket_round]] + offsets_in_bin[bucket_round]
                self._place_expert_at_slot(device_workspace, smem_base, slot, bucket, totals[bucket])
        cute.arch.sync_threads()

    @cute.jit
    def _publish_padded_prefix(
        self,
        device_workspace: DeviceWorkspace,
        loads_in_scan_order: cute.Tensor,
        scan_order_experts: cute.Tensor,
        scan_input: cute.Tensor,
        prefix: cute.Tensor,
        warp_totals: cute.Tensor,
        padding_block: int,
        region_name: str,
        thread_idx: Int32,
        lane_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        """Exclusive prefix of per-expert padded row counts, into one row space.

        The loads are read twice, once per row space, so the padded values go to a
        separate scan input instead of overwriting them.

        The padding call is the shared one the scheduler uses, because the main
        kernel rebuilds these same bases from the sizes it is handed and the two
        have to agree exactly.

        ``scan_order_experts`` is the slot-to-expert order, so the scan accumulates
        along slots and only the store side translates back to an expert.
        """
        bucket_rounds = ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if scan_entry < Int32(self.local_expert_bucket_count):
                scan_input[scan_entry] = padded_expert_rows(loads_in_scan_order[scan_entry], padding_block)
        cute.arch.sync_threads()

        smem_exclusive_prefix(scan_input, prefix, warp_totals, self.threads_per_cta, thread_idx, lane_idx, warp_idx)
        cute.arch.sync_threads()

        destination = device_workspace.tensor(region_name)
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if scan_entry < Int32(self.local_expert_bucket_count):
                destination[scan_order_experts[scan_entry]] = prefix[scan_entry]
        cute.arch.sync_threads()

    @cute.jit
    def _publish_refine_block_prefix(
        self,
        device_workspace: DeviceWorkspace,
        loads_in_scan_order: cute.Tensor,
        scan_order_experts: cute.Tensor,
        scan_input: cute.Tensor,
        prefix: cute.Tensor,
        warp_totals: cute.Tensor,
        thread_idx: Int32,
        lane_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        """Per-expert refine block counts and their prefix.

        A block is one SF padding block of scale-factor rows, the row count of one
        canonical atom. Only blocks holding at least one live route are enumerated:
        padding rows carry scale factors the MMA's dynamic instruction extent never
        reads.

        This count is also what the main kernel waits for on ``fc1_sf_ready``, so
        the divisor here and the one it compares against are the same field.

        Scanning in the same order as the row-space bases is not just for
        symmetry: it makes the linear block index the refine workers claim run
        through the experts in the order the main kernel processes them, so the
        scale factors of the expert scheduled first are also refined first.
        """
        bucket_rounds = ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if scan_entry < Int32(self.local_expert_bucket_count):
                scan_input[scan_entry] = ceil_div(loads_in_scan_order[scan_entry], Int32(self.sf_padding_block))
        cute.arch.sync_threads()

        block_total = smem_exclusive_prefix(
            scan_input, prefix, warp_totals, self.threads_per_cta, thread_idx, lane_idx, warp_idx
        )
        cute.arch.sync_threads()

        destination = device_workspace.tensor(self.refine_block_base_region)
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if scan_entry < Int32(self.local_expert_bucket_count):
                destination[scan_order_experts[scan_entry]] = prefix[scan_entry]
        if thread_idx == Int32(0):
            device_workspace.tensor(self.refine_block_total_region)[0] = block_total
        cute.arch.sync_threads()

    @cute.jit
    def _publish_source_segment_bases(
        self, device_workspace: DeviceWorkspace, count_matrix: cute.Tensor, local_rank: Int32, thread_idx: Int32
    ) -> None:
        """Where each (source rank, expert) segment starts in the data row space.

        Sources are laid out in ring order beginning at this rank, so peers write
        to different offsets within an expert rather than all piling onto its
        front.
        """
        data_expert_base = device_workspace.tensor(self.data_expert_base_region)
        source_expert_base = device_workspace.tensor(self.source_expert_base_region)

        for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.local_expert_bucket_count):
                segment_begin = data_expert_base[bucket]
                for ring_position in cutlass.range_constexpr(self.world_size):
                    source_rank = (local_rank + Int32(ring_position)) % Int32(self.world_size)
                    source_expert_base[source_rank, bucket] = segment_begin
                    segment_begin = segment_begin + count_matrix[source_rank, bucket]
        cute.arch.sync_threads()

    @cute.jit
    def _run_refine(self, device_workspace: DeviceWorkspace, smem_base: cute.Pointer, thread_idx: Int32) -> None:
        """Rewrite the received scale factors into the layout the MMA reads."""
        group_threads = self.refine_warps_per_group * 32
        group_idx = thread_idx // Int32(group_threads)
        thread_in_group = thread_idx % Int32(group_threads)
        # Warp-uniform because a group owns whole warps, which is what makes an
        # implicitly aligned `bar.sync` on a runtime id legal.
        group_barrier = Int32(self.refine_barrier_base) + group_idx

        # Scale factors arrive as tagged LL words, so no flag gates the rows: a
        # staged word whose tag is stale is re-polled where it lands. The expert
        # table and the first claim depend only on the helper's prefix tables, so
        # they run ahead of the metadata; only the row sources wait for it.
        sf_tag = self._call_tag(device_workspace)
        if cutlass.const_expr(self.adaptive_route_experts > 0):
            # Pusher CTAs wrote and read pusher_route_table_region through the generic proxy; order those
            # shared-memory accesses for the async proxy ahead of the CTA barrier before refine reuses the overlay.
            cute.arch.fence_proxy("async.shared", space="cta")
        elif cutlass.const_expr(self.ex_refine_ctas > 0):
            # Order prior generic-proxy SMEM writes from exchange/sort for the async proxy before refine reuses SMEM.
            cute.arch.fence_proxy("async.shared", space="cta")
        iket.range_push("refine.wait_prefix")
        if thread_idx == Int32(0):
            if cutlass.const_expr(self.sf_plain_transport and (not self.sf_plain_early_refine)):
                # Everything up to the first block's row sources depends only on the
                # routing metadata, so it runs ahead of the scale-factor flag.
                spin_wait(
                    device_workspace.ptr(self.metadata_ready_region),
                    lambda value: value == Int32(self.metadata_ready_target),
                    scope="gpu",
                )
            else:
                if cutlass.const_expr(self.use_par_sort):
                    ref_pfx_tag = (
                        cute.arch.load(device_workspace.ptr(self.call_sync_region), Int32, sem="relaxed", scope="gpu")
                        + Int32(1)
                    )
                    spin_wait(
                        device_workspace.ptr(self.prefix_ready_region),
                        lambda value: value == ref_pfx_tag,
                        scope="gpu",
                    )
                else:
                    spin_wait(device_workspace.ptr(self.prefix_ready_region), lambda value: value == Int32(1), scope="gpu")
        cute.arch.sync_threads()
        iket.range_pop()

        group_mbarriers = self._smem_workspace.ptr(self.refine_mbarrier_region, smem_base)
        if thread_idx < Int32(self.refine_participant_groups):
            cute.arch.mbarrier_init(group_mbarriers + thread_idx, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        stage_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        iket.range_push("refine.table")
        expert_table = self._stage_refine_expert_table(device_workspace, smem_base, thread_idx)
        iket.range_pop()
        claim = self._smem_workspace.tensor(self.refine_claim_region, smem_base)
        work_counter = device_workspace.ptr(self.refine_work_counter_region)
        # Work items are (block, column part), block-major, so the claim field
        # that used to hold the block holds the item.
        parts = self.refine_parts_per_block
        block_total = device_workspace.tensor(self.refine_block_total_region)[0] * Int32(parts)

        claim_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128)
        claimed = cute.make_rmem_tensor((self.refine_claim_fields,), cutlass.Int32)

        fc1_sf_ready = device_workspace.ptr(self.fc1_sf_ready_region)
        owning_expert = self._claim_next_block(
            claim, expert_table, work_counter, block_total, group_idx, thread_in_group, group_barrier, group_threads
        )
        cute.copy(claim_atom, claim[group_idx, None], claimed)

        if cutlass.const_expr(self.sf_plain_transport):
            if cutlass.const_expr(self.sf_plain_early_refine):
                source_row = self._block_row_source(
                    device_workspace,
                    claimed[self.refine_claim_data_row],
                    claimed[self.refine_claim_live_rows],
                    thread_in_group,
                    sf_tag,
                )
            else:
                source_row = self._block_row_source_plain(
                    device_workspace, claimed[self.refine_claim_data_row], claimed[self.refine_claim_live_rows], thread_in_group
                )
            iket.range_push("refine.wait_sf")
            if thread_idx == Int32(0):
                sf_epoch = Int32(0)
                if cutlass.const_expr(self.ready_counters_never_reset):
                    sf_epoch = cute.arch.load(device_workspace.ptr(self.call_sync_region), Int32, sem="relaxed", scope="gpu")
                sf_target = self.ready_counter_target(sf_epoch, self.sf_ready_target)
                spin_wait(
                    device_workspace.ptr(self.token_sf_plain_ready_region) + self.ready_counter_slot(sf_epoch),
                    lambda value: value == sf_target,
                    scope="sys",
                )
            cute.arch.sync_threads()
            iket.range_pop()
        else:
            source_row = self._block_row_source(
                device_workspace,
                claimed[self.refine_claim_data_row],
                claimed[self.refine_claim_live_rows],
                thread_in_group,
                sf_tag,
            )

        while claimed[self.refine_claim_block] < block_total:
            if cutlass.const_expr(self.sf_plain_transport):
                stage_state = self._refine_one_block_plain(
                    device_workspace,
                    smem_base,
                    stage_state,
                    source_row,
                    claimed[self.refine_claim_sf_row],
                    claimed[self.refine_claim_live_rows],
                    group_idx,
                    thread_in_group,
                    group_barrier,
                    group_threads,
                )
            else:
                stage_state = self._refine_one_block(
                    device_workspace,
                    smem_base,
                    stage_state,
                    source_row,
                    claimed[self.refine_claim_sf_row],
                    claimed[self.refine_claim_live_rows],
                    claimed[self.refine_claim_block] % Int32(parts),
                    sf_tag,
                    group_idx,
                    thread_in_group,
                    group_barrier,
                    group_threads,
                )
            iket.range_push("refine.publish_block")
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)
            if thread_in_group == Int32(0):
                red_async_add_release_gpu_s32(fc1_sf_ready + owning_expert, Int32(1))
            iket.range_pop()
            owning_expert = self._claim_next_block(
                claim, expert_table, work_counter, block_total, group_idx, thread_in_group, group_barrier, group_threads
            )
            cute.copy(claim_atom, claim[group_idx, None], claimed)
            if cutlass.const_expr(self.sf_plain_transport and (not self.sf_plain_early_refine)):
                source_row = self._block_row_source_plain(
                    device_workspace, claimed[self.refine_claim_data_row], claimed[self.refine_claim_live_rows], thread_in_group
                )
            else:
                source_row = self._block_row_source(
                    device_workspace,
                    claimed[self.refine_claim_data_row],
                    claimed[self.refine_claim_live_rows],
                    thread_in_group,
                    sf_tag,
                )

    @cute.jit
    def _block_row_source(
        self,
        device_workspace: DeviceWorkspace,
        data_row_begin: Int32,
        live_rows: Int32,
        thread_in_group: Int32,
        sf_tag: Int32,
    ) -> Int32:
        """The dense (source rank, token) row this thread stages for a claimed block, or -1 past its live rows.

        Read from ``gather_index`` as soon as a block is claimed, because that
        depends only on the metadata: the load then overlaps the wait for the
        scale-factor flag instead of following it.
        """
        source_row = Int32(-1)
        if thread_in_group < live_rows:
            source_row = poll_ll_word(
                device_workspace.ptr(self.refine_row_source_ll_region).toint()
                + Int64(data_row_begin + thread_in_group) * Int64(8),
                sf_tag,
            )
        return source_row

    @cute.jit
    def _claim_next_block(
        self,
        claim: cute.Tensor,
        expert_table: cute.Tensor,
        work_counter: cute.Pointer,
        block_total: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> Int32:
        """Take the next block and publish everything it implies.

        Only the group's first warp resolves the block, and the barrier that has
        to be here anyway hands the result to the rest. Resolving inside the block
        body instead would have every warp repeat the same ballot and every thread
        the same table lookups to reach one group-uniform answer.

        The fields are assembled in registers and published as one 16-byte store,
        so a reader either sees the whole claim or none of it.

        The owning expert is returned rather than stored with them: only the
        thread that publishes this block's readiness needs it, and that thread is
        in the warp that just resolved it. Widening the claim would cost the
        single-store property for a value no other thread reads.
        """
        owning_expert = Int32(-1)
        if thread_in_group < Int32(32):
            claimed_block = Int32(0)
            if thread_in_group == Int32(0):
                claimed_block = Int32(cute.arch.atomic_add(work_counter, Int32(1), sem="relaxed", scope="gpu"))
            # Broadcast rather than staged through shared memory: the ballot below
            # needs the whole warp to agree on the block, and a shuffle gets it
            # there without a second barrier.
            claimed_block = Int32(cute.arch.shuffle_sync(claimed_block, Int32(0)))

            resolved = cute.make_rmem_tensor((self.refine_claim_fields,), cutlass.Int32)
            resolved[self.refine_claim_block] = claimed_block
            resolved[self.refine_claim_data_row] = Int32(0)
            resolved[self.refine_claim_sf_row] = Int32(0)
            resolved[self.refine_claim_live_rows] = Int32(0)
            if claimed_block < block_total:
                block_rows = Int32(self.sf_padding_block)
                # `claimed_block` is the work item; the rows are its block's.
                item_block = claimed_block // Int32(self.refine_parts_per_block)
                owning_expert = self._resolve_block_expert(expert_table, item_block, thread_in_group)
                rows_before = (item_block - expert_table[self.refine_table_block_base, owning_expert]) * block_rows
                expert_size = expert_table[self.refine_table_expert_size, owning_expert]
                data_base = expert_table[self.refine_table_data_base, owning_expert]
                sf_base = expert_table[self.refine_table_sf_base, owning_expert]
                resolved[self.refine_claim_data_row] = data_base + rows_before
                resolved[self.refine_claim_sf_row] = sf_base + rows_before
                resolved[self.refine_claim_live_rows] = cutlass.min(expert_size - rows_before, block_rows)

            if thread_in_group == Int32(0):
                claim_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128)
                cute.copy(claim_atom, resolved, claim[group_idx, None])
        cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)
        return owning_expert

    @cute.jit
    def _stage_refine_expert_table(
        self, device_workspace: DeviceWorkspace, smem_base: cute.Pointer, thread_idx: Int32
    ) -> cute.Tensor:
        """Bring the four per-expert columns the claim loop needs into SMEM.

        Every thread resolves its block's owning expert by scanning all buckets,
        so these belong in SMEM rather than being re-read from GMEM per block.
        """
        expert_table = self._smem_workspace.tensor(self.refine_expert_table_region, smem_base)
        block_base = device_workspace.tensor(self.refine_block_base_region)
        data_base = device_workspace.tensor(self.data_expert_base_region)
        sf_base = device_workspace.tensor(self.sf_expert_base_region)
        expert_sizes = device_workspace.tensor(self.expert_sizes_region)

        for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, self.threads_per_cta)):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.local_expert_bucket_count):
                expert_table[self.refine_table_block_base, bucket] = block_base[bucket]
                expert_table[self.refine_table_data_base, bucket] = data_base[bucket]
                expert_table[self.refine_table_sf_base, bucket] = sf_base[bucket]
                # `expert_sizes` only covers live experts; padded buckets read as
                # empty so the ownership test rejects them.
                expert_table[self.refine_table_expert_size, bucket] = Int32(0)
                if bucket < Int32(self.experts_per_rank):
                    expert_table[self.refine_table_expert_size, bucket] = expert_sizes[bucket]
        cute.arch.sync_threads()
        return expert_table

    @cute.jit
    def _refine_one_block(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        stage_state: pipeline.PipelineState,
        source_row: Int32,
        sf_row_begin: Int32,
        live_rows: Int32,
        part: Int32,
        sf_tag: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> pipeline.PipelineState:
        """Turn one column part of a 128-row block of LL scale-factor rows into canonical atoms.

        Takes the rows to move rather than the block to resolve: which expert the
        block landed in was settled when it was claimed.

        Both global memory legs are fully coalesced and the whole permutation
        happens in shared memory addressing: rows arrive as contiguous per-token
        runs and leave as contiguous atom runs.
        """
        iket.range_push("refine.into_smem")
        stage_state = self._stage_block_rows(
            device_workspace,
            smem_base,
            stage_state,
            source_row,
            live_rows,
            part,
            group_idx,
            thread_in_group,
            group_barrier,
            group_threads,
        )
        iket.range_pop()

        iket.range_push("refine.out_of_smem")
        self._scatter_block_atoms(
            device_workspace,
            smem_base,
            sf_row_begin,
            live_rows,
            part,
            sf_tag,
            group_idx,
            thread_in_group,
            group_barrier,
            group_threads,
        )
        iket.range_pop()
        return stage_state

    @cute.jit
    def _resolve_block_expert(self, expert_table: cute.Tensor, block_index: Int32, lane_idx: Int32) -> Int32:
        """Which local expert owns a linear refine block.

        One lane per bucket, so the answer comes out of a ballot rather than a scan
        every thread repeats. The whole group works on one block, so a scan would
        have all `group_threads` threads walk every bucket to reach the same
        answer, and would read one bucket broadcast to all lanes instead of one
        bucket per lane.

        Exactly one bucket satisfies the half-open test. Testing the upper bound
        too, rather than just taking the last bucket whose base fits, is what keeps
        empty experts from claiming a block that starts where they end.
        """
        resolved = Int32(0)
        for bucket_round in cutlass.range_constexpr(ceil_div(self.local_expert_bucket_count, 32)):
            bucket = Int32(bucket_round * 32) + lane_idx
            bucket_owns_block = cutlass.Boolean(False)
            if bucket < Int32(self.local_expert_bucket_count):
                bucket_base = expert_table[self.refine_table_block_base, bucket]
                bucket_blocks = ceil_div(
                    expert_table[self.refine_table_expert_size, bucket], Int32(self.sf_padding_block)
                )
                bucket_owns_block = (bucket_base <= block_index) & (block_index < bucket_base + bucket_blocks)
            owning_lane = _first_matching_lane(bucket_owns_block)
            if owning_lane >= Int32(0):
                resolved = Int32(bucket_round * 32) + owning_lane
        return resolved

    @cute.jit
    def _stage_block_rows(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        stage_state: pipeline.PipelineState,
        source_row: Int32,
        live_rows: Int32,
        part: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> pipeline.PipelineState:
        """Pull one column part of 128 gathered scale-factor rows into the staging tile.

        One thread owns one row, so the padded row is a single bulk copy and the
        read side of the permutation never touches global memory again.

        The permutation the canonical layout needs lives here, in which staging row
        a thread writes, rather than in which row it reads back. Both orders are
        equivalent, but this one leaves the ``gather_index`` read sequential and
        costs nothing: a bulk copy's destination address is per-thread anyway.

        Rows past the expert's live count are left holding whatever the previous
        block put there. They land in atoms the MMA does read, but only in N
        columns its dynamic instruction extent excludes.
        """
        ll_sf = self.dense_sf_ll_tensor(device_workspace)
        staging = self._smem_workspace.tensor(self.refine_staging_region, smem_base)
        row_sources = self._smem_workspace.tensor(self.refine_row_source_region, smem_base)
        mbarrier = self._smem_workspace.ptr(self.refine_mbarrier_region, smem_base) + group_idx
        # A run is four LL words, one per atom. The inbox row is run-padded, so a
        # partial last run still reads inside the row. The part's runs land at the
        # start of the staging row; the last part of a row may hold fewer runs.
        run_bytes = self.refine_atoms_per_stage * 8
        part_runs = cutlass.min(
            Int32(self.refine_item_runs), Int32(self.refine_run_count) - part * Int32(self.refine_item_runs)
        )
        row_bytes = part_runs * Int32(run_bytes)
        part_word = part * Int32(self.refine_item_runs * self.refine_atoms_per_stage)
        staging_row = Int32(4) * (thread_in_group % Int32(32)) + thread_in_group // Int32(32)
        # Kept for the stale-word path, which the thread owning the staging row runs.
        row_sources[group_idx, staging_row] = source_row

        if thread_in_group == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(mbarrier, live_rows * row_bytes)
        cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)

        if thread_in_group < live_rows:
            tma_load_1d(
                staging[group_idx, staging_row, None].iterator,
                ll_sf[source_row, None].iterator + part_word,
                mbarrier,
                row_bytes,
            )
        cute.arch.mbarrier_wait(mbarrier, stage_state.phase)
        # One stage, so every advance flips the phase. All 128 threads run the same
        # number of blocks, which is what keeps the phase group-uniform. Returned
        # because the state is a value: an advance made here is invisible upstream.
        stage_state.advance()
        return stage_state

    @cute.jit
    def _scatter_block_atoms(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        sf_row_begin: Int32,
        live_rows: Int32,
        part: Int32,
        sf_tag: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> None:
        """Build canonical atoms from the staged LL words (one column part) and store them.

        Thread ``t`` reads staging row ``t``, which the stage side arranged to hold
        the source row whose canonical position is word ``t`` of the atom. LL word
        ``a`` of a run is exactly that row's four scale factors of atom ``a``, so
        thread ``t`` stores the low half of each word as word ``t`` of the atom.

        The whole item's words are read up front in 16-byte loads (conflict-free at
        the skewed row stride) and their tags checked once, so the run loop below
        only moves bytes. A stale tag means the word had not landed when the row
        was staged: the thread polls it where it lands. Staging rows past the
        block's live rows hold another item's words and are neither checked nor
        stored anywhere the MMA reads.
        """
        staging = self._smem_workspace.tensor(self.refine_staging_region, smem_base)
        row_sources = self._smem_workspace.tensor(self.refine_row_source_region, smem_base)
        output = self._smem_workspace.tensor(self.refine_output_region, smem_base)
        canonical = self.canonical_activation_sf_tensor(device_workspace)
        sf_vec_size = self.quant_kind.sf_vec_size
        columns_per_run = self.refine_run_columns
        atoms_per_run = self.refine_atoms_per_stage
        item_runs = min(self.refine_item_runs, self.refine_run_count)
        item_words = item_runs * atoms_per_run

        staged_words = cute.make_tensor(
            cute.recast_ptr(staging[group_idx, thread_in_group, None].iterator, dtype=cutlass.Int64),
            cute.make_layout((item_words,)),
        )
        words = cute.make_rmem_tensor(cute.make_layout((item_words,)), cutlass.Int64)
        word_load_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int64, num_bits_per_copy=128)
        cute.copy(word_load_atom, cute.zipped_divide(staged_words, (2,)), cute.zipped_divide(words, (2,)))

        # Row `(t % 4) * 32 + t // 4` of the block sits in staging row `t`.
        staged_row = (thread_in_group % Int32(4)) * Int32(32) + thread_in_group // Int32(4)
        part_word = part * Int32(item_words)
        live_words = cutlass.min(Int32(item_words), Int32(self.sf_ll_live_words) - part_word)
        if staged_row < live_rows:
            stale = Int32(0)
            for w in cutlass.range_constexpr(item_words):
                if Int32(w) < live_words:
                    stale = stale | Int32(Int32(words[w] >> Int64(32)) != sf_tag)
            if stale != Int32(0):
                ll_sf = self.dense_sf_ll_tensor(device_workspace)
                row_address = ll_sf[row_sources[group_idx, thread_in_group], None].iterator.toint() + Int64(
                    part_word
                ) * Int64(8)
                for w in cutlass.range_constexpr(item_words):
                    if Int32(w) < live_words:
                        if Int32(words[w] >> Int64(32)) != sf_tag:
                            value = poll_ll_word(row_address + Int64(w * 8), sf_tag)
                            words[w] = (Int64(sf_tag) << Int64(32)) | (Int64(value) & Int64(0xFFFFFFFF))

        for part_run in cutlass.range_constexpr(item_runs):
            run = part * Int32(self.refine_item_runs) + Int32(part_run)
            # Group-uniform: the whole group works on one item.
            if run < Int32(self.refine_run_count):
                stage_slot = part_run % self.refine_output_stages
                live_atoms = cutlass.min(
                    Int32(self.refine_atoms_per_stage),
                    Int32(self.refine_total_atoms) - run * Int32(self.refine_atoms_per_stage),
                )
                # Word `t` of each 512-byte atom of the run.
                out_words = cute.make_tensor(
                    cute.recast_ptr(output[group_idx, stage_slot, None].iterator, dtype=cutlass.Int32),
                    cute.make_layout((128 * atoms_per_run,)),
                )
                for atom in cutlass.range_constexpr(atoms_per_run):
                    out_words[thread_in_group + Int32(atom * 128)] = Int32(
                        words[part_run * atoms_per_run + atom] & Int64(0xFFFFFFFF)
                    )
                # The atoms were written through the generic proxy and leave through the
                # async one (the bulk store below): every writer orders its stores for
                # the async proxy before the barrier hands the slot to the issuer.
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)

                # `sf_row_begin` is atom-aligned and the run starts on an atom
                # boundary, so the tensor's own layout hands back the run base.
                destination = cute.domain_offset((sf_row_begin, run * Int32(columns_per_run * sf_vec_size)), canonical)
                # Elected inside the group's first warp, not in every warp: the stage
                # slot is written cooperatively by all `group_threads` threads, so it
                # leaves as one store. A bare `elect_one` would issue the same address
                # once per warp.
                #
                # Only the live atoms are stored; a partial last run built the rest
                # from staging padding and they have no place in the pool.
                if thread_in_group // Int32(32) == Int32(0):
                    with cute.arch.elect_one():
                        cp_async_bulk_s2g(
                            destination.iterator, output[group_idx, stage_slot, None].iterator, live_atoms * Int32(512)
                        )
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(self.refine_output_stages - 1, read=True)
                cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)

    @cute.jit
    def _block_row_source_plain(
        self, device_workspace: DeviceWorkspace, data_row_begin: Int32, live_rows: Int32, thread_in_group: Int32
    ) -> Int32:
        """The dense (source rank, token) row this thread stages for a claimed block, or -1 past its live rows.

        Read from ``gather_index`` as soon as a block is claimed, because that
        depends only on the metadata: the load then overlaps the wait for the
        scale-factor flag instead of following it.
        """
        source_row = Int32(-1)
        if thread_in_group < live_rows:
            source_row = device_workspace.tensor(self.gather_index_region)[data_row_begin + thread_in_group]
        return source_row

    @cute.jit
    def _refine_one_block_plain(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        stage_state: pipeline.PipelineState,
        source_row: Int32,
        sf_row_begin: Int32,
        live_rows: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> pipeline.PipelineState:
        """Turn one 128-row block of plain scale factors into canonical atoms.

        Takes the rows to move rather than the block to resolve: which expert the
        block landed in was settled when it was claimed.

        Both global memory legs are fully coalesced and the whole permutation
        happens in shared memory addressing: rows arrive as contiguous per-token
        runs and leave as contiguous atom runs.
        """
        iket.range_push("refine.into_smem")
        stage_state = self._stage_block_rows_plain(
            device_workspace,
            smem_base,
            stage_state,
            source_row,
            live_rows,
            group_idx,
            thread_in_group,
            group_barrier,
            group_threads,
        )
        iket.range_pop()

        iket.range_push("refine.out_of_smem")
        self._scatter_block_atoms_plain(
            device_workspace, smem_base, sf_row_begin, group_idx, thread_in_group, group_barrier, group_threads
        )
        iket.range_pop()
        return stage_state

    @cute.jit
    def _stage_block_rows_plain(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        stage_state: pipeline.PipelineState,
        source_row: Int32,
        live_rows: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> pipeline.PipelineState:
        """Pull 128 gathered scale-factor rows into the staging tile.

        One thread owns one row, so the padded row is a single bulk copy and the
        read side of the permutation never touches global memory again.

        The permutation the canonical layout needs lives here, in which staging row
        a thread writes, rather than in which row it reads back. Both orders are
        equivalent, but this one leaves the ``gather_index`` read sequential and
        costs nothing: a bulk copy's destination address is per-thread anyway.

        Rows past the expert's live count are left holding whatever the previous
        block put there. They land in atoms the MMA does read, but only in N
        columns its dynamic instruction extent excludes.
        """
        plain_sf = self.dense_activation_sf_tensor(device_workspace)
        staging = self._smem_workspace.tensor(self.refine_staging_region, smem_base)
        mbarrier = self._smem_workspace.ptr(self.refine_mbarrier_region, smem_base) + group_idx
        # The staging tile's own column extent, which is also the destination row's
        # whole width. Reading it out of the linear plane goes past that plane's
        # `hidden_sf` columns into its row padding, which is why the plane's region
        # has to own that padding rather than just address it.
        row_bytes = self.refine_row_columns * int(self.activation_sf_dtype.width) // 8

        if thread_in_group == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(mbarrier, live_rows * Int32(row_bytes))
        cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)

        if thread_in_group < live_rows:
            staging_row = Int32(4) * (thread_in_group % Int32(32)) + thread_in_group // Int32(32)
            tma_load_1d(
                staging[group_idx, staging_row, None].iterator,
                plain_sf[source_row, None].iterator,
                mbarrier,
                Int32(row_bytes),
            )
        cute.arch.mbarrier_wait(mbarrier, stage_state.phase)
        # One stage, so every advance flips the phase. All 128 threads run the same
        # number of blocks, which is what keeps the phase group-uniform. Returned
        # because the state is a value: an advance made here is invisible upstream.
        stage_state.advance()
        return stage_state

    @cute.jit
    def _scatter_block_atoms_plain(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        sf_row_begin: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> None:
        """Build canonical atoms from the staging tile and store them.

        Thread ``t`` reads staging row ``t``, which the stage side arranged to hold
        the source row whose canonical position is word ``t`` of the atom. Both
        legs are therefore linear across the warp: the read walks consecutive rows
        four banks apart, the store walks consecutive words.
        """
        staging = self._smem_workspace.tensor(self.refine_staging_region, smem_base)
        output = self._smem_workspace.tensor(self.refine_output_region, smem_base)
        canonical = self.canonical_activation_sf_tensor(device_workspace)
        sf_vec_size = self.quant_kind.sf_vec_size
        columns_per_run = self.refine_run_columns

        atom_row_group = thread_in_group % Int32(4)
        atom_row = thread_in_group // Int32(4)
        # The runs tile the row exactly: the staging tile's column extent is the
        # run-aligned one, so a partial last run reads columns past `hidden_sf`
        # that belong to this row rather than to the next.
        staged_runs = cute.zipped_divide(staging[group_idx, thread_in_group, None], (columns_per_run,))

        load_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.activation_sf_dtype, num_bits_per_copy=8 * columns_per_run
        )
        store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.activation_sf_dtype, num_bits_per_copy=32)
        staged_values = cute.make_rmem_tensor(cute.make_layout((columns_per_run,)), self.activation_sf_dtype)
        value_atoms = cute.zipped_divide(staged_values, (4,))

        for run in cutlass.range_constexpr(self.refine_run_count):
            stage_slot = run % self.refine_output_stages
            live_atoms = min(self.refine_atoms_per_stage, self.refine_total_atoms - run * self.refine_atoms_per_stage)
            # One run of atoms, addressed the way the MMA reads it: 32 rows by 4
            # row-groups against 4 scale factors by 4 atoms.
            run_output = cute.make_tensor(
                output[group_idx, stage_slot, None].iterator,
                cute.make_layout(((32, 4), (4, self.refine_atoms_per_stage)), stride=((16, 4), (1, 512))),
            )
            cute.copy(load_atom, staged_runs[None, run], staged_values)
            for atom in cutlass.range_constexpr(self.refine_atoms_per_stage):
                cute.copy(store_atom, value_atoms[None, atom], run_output[(atom_row, atom_row_group), (None, atom)])
            # The atoms were written through the generic proxy and leave through the
            # async one (the bulk store below): every writer orders its stores for
            # the async proxy before the barrier hands the slot to the issuer.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)

            # `sf_row_begin` is atom-aligned and the run starts on an atom
            # boundary, so the tensor's own layout hands back the run base.
            destination = cute.domain_offset((sf_row_begin, Int32(run * columns_per_run * sf_vec_size)), canonical)
            # Elected inside the group's first warp, not in every warp: the stage
            # slot is written cooperatively by all `group_threads` threads, so it
            # leaves as one store. A bare `elect_one` would issue the same address
            # once per warp.
            #
            # Only the live atoms are stored; a partial last run built the rest
            # from staging padding and they have no place in the pool.
            if thread_in_group // Int32(32) == Int32(0):
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(
                        destination.iterator, output[group_idx, stage_slot, None].iterator, Int32(live_atoms * 512)
                    )
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(self.refine_output_stages - 1, read=True)
            cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)

    # ------------------------------------------------------------------
    # DSL plumbing
    # ------------------------------------------------------------------

    def __extract_mlir_values__(self) -> list:
        return []

    def __new_from_mlir_values__(self, values: list) -> "GenphaseTokenComm":
        if values:
            raise ValueError("GenphaseTokenComm carries no MLIR values.")
        return self


__all__ = ["GenphaseTokenComm", "GenphaseTokenCommArgs"]
