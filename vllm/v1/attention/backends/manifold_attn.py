# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 full in-tree attention backend for vLLM v1.

Implements ALL ManifoldKV-v2 geometric mechanisms natively on CUDA and Intel XPU:
  1. Planar head-major 64-token DC sub-blocks with per-sub-block FP8 rotated DC means
  2. 0-byte sign-bit per-token DC gate g_t packed in bit 15 of the FP16 per-token scale
  3. Exact finite-D projection scale s_t* = ||y_t||_2^2 / <q_t, y_t> (0 extra bits)
  4. 0-byte post-RoPE Cauchy-Schwarz channel preconditioning d_c* = sqrt(bar{g}_k /
  bar{g}_q)
     fused directly into R_k = diag(d_inv) @ R and R_q = diag(d) @ R on QK-norm models
  5. Exact BF16 attention-sink preservation for positions 0..3 (when no learned sink
  logit)

Supported packed KV-cache dtypes (block_size >= 64 -> sub_blk = 64):
  - `manifold_2b2b`      (72 B @ D=128 = 7.11x; 140 B @ D=256 = 7.31x)
  - `manifold_4b4b`      (136 B @ D=128 = 3.76x; 268 B @ D=256 = 3.82x)
  - `manifold_5b5b_fp16` (168 B @ D=128 = 3.05x; 332 B @ D=256 = 3.08x)
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func,
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.backends.turboquant_attn import (
    _HAS_FLASH_ATTN,
    TurboQuantAttentionBackend,
    TurboQuantAttentionImpl,
    TurboQuantMetadata,
    TurboQuantMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.manifold.format import (
    MANIFOLD_PRESETS,
    NUM_EXACT_SINKS,
    build_rht_matrix,
    compute_postrope_cs_precond,
    get_lloyd_max_codebook,
    get_manifold_preset,
    slot_size,
)
from vllm.v1.attention.ops.manifold.tail_ring import (
    MAX_BP_TAIL_BLOCKS as _MAX_BP_TAIL_BLOCKS,
)
from vllm.v1.attention.ops.manifold.tail_ring import (
    TAIL_SUB_BLK as _TAIL_SUB_BLK,
)
from vllm.v1.attention.ops.manifold.tail_ring import (
    PagedTailPool,
    bp_tail_read_slice,
    bp_tail_write_slice,
    compute_bp_tail_layout,
    manifold_tail_flush_evicted,
    manifold_tail_flush_subblock,
    manifold_tail_update_and_flush,
)
from vllm.v1.attention.ops.manifold.triton_decode import (
    HAVE_TRITON as _HAVE_MANIFOLD_TRITON,
)
from vllm.v1.attention.ops.manifold.triton_decode import (
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
)
from vllm.v1.attention.ops.manifold.triton_store import (
    manifold_dequant_kv,
    manifold_store,
    manifold_unpack_paged_to_bf16,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

logger = init_logger(__name__)

_MANIFOLD_DTYPES: list[CacheDType] = [
    "manifold_2b2b",
    "manifold_4b4b",
    "manifold_5b5b_fp16",
]

_MAX_SINK_SLOTS = 256
# Fallback tail capacity when ops/impl are called outside vLLM's metadata builder (unit
# tests)
_DEFAULT_TAIL_SLOTS = 32
_MAX_EVICT_FLUSH = 16


class _TailSlotAllocator:
    """Collision-free dense slot allocator for the 64-token exact BF16 recent-token
    tail.

    Maps each active request's current physical KV block `cur_phys_blk` to an
    exclusive
    slot in `[0, num_slots)` with 0.0% birthday-paradox collisions for any batch up to
    `max_num_seqs`. Tracks per-block partial tail lengths so any completed, preempted,
    or evicted request with `1 <= (seq_len % 64) <= 63` flushes its DC-centered
    partial
    sub-block into `kv_cache` before its tail slot is recycled.
    """

    def __init__(self, num_slots: int) -> None:
        self.num_slots = max(1, int(num_slots))
        self.blk_to_slot: dict[int, int] = {}
        self.slot_to_blk: list[int] = [-1] * self.num_slots
        self.free_slots: list[int] = list(range(self.num_slots - 1, -1, -1))
        self._evict_cursor: int = 0
        # phys_blk -> (slot, sub_in_blk, sub_idx, valid_len) for partial-block eviction
        # flush
        self.blk_state: dict[int, tuple[int, int, int, int]] = {}

    def lookup(self, phys_blk: int) -> int:
        return self.blk_to_slot.get(int(phys_blk), -1)

    def acquire(self, phys_blk: int, protected: set[int]) -> int:
        pb = int(phys_blk)
        existing = self.blk_to_slot.get(pb)
        if existing is not None:
            return existing
        if self.free_slots:
            slot = self.free_slots.pop()
        else:
            # Reclaim an inactive slot whose owner is not in the current batch
            slot = -1
            n = self.num_slots
            for _ in range(n):
                cand = self._evict_cursor
                self._evict_cursor = (self._evict_cursor + 1) % n
                owner = self.slot_to_blk[cand]
                if owner not in protected:
                    if owner >= 0:
                        self.blk_to_slot.pop(owner, None)
                        self.blk_state.pop(owner, None)
                    slot = cand
                    break
            if slot < 0:
                return -1
        self.blk_to_slot[pb] = slot
        self.slot_to_blk[slot] = pb
        return slot

    def release(self, phys_blk: int) -> None:
        pb = int(phys_blk)
        slot = self.blk_to_slot.pop(pb, None)
        self.blk_state.pop(pb, None)
        if slot is not None:
            self.slot_to_blk[slot] = -1
            self.free_slots.append(slot)

    def assign_batch(
        self,
        cur_phys_blks: list[int],
        protected_extra: set[int] | None = None,
    ) -> list[int]:
        protected: set[int] = {pb for pb in cur_phys_blks if pb >= 0}
        if protected_extra:
            protected.update(pb for pb in protected_extra if pb >= 0)
        out: list[int] = []
        for pb in cur_phys_blks:
            if pb < 0:
                out.append(-1)
            else:
                out.append(self.acquire(pb, protected))
        return out

    def assign_and_collect_evicts(
        self,
        cur_phys_blks: list[int],
        cur_sub_in_blks: list[int],
        cur_sub_idxs: list[int],
        cur_valid_lens: list[int],
        protected_extra: set[int] | None = None,
        overwritten_blks: set[int] | None = None,
        max_evicts: int = _MAX_EVICT_FLUSH,
    ) -> tuple[list[int], list[tuple[int, int, int, int, int]]]:
        """Assign collision-free slots and collect partial blocks whose owners left the
        batch.

        Blocks in `overwritten_blks` (freed and reallocated to a new prefill chunk on
        this
        step) are dropped from `blk_state` without flushing so dead tail tokens never
        clobber freshly written KV blocks.
        """
        protected: set[int] = {pb for pb in cur_phys_blks if pb >= 0}
        if protected_extra:
            protected.update(pb for pb in protected_extra if pb >= 0)
        reused = overwritten_blks or set()

        evicts: list[tuple[int, int, int, int, int]] = []
        stale_blks: list[int] = []
        for pb, (sl, sub_in_blk, sub_idx, vlen) in self.blk_state.items():
            if pb in reused and pb not in protected:
                # Physical block was freed and reallocated to a new prefill chunk; do
                # not clobber
                stale_blks.append(pb)
            elif pb not in protected:
                if 0 < vlen < 64 and len(evicts) < max_evicts:
                    evicts.append((sl, pb, sub_in_blk, sub_idx, vlen))
                    stale_blks.append(pb)
                elif vlen == 0:
                    stale_blks.append(pb)
        for pb in stale_blks:
            self.blk_state.pop(pb, None)
            if pb in reused and pb not in protected:
                self.release(pb)

        out: list[int] = []
        for pb, sib, sidx, vlen in zip(
            cur_phys_blks, cur_sub_in_blks, cur_sub_idxs, cur_valid_lens
        ):
            if pb < 0:
                out.append(-1)
                continue
            slot = self.acquire(pb, protected)
            out.append(slot)
            if slot >= 0:
                self.blk_state[pb] = (slot, sib, sidx, vlen)
        return out, evicts


@dataclass
class ManifoldMetadata(TurboQuantMetadata):
    """Per-step attention metadata for ManifoldKV-v2 with BlockPool tail blocks."""

    tail_slots: int = _DEFAULT_TAIL_SLOTS
    tail_active_slots: int = 16
    tail_slot_ids: torch.Tensor | None = (
        None  # (num_reqs,) int32 static GPU buffer view
    )
    tail_allocator: _TailSlotAllocator | None = None
    evict_meta: torch.Tensor | None = (
        None  # (_MAX_EVICT_FLUSH, 5) int32 static GPU buffer
    )
    has_pending_evicts: bool = False
    tail_blk_table: torch.Tensor | None = (
        None  # (num_reqs, K_tail) int32 BlockPool-backed tail
    )
    use_bp_tail: bool = False


# Reusable single-layer BF16 scratch buffers for fast chunked continuation prefill
_SCRATCH_KV: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_scratch_kv(
    device: torch.device, kv_len: int, Hk: int, D: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), Hk, D)
    pair = _SCRATCH_KV.get(key)
    if pair is None or pair[0].shape[0] < kv_len:
        alloc_len = max(kv_len, 8192)
        alloc_len = ((alloc_len + 8191) // 8192) * 8192
        k_buf = torch.empty((alloc_len, Hk, D), device=device, dtype=torch.bfloat16)
        v_buf = torch.empty((alloc_len, Hk, D), device=device, dtype=torch.bfloat16)
        pair = (k_buf, v_buf)
        _SCRATCH_KV[key] = pair
    return pair[0][:kv_len], pair[1][:kv_len]


class ManifoldAttentionBackend(TurboQuantAttentionBackend):
    """Standalone vLLM v1 backend for ManifoldKV-v2 `manifold_*` KV dtypes."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = _MANIFOLD_DTYPES
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Compute exact per-head packed slot size and BlockPool tail count."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_manifold:
            return spec
        preset_name = spec.kv_quant_mode.name.lower()
        # Hybrid Mamba/DeltaNet page alignment (vllm/platforms/interface.py) probes
        # customize_spec with a dummy block_size=1 spec to estimate per-token KV size.
        # Since get_preferred_block_size enforces block_size >= 64 in production, use
        # 64 for the 1-token probe while keeping exact small-block sizing for tests.
        eff_block_size = 64 if spec.block_size == 1 else spec.block_size
        ss = slot_size(spec.head_size, preset_name, block_size=eff_block_size)
        extra_blks = (
            compute_bp_tail_layout(spec.block_size, ss, spec.head_size)[0]
            if spec.block_size >= _TAIL_SUB_BLK
            else 0
        )
        return replace(
            spec,
            state_content_bytes=ss,
            extra_blocks_per_req=extra_blks,
        )

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_KV"

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return max(64, default_block_size)

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec=None,
    ) -> list[int | MultipleOf]:
        return [16, 32, MultipleOf(64)]

    @staticmethod
    def get_impl_cls() -> type[ManifoldAttentionImpl]:
        return ManifoldAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[ManifoldAttentionMetadataBuilder]:
        return ManifoldAttentionMetadataBuilder

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in MANIFOLD_PRESETS

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (64, 128, 256)

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False


class ManifoldAttentionMetadataBuilder(TurboQuantMetadataBuilder):
    """Metadata builder for ManifoldKV-v2 with dynamic collision-free tail slot
    allocation."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        max_num_seqs = max(1, int(self.vllm_config.scheduler_config.max_num_seqs))
        # Dynamic tail pool sized to max_num_seqs (+4 headroom for chunked-prefill
        # overlap)
        # rather than a fixed 128-slot direct-mapped table.
        self._tail_slots = max_num_seqs + 4
        self._tail_alloc = _TailSlotAllocator(self._tail_slots)
        buf_cap = max(self._tail_slots + 64, 256)
        self._tail_slot_ids_buf = torch.zeros(
            (buf_cap,), device=self.device, dtype=torch.int32
        )
        self._evict_meta_buf = torch.zeros(
            (_MAX_EVICT_FLUSH, 5), device=self.device, dtype=torch.int32
        )
        self._evict_meta_cpu = torch.zeros((_MAX_EVICT_FLUSH, 5), dtype=torch.int32)
        self._use_bp_tail = self.kv_cache_spec.block_size >= _TAIL_SUB_BLK
        self._bp_tail_blk_table = torch.zeros(
            (buf_cap, _MAX_BP_TAIL_BLOCKS), device=self.device, dtype=torch.int32
        )

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: Any,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        if getattr(vllm_config, "speculative_config", None) is not None:
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return cls._cudagraph_support

    def _ensure_slot_buf(self, num_reqs: int) -> None:
        if num_reqs > self._tail_slot_ids_buf.shape[0]:
            self._tail_slot_ids_buf = torch.zeros(
                (num_reqs + 64,), device=self.device, dtype=torch.int32
            )
        if num_reqs > self._bp_tail_blk_table.shape[0]:
            self._bp_tail_blk_table = torch.zeros(
                (num_reqs + 64, _MAX_BP_TAIL_BLOCKS),
                device=self.device,
                dtype=torch.int32,
            )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> ManifoldMetadata:
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, _num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        num_reqs = int(cam.seq_lens.shape[0])
        self._ensure_slot_buf(num_reqs)
        self._tail_slot_ids_buf[:num_reqs].zero_()
        self._bp_tail_blk_table[:num_reqs].zero_()
        self._evict_meta_buf.zero_()
        cam.seq_lens.fill_(1)
        return ManifoldMetadata(
            seq_lens=cam.seq_lens,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=(cam.max_query_len > 1),
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            query_start_loc_cpu=cam.query_start_loc_cpu,
            seq_lens_cpu=cam.seq_lens_cpu_upper_bound,
            tail_slots=self._tail_slots,
            tail_active_slots=16,
            tail_slot_ids=self._tail_slot_ids_buf[:num_reqs],
            tail_allocator=self._tail_alloc,
            evict_meta=self._evict_meta_buf,
            has_pending_evicts=False,
            tail_blk_table=self._bp_tail_blk_table[:num_reqs]
            if self._use_bp_tail
            else None,
            use_bp_tail=self._use_bp_tail,
        )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        """Build ManifoldMetadata with BlockPool-backed tail blocks (zero out-of-band
        alloc)."""
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, _num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )

        num_reqs = int(cam.seq_lens.shape[0])
        self._ensure_slot_buf(num_reqs)
        tail_slot_ids_view = self._tail_slot_ids_buf[:num_reqs]
        has_pending_evicts = False

        if self._use_bp_tail:
            bp_view = self._bp_tail_blk_table[:num_reqs]
            src_tail = getattr(cam, "tail_block_table", None)
            if src_tail is not None and num_reqs > 0:
                src = src_tail
                r_n = min(num_reqs, src.shape[0])
                c_n = min(_MAX_BP_TAIL_BLOCKS, src.shape[1])
                bp_view.zero_()
                bp_view[:r_n, :c_n].copy_(src[:r_n, :c_n], non_blocking=True)
            else:
                bp_view.zero_()
            return ManifoldMetadata(
                seq_lens=cam.seq_lens,
                slot_mapping=cam.slot_mapping,
                block_table=cam.block_table_tensor,
                query_start_loc=cam.query_start_loc,
                num_actual_tokens=cam.num_actual_tokens,
                max_query_len=cam.max_query_len,
                max_seq_len=cam.max_seq_len,
                is_prefill=(cam.max_query_len > 1),
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                query_start_loc_cpu=cam.query_start_loc_cpu,
                seq_lens_cpu=cam.seq_lens_cpu_upper_bound,
                tail_slots=self._tail_slots,
                tail_active_slots=0,
                tail_slot_ids=None,
                tail_allocator=None,
                evict_meta=None,
                has_pending_evicts=False,
                tail_blk_table=bp_view,
                use_bp_tail=True,
            )

        tail_active_slots = 16
        block_size = self.kv_cache_spec.block_size
        if block_size >= _TAIL_SUB_BLK and num_reqs > 0:
            sl_cpu = (
                cam.seq_lens_cpu_upper_bound[:num_reqs]
                if cam.seq_lens_cpu_upper_bound is not None
                else cam.seq_lens[:num_reqs].cpu()
            )
            qsl_cpu = cam.query_start_loc_cpu
            sl_list = sl_cpu.tolist()
            bt = cam.block_table_tensor
            max_blks = bt.shape[1]
            blk_idx_list = [
                min(max((int(s) - 1) // block_size, 0), max_blks - 1) for s in sl_list
            ]
            row_idx = torch.arange(num_reqs, device=bt.device, dtype=torch.long)
            blk_idx_t = torch.tensor(blk_idx_list, device=bt.device, dtype=torch.long)
            raw_cur_blks = bt[row_idx, blk_idx_t].tolist()
            cur_blks: list[int] = []
            cur_sub_in_blks: list[int] = []
            cur_sub_idxs: list[int] = []
            cur_valid_lens: list[int] = []
            for pb, s, bidx in zip(raw_cur_blks, sl_list, blk_idx_list):
                si = int(s)
                if si > 0:
                    cur_blks.append(int(pb))
                    pos_last = si - 1
                    cur_sub_in_blks.append((pos_last - bidx * block_size) // 64)
                    cur_sub_idxs.append(pos_last // 64)
                    cur_valid_lens.append(si & 63)  # 0 if full 64-tok sub-block
                else:
                    cur_blks.append(-1)
                    cur_sub_in_blks.append(0)
                    cur_sub_idxs.append(0)
                    cur_valid_lens.append(0)

            # Protect any continuation-prefill partial cached block from eviction, and
            # track
            # all physical blocks being written by prefill chunks so freed/reallocated
            # blocks
            # are never clobbered by stale eviction flushes from finished requests.
            protected_extra: set[int] = set()
            overwritten_blks: set[int] = set()
            if cam.max_query_len > 1 and qsl_cpu is not None:
                qsl_list = qsl_cpu.tolist()
                n_q = min(num_reqs, len(qsl_list) - 1)
                for r in range(num_decodes, n_q):
                    q_len = int(qsl_list[r + 1]) - int(qsl_list[r])
                    kv_len = int(sl_list[r])
                    cached_len = kv_len - q_len
                    if q_len > 0 and cached_len > 0 and (cached_len & 63) != 0:
                        c_bidx = min((cached_len - 1) // block_size, max_blks - 1)
                        protected_extra.add(int(bt[r, c_bidx].item()))
                    if q_len > 0 and kv_len > 0:
                        b_lo = max(0, cached_len) // block_size
                        b_hi = min((kv_len - 1) // block_size, max_blks - 1)
                        if b_lo <= b_hi:
                            overwritten_blks.update(bt[r, b_lo : b_hi + 1].tolist())

            slot_ids_cpu, evicts = self._tail_alloc.assign_and_collect_evicts(
                cur_blks,
                cur_sub_in_blks,
                cur_sub_idxs,
                cur_valid_lens,
                protected_extra=protected_extra,
                overwritten_blks=overwritten_blks,
                max_evicts=_MAX_EVICT_FLUSH,
            )
            max_assigned = max(slot_ids_cpu, default=-1)
            if evicts:
                max_assigned = max(max_assigned, max(r[0] for r in evicts))
            if max_assigned >= 0:
                tail_active_slots = max(tail_active_slots, max_assigned + 1)
            tail_slot_ids_view.copy_(
                torch.tensor(slot_ids_cpu, dtype=torch.int32), non_blocking=True
            )
            self._evict_meta_cpu.zero_()
            if evicts:
                has_pending_evicts = True
                for i, row in enumerate(evicts):
                    self._evict_meta_cpu[i, 0] = row[0]
                    self._evict_meta_cpu[i, 1] = row[1]
                    self._evict_meta_cpu[i, 2] = row[2]
                    self._evict_meta_cpu[i, 3] = row[3]
                    self._evict_meta_cpu[i, 4] = row[4]
                self._evict_meta_buf.copy_(self._evict_meta_cpu, non_blocking=True)
            else:
                self._evict_meta_buf.zero_()
        elif num_reqs > 0:
            tail_slot_ids_view.fill_(-1)
            self._evict_meta_buf.zero_()

        return ManifoldMetadata(
            seq_lens=cam.seq_lens,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=(cam.max_query_len > 1),
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            query_start_loc_cpu=cam.query_start_loc_cpu,
            seq_lens_cpu=cam.seq_lens_cpu_upper_bound,
            tail_slots=self._tail_slots,
            tail_active_slots=tail_active_slots,
            tail_slot_ids=tail_slot_ids_view,
            tail_allocator=self._tail_alloc,
            evict_meta=self._evict_meta_buf,
            has_pending_evicts=has_pending_evicts,
        )

    def _reserve_workspace(self) -> None:
        sched_cfg = self.vllm_config.scheduler_config
        cache_cfg = self.vllm_config.cache_config
        model_cfg = self.vllm_config.model_config
        can_continuation = (
            sched_cfg.enable_chunked_prefill
            or cache_cfg.enable_prefix_caching
            or getattr(self.vllm_config, "speculative_config", None) is not None
        )
        if (
            can_continuation
            and is_flash_attn_varlen_func_available()
            and model_cfg.max_model_len > 0
        ):
            bs = self.kv_cache_spec.block_size
            alloc_len = ((model_cfg.max_model_len + bs - 1) // bs) * bs
            _get_scratch_kv(
                self.device,
                alloc_len,
                self.kv_cache_spec.num_kv_heads,
                self.kv_cache_spec.head_size,
            )


class ManifoldAttentionImpl(TurboQuantAttentionImpl):
    """Full ManifoldKV-v2 attention implementation (planar DC + sign-bit gate +
    exact projection scale + fused post-RoPE Cauchy-Schwarz + exact BF16 sinks)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "manifold_5b5b_fp16",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs,
    ):
        if logits_soft_cap is not None:
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support logits_soft_cap."
            )
        if alibi_slopes is not None:
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support alibi_slopes."
            )
        if head_size not in (64, 128, 256):
            raise ValueError(
                f"ManifoldAttentionImpl requires head_size in (64, 128, 256), got {head_size}"  # noqa: E501
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.preset = get_manifold_preset(kv_cache_dtype)
        self.sliding_window = sliding_window
        self.sinks = kwargs.get("sinks")
        self.fa_version = get_flash_attn_version(head_size=head_size)

    def _ensure_on_device(
        self,
        layer: Any,
        device: torch.device | str,
        tail_slots: int = _DEFAULT_TAIL_SLOTS,
        tail_active_slots: int = 16,
        use_bp_tail: bool = False,
    ) -> None:
        if not hasattr(layer, "_tq_cached"):
            self.preset = get_manifold_preset(
                self.kv_cache_dtype,
                is_hybrid=bool(getattr(layer, "_mkv_is_hybrid", False)),
            )
            D = self.head_size
            R = build_rht_matrix(D, device)
            layer._tq_PiT = R
            layer._tq_Pi = R
            layer._tq_Pi_half = R.to(torch.float16)
            cb_k, _ = get_lloyd_max_codebook(self.preset.k_bits, device)
            layer._tq_centroids = cb_k
            layer._mkv_zero_i32 = torch.zeros(1, device=device, dtype=torch.int32)

            # Fuse 0-byte post-RoPE Cauchy-Schwarz preconditioning directly into R_k,
            # R_q
            qk_norm = getattr(layer, "_mkv_qk_norm", None)
            if qk_norm is not None:
                kw, qw, rotary_dim = qk_norm
                d_q, d_k_inv = compute_postrope_cs_precond(
                    kw.to(device), qw.to(device), rotary_dim
                )
                layer._mkv_R_k = (d_k_inv.unsqueeze(1) * R).contiguous()
                layer._mkv_R_q = (d_q.unsqueeze(1) * R).contiguous()
                layer._mkv_R_k_inv = (R.T * d_q.unsqueeze(0)).contiguous()
            else:
                layer._mkv_R_k = R
                layer._mkv_R_q = R
                layer._mkv_R_k_inv = R.T.contiguous()
            layer._mkv_R_k_bf16 = layer._mkv_R_k.to(torch.bfloat16).contiguous()
            layer._mkv_R_q_bf16 = layer._mkv_R_q.to(torch.bfloat16).contiguous()
            layer._mkv_R_v_bf16 = R.to(torch.bfloat16).contiguous()
            layer._mkv_R_vT_bf16 = R.T.to(torch.bfloat16).contiguous()
            layer._mkv_R_vT_f32 = R.T.to(torch.float32).contiguous()
            layer._mkv_prefill_rot = None
            layer._mkv_blk_to_sink_map = {}

            # Exact BF16 sink cache (positions 0..3) when no learned sink logit is
            # present,
            # sized dynamically to engine concurrency (16..1024 slots) to avoid static
            # bloat
            # at small max_num_seqs and prevent wraparound eviction at high concurrency.
            if self.sinks is None:
                n_sink_slots = max(16, min(1024, int(tail_slots)))
                layer._mkv_sink_slots = n_sink_slots
                layer._mkv_sink_k = torch.zeros(
                    (n_sink_slots, NUM_EXACT_SINKS, self.num_kv_heads, D),
                    device=device,
                    dtype=torch.bfloat16,
                )
                layer._mkv_sink_v = torch.zeros(
                    (n_sink_slots, NUM_EXACT_SINKS, self.num_kv_heads, D),
                    device=device,
                    dtype=torch.bfloat16,
                )
                layer._mkv_blk_to_sink = None
                layer._mkv_sink_owner = [-1] * n_sink_slots
                layer._mkv_sink_cursor = 0
            else:
                layer._mkv_sink_slots = 0
                layer._mkv_sink_k = None
                layer._mkv_sink_v = None
                layer._mkv_blk_to_sink = None

            # BlockPool-backed tails live directly inside vLLM's pre-allocated kv_cache
            # (0.00 GiB separate tail VRAM, zero out-of-band allocations, full scheduler
            # preemption safety). Standalone unit tests without BlockPool fall back to
            # PagedTailPool.
            if use_bp_tail:
                layer._mkv_tail_pool = None
                layer._mkv_tail_k = None
                layer._mkv_tail_v = None
                layer._mkv_tail_owner_blk = None
                layer._mkv_tail_valid_sub = None
            else:
                n_tail = max(1, int(tail_slots))
                pool = PagedTailPool(
                    max_slots=n_tail,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=D,
                    device=device,
                    init_slots=min(n_tail, max(16, int(tail_active_slots))),
                )
                layer._mkv_tail_pool = pool
                layer._mkv_tail_k = pool.k_ptrs
                layer._mkv_tail_v = pool.v_ptrs
                layer._mkv_tail_owner_blk = pool.owner_blk
                layer._mkv_tail_valid_sub = pool.valid_sub

            layer._tq_cached = True
        else:
            if not use_bp_tail:
                existing_pool: PagedTailPool | None = getattr(
                    layer, "_mkv_tail_pool", None
                )
                if existing_pool is None:
                    n_tail = max(1, int(tail_slots))
                    existing_pool = PagedTailPool(
                        max_slots=n_tail,
                        num_kv_heads=self.num_kv_heads,
                        head_dim=self.head_size,
                        device=device,
                        init_slots=min(n_tail, max(16, int(tail_active_slots))),
                    )
                    layer._mkv_tail_pool = existing_pool
                    layer._mkv_tail_k = existing_pool.k_ptrs
                    layer._mkv_tail_v = existing_pool.v_ptrs
                    layer._mkv_tail_owner_blk = existing_pool.owner_blk
                    layer._mkv_tail_valid_sub = existing_pool.valid_sub
                elif tail_slots > existing_pool.max_slots:
                    existing_pool = PagedTailPool(
                        max_slots=int(tail_slots),
                        num_kv_heads=self.num_kv_heads,
                        head_dim=self.head_size,
                        device=device,
                        init_slots=min(
                            int(tail_slots), max(16, int(tail_active_slots))
                        ),
                    )
                    layer._mkv_tail_pool = existing_pool
                    layer._mkv_tail_k = existing_pool.k_ptrs
                    layer._mkv_tail_v = existing_pool.v_ptrs
                    layer._mkv_tail_owner_blk = existing_pool.owner_blk
                    layer._mkv_tail_valid_sub = existing_pool.valid_sub
                elif tail_active_slots > existing_pool.allocated_slots:
                    existing_pool.ensure_slots(int(tail_active_slots))

    def _ensure_sink_map(
        self, layer: Any, num_blocks: int, device: torch.device
    ) -> None:
        if self.sinks is not None or layer is None:
            return
        if not hasattr(layer, "_mkv_blk_to_sink_map"):
            layer._mkv_blk_to_sink_map = {}
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        if b2s is None or b2s.shape[0] < num_blocks:
            new_b2s = torch.full((num_blocks,), -1, device=device, dtype=torch.int32)
            if b2s is not None:
                new_b2s[: b2s.shape[0]].copy_(b2s)
            layer._mkv_blk_to_sink = new_b2s

    def _alloc_sink_slot(self, layer: Any, phys_blk0: int) -> int:
        b2s = layer._mkv_blk_to_sink
        sink_map: dict[int, int] = layer._mkv_blk_to_sink_map
        s_slot = sink_map.get(phys_blk0, -1)
        if s_slot < 0:
            n_sink_slots = int(getattr(layer, "_mkv_sink_slots", _MAX_SINK_SLOTS))
            s_slot = layer._mkv_sink_cursor
            layer._mkv_sink_cursor = (s_slot + 1) % n_sink_slots
            old_blk = layer._mkv_sink_owner[s_slot]
            if old_blk >= 0 and old_blk < b2s.shape[0]:
                b2s[old_blk] = -1
                sink_map.pop(old_blk, None)
            layer._mkv_sink_owner[s_slot] = phys_blk0
            sink_map[phys_blk0] = s_slot
            b2s[phys_blk0] = s_slot
        return s_slot

    def _save_exact_sinks(
        self,
        layer: Any,
        phys_blk0: int,
        k_sinks: torch.Tensor,  # (ns, Hk, D)
        v_sinks: torch.Tensor,  # (ns, Hk, D)
        num_blocks: int,
    ) -> None:
        if self.sinks is not None or layer is None or k_sinks.shape[0] == 0:
            return
        self._ensure_sink_map(layer, num_blocks, k_sinks.device)
        s_slot = self._alloc_sink_slot(layer, phys_blk0)
        ns = min(NUM_EXACT_SINKS, k_sinks.shape[0])
        k_rot = torch.matmul(k_sinks[:ns].float(), layer._mkv_R_k).to(torch.bfloat16)
        v_rot = torch.matmul(v_sinks[:ns].float(), layer._tq_PiT).to(torch.bfloat16)
        layer._mkv_sink_k[s_slot, :ns].copy_(k_rot)
        layer._mkv_sink_v[s_slot, :ns].copy_(v_rot)

    def _save_exact_sinks_batch(
        self,
        layer: Any,
        items: list[tuple[int, int, int]],  # (s, ns, blk0)
        key: torch.Tensor,
        value: torch.Tensor,
        num_blocks: int,
    ) -> None:
        if not items or self.sinks is not None or layer is None:
            return
        if len(items) == 1:
            s, ns, blk0 = items[0]
            self._save_exact_sinks(
                layer, blk0, key[s : s + ns], value[s : s + ns], num_blocks
            )
            return
        self._ensure_sink_map(layer, num_blocks, key.device)
        slots = [self._alloc_sink_slot(layer, blk0) for _, _, blk0 in items]
        k_chunks = [key[s : s + ns] for s, ns, _ in items]
        v_chunks = [value[s : s + ns] for s, ns, _ in items]
        k_cat = torch.cat(k_chunks, dim=0)
        v_cat = torch.cat(v_chunks, dim=0)
        k_rot = torch.matmul(k_cat.float(), layer._mkv_R_k).to(torch.bfloat16)
        v_rot = torch.matmul(v_cat.float(), layer._tq_PiT).to(torch.bfloat16)
        off = 0
        for s_slot, (_, ns, _) in zip(slots, items):
            layer._mkv_sink_k[s_slot, :ns].copy_(k_rot[off : off + ns])
            layer._mkv_sink_v[s_slot, :ns].copy_(v_rot[off : off + ns])
            off += ns

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store compressed K/V into the paged cache, skipping redundant decode
        double-writes.

        For pure decode steps (and CUDA graph capture) when the 64-token exact BF16 tail
        ring is active (`block_size >= 64`), decode tokens are buffered losslessly in
        the
        tail ring and DC-flushed in full 64-token sub-blocks (or on partial-block
        eviction),
        eliminating redundant per-step `manifold_store` writes.
        """
        N = slot_mapping.shape[0]
        if N <= 0:
            return
        device = key.device
        meta: ManifoldMetadata | None = None
        try:
            fc = get_forward_context()
            raw_meta: Any = fc.attn_metadata
            cand: Any
            if isinstance(raw_meta, dict):
                lname = getattr(layer, "layer_name", None)
                cand = (
                    raw_meta.get(lname)
                    if lname is not None
                    else next(iter(raw_meta.values()), None)
                )
            elif isinstance(raw_meta, list) and raw_meta:
                lname = getattr(layer, "layer_name", None)
                cand = (
                    raw_meta[0].get(lname)
                    if lname is not None
                    else next(iter(raw_meta[0].values()), None)
                )
            else:
                cand = raw_meta
            if isinstance(cand, ManifoldMetadata):
                meta = cand
        except Exception:  # noqa: BLE001
            meta = None

        meta_tail_slots = meta.tail_slots if meta is not None else _DEFAULT_TAIL_SLOTS
        meta_tail_active = meta.tail_active_slots if meta is not None else 16
        meta_use_bp = bool(meta.use_bp_tail) if meta is not None else False
        self._ensure_on_device(
            layer,
            device,
            tail_slots=meta_tail_slots,
            tail_active_slots=meta_tail_active,
            use_bp_tail=meta_use_bp,
        )

        # kv_cache arrives as (num_blocks, Hk, block_size, ss) before transpose(1, 2)
        block_size = kv_cache.shape[2]
        d = 0
        if meta is not None and block_size >= _TAIL_SUB_BLK:
            if not meta.is_prefill:
                # Pure decode (including CUDA graph capture): handled by tail_append +
                # flush
                return
            d = int(meta.num_decode_tokens)
            if d > 0 and d >= N:
                return
        k = key[d:N].view(N - d, self.num_kv_heads, self.head_size)
        v = value[d:N].view(N - d, self.num_kv_heads, self.head_size)
        sm_slice = slot_mapping[d:N] if d > 0 else slot_mapping
        kv_cache = kv_cache.transpose(1, 2)

        contig_hint: bool | None = None
        if meta is not None and self.preset.use_dc_gate:
            contig_hint = getattr(meta, "_mkv_contig_hint", None)
            if contig_hint is None:
                from vllm.v1.attention.ops.manifold.format import dc_subblock_size

                sub_blk = dc_subblock_size(block_size)
                n_eff = N - d
                if sub_blk <= n_eff and (sub_blk & (sub_blk - 1)) == 0:
                    m_fast = n_eff // sub_blk
                    sm_p = sm_slice[: m_fast * sub_blk].view(m_fast, sub_blk)
                    first = sm_p[:, 0]
                    ar = torch.arange(sub_blk, device=device, dtype=sm_p.dtype)
                    contig_hint = bool(
                        (
                            (first >= 0)
                            & ((first % sub_blk) == 0)
                            & ((sm_p - first.unsqueeze(1)) == ar.unsqueeze(0)).all(
                                dim=1
                            )
                        ).all()
                    )
                else:
                    contig_hint = False
                meta._mkv_contig_hint = contig_hint  # type: ignore[attr-defined]

        need_rot = (
            meta is not None
            and meta.is_prefill
            and meta.max_query_len < meta.max_seq_len
        )
        rot_pair = self._store_kv(
            k,
            v,
            kv_cache,
            sm_slice,
            layer,
            contig_hint=contig_hint,
            return_rotated=need_rot,
        )
        if need_rot and rot_pair is not None:
            layer._mkv_prefill_rot = (rot_pair[0], rot_pair[1], key[d:N].data_ptr(), d)
        else:
            layer._mkv_prefill_rot = None

    def _store_kv(
        self,
        key: torch.Tensor,  # (N, Hk, D)
        value: torch.Tensor,  # (N, Hk, D)
        kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size)
        slot_mapping: torch.Tensor,
        layer: Any,
        contig_hint: bool | None = None,
        return_rotated: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        R_k = getattr(layer, "_mkv_R_k", layer._tq_PiT)
        return manifold_store(
            key=key,
            value=value,
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            R_mat=layer._tq_PiT,
            preset=self.preset,
            R_k_mat=R_k,
            contig_hint=contig_hint,
            return_rotated=return_rotated,
        )

    def _resolve_tail_slot(
        self,
        phys_blk: int,
        n_tail: int,
        attn_metadata: TurboQuantMetadata,
        req_idx: int | None = None,
        alloc_if_missing: bool = False,
    ) -> int:
        alloc = getattr(attn_metadata, "tail_allocator", None)
        if alloc is not None:
            sl = alloc.lookup(phys_blk)
            if sl >= 0:
                return sl
            if alloc_if_missing:
                return alloc.acquire(phys_blk, {phys_blk})
            return -1
        ts_ids = getattr(attn_metadata, "tail_slot_ids", None)
        if ts_ids is not None and req_idx is not None and req_idx < ts_ids.shape[0]:
            return int(ts_ids[req_idx].item())
        return phys_blk % n_tail

    def _update_prefill_tail(
        self,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        qsl: list[int],
        seq_lens_list: list[int],
        R: torch.Tensor,
    ) -> None:
        """Populate/flush the 64-token exact BF16 recent-token tail after prefill
        chunks."""
        if layer is None or kv_cache.shape[1] < _TAIL_SUB_BLK:
            return
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        block_size = kv_cache.shape[1]
        num_reqs = len(qsl) - 1
        has_any_tail = False
        for r in range(num_reqs):
            q_len = qsl[r + 1] - qsl[r]
            if q_len <= 0:
                continue
            kv_len = seq_lens_list[r]
            cached_len = kv_len - q_len
            if (cached_len > 0 and (cached_len & 63) != 0) or (
                (kv_len & 63) != 0 and q_len >= (kv_len & 63)
            ):
                has_any_tail = True
                break
        if not has_any_tail:
            return
        R_f32 = R.to(device=key.device, dtype=torch.float32)
        R_k_f32 = getattr(layer, "_mkv_R_k", R_f32).to(
            device=key.device, dtype=torch.float32
        )

        if tail_blk_table is not None:
            k_tail, toks_per_blk = compute_bp_tail_layout(
                block_size, kv_cache.shape[3], self.head_size
            )
            if k_tail <= 0 or toks_per_blk <= 0:
                return
            t_blk0_list = getattr(attn_metadata, "_mkv_tail_blk0_list", None)
            if t_blk0_list is None:
                t_blk0_list = tail_blk_table[:, 0].tolist()
                with contextlib.suppress(Exception):
                    attn_metadata._mkv_tail_blk0_list = t_blk0_list  # type: ignore[attr-defined]
            for r in range(num_reqs):
                if r >= len(t_blk0_list) or t_blk0_list[r] <= 0:
                    continue
                t_row = tail_blk_table[r]
                s, e = qsl[r], qsl[r + 1]
                q_len = e - s
                if q_len <= 0:
                    continue
                kv_len = seq_lens_list[r]
                cached_len = kv_len - q_len

                if cached_len > 0 and (cached_len & 63) != 0:
                    c_sub = (cached_len - 1) // 64
                    c_rem = cached_len & 63
                    need = 64 - c_rem
                    take = min(need, q_len)
                    k_add = torch.matmul(key[s : s + take].float(), R_k_f32).to(
                        torch.bfloat16
                    )
                    v_add = torch.matmul(value[s : s + take].float(), R_f32).to(
                        torch.bfloat16
                    )
                    bp_tail_write_slice(
                        kv_cache, t_row, c_rem, k_add, v_add, toks_per_blk
                    )
                    if take == need:
                        manifold_tail_flush_subblock(
                            kv_cache=kv_cache,
                            block_table_row=attn_metadata.block_table[r],
                            completed_seq_len=(c_sub + 1) * 64,
                            tail_k=None,
                            tail_v=None,
                            tail_owner_blk=None,
                            tail_valid_sub=None,
                            preset=self.preset,
                            head_dim=self.head_size,
                            tail_blk_row=t_row,
                        )
                    else:
                        continue

                rem = kv_len & 63
                if rem > 0 and q_len >= rem:
                    k_tail_s = torch.matmul(key[e - rem : e].float(), R_k_f32).to(
                        torch.bfloat16
                    )
                    v_tail_s = torch.matmul(value[e - rem : e].float(), R_f32).to(
                        torch.bfloat16
                    )
                    bp_tail_write_slice(
                        kv_cache, t_row, 0, k_tail_s, v_tail_s, toks_per_blk
                    )
            return

        if getattr(layer, "_mkv_tail_k", None) is None:
            return
        pool = getattr(layer, "_mkv_tail_pool", None)
        n_tail = pool.max_slots if pool is not None else layer._mkv_tail_k.shape[0]
        for r in range(num_reqs):
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len <= 0:
                continue
            kv_len = seq_lens_list[r]
            cached_len = kv_len - q_len

            # Step 1: if continuation chunk resumed a partial 64-token tail,
            # complete/flush it
            if cached_len > 0 and (cached_len & 63) != 0:
                c_sub = (cached_len - 1) // 64
                c_rem = cached_len & 63
                c_phys_blk = int(
                    attn_metadata.block_table[r, (cached_len - 1) // block_size].item()
                )
                c_slot = self._resolve_tail_slot(
                    c_phys_blk,
                    n_tail,
                    attn_metadata,
                    req_idx=None,
                    alloc_if_missing=False,
                )
                if (
                    0 <= c_slot < n_tail
                    and int(layer._mkv_tail_owner_blk[c_slot].item()) == c_phys_blk
                    and int(layer._mkv_tail_valid_sub[c_slot].item()) == c_sub
                ):
                    need = 64 - c_rem
                    take = min(need, q_len)
                    k_add = torch.matmul(key[s : s + take].float(), R_k_f32).to(
                        torch.bfloat16
                    )
                    v_add = torch.matmul(value[s : s + take].float(), R_f32).to(
                        torch.bfloat16
                    )
                    if pool is not None:
                        tk_slot, tv_slot = pool.slot_views(c_slot)
                        tk_slot[c_rem : c_rem + take].copy_(k_add)
                        tv_slot[c_rem : c_rem + take].copy_(v_add)
                    else:
                        layer._mkv_tail_k[c_slot, c_rem : c_rem + take].copy_(k_add)
                        layer._mkv_tail_v[c_slot, c_rem : c_rem + take].copy_(v_add)
                    if take == need:
                        manifold_tail_flush_subblock(
                            kv_cache=kv_cache,
                            block_table_row=attn_metadata.block_table[r],
                            completed_seq_len=(c_sub + 1) * 64,
                            tail_k=layer._mkv_tail_k,
                            tail_v=layer._mkv_tail_v,
                            tail_owner_blk=layer._mkv_tail_owner_blk,
                            tail_valid_sub=layer._mkv_tail_valid_sub,
                            preset=self.preset,
                            tail_slot_id=c_slot,
                            head_dim=self.head_size,
                        )
                    else:
                        # Still inside the same partial sub-block; already updated in
                        # place
                        continue

            # Step 2: record trailing <64 tokens of this chunk as the active exact BF16
            # tail
            rem = kv_len & 63
            if rem > 0 and q_len >= rem:
                t_sub = (kv_len - 1) // 64
                t_phys_blk = int(
                    attn_metadata.block_table[r, (kv_len - 1) // block_size].item()
                )
                t_slot = self._resolve_tail_slot(
                    t_phys_blk, n_tail, attn_metadata, req_idx=r, alloc_if_missing=True
                )
                if 0 <= t_slot < n_tail:
                    k_tail = torch.matmul(key[e - rem : e].float(), R_k_f32).to(
                        torch.bfloat16
                    )
                    v_tail = torch.matmul(value[e - rem : e].float(), R_f32).to(
                        torch.bfloat16
                    )
                    if pool is not None:
                        tk_slot, tv_slot = pool.slot_views(t_slot)
                        tk_slot[:rem].copy_(k_tail)
                        tv_slot[:rem].copy_(v_tail)
                    else:
                        layer._mkv_tail_k[t_slot, :rem].copy_(k_tail)
                        layer._mkv_tail_v[t_slot, :rem].copy_(v_tail)
                    layer._mkv_tail_owner_blk[t_slot] = t_phys_blk
                    layer._mkv_tail_valid_sub[t_slot] = t_sub

    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = query.shape[0]
        if output is None:
            output = torch.zeros(
                num_tokens,
                self.num_heads * self.head_size,
                dtype=query.dtype,
                device=query.device,
            )
        if attn_metadata is None:
            return output.fill_(0)

        kv_cache = kv_cache.transpose(1, 2)
        N = attn_metadata.num_actual_tokens
        if N <= 0:
            return output.fill_(0)

        q = query[:N].view(N, self.num_heads, self.head_size)
        k = key[:N].view(N, self.num_kv_heads, self.head_size)
        v = value[:N].view(N, self.num_kv_heads, self.head_size)

        tq_layer: Any = layer
        device = q.device
        meta_tail_slots = getattr(attn_metadata, "tail_slots", _DEFAULT_TAIL_SLOTS)
        meta_tail_active = getattr(attn_metadata, "tail_active_slots", 16)
        meta_use_bp = bool(getattr(attn_metadata, "use_bp_tail", False))
        self._ensure_on_device(
            tq_layer,
            device,
            tail_slots=meta_tail_slots,
            tail_active_slots=meta_tail_active,
            use_bp_tail=meta_use_bp,
        )
        Pi = tq_layer._tq_Pi
        PiT = tq_layer._tq_PiT
        centroids = tq_layer._tq_centroids

        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens

        if not attn_metadata.is_prefill:
            tq_layer._mkv_prefill_rot = None
            attn_out = self._decode_attention(
                q,
                kv_cache,
                attn_metadata,
                Pi,
                centroids,
                PiT,
                layer,
                key=k,
                value=v,
            )
        elif num_decodes == 0:
            attn_out = self._prefill_attention(
                q,
                k,
                v,
                kv_cache,
                attn_metadata,
                Pi,
                centroids,
                PiT,
                layer=layer,
            )
        else:
            attn_out = torch.empty(
                N, self.num_heads, self.head_size, device=device, dtype=q.dtype
            )
            ts_ids = getattr(attn_metadata, "tail_slot_ids", None)
            t_alloc = getattr(attn_metadata, "tail_allocator", None)
            ev_meta = getattr(attn_metadata, "evict_meta", None)
            has_ev = getattr(attn_metadata, "has_pending_evicts", False)
            t_bpt = getattr(attn_metadata, "tail_blk_table", None)
            decode_meta = ManifoldMetadata(
                seq_lens=attn_metadata.seq_lens[:num_decodes],
                slot_mapping=attn_metadata.slot_mapping[:num_decode_tokens],
                block_table=attn_metadata.block_table[:num_decodes],
                query_start_loc=attn_metadata.query_start_loc[: num_decodes + 1],
                num_actual_tokens=num_decode_tokens,
                max_query_len=1,
                max_seq_len=attn_metadata.max_seq_len,
                is_prefill=False,
                tail_slots=meta_tail_slots,
                tail_slot_ids=ts_ids[:num_decodes] if ts_ids is not None else None,
                tail_allocator=t_alloc,
                evict_meta=ev_meta,
                has_pending_evicts=has_ev,
                tail_blk_table=t_bpt[:num_decodes] if t_bpt is not None else None,
                use_bp_tail=meta_use_bp,
            )
            attn_out[:num_decode_tokens] = self._decode_attention(
                q[:num_decode_tokens],
                kv_cache,
                decode_meta,
                Pi,
                centroids,
                PiT,
                layer,
                key=k[:num_decode_tokens],
                value=v[:num_decode_tokens],
            )

            prefill_seq_lens = attn_metadata.seq_lens[num_decodes:]
            if attn_metadata.seq_lens_cpu is not None:
                prefill_max_seq = int(attn_metadata.seq_lens_cpu[num_decodes:].max())
            else:
                prefill_max_seq = attn_metadata.max_seq_len
            prefill_qsl = (
                attn_metadata.query_start_loc[num_decodes:] - num_decode_tokens
            )
            prefill_qsl_cpu = (
                attn_metadata.query_start_loc_cpu[num_decodes:] - num_decode_tokens
                if attn_metadata.query_start_loc_cpu is not None
                else None
            )
            prefill_meta = ManifoldMetadata(
                seq_lens=prefill_seq_lens,
                slot_mapping=attn_metadata.slot_mapping[num_decode_tokens:N],
                block_table=attn_metadata.block_table[num_decodes:],
                query_start_loc=prefill_qsl,
                num_actual_tokens=N - num_decode_tokens,
                max_query_len=attn_metadata.max_query_len,
                max_seq_len=prefill_max_seq,
                is_prefill=True,
                query_start_loc_cpu=prefill_qsl_cpu,
                seq_lens_cpu=attn_metadata.seq_lens_cpu[num_decodes:]
                if attn_metadata.seq_lens_cpu is not None
                else None,
                tail_slots=meta_tail_slots,
                tail_slot_ids=ts_ids[num_decodes:] if ts_ids is not None else None,
                tail_allocator=t_alloc,
                evict_meta=None,
                has_pending_evicts=False,
                tail_blk_table=t_bpt[num_decodes:] if t_bpt is not None else None,
                use_bp_tail=meta_use_bp,
            )
            attn_out[num_decode_tokens:] = self._prefill_attention(
                q[num_decode_tokens:],
                k[num_decode_tokens:],
                v[num_decode_tokens:],
                kv_cache,
                prefill_meta,
                Pi,
                centroids,
                PiT,
                layer=layer,
            )

        if output.ndim == 3:
            output[:N] = attn_out.to(output.dtype)
        else:
            output[:N] = attn_out.reshape(N, self.num_heads * self.head_size).to(
                output.dtype
            )
        return output

    def _decode_attention(
        self,
        query: torch.Tensor,  # (B, Hq, D)
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: torch.nn.Module | None = None,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
    ) -> torch.Tensor:
        R = PiT if PiT is not None else Pi
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R
        R_k = getattr(layer, "_mkv_R_k", R) if layer is not None else R
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )
        tail_k = getattr(layer, "_mkv_tail_k", None) if layer is not None else None
        tail_v = getattr(layer, "_mkv_tail_v", None) if layer is not None else None
        tail_owner_blk = (
            getattr(layer, "_mkv_tail_owner_blk", None) if layer is not None else None
        )
        tail_valid_sub = (
            getattr(layer, "_mkv_tail_valid_sub", None) if layer is not None else None
        )
        tail_slot_ids = getattr(attn_metadata, "tail_slot_ids", None)
        evict_meta = getattr(attn_metadata, "evict_meta", None)
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        has_any_tail = (tail_blk_table is not None) or (
            tail_k is not None
            and tail_v is not None
            and tail_owner_blk is not None
            and tail_valid_sub is not None
        )

        if (
            tail_blk_table is None
            and evict_meta is not None
            and tail_k is not None
            and tail_v is not None
            and tail_owner_blk is not None
            and tail_valid_sub is not None
            and kv_cache.shape[1] >= _TAIL_SUB_BLK
        ):
            manifold_tail_flush_evicted(
                kv_cache=kv_cache,
                evict_meta=evict_meta,
                tail_k=tail_k,
                tail_v=tail_v,
                tail_owner_blk=tail_owner_blk,
                tail_valid_sub=tail_valid_sub,
                preset=self.preset,
                head_dim=self.head_size,
            )

        if (
            key is not None
            and value is not None
            and has_any_tail
            and kv_cache.shape[1] >= _TAIL_SUB_BLK
        ):
            manifold_tail_update_and_flush(
                key=key,
                value=value,
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                tail_k=tail_k,
                tail_v=tail_v,
                tail_owner_blk=tail_owner_blk,
                tail_valid_sub=tail_valid_sub,
                R_v=R,
                R_k=R_k,
                preset=self.preset,
                blk_to_sink=blk_to_sink,
                sink_k=sink_k,
                sink_v=sink_v,
                tail_slot_ids=tail_slot_ids,
                tail_blk_table=tail_blk_table,
            )

        return manifold_paged_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=attn_metadata.block_table,
            seq_lens=attn_metadata.seq_lens,
            R_mat=R,
            preset=self.preset,
            scale=self.scale,
            sliding_window=self.sliding_window,
            sinks=self.sinks,
            max_seq_len=attn_metadata.max_seq_len,
            R_q_mat=R_q,
            exact_sink_k=sink_k,
            exact_sink_v=sink_v,
            blk_to_sink=blk_to_sink,
            exact_tail_k=tail_k,
            exact_tail_v=tail_v,
            tail_owner_blk=tail_owner_blk,
            tail_valid_sub=tail_valid_sub,
            tail_slot_ids=tail_slot_ids,
            tail_blk_table=tail_blk_table,
        )

    def _streaming_tiled_attention(
        self,
        # (q_len, Hq, D) fp32 (in raw space if k_source else rotated R_q space)
        qr: torch.Tensor,
        kv_len: int,
        q_len: int,
        k_source: torch.Tensor | None,
        v_source: torch.Tensor | None,
        kv_cache: torch.Tensor,
        block_table_row: torch.Tensor,
        R: torch.Tensor,
        kv_chunk_tokens: int = 2048,
        q_chunk_tokens: int = 256,
        layer: Any = None,
        attn_metadata: TurboQuantMetadata | None = None,
        cur_k: torch.Tensor | None = None,
        cur_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """O(1)-memory tiled online-softmax attention over (q_chunk, kv_chunk)."""
        device = qr.device
        Hq, D = self.num_heads, self.head_size
        Hk, G = self.num_kv_heads, self.num_kv_groups
        block_size = kv_cache.shape[1]
        sw = (
            self.sliding_window
            if (self.sliding_window is not None and self.sliding_window > 0)
            else 0
        )

        work_dtype = (
            torch.bfloat16 if qr.device.type in ("cuda", "xpu") else torch.float32
        )
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R
        R_k = getattr(layer, "_mkv_R_k", R) if layer is not None else R
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )

        in_rot_space = k_source is None
        if k_source is None:
            q_eff = torch.matmul(qr, R_q.to(device=device, dtype=torch.float32))
            ks_full, vs_full = manifold_dequant_kv(
                kv_cache,
                block_table_row.unsqueeze(0),
                torch.tensor([kv_len], device=device, dtype=torch.int32),
                D,
                R,
                self.preset,
                out_dtype=work_dtype,
                sink_k=sink_k,
                sink_v=sink_v,
                blk_to_sink=blk_to_sink,
                rotated_space=True,
            )
            k_full, v_full = ks_full[0], vs_full[0]
            cached_len = kv_len - q_len
            # Overlay exact BF16 tail for partial cached sub-block (parity with FA2
            # path)
            if (
                layer is not None
                and cached_len > 0
                and block_size >= _TAIL_SUB_BLK
                and (cached_len & 63) != 0
                and getattr(layer, "_mkv_tail_k", None) is not None
            ):
                pool = getattr(layer, "_mkv_tail_pool", None)
                n_tail = (
                    pool.max_slots if pool is not None else layer._mkv_tail_k.shape[0]
                )
                c_sub = (cached_len - 1) // 64
                c_rem = cached_len & 63
                c_phys_blk = int(block_table_row[(cached_len - 1) // block_size].item())
                c_slot = (
                    self._resolve_tail_slot(
                        c_phys_blk,
                        n_tail,
                        attn_metadata,
                        req_idx=None,
                        alloc_if_missing=False,
                    )
                    if attn_metadata is not None
                    else (c_phys_blk % n_tail)
                )
                if (
                    0 <= c_slot < n_tail
                    and int(layer._mkv_tail_owner_blk[c_slot].item()) == c_phys_blk
                    and int(layer._mkv_tail_valid_sub[c_slot].item()) == c_sub
                ):
                    c0 = 4 if (c_sub == 0 and self.sinks is None) else 0
                    if c_rem > c0:
                        t_start = c_sub * 64
                        if pool is not None:
                            tk_slot, tv_slot = pool.slot_views(c_slot)
                            k_full[t_start + c0 : cached_len].copy_(
                                tk_slot[c0:c_rem].to(work_dtype)
                            )
                            v_full[t_start + c0 : cached_len].copy_(
                                tv_slot[c0:c_rem].to(work_dtype)
                            )
                        else:
                            k_full[t_start + c0 : cached_len].copy_(
                                layer._mkv_tail_k[c_slot, c0:c_rem].to(work_dtype)
                            )
                            v_full[t_start + c0 : cached_len].copy_(
                                layer._mkv_tail_v[c_slot, c0:c_rem].to(work_dtype)
                            )
            # Keep current prefill chunk in exact BF16 (parity with FA2 path)
            if cur_k is not None and cur_v is not None and cached_len >= 0:
                k_full[cached_len:kv_len].copy_(
                    torch.matmul(
                        cur_k.float(), R_k.to(device=device, dtype=torch.float32)
                    ).to(work_dtype)
                )
                v_full[cached_len:kv_len].copy_(
                    torch.matmul(
                        cur_v.float(), R.to(device=device, dtype=torch.float32)
                    ).to(work_dtype)
                )
        else:
            q_eff = qr
            k_full, v_full = k_source, v_source

        q_grouped = q_eff.to(work_dtype).transpose(0, 1).view(Hk, G, q_len, D)
        sink_base = (
            self.sinks.to(device=device, dtype=torch.float32).view(Hk, G, 1)
            if self.sinks is not None
            else None
        )

        min_q_pos = kv_len - q_len
        kv_start_global = max(0, min_q_pos - sw + 1) if sw > 0 else 0

        m_all = torch.full(
            (Hk, G, q_len), float("-inf"), device=device, dtype=torch.float32
        )
        l_all = torch.zeros((Hk, G, q_len), device=device, dtype=torch.float32)
        acc_all = torch.zeros((Hk, G, q_len, D), device=device, dtype=torch.float32)
        if sink_base is not None:
            m_all = sink_base.expand(Hk, G, q_len).clone()
            l_all = torch.ones((Hk, G, q_len), device=device, dtype=torch.float32)

        q_pos_all = torch.arange(kv_len - q_len, kv_len, device=device)

        for ks in range(kv_start_global, kv_len, kv_chunk_tokens):
            ke = min(ks + kv_chunk_tokens, kv_len)
            kc = k_full[ks:ke].to(work_dtype)
            vc = v_full[ks:ke].to(work_dtype)
            kc_t = kc.transpose(0, 1).transpose(1, 2).contiguous()
            vc_t = vc.transpose(0, 1).contiguous()
            k_pos = torch.arange(ks, ke, device=device)

            for qs in range(0, q_len, q_chunk_tokens):
                qe = min(qs + q_chunk_tokens, q_len)
                if kv_len - q_len + qe - 1 < ks:
                    continue
                if sw > 0 and (ke - 1) < (kv_len - q_len + qs - sw + 1):
                    continue
                qc = q_grouped[:, :, qs:qe, :]
                qc_len = qe - qs
                q_pos = q_pos_all[qs:qe]

                logits = (
                    torch.bmm(qc.reshape(Hk, G * qc_len, D), kc_t)
                    .float()
                    .view(Hk, G, qc_len, ke - ks)
                    * self.scale
                )
                if not (sw <= 0 and (ke - 1) <= (kv_len - q_len + qs)):
                    mask = k_pos[None, :] <= q_pos[:, None]
                    if sw > 0:
                        mask = mask & (k_pos[None, :] >= (q_pos[:, None] - sw + 1))
                    logits = logits.masked_fill(
                        ~mask.view(1, 1, qc_len, ke - ks), float("-inf")
                    )

                m_i = m_all[:, :, qs:qe]
                tile_max = logits.amax(dim=-1)
                m_new = torch.maximum(m_i, tile_max)
                alpha = torch.where(
                    torch.isfinite(m_new), torch.exp(m_i - m_new), torch.zeros_like(m_i)
                )
                p = torch.where(
                    torch.isfinite(m_new).unsqueeze(-1),
                    torch.exp(logits - m_new.unsqueeze(-1)),
                    torch.zeros_like(logits),
                )
                l_all[:, :, qs:qe] = l_all[:, :, qs:qe] * alpha + p.sum(dim=-1)
                pv = (
                    torch.bmm(p.to(work_dtype).reshape(Hk, G * qc_len, ke - ks), vc_t)
                    .float()
                    .view(Hk, G, qc_len, D)
                )
                acc_all[:, :, qs:qe, :] = (
                    acc_all[:, :, qs:qe, :] * alpha.unsqueeze(-1) + pv
                )
                m_all[:, :, qs:qe] = m_new

        out = (
            (acc_all / l_all.clamp(min=1e-12).unsqueeze(-1))
            .reshape(Hq, q_len, D)
            .transpose(0, 1)
        )
        if in_rot_space:
            out = torch.matmul(
                out, R.to(device=device, dtype=torch.float32).T.contiguous()
            )
        return out

    def _prefill_attention(
        self,
        query: torch.Tensor,  # (N, Hq, D)
        key: torch.Tensor,  # (N, Hk, D)
        value: torch.Tensor,  # (N, Hk, D)
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: Any = None,
    ) -> torch.Tensor:
        N, Hq, D = query.shape
        Hk = key.shape[1]
        R = PiT if PiT is not None else Pi
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R

        qsl = (
            attn_metadata.query_start_loc_cpu.tolist()
            if attn_metadata.query_start_loc_cpu is not None
            else attn_metadata.query_start_loc.tolist()
        )
        seq_lens_list = (
            attn_metadata.seq_lens_cpu.tolist()
            if attn_metadata.seq_lens_cpu is not None
            else attn_metadata.seq_lens.tolist()
        )
        num_reqs = len(qsl) - 1

        # Flush any evicted/completed partial tail blocks before reading/overwriting
        # cache
        evict_meta = getattr(attn_metadata, "evict_meta", None)
        if (
            getattr(attn_metadata, "has_pending_evicts", False)
            and evict_meta is not None
            and layer is not None
            and getattr(layer, "_mkv_tail_k", None) is not None
            and kv_cache.shape[1] >= _TAIL_SUB_BLK
        ):
            manifold_tail_flush_evicted(
                kv_cache=kv_cache,
                evict_meta=evict_meta,
                tail_k=layer._mkv_tail_k,
                tail_v=layer._mkv_tail_v,
                tail_owner_blk=layer._mkv_tail_owner_blk,
                tail_valid_sub=layer._mkv_tail_valid_sub,
                preset=self.preset,
                head_dim=self.head_size,
            )

        prefill_rot = (
            getattr(layer, "_mkv_prefill_rot", None) if layer is not None else None
        )
        if layer is not None:
            layer._mkv_prefill_rot = None
        if prefill_rot is not None and (
            prefill_rot[2] != key.data_ptr() or prefill_rot[0].shape[0] != N
        ):
            prefill_rot = None

        blk0_list = getattr(attn_metadata, "_mkv_blk0_list", None)
        if blk0_list is None and num_reqs > 0:
            blk0_list = attn_metadata.block_table[:num_reqs, 0].tolist()
            with contextlib.suppress(Exception):
                attn_metadata._mkv_blk0_list = blk0_list  # type: ignore[attr-defined]

        # Save exact BF16 sinks (positions 0..3) for every first-chunk request
        if self.sinks is None and layer is not None:
            num_blocks = kv_cache.shape[0]
            sink_items: list[tuple[int, int, int]] = []
            for r in range(num_reqs):
                s, e = qsl[r], qsl[r + 1]
                q_len = e - s
                kv_len = seq_lens_list[r]
                if q_len > 0 and q_len == kv_len:
                    ns = min(NUM_EXACT_SINKS, q_len)
                    blk0 = (
                        int(blk0_list[r])
                        if blk0_list is not None
                        else int(attn_metadata.block_table[r, 0].item())
                    )
                    sink_items.append((s, ns, blk0))
            if sink_items:
                self._save_exact_sinks_batch(layer, sink_items, key, value, num_blocks)

        all_first_chunk = all(
            seq_lens_list[r] == (qsl[r + 1] - qsl[r]) for r in range(num_reqs)
        )

        if (
            _HAS_FLASH_ATTN
            and self.fa_version is not None
            and self.sinks is None
            and (self.sliding_window is None or self.sliding_window <= 0)
            and all_first_chunk
            and D <= 256
        ):
            self._update_prefill_tail(
                layer, key, value, kv_cache, attn_metadata, qsl, seq_lens_list, R
            )
            return self._flash_attn_varlen(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=attn_metadata.query_start_loc,
                cu_seqlens_k=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                max_seqlen_k=attn_metadata.max_query_len,
            )

        output = torch.zeros(N, Hq, D, device=query.device, dtype=query.dtype)
        sw = self.sliding_window
        on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
        can_triton = (
            _HAVE_MANIFOLD_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
            and self.preset.k_bits == self.preset.v_bits
            and (kv_cache.shape[1] % 16 == 0)
        )
        has_fa_varlen = (
            self.fa_version is not None
            and is_flash_attn_varlen_func_available()
            and flash_attn_varlen_func is not None
        )
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )
        sink_map: dict[int, int] | None = (
            getattr(layer, "_mkv_blk_to_sink_map", None) if layer is not None else None
        )

        for r in range(num_reqs):
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len == 0:
                continue
            kv_len = seq_lens_list[r]

            if self.sinks is None and (sw is None or sw <= 0) and q_len == kv_len:
                qr = query[s:e].transpose(0, 1).unsqueeze(0)
                kr = key[s:e].transpose(0, 1).unsqueeze(0)
                vr = value[s:e].transpose(0, 1).unsqueeze(0)
                out_r = (
                    F.scaled_dot_product_attention(
                        qr,
                        kr,
                        vr,
                        is_causal=True,
                        scale=self.scale,
                        enable_gqa=(Hk < Hq),
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                    .to(query.dtype)
                )
            elif can_triton and q_len <= 16 and q_len < kv_len:
                out_r = manifold_paged_verify_attention(
                    query=query[s:e],
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=self.preset,
                    scale=self.scale,
                    sliding_window=sw,
                    sinks=self.sinks,
                    seq_len_tensor=attn_metadata.seq_lens[r : r + 1],
                    R_q_mat=R_q,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                )
            elif (
                can_triton
                and has_fa_varlen
                and self.sinks is None
                and (sw is None or sw <= 0)
                and q_len < kv_len
            ):
                k_rot, v_rot = _get_scratch_kv(query.device, kv_len, Hk, D)
                cached_len = kv_len - q_len
                if cached_len > 0:
                    r_sink_slot: int | None = None
                    if sink_k is not None and sink_v is not None:
                        if sink_map is not None and blk0_list is not None:
                            r_sink_slot = sink_map.get(int(blk0_list[r]), -1)
                        elif blk_to_sink is None:
                            r_sink_slot = -1
                    manifold_unpack_paged_to_bf16(
                        kv_cache=kv_cache,
                        block_table_row=attn_metadata.block_table[r],
                        kv_len=cached_len,
                        head_dim=D,
                        preset=self.preset,
                        k_out=k_rot[:cached_len],
                        v_out=v_rot[:cached_len],
                        sink_k=sink_k,
                        sink_v=sink_v,
                        blk_to_sink=blk_to_sink,
                        sink_slot=r_sink_slot,
                    )
                    # Overlay exact BF16 tail for partial trailing cached sub-block
                    t_bpt_pre = getattr(attn_metadata, "tail_blk_table", None)
                    t_bpt_ok = False
                    if (
                        layer is not None
                        and kv_cache.shape[1] >= _TAIL_SUB_BLK
                        and (cached_len & 63) != 0
                        and t_bpt_pre is not None
                        and r < t_bpt_pre.shape[0]
                    ):
                        t_blk0_list = getattr(
                            attn_metadata, "_mkv_tail_blk0_list", None
                        )
                        if t_blk0_list is None:
                            t_blk0_list = t_bpt_pre[:, 0].tolist()
                            with contextlib.suppress(Exception):
                                attn_metadata._mkv_tail_blk0_list = t_blk0_list  # type: ignore[attr-defined]
                        t_bpt_ok = int(t_blk0_list[r]) > 0
                    if t_bpt_ok and t_bpt_pre is not None:
                        _, toks_per_blk = compute_bp_tail_layout(
                            kv_cache.shape[1], kv_cache.shape[3], D
                        )
                        c_sub = (cached_len - 1) // 64
                        c_rem = cached_len & 63
                        c0 = 4 if (c_sub == 0 and self.sinks is None) else 0
                        if c_rem > c0 and toks_per_blk > 0:
                            t_start = c_sub * 64
                            bp_tail_read_slice(
                                kv_cache,
                                t_bpt_pre[r],
                                c0,
                                c_rem,
                                k_rot[t_start + c0 : cached_len],
                                v_rot[t_start + c0 : cached_len],
                                toks_per_blk,
                            )
                    elif (
                        layer is not None
                        and kv_cache.shape[1] >= _TAIL_SUB_BLK
                        and (cached_len & 63) != 0
                        and getattr(layer, "_mkv_tail_k", None) is not None
                    ):
                        pool = getattr(layer, "_mkv_tail_pool", None)
                        n_tail = (
                            pool.max_slots
                            if pool is not None
                            else layer._mkv_tail_k.shape[0]
                        )
                        c_sub = (cached_len - 1) // 64
                        c_rem = cached_len & 63
                        c_phys_blk = int(
                            attn_metadata.block_table[
                                r, (cached_len - 1) // kv_cache.shape[1]
                            ].item()
                        )
                        c_slot = self._resolve_tail_slot(
                            c_phys_blk,
                            n_tail,
                            attn_metadata,
                            req_idx=None,
                            alloc_if_missing=False,
                        )
                        if (
                            0 <= c_slot < n_tail
                            and int(layer._mkv_tail_owner_blk[c_slot].item())
                            == c_phys_blk
                            and int(layer._mkv_tail_valid_sub[c_slot].item()) == c_sub
                        ):
                            c0 = 4 if (c_sub == 0 and self.sinks is None) else 0
                            if c_rem > c0:
                                t_start = c_sub * 64
                                if pool is not None:
                                    tk_slot, tv_slot = pool.slot_views(c_slot)
                                    k_rot[t_start + c0 : cached_len].copy_(
                                        tk_slot[c0:c_rem]
                                    )
                                    v_rot[t_start + c0 : cached_len].copy_(
                                        tv_slot[c0:c_rem]
                                    )
                                else:
                                    k_rot[t_start + c0 : cached_len].copy_(
                                        layer._mkv_tail_k[c_slot, c0:c_rem]
                                    )
                                    v_rot[t_start + c0 : cached_len].copy_(
                                        layer._mkv_tail_v[c_slot, c0:c_rem]
                                    )
                cu_q_pairs = getattr(attn_metadata, "_mkv_cu_q_pairs", None)
                cu_k_pairs = getattr(attn_metadata, "_mkv_cu_k_pairs", None)
                if cu_q_pairs is None or cu_k_pairs is None:
                    zeros_r = torch.zeros(
                        (num_reqs, 1), device=query.device, dtype=torch.int32
                    )
                    q_lens_t = (
                        attn_metadata.query_start_loc[1 : num_reqs + 1]
                        - attn_metadata.query_start_loc[:num_reqs]
                    )
                    cu_q_pairs = torch.cat(
                        [zeros_r, q_lens_t.to(torch.int32).unsqueeze(1)], dim=1
                    )
                    cu_k_pairs = torch.cat(
                        [
                            zeros_r,
                            attn_metadata.seq_lens[:num_reqs]
                            .to(torch.int32)
                            .unsqueeze(1),
                        ],
                        dim=1,
                    )
                    with contextlib.suppress(Exception):
                        attn_metadata._mkv_cu_q_pairs = cu_q_pairs  # type: ignore[attr-defined]
                        attn_metadata._mkv_cu_k_pairs = cu_k_pairs  # type: ignore[attr-defined]
                cu_q = cu_q_pairs[r]
                cu_k = cu_k_pairs[r]

                if prefill_rot is not None:
                    k_rot[cached_len:kv_len].copy_(
                        prefill_rot[0][s:e].to(torch.bfloat16)
                    )
                    v_rot[cached_len:kv_len].copy_(
                        prefill_rot[1][s:e].to(torch.bfloat16)
                    )
                else:
                    R_v_bf16 = (
                        getattr(layer, "_mkv_R_v_bf16", None)
                        if layer is not None
                        else None
                    )
                    R_k_bf16 = (
                        getattr(layer, "_mkv_R_k_bf16", None)
                        if layer is not None
                        else None
                    )
                    if R_v_bf16 is None:
                        R_v_bf16 = R.to(device=query.device, dtype=torch.bfloat16)
                    if R_k_bf16 is None:
                        R_k_bf16 = (
                            getattr(layer, "_mkv_R_k", R) if layer is not None else R
                        ).to(device=query.device, dtype=torch.bfloat16)
                    k_rot[cached_len:kv_len].copy_(
                        torch.matmul(key[s:e].to(torch.bfloat16), R_k_bf16)
                    )
                    v_rot[cached_len:kv_len].copy_(
                        torch.matmul(value[s:e].to(torch.bfloat16), R_v_bf16)
                    )

                R_q_bf16 = (
                    getattr(layer, "_mkv_R_q_bf16", None) if layer is not None else None
                )
                R_vT_bf16 = (
                    getattr(layer, "_mkv_R_vT_bf16", None)
                    if layer is not None
                    else None
                )
                if R_q_bf16 is None:
                    R_q_bf16 = R_q.to(device=query.device, dtype=torch.bfloat16)
                if R_vT_bf16 is None:
                    R_vT_bf16 = R.to(
                        device=query.device, dtype=torch.bfloat16
                    ).T.contiguous()
                q_rot = torch.matmul(query[s:e].to(torch.bfloat16), R_q_bf16)
                assert self.fa_version is not None
                out_rot = flash_attn_varlen_func(
                    q_rot,
                    k_rot,
                    v_rot,
                    max_seqlen_q=q_len,
                    cu_seqlens_q=cu_q,
                    max_seqlen_k=kv_len,
                    cu_seqlens_k=cu_k,
                    softmax_scale=self.scale,
                    causal=True,
                    fa_version=self.fa_version,
                )
                out_r = torch.matmul(out_rot, R_vT_bf16)
                if out_r.dtype != query.dtype:
                    out_r = out_r.to(query.dtype)
            else:
                out_r = self._streaming_tiled_attention(
                    qr=query[s:e].float(),
                    kv_len=kv_len,
                    q_len=q_len,
                    k_source=(key[s:e] if q_len == kv_len else None),
                    v_source=(value[s:e] if q_len == kv_len else None),
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    R=R,
                    layer=layer,
                    attn_metadata=attn_metadata,
                    cur_k=key[s:e],
                    cur_v=value[s:e],
                ).to(query.dtype)
            output[s:e] = out_r

        self._update_prefill_tail(
            layer, key, value, kv_cache, attn_metadata, qsl, seq_lens_list, R
        )
        return output
