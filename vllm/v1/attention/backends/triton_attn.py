# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-Performance Triton-only Attention layer."""

import os
from dataclasses import dataclass, replace
from typing import ClassVar

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import (
    compute_mm_prefix_range_tensor,
    get_num_attention_heads_from_layers,
    set_triton_ptr_range,
)
from vllm.v1.attention.ops.hd512_mfma_chunk import (
    HD512ChunkStepPlan,
    hd512_build_step_plan,
    hd512_chunk_attention,
    hd512c_get_kernel,
    hd512c_scratch_shape,
)
from vllm.v1.attention.ops.hd512_mfma_decode import (
    HD512MixedSplit,
    hd512_build_split,
    hd512_cascade_attention,
    hd512_cascade_groups,
    hd512_cascade_rows,
    hd512_cascade_scratch_shape,
    hd512_decode_attention,
    hd512_decode_rows,
    hd512_get_kernel,
    hd512_partial_scratch_shape,
)
from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from vllm.v1.attention.ops.triton_unified_attention import (
    MAX_3D_QUERY_LEN,
    unified_attention,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)

logger = init_logger(__name__)


# constants
MIN_LAUNCH_GRID_SIZE_2D = 128  # Minimum launch grid size of 2D kernel
NUM_PAR_SOFTMAX_SEGMENTS = 16  # Number of parallel tiled softmax segments


class HD512CascadeBufs:
    """Persistent device buffers for the hd512 cascade decode path
    (VLLM_GEMMA4_HD512_CASCADE); written per step by the builder from the
    runner-side group detection, captured into decode CUDA graphs."""

    it_row: torch.Tensor
    it_mem: torch.Tensor
    it_sblk: torch.Tensor
    grp_flag: torch.Tensor
    sq_shifted: torch.Tensor
    bt_shifted: torch.Tensor
    grp_part_o: torch.Tensor
    grp_part_ml: torch.Tensor
    max_items: int
    capacity: int

    __slots__ = (
        "it_row",
        "it_mem",
        "it_sblk",
        "grp_flag",
        "sq_shifted",
        "bt_shifted",
        "grp_part_o",
        "grp_part_ml",
        "max_items",
        "capacity",
    )


@dataclass
class TritonAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    seq_threshold_3D: int
    num_par_softmax_segments: int
    softmax_segm_output: torch.Tensor
    softmax_segm_max: torch.Tensor
    softmax_segm_expsum: torch.Tensor

    causal: bool | torch.Tensor

    # Optional aot scheduling
    scheduler_metadata: torch.Tensor | None = None
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None = None
    mm_prefix_range_tensor: torch.Tensor | None = None
    rswa_prefix_lens: torch.Tensor | None = None
    rswa_window: int | None = None

    # gfx942 hd512 split-KV MFMA decode kernel (VLLM_GEMMA4_HD512_DECODE):
    # persistent scratch, sized for max(cudagraph capture, scheduler) batch.
    hd512_part_o: torch.Tensor | None = None
    hd512_part_ml: torch.Tensor | None = None
    hd512_capacity: int = 0

    # gfx942 hd512 cascade (VLLM_GEMMA4_HD512_CASCADE): the group's
    # persistent descriptor/scratch snapshot; presence arms the cascade
    # dispatch in TritonAttentionImpl.forward.
    hd512_cascade: "HD512CascadeBufs | None" = None
    # Mixed-batch (chunked prefill + decode) support for the same kernel:
    # CPU query offsets for the per-step partition plan, cached on the
    # shared metadata object so every hd512 layer of the group reuses it.
    query_start_loc_cpu: torch.Tensor | None = None
    num_reqs: int = 0
    hd512_split: HD512MixedSplit | None = None
    # Step-wide decode/routed-chunk/stock plan for the hd512 chunk kernel
    # (VLLM_GEMMA4_HD512_CHUNK): built once per step, shared by all hd512
    # layers of the KV-cache group.
    hd512_step: HD512ChunkStepPlan | None = None
    seq_lens_cpu_ub: torch.Tensor | None = None


class TritonAttentionMetadataBuilder(AttentionMetadataBuilder[TritonAttentionMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS
    # Step-dependent fields reference persistent input buffers directly.
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        self.block_size = kv_cache_spec.block_size

        model_config = vllm_config.model_config
        # Compatible with models with non-uniform per-layer head counts.
        self.num_heads_q = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or model_config.get_num_attention_heads(vllm_config.parallel_config)
        self.num_heads_kv = kv_cache_spec.num_kv_heads
        self.headdim = kv_cache_spec.head_size

        # Check if CUDA Graphs are enabled for decode
        self.decode_cudagraph_enabled = (
            self.vllm_config.compilation_config.cudagraph_mode
            in (
                CUDAGraphMode.FULL_AND_PIECEWISE,
                CUDAGraphMode.FULL_DECODE_ONLY,
                CUDAGraphMode.FULL,
            )
        )

        # The launch grid for the 2D kernel is defined as (num_q_blocks, num_heads_kv).
        # A lower bound for num_q_blocks is the number of sequences.
        # To ensure the minimum launch grid size is achieved, the number of sequences
        # must be at least equal to the threshold below.
        # If this threshold is not reached (i.e., the batch size is not large enough),
        # the 3D kernel will be selected instead.
        self.seq_threshold_3D = MIN_LAUNCH_GRID_SIZE_2D // self.num_heads_kv

        # Modify the threshold if needed.
        if self.decode_cudagraph_enabled:
            capture_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
            assert capture_sizes, "CUDA Graphs enabled but no capture sizes specified."

            # Select the CUDA Graph capture size closest to self.seq_threshold_3D
            # as threshold. This ensures that each captured graph covers the
            # correct execution path.
            self.seq_threshold_3D = min(
                capture_sizes,
                key=lambda x: abs(x - self.seq_threshold_3D),
            )

        self.num_par_softmax_segments = NUM_PAR_SOFTMAX_SEGMENTS
        # On SM120, batches whose 16-segment decode grid under-fills the SMs use
        # 64. This counts requests, not Q blocks, on purpose: for 1..11 verify
        # requests (K=3/5, 8 q / 1 KV head, 2k-128k context) 64 segments were
        # faster or within 6% at 2k, and 1.1-3.6x faster from 8k up.
        self.max_seqs_64_segments = 0
        if current_platform.is_cuda() and current_platform.is_device_capability(
            (12, 0)
        ):
            self.max_seqs_64_segments = (current_platform.num_compute_units() - 1) // (
                NUM_PAR_SOFTMAX_SEGMENTS * self.num_heads_kv
            )
        elif current_platform.is_rocm():
            from vllm.platforms.rocm import get_cdna_version

            # 64 segments stay faster until the 16-segment grid has about two
            # programs per CU (measured on MI325X, 304 CUs).
            if get_cdna_version() == 3:
                self.max_seqs_64_segments = (
                    2 * current_platform.num_compute_units() - 1
                ) // (NUM_PAR_SOFTMAX_SEGMENTS * self.num_heads_kv)
        headdim_padded = next_power_of_2(self.headdim)
        max_query_len_3d = 1
        speculative_config = vllm_config.speculative_config
        # The INT4 launcher runs multi-query batches in 2D only.
        if (
            speculative_config is not None
            and kv_cache_spec.kv_quant_mode != KVQuantMode.INT4_PER_TOKEN_HEAD
        ):
            num_speculative_tokens = speculative_config.num_speculative_tokens or 0
            query_len = 1 + num_speculative_tokens * (
                2 if speculative_config.speculator_config.parallel_drafting else 1
            )
            max_query_len_3d = min(query_len, MAX_3D_QUERY_LEN)
        # Scratch is indexed by query token, including verification tokens.
        max_num_seqs_3d = min(
            self.seq_threshold_3D, vllm_config.scheduler_config.max_num_seqs
        )
        max_num_tokens_3d = max_num_seqs_3d * max_query_len_3d
        if self.max_seqs_64_segments > 0:
            self.num_par_softmax_segments = 64
            # build() reuses this scratch at 16 segments with proportionally more rows.
            max_num_tokens_3d = max(
                min(self.max_seqs_64_segments, max_num_seqs_3d) * max_query_len_3d,
                cdiv(
                    max_num_tokens_3d,
                    self.num_par_softmax_segments // NUM_PAR_SOFTMAX_SEGMENTS,
                ),
            )
        self.softmax_segm_output = torch.empty(
            (
                max_num_tokens_3d,
                self.num_heads_q,
                self.num_par_softmax_segments,
                headdim_padded,
            ),
            dtype=torch.float32,
            device=device,
        )
        self.softmax_segm_max = torch.empty(
            (max_num_tokens_3d, self.num_heads_q, self.num_par_softmax_segments),
            dtype=torch.float32,
            device=device,
        )
        self.softmax_segm_expsum = torch.empty(
            (max_num_tokens_3d, self.num_heads_q, self.num_par_softmax_segments),
            dtype=torch.float32,
            device=device,
        )
        self.rswa_window = model_config.rswa_window
        # R-SWA restages prefix lengths in build(), which the no-op
        # update_draft_decode_metadata() does not refresh.
        self.supports_draft_decode_metadata_update = self.rswa_window is None
        self.persistent_rswa_prefix_lens: torch.Tensor | None = None
        if self.rswa_window is not None:
            self.persistent_rswa_prefix_lens = torch.empty(
                vllm_config.scheduler_config.max_num_seqs,
                dtype=torch.int32,
                device=device,
            )

        # gfx942 hd512 MFMA decode kernel scratch (VLLM_GEMMA4_HD512_DECODE):
        # one shared set for all layers of this KV cache group, persistent
        # across CUDA graph captures and replays.
        self.hd512_part_o: torch.Tensor | None = None
        self.hd512_part_ml: torch.Tensor | None = None
        self.hd512_capacity = 0
        if (
            (envs.VLLM_GEMMA4_HD512_DECODE or envs.VLLM_GEMMA4_HD512_CASCADE)
            and current_platform.is_rocm()
            and kv_cache_spec.head_size == 512
            and kv_cache_spec.dtype == torch.bfloat16
            and kv_cache_spec.num_kv_heads == 2
        ):
            max_reqs = vllm_config.scheduler_config.max_num_seqs
            hd512_capture_sizes = (
                vllm_config.compilation_config.cudagraph_capture_sizes or ()
            )
            if hd512_capture_sizes:
                max_reqs = max(max_reqs, max(hd512_capture_sizes))
            part_o_elems, part_ml_elems = hd512_partial_scratch_shape(max_reqs)
            self.hd512_part_o = torch.empty(
                part_o_elems, dtype=torch.float32, device=device
            )
            self.hd512_part_ml = torch.empty(
                part_ml_elems, dtype=torch.float32, device=device
            )
            self.hd512_capacity = max_reqs
            # Compile the HIP kernels up front (~2-4 min on first build;
            # cached afterwards) so it happens outside graph capture.
            hd512_get_kernel()

        # gfx942 hd512 cascade (VLLM_GEMMA4_HD512_CASCADE): descriptor
        # buffers (fixed shapes, CUDA-graph safe), pinned H2D staging and a
        # dedicated A-pass scratch. max_items == capacity // 2: every item
        # holds >= 2 members. Capacity matches the split-KV scratch.
        self.hd512_cascade_bufs: HD512CascadeBufs | None = None
        self._cascade_pin: dict | None = None
        self._cascade_step: tuple | None = None
        if (
            envs.VLLM_GEMMA4_HD512_CASCADE
            and current_platform.is_rocm()
            and kv_cache_spec.head_size == 512
            and kv_cache_spec.dtype == torch.bfloat16
            and kv_cache_spec.num_kv_heads == 2
        ):
            max_reqs = vllm_config.scheduler_config.max_num_seqs
            hd512_capture_sizes = (
                vllm_config.compilation_config.cudagraph_capture_sizes or ()
            )
            if hd512_capture_sizes:
                max_reqs = max(max_reqs, max(hd512_capture_sizes))
            max_items = max_reqs // 2
            max_blk = (
                model_config.max_model_len + self.block_size - 1
            ) // self.block_size
            bufs = HD512CascadeBufs()
            bufs.max_items = max_items
            bufs.capacity = max_reqs
            bufs.it_row = torch.zeros(max_items, dtype=torch.int32, device=device)
            bufs.it_mem = torch.full(
                (max_items * 4,), -1, dtype=torch.int32, device=device
            )
            bufs.it_sblk = torch.zeros(max_items, dtype=torch.int32, device=device)
            bufs.grp_flag = torch.zeros(max_reqs, dtype=torch.int32, device=device)
            # Safe defaults for CUDA-graph capture builds, which skip the
            # per-step hook: no groups, one-token effective lengths.
            bufs.sq_shifted = torch.ones(max_reqs, dtype=torch.int32, device=device)
            bufs.bt_shifted = torch.zeros(
                (max_reqs, max_blk), dtype=torch.int32, device=device
            )
            o_elems, ml_elems = hd512_cascade_scratch_shape(max_reqs)
            bufs.grp_part_o = torch.zeros(o_elems, dtype=torch.float32, device=device)
            bufs.grp_part_ml = torch.zeros(ml_elems, dtype=torch.float32, device=device)
            self.hd512_cascade_bufs = bufs
            self._cascade_pin = {
                "it_row": torch.zeros(max_items, dtype=torch.int32, pin_memory=True),
                "it_mem": torch.full(
                    (max_items * 4,), -1, dtype=torch.int32, pin_memory=True
                ),
                "it_sblk": torch.zeros(max_items, dtype=torch.int32, pin_memory=True),
                "grp_flag": torch.zeros(max_reqs, dtype=torch.int32, pin_memory=True),
                "sq_shifted": torch.ones(max_reqs, dtype=torch.int32, pin_memory=True),
                "bt_shifted": torch.zeros(
                    (max_reqs, max_blk), dtype=torch.int32, pin_memory=True
                ),
            }

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> TritonAttentionMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        # When doing full graph capture, setting seq_lens to
        # max_model_len will cause graph capture to be extremely
        # slow, so here we set it to 1.
        attn_metadata.seq_lens.fill_(1)
        return attn_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> TritonAttentionMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len

        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        attn_metadata = TritonAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            block_table=block_table_tensor,
            slot_mapping=slot_mapping,
            causal=common_attn_metadata.causal,
            seq_threshold_3D=self.seq_threshold_3D,
            num_par_softmax_segments=self.num_par_softmax_segments,
            softmax_segm_output=self.softmax_segm_output,
            softmax_segm_max=self.softmax_segm_max,
            softmax_segm_expsum=self.softmax_segm_expsum,
        )
        if self.max_seqs_64_segments > 0 and (
            self.max_seqs_64_segments < seq_lens.shape[0]
            or self.softmax_segm_max.shape[0] < num_actual_tokens
        ):
            # The 16-segment grid fills the SMs, or the 64-segment rows cannot
            # hold every query token: same scratch, 16-segment layout.
            segments = NUM_PAR_SOFTMAX_SEGMENTS
            attn_metadata.num_par_softmax_segments = segments
            attn_metadata.softmax_segm_output = self.softmax_segm_output.view(
                -1, self.num_heads_q, segments, self.softmax_segm_output.shape[-1]
            )
            attn_metadata.softmax_segm_max = self.softmax_segm_max.view(
                -1, self.num_heads_q, segments
            )
            attn_metadata.softmax_segm_expsum = self.softmax_segm_expsum.view(
                -1, self.num_heads_q, segments
            )

        mm_ranges = common_attn_metadata.mm_req_doc_ranges
        if mm_ranges is not None:
            attn_metadata.mm_prefix_range = mm_ranges
            attn_metadata.mm_prefix_range_tensor = compute_mm_prefix_range_tensor(
                mm_ranges, num_reqs, seq_lens.device
            )

        rswa_prefix_lens = common_attn_metadata.rswa_prefix_lens
        if self.rswa_window is not None and rswa_prefix_lens is not None:
            assert self.persistent_rswa_prefix_lens is not None
            rswa_prefix_lens = rswa_prefix_lens.to(
                device=self.device, dtype=torch.int32, non_blocking=True
            )
            persistent_prefix_lens = self.persistent_rswa_prefix_lens[:num_reqs]
            persistent_prefix_lens.copy_(rswa_prefix_lens[:num_reqs])
            attn_metadata.rswa_prefix_lens = persistent_prefix_lens
            attn_metadata.rswa_window = self.rswa_window

        attn_metadata.hd512_part_o = self.hd512_part_o
        attn_metadata.hd512_part_ml = self.hd512_part_ml
        attn_metadata.hd512_capacity = self.hd512_capacity
        attn_metadata.hd512_cascade = self.hd512_cascade_bufs
        if self.hd512_cascade_bufs is not None:
            self._hd512_cascade_commit()
        attn_metadata.query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        attn_metadata.seq_lens_cpu_ub = common_attn_metadata.seq_lens_cpu_upper_bound
        attn_metadata.num_reqs = num_reqs
        return attn_metadata

    def update_draft_decode_metadata(self, _metadata: TritonAttentionMetadata) -> None:
        pass

    def hd512_cascade_set_step(
        self, block_table, num_reqs: int, seq_lens_cpu_np
    ) -> None:
        """Runner-side per-step hook (VLLM_GEMMA4_HD512_CASCADE): sibling
        group detection from the CPU block table; staged into pinned
        buffers for build() to copy to the device. Runs only on groups
        whose builder allocated cascade buffers (head_size 512)."""
        self.hd512_cascade_set_step_np(
            block_table.get_numpy_array(),
            block_table.num_blocks_per_row,
            num_reqs,
            seq_lens_cpu_np,
        )

    def hd512_cascade_set_step_np(
        self, bt_np, nblk_np, num_reqs: int, seq_lens_cpu_np
    ) -> None:
        """Same as hd512_cascade_set_step but takes the batch-ordered CPU
        block table and per-row block counts directly (the V2 model runner
        keeps no runner-side CPU block_table object)."""
        bufs = self.hd512_cascade_bufs
        if os.environ.get("VLLM_GEMMA4_HD512_CASCADE_DBG") == "1":
            print(
                f"[hd512] set_step_np n={num_reqs} bufs={bufs is not None} "
                f"capturing={torch.cuda.is_current_stream_capturing()}",
                flush=True,
            )
        if bufs is None:
            return
        (
            it_row,
            it_mem,
            it_sblk,
            grp_flag,
            bt_sh,
            sq_sh,
            n_groups,
            n_items,
            max_sqb,
        ) = hd512_cascade_groups(
            bt_np[:num_reqs],
            nblk_np[:num_reqs],
            seq_lens_cpu_np[:num_reqs],
            bufs.max_items,
        )
        self._cascade_step = (
            num_reqs,
            it_row,
            it_mem,
            it_sblk,
            grp_flag,
            bt_sh,
            sq_sh,
            max_sqb,
        )
        if os.environ.get("VLLM_GEMMA4_HD512_CASCADE_DEBUG") == "1":
            _c = getattr(self, "_cascade_dbg_n", 0) + 1
            self._cascade_dbg_n = _c
            if _c <= 4 or _c % 500 == 0:
                import sys

                print(
                    f"[cascade-dbg set_step #{_c} n={num_reqs}"
                    f" groups={n_groups} items={n_items}"
                    f" max_sqb={max_sqb}]",
                    file=sys.stderr,
                    flush=True,
                )

    def _hd512_cascade_commit(self) -> None:
        """Copy this step's cascade descriptors to the persistent device
        buffers (or the zeroed defaults when the hook did not run, e.g.
        CUDA-graph capture). build() calls this every step."""
        bufs = self.hd512_cascade_bufs
        pin = self._cascade_pin
        step = self._cascade_step
        self._cascade_step = None
        assert bufs is not None and pin is not None
        if os.environ.get("VLLM_GEMMA4_HD512_CASCADE_DBG") == "1":
            print(
                f"[hd512] commit step={'set' if step is not None else 'none'} "
                f"capturing={torch.cuda.is_current_stream_capturing()}",
                flush=True,
            )
        if step is None or torch.cuda.is_current_stream_capturing():
            # No hook this step (CUDA-graph capture builds, draft-decode
            # refresh) or a capture-build running on current main: fall
            # back to the zeroed defaults from __init__, which the HIP kernels
            # treat as "no groups, take the plain path" (pad-safe).
            bufs.it_row.zero_()
            bufs.it_mem.fill_(-1)
            bufs.it_sblk.zero_()
            bufs.grp_flag.zero_()
            bufs.sq_shifted.zero_()
            bufs.bt_shifted.zero_()
            return
        n, it_row, it_mem, it_sblk, grp_flag, bt_sh, sq_sh, max_sqb = step
        pin["it_row"].zero_()
        pin["it_row"].copy_(torch.from_numpy(it_row), non_blocking=False)
        pin["it_mem"].fill_(-1)
        pin["it_mem"].copy_(torch.from_numpy(it_mem), non_blocking=False)
        pin["it_sblk"].zero_()
        pin["it_sblk"].copy_(torch.from_numpy(it_sblk), non_blocking=False)
        pin["grp_flag"].zero_()
        pin["grp_flag"][:n].copy_(torch.from_numpy(grp_flag), non_blocking=False)
        pin["bt_shifted"].zero_()
        pin["sq_shifted"].zero_()
        pin["sq_shifted"][:n].copy_(torch.from_numpy(sq_sh), non_blocking=False)
        # bt_sh is trimmed to the longest row's block count; a single
        # (ungrouped) row whose length is block-aligned makes
        # max_sqb == bt_sh.shape[1], so the max_sqb + 1 slice would
        # overrun it. Every B-pass block index is < sq_shifted's bound,
        # so columns past bt_sh's width are never read.
        wbt = min(max_sqb + 1, bt_sh.shape[1])
        pin["bt_shifted"][:n, :wbt].copy_(
            torch.from_numpy(bt_sh[:, :wbt]), non_blocking=False
        )
        bufs.it_row.copy_(pin["it_row"], non_blocking=True)
        bufs.it_mem.copy_(pin["it_mem"], non_blocking=True)
        bufs.it_sblk.copy_(pin["it_sblk"], non_blocking=True)
        bufs.grp_flag.copy_(pin["grp_flag"], non_blocking=True)
        bufs.sq_shifted.copy_(pin["sq_shifted"], non_blocking=True)
        bufs.bt_shifted[:, :wbt].copy_(pin["bt_shifted"][:, :wbt], non_blocking=True)


class TritonAttentionBackend(AttentionBackend):
    @classmethod
    def customize_spec(cls, spec: "AttentionSpec") -> "AttentionSpec":
        """Per-token-head modes pack inline fp32 scales after each head's
        data, so the content is (data + one scale) per K/V side."""
        mode = spec.kv_quant_mode
        if spec.state_content_bytes is not None or not mode.is_per_token_head:
            return spec
        hs_k, hs_v = spec.head_size, spec.head_size_v
        if mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
            hs_k, hs_v = hs_k // 2, hs_v // 2
        scale_bytes = get_dtype_size(torch.float32)
        content = (hs_k + hs_v) * get_dtype_size(spec.dtype) + 2 * scale_bytes
        return replace(spec, state_content_bytes=content)

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
        "int4_per_token_head",
        "int8_per_token_head",
        "fp8_per_token_head",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True
        return block_size % 16 == 0

    forward_includes_kv_cache_update: bool = False

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN"

    @classmethod
    def supports_rswa(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type["TritonAttentionImpl"]:
        return TritonAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["TritonAttentionMetadataBuilder"]:
        return TritonAttentionMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size >= 32

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """TritonAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True


class TritonAttentionImpl(AttentionImpl):
    # Per-token-head quant: scale views carved from inline head padding.
    _k_scale_cache: torch.Tensor | None = None
    _v_scale_cache: torch.Tensor | None = None

    def _ensure_scale_caches(self, kv_cache: torch.Tensor) -> None:
        """Extract per-head scale views from the padded content dimension.

        The KV cache is packed as logical shape
        `(num_blocks, nkv, block_size, 2 * (hs + pad))` where
        `pad = sizeof(float32) / sizeof(cache_dtype)`.  The content dim holds
        `[K(hs) | K_scale(pad) | V(hs) | V_scale(pad)]` per (head, slot); the
        last `pad` elements of each half hold one float32 scale.  We create
        strided float32 views over those bytes.  `kv_cache` must be the
        packed logical tensor (call before any transpose), but may have HND or
        NHD physical strides.

        Scale shape: `(num_blocks, block_size, num_kv_heads)`
        """
        if self._k_scale_cache is not None:
            return
        from vllm.utils.torch_utils import get_dtype_size

        num_blocks, nkv, block_size, content = kv_cache.shape
        dtype_sz = kv_cache.element_size()
        scale_pad = get_dtype_size(torch.float32) // dtype_sz  # e.g. 4
        padded_hs = content // 2
        hs = padded_hs - scale_pad

        raw = kv_cache.untyped_storage()
        base_f32 = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(
            raw
        )

        def to_f32_units(elements: int) -> int:
            nbytes = elements * dtype_sz
            assert nbytes % 4 == 0
            return nbytes // 4

        # Actual strides (in float32 units) from the tensor. The logical cache
        # may be physically NHD, so do not assume C-contiguous HND layout.
        strides = kv_cache.stride()
        block_f32 = to_f32_units(strides[0])
        head_f32 = to_f32_units(strides[1])
        slot_f32 = to_f32_units(strides[2])
        # Scale sits at byte offset hs within each (K, then V) content half.
        base_off_f32 = to_f32_units(kv_cache.storage_offset())
        k_scale_off_f32 = base_off_f32 + to_f32_units(hs)
        v_scale_off_f32 = base_off_f32 + to_f32_units(padded_hs + hs)

        # Not initialized: each scale is written with its token before any
        # unmasked read, and an extensible KV cache backs only a prefix of
        # num_blocks during warmup.
        # K scales (first content half)
        self._k_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_f32, slot_f32, head_f32),
            storage_offset=k_scale_off_f32,
        )

        # V scales (second content half)
        self._v_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_f32, slot_f32, head_f32),
            storage_offset=v_scale_off_f32,
        )
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, self._k_scale_cache, self._v_scale_cache)

    def fused_output_quant_supported(self, quant_key: QuantKey):
        return quant_key == kFp8StaticTensorSym

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
        use_alibi_sqrt: bool = False,
        chunk_lookback: int = -1,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if current_platform.is_cuda():
            cap = current_platform.get_device_capability()
            cap_str = cap.as_version_str() if cap is not None else "unknown"
            dev = current_platform.get_device_name()
            if self.kv_cache_dtype.startswith("fp8") and not (
                current_platform.has_device_capability(89)
            ):
                suggested = (
                    "float16" if (cap is None or cap.to_int() < 80) else "bfloat16"
                )
                raise ValueError(
                    f"FP8 KV cache is not supported by the Triton attention backend "
                    f"on {dev} (compute capability {cap_str}); native FP8 (fp8e4nv) "
                    f"requires SM89+. Re-run with --kv-cache-dtype {suggested}."
                )
            if self.kv_cache_dtype == "bfloat16" and not (
                current_platform.has_device_capability(80)
            ):
                raise ValueError(
                    f"bfloat16 KV cache is not supported on {dev} (compute capability "
                    f"{cap_str}); bfloat16 requires SM80+. Re-run with "
                    f"--kv-cache-dtype float16."
                )
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        self.fp8_dtype = current_platform.fp8_dtype()

        self.sinks = sinks
        if sinks is not None:
            assert sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                f"heads in the layer. Sinks shape: {sinks.shape}, "
                f"num_heads: {num_heads}."
            )
        self.use_alibi_sqrt = use_alibi_sqrt
        self.chunk_lookback = chunk_lookback
        self.supports_quant_query_input = current_platform.is_cuda()
        if current_platform.is_rocm():
            # Enable GPUs with fp8 MMA support
            from vllm.platforms.rocm import on_gfx11, on_gfx90a

            self.supports_quant_query_input = not (on_gfx90a() or on_gfx11())

        self._kv_quant_mode = get_kv_quant_mode(kv_cache_dtype)
        self._is_per_token_head_quant = self._kv_quant_mode.is_per_token_head
        if self._kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
            from vllm.v1.attention.ops.int4_per_token_head import init_rht_signs

            init_rht_signs(
                head_size,
                torch.device(
                    current_platform.device_type,
                    torch.accelerator.current_device_index(),
                ),
            )

        # Enable tensor descriptors for Q/K/V load/store on platforms that
        # benefit from HW 2D block reads (Intel XPU).  The dead branch
        # is eliminated at Triton compile time, so other platforms see
        # zero cost when TD is off.
        #
        # ``VLLM_TRITON_USE_TD``:
        #   - unset or ``1``: on for XPU, off elsewhere,
        #   - ``0``: force TD off regardless of platform (useful for A/B).
        td_override = envs.VLLM_TRITON_USE_TD
        if td_override is None:
            self.use_td = current_platform.is_xpu()
        else:
            self.use_td = td_override and current_platform.is_xpu()
            if td_override and not self.use_td:
                logger.warning_once(
                    "VLLM_TRITON_USE_TD=1 is ignored by TRITON_ATTN: its "
                    "tensor-descriptor path is XPU-only."
                )
        self._set_kv_ptr_range = current_platform.is_rocm()

        # gfx942 hd512 split-KV MFMA decode kernel (VLLM_GEMMA4_HD512_DECODE).
        # The kernel hardcodes GQA 8Q/2KV, head_size 512, bf16 full-causal
        # cache reads; anything else keeps the stock Triton unified path.
        self._hd512_mfma_decode = (
            envs.VLLM_GEMMA4_HD512_DECODE
            and current_platform.is_rocm()
            and head_size == 512
            and num_heads == 8
            and num_kv_heads == 2
            and attn_type == AttentionType.DECODER
            and self.sliding_window == (-1, -1)
            and kv_cache_dtype in ("auto", "bfloat16")
            and self.alibi_slopes is None
            and sinks is None
            and (logits_soft_cap or 0.0) == 0.0
        )

        # gfx942 hd512 cascade decode (VLLM_GEMMA4_HD512_CASCADE): same
        # kernel geometry as _hd512_mfma_decode, armed by its own flag.
        self._hd512_mfma_cascade = (
            not os.environ.get("VLLM_GEMMA4_HD512_CASCADE_NO_DISPATCH")
            and envs.VLLM_GEMMA4_HD512_CASCADE
            and current_platform.is_rocm()
            and head_size == 512
            and num_heads == 8
            and num_kv_heads == 2
            and attn_type == AttentionType.DECODER
            and self.sliding_window == (-1, -1)
            and kv_cache_dtype in ("auto", "bfloat16")
            and self.alibi_slopes is None
            and sinks is None
            and (logits_soft_cap or 0.0) == 0.0
        )

        # gfx942 hd512 cascade over the decode-row subset of MIXED batches
        # (VLLM_GEMMA4_HD512_CASCADE_MIXED): armed by the cascade flag's
        # geometry; mixed-batch precedence is defined at the dispatch site
        # (inside the chunk routing branch, which requires _hd512_mfma_chunk).
        self._hd512_cascade_mixed = (
            envs.VLLM_GEMMA4_HD512_CASCADE_MIXED and self._hd512_mfma_cascade
        )

        # gfx942 hd512 MFMA chunk kernel (VLLM_GEMMA4_HD512_CHUNK): same
        # covered set as the decode kernel; routes this layer's prefill/chunk
        # rows above a prefix threshold to it.
        self._hd512_mfma_chunk = (
            envs.VLLM_GEMMA4_HD512_CHUNK
            and current_platform.is_rocm()
            and head_size == 512
            and num_heads == 8
            and num_kv_heads == 2
            and attn_type == AttentionType.DECODER
            and self.sliding_window == (-1, -1)
            and kv_cache_dtype in ("auto", "bfloat16")
            and self.alibi_slopes is None
            and sinks is None
            and (logits_soft_cap or 0.0) == 0.0
        )
        self._hd512_chunk_prefix_th = envs.VLLM_GEMMA4_HD512_CHUNK_PREFIX
        self._hd512_chunk_segs = envs.VLLM_GEMMA4_HD512_CHUNK_SEGS
        if self._hd512_mfma_chunk:
            # Compile the chunk kernels up front (~2-4 min on first build;
            # cached afterwards) so it happens outside graph capture.
            hd512c_get_kernel()

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with Paged Attention impl. in Triton.

        Args:
            layer: The attention layer, providing the q/k/v quantization scales.
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, num_kv_heads, block_size, 2 * head_size]
            attn_metadata: Metadata for attention.
            output: Tensor that the attention result is written into.
            output_scale: Scale for fused output quantization.
            output_block_scale: Block scale for fused output quantization;
                not supported by this backend.

        Returns:
            shape = [num_tokens, num_heads * head_size]

        """
        if output_block_scale is not None:
            raise NotImplementedError(
                "fused block_scale output quantization is not yet supported"
                " for TritonAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        num_actual_tokens = attn_metadata.num_actual_tokens

        # gfx942 hd512 cascade decode (VLLM_GEMMA4_HD512_CASCADE):
        # sibling-group shared-prefix pass + effective-context B pass +
        # flagged LSE fold. Replaces the plain split-KV dispatch below;
        # rows without a group keep byte-identical math to it.
        if (
            self._hd512_mfma_cascade
            and attn_metadata.max_query_len == 1
            and attn_metadata.hd512_cascade is not None
            and num_actual_tokens <= attn_metadata.hd512_cascade.capacity
            and kv_cache.shape[2] == 16
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.stride(3) == 1
            and query.dtype == torch.bfloat16
            and query.is_contiguous()
            and output.is_contiguous()
        ):
            _bufs = attn_metadata.hd512_cascade
            hd512_cascade_attention(
                q=query[:num_actual_tokens],
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                it_row=_bufs.it_row,
                it_mem=_bufs.it_mem,
                it_sblk=_bufs.it_sblk,
                grp_flag=_bufs.grp_flag,
                bt_shifted=_bufs.bt_shifted,
                sq_shifted=_bufs.sq_shifted,
                grp_part_o=_bufs.grp_part_o,
                grp_part_ml=_bufs.grp_part_ml,
                part_o=attn_metadata.hd512_part_o,
                part_ml=attn_metadata.hd512_part_ml,
                out=output[:num_actual_tokens],
                softmax_scale=self.scale,
            )
            return output

        # gfx942 hd512 MFMA split-KV decode (VLLM_GEMMA4_HD512_DECODE):
        # pure-decode batches only (one query token per request, so
        # query/token i is request i). Anything else falls through to the
        # stock unified path.
        if (
            self._hd512_mfma_decode
            and attn_metadata.max_query_len == 1
            and attn_metadata.hd512_part_o is not None
            and attn_metadata.hd512_part_ml is not None
            and num_actual_tokens <= attn_metadata.hd512_capacity
            and kv_cache.shape[2] == 16
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.stride(3) == 1
            and query.dtype == torch.bfloat16
            and query.is_contiguous()
            and output.is_contiguous()
        ):
            hd512_decode_attention(
                q=query[:num_actual_tokens],
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                part_o=attn_metadata.hd512_part_o,
                part_ml=attn_metadata.hd512_part_ml,
                out=output[:num_actual_tokens],
                softmax_scale=self.scale,
            )
            return output

        # gfx942 hd512 chunk routing (VLLM_GEMMA4_HD512_CHUNK): the batch's
        # prefill/chunk rows with a prefix at VLLM_GEMMA4_HD512_CHUNK_PREFIX
        # or above run this module's MFMA chunk kernel (written directly
        # into the full batch's output rows); its decode rows run the
        # split-KV kernel when the decode flag is on too; every other row
        # goes to the stock unified kernel over a packed subset. The stock
        # 2D chunk kernel runs these hd512 rows at ~13% of the achievable
        # BF16 compute peak; the chunk kernel does the same
        # rows at ~28% isolated (2.2x). Any feature outside the covered set
        # falls through to the stock full-batch path.
        if (
            self._hd512_mfma_chunk
            and not torch.cuda.is_current_stream_capturing()
            and attn_metadata.max_query_len > 1
            and kv_cache.shape[2] == 16
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.stride(3) == 1
            and query.dtype == torch.bfloat16
            and query.is_contiguous()
            and output.is_contiguous()
            and not self._is_per_token_head_quant
            and output_scale is None
            and attn_metadata.causal is True
            and attn_metadata.mm_prefix_range_tensor is None
            and attn_metadata.rswa_prefix_lens is None
            and attn_metadata.query_start_loc_cpu is not None
        ):
            plan = attn_metadata.hd512_step
            if plan is None:
                plan = hd512_build_step_plan(
                    attn_metadata.query_start_loc_cpu,
                    attn_metadata.num_reqs,
                    attn_metadata.seq_lens_cpu_ub,
                    attn_metadata.block_table,
                    attn_metadata.seq_lens,
                    attn_metadata.query_start_loc,
                    decode_rows_armed=self._hd512_mfma_decode,
                    prefix_threshold=self._hd512_chunk_prefix_th,
                )
                attn_metadata.hd512_step = plan
            if plan is not None and plan.num_dec <= attn_metadata.hd512_capacity:
                if plan.num_dec:
                    assert plan.dec_req is not None
                    assert plan.dec_tok is not None
                    assert plan.q_map is not None
                    # Mixed-batch precedence: with CASCADE_MIXED (which
                    # requires CASCADE) the decode-row subset runs the
                    # cascade chain over the step's group descriptors
                    # instead of the plain split-KV row pass.
                    mixed_bufs = attn_metadata.hd512_cascade
                    if (
                        self._hd512_cascade_mixed
                        and mixed_bufs is not None
                        and attn_metadata.num_reqs <= mixed_bufs.capacity
                    ):
                        hd512_cascade_rows(
                            query[:num_actual_tokens],
                            output,
                            kv_cache,
                            plan.dec_req,
                            plan.dec_tok,
                            plan.q_map,
                            attn_metadata.block_table,
                            mixed_bufs,
                            attn_metadata.hd512_part_o,
                            attn_metadata.hd512_part_ml,
                            self.scale,
                        )
                    else:
                        hd512_decode_rows(
                            query[:num_actual_tokens],
                            output,
                            kv_cache,
                            plan,
                            attn_metadata.hd512_part_o,
                            attn_metadata.hd512_part_ml,
                            self.scale,
                        )
                if plan.routed:
                    assert plan.rt_tile_map is not None
                    assert plan.rt_prefixes is not None
                    assert plan.rt_q_off is not None
                    assert plan.rt_seqk is not None
                    assert plan.rt_bt is not None
                    n_o, n_ml = hd512c_scratch_shape(
                        plan.rt_ntiles, self._hd512_chunk_segs
                    )
                    part_o = torch.empty(n_o, dtype=torch.float32, device=query.device)
                    part_ml = torch.empty(
                        n_ml, dtype=torch.float32, device=query.device
                    )
                    n_routed = plan.rt_seqk.shape[0]
                    tbytes = n_routed * plan.rt_nblk_max * 2 * 16384
                    tab = torch.empty(tbytes, dtype=torch.uint8, device=query.device)
                    vtab = torch.empty(tbytes, dtype=torch.uint8, device=query.device)
                    hd512_chunk_attention(
                        q=query[:num_actual_tokens],
                        kv_cache=kv_cache,
                        bt=plan.rt_bt,
                        seqk=plan.rt_seqk,
                        prefixes=plan.rt_prefixes,
                        q_off=plan.rt_q_off,
                        tile_map=plan.rt_tile_map,
                        part_o=part_o,
                        part_ml=part_ml,
                        out=output,
                        tab=tab,
                        vtab=vtab,
                        softmax_scale=self.scale,
                        ntiles=plan.rt_ntiles,
                        nblk_max=plan.rt_nblk_max,
                        n_routed=n_routed,
                        segs=self._hd512_chunk_segs,
                    )
                if plan.stock_tok is not None:
                    assert plan.stock_cu is not None
                    assert plan.bt_stock is not None
                    assert plan.sl_stock is not None
                    kv_t = kv_cache.transpose(1, 2)
                    key_cache, value_cache = kv_t.split(self.head_size, dim=-1)
                    q_chunk = query[:num_actual_tokens].index_select(0, plan.stock_tok)
                    out_chunk = torch.empty_like(q_chunk)
                    unified_attention(
                        q=q_chunk,
                        k=key_cache,
                        v=value_cache,
                        out=out_chunk,
                        cu_seqlens_q=plan.stock_cu,
                        max_seqlen_q=plan.stock_max_q,
                        seqused_k=plan.sl_stock,
                        max_seqlen_k=attn_metadata.max_seq_len,
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.sliding_window,
                        block_table=plan.bt_stock,
                        softcap=self.logits_soft_cap,
                        q_descale=None,
                        k_descale=None,
                        v_descale=None,
                        seq_threshold_3D=attn_metadata.seq_threshold_3D,
                        num_par_softmax_segments=(
                            attn_metadata.num_par_softmax_segments
                        ),
                        softmax_segm_output=attn_metadata.softmax_segm_output,
                        softmax_segm_max=attn_metadata.softmax_segm_max,
                        softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
                        alibi_slopes=None,
                        sinks=None,
                        chunk_lookback=self.chunk_lookback,
                    )
                    output.index_copy_(0, plan.stock_tok, out_chunk)
                return output

        # gfx942 hd512 split over a mixed (chunked-prefill + decode) batch
        # (VLLM_GEMMA4_HD512_DECODE): the batch's decode rows (one query
        # token per request) run the split-KV kernel; its prefill-chunk rows
        # run the stock unified kernel over a packed subset written back into
        # the output's rows. The mixed stock call's decode rows are
        # element-rate limited on this geometry (~3 TB/s in-trace where the
        # pure-decode split-KV kernel does ~4.7 TB/s for the same read), so
        # this dispatches each row class to its faster kernel. Any feature
        # outside the covered set falls through to the stock full-batch path.
        if (
            self._hd512_mfma_decode
            and attn_metadata.max_query_len > 1
            and attn_metadata.hd512_part_o is not None
            and attn_metadata.hd512_part_ml is not None
            and kv_cache.shape[2] == 16
            and kv_cache.dtype == torch.bfloat16
            and kv_cache.stride(3) == 1
            and query.dtype == torch.bfloat16
            and query.is_contiguous()
            and output.is_contiguous()
            and not self._is_per_token_head_quant
            and output_scale is None
            and attn_metadata.causal is True
            and attn_metadata.mm_prefix_range_tensor is None
            and attn_metadata.rswa_prefix_lens is None
            and attn_metadata.query_start_loc_cpu is not None
        ):
            split = attn_metadata.hd512_split
            if split is None:
                split = hd512_build_split(
                    attn_metadata.query_start_loc_cpu,
                    attn_metadata.num_reqs,
                    attn_metadata.block_table,
                    attn_metadata.seq_lens,
                )
                attn_metadata.hd512_split = split
            if split is not None and split.num_dec <= attn_metadata.hd512_capacity:
                hd512_decode_rows(
                    query[:num_actual_tokens],
                    output,
                    kv_cache,
                    split,
                    attn_metadata.hd512_part_o,
                    attn_metadata.hd512_part_ml,
                    self.scale,
                )
                if split.chunk_tok is not None:
                    assert split.chunk_cu is not None
                    assert split.bt_chunk is not None
                    assert split.sl_chunk is not None
                    kv_t = kv_cache.transpose(1, 2)
                    key_cache, value_cache = kv_t.split(self.head_size, dim=-1)
                    q_chunk = query[:num_actual_tokens].index_select(0, split.chunk_tok)
                    out_chunk = torch.empty_like(q_chunk)
                    unified_attention(
                        q=q_chunk,
                        k=key_cache,
                        v=value_cache,
                        out=out_chunk,
                        cu_seqlens_q=split.chunk_cu,
                        max_seqlen_q=split.chunk_max_q,
                        seqused_k=split.sl_chunk,
                        max_seqlen_k=attn_metadata.max_seq_len,
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.sliding_window,
                        block_table=split.bt_chunk,
                        softcap=self.logits_soft_cap,
                        q_descale=None,
                        k_descale=None,
                        v_descale=None,
                        seq_threshold_3D=attn_metadata.seq_threshold_3D,
                        num_par_softmax_segments=(
                            attn_metadata.num_par_softmax_segments
                        ),
                        softmax_segm_output=attn_metadata.softmax_segm_output,
                        softmax_segm_max=attn_metadata.softmax_segm_max,
                        softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
                        alibi_slopes=None,
                        sinks=None,
                        chunk_lookback=self.chunk_lookback,
                    )
                    output.index_copy_(0, split.chunk_tok, out_chunk)
                return output

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        # Handle encoder attention differently - no KV cache needed
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        # KV cache arrives in logical (B, H, N, 2*hs) order.
        # Per-token-head quantized KV cache: handled by the core unified
        # kernel, which dequantizes per-(token, head) inline via constexpr
        # branches (INT8 / FP8) and dispatches to the packed INT4 kernel.
        if self._is_per_token_head_quant:
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            q_descale = k_descale = v_descale = None
        # FP8 per-tensor / auto path (original flow).
        else:
            kv_cache = kv_cache.transpose(1, 2)
            hs = self.head_size
            key_cache, value_cache = kv_cache.split(hs, dim=-1)
            if (
                is_quantized_kv_cache(self.kv_cache_dtype)
                and key_cache.dtype != self.fp8_dtype
            ):
                key_cache = key_cache.view(self.fp8_dtype)
                value_cache = value_cache.view(self.fp8_dtype)
            if self._set_kv_ptr_range:
                set_triton_ptr_range(kv_cache, key_cache, value_cache)
            descale_shape = (
                attn_metadata.query_start_loc.shape[0] - 1,
                key_cache.shape[2],
            )
            q_descale = (
                layer._q_scale
                if (
                    self._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
                    and query.dtype == self.fp8_dtype
                )
                else None
            )
            k_descale = layer._k_scale.expand(descale_shape)
            v_descale = layer._v_scale.expand(descale_shape)
            k_scale_cache = None
            v_scale_cache = None

        cu_seqlens_q = attn_metadata.query_start_loc
        seqused_k = attn_metadata.seq_lens
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_seq_len
        block_table = attn_metadata.block_table

        seq_threshold_3D = attn_metadata.seq_threshold_3D
        num_par_softmax_segments = attn_metadata.num_par_softmax_segments
        softmax_segm_output = attn_metadata.softmax_segm_output
        softmax_segm_max = attn_metadata.softmax_segm_max
        softmax_segm_expsum = attn_metadata.softmax_segm_expsum

        mm_prefix_range_tensor = attn_metadata.mm_prefix_range_tensor

        unified_attention(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_actual_tokens],
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            use_alibi_sqrt=self.use_alibi_sqrt,
            window_size=self.sliding_window,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            seq_threshold_3D=seq_threshold_3D,
            num_par_softmax_segments=num_par_softmax_segments,
            softmax_segm_output=softmax_segm_output,
            softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum,
            sinks=self.sinks,
            output_scale=output_scale,
            mm_prefix_range=mm_prefix_range_tensor,
            rswa_prefix_lens=attn_metadata.rswa_prefix_lens,
            rswa_window=attn_metadata.rswa_window,
            kv_quant_mode=self._kv_quant_mode,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            chunk_lookback=self.chunk_lookback,
            use_td=self.use_td,
            mm_prefix_clamp_sliding_window=getattr(
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )

        return output

    def _pth_key_value_caches(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token-head K/V cache views (ensures scale caches; FP8 retyped)."""
        self._ensure_scale_caches(kv_cache)
        padded_hs = kv_cache.shape[-1] // 2
        key_cache, value_cache = kv_cache.transpose(1, 2).split(padded_hs, dim=-1)
        if self._kv_quant_mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
        return key_cache, value_cache

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache.

        Args:
            query: shape = [num_encoder_tokens, num_heads, head_size]
            key: shape = [num_encoder_tokens, num_kv_heads, head_size]
            value: shape = [num_encoder_tokens, num_kv_heads, head_size]
            output: shape = [num_encoder_tokens, num_heads, head_size]
            attn_metadata: Encoder attention metadata
            layer: The attention layer

        """
        # Quantized KV cache is not supported for encoder attention.
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "quantized KV cache is not supported for encoder attention"
            )

        # Use encoder-specific metadata for sequence information
        query_start_loc = attn_metadata.query_start_loc
        # No KV cache: K/V length is the query length, not seq_lens.
        seq_lens = query_start_loc[1:] - query_start_loc[:-1]
        max_query_len = attn_metadata.max_query_len

        # Call flash attention directly on Q, K, V tensors
        context_attention_fwd(
            q=query,
            k=key,
            v=value,
            o=output,
            b_start_loc=query_start_loc,
            b_seq_len=seq_lens,
            max_input_len=max_query_len,
            is_causal=False,  # Encoder attention is bidirectional
            softmax_scale=self.scale,
            sliding_window_q=self.sliding_window[0],
            sliding_window_k=self.sliding_window[1],
            sinks=self.sinks,
        )
        return output

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return
        # Reshape the input keys and values and store them in the cache.
        if self._is_per_token_head_quant:
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            triton_reshape_and_cache_flash_per_token_head_quant(
                key,
                value,
                key_cache,
                value_cache,
                k_scale_cache,
                v_scale_cache,
                slot_mapping,
                kv_quant_mode=self._kv_quant_mode,
            )
            return
        # For decoder and cross-attention, use KV cache as before.
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        if is_quantized_kv_cache(self.kv_cache_dtype):
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
        triton_reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def fused_rope_kvcache_supported(self):
        if self._is_per_token_head_quant:
            return False
        return rocm_aiter_ops.is_enabled()

    def do_rope_and_kv_cache_update(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
        query_out: torch.Tensor | None = None,
        key_out: torch.Tensor | None = None,
    ):
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        flash_layout = True

        is_fp8_kv_cache = is_quantized_kv_cache(self.kv_cache_dtype)
        if is_fp8_kv_cache:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)

        rocm_aiter_ops.triton_rope_and_cache(
            query,
            key,
            value,
            positions,
            cos_sin_cache,
            is_neox,
            key_cache,
            value_cache,
            layer_slot_mapping,
            layer._k_scale,
            layer._v_scale,
            flash_layout,
            is_fp8_kv_cache,
            query_out=query_out,
            key_out=key_out,
        )
