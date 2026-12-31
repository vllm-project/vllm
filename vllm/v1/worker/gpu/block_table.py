# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.buffer_utils import (
    FusedStagedWriter,
    StagedWriteTensor,
    UvaBackedTensor,
    _load_ptr,
)


def make_slot_mappings(
    num_groups: int, num_tokens: int, device: torch.device
) -> torch.Tensor:
    """Allocate a [num_groups, num_tokens] int64 slot-mapping buffer.

    Each group's row is handed to attention as its own tensor, and some
    kernels assume an aligned base address (DeepSeek-V4's CuTe DSL compressor
    requires 64 bytes). Pad the row stride so every row starts 128-byte
    aligned whatever num_tokens is.
    """
    buffer = torch.zeros(
        num_groups, round_up(num_tokens, 16), dtype=torch.int64, device=device
    )
    return buffer[:, :num_tokens]


class BlockTables:
    # Set by warmups so their KV writes land in the null block.
    redirect_writes_to_null_block = False

    def __init__(
        self,
        block_sizes: list[int],
        max_num_reqs: int,
        max_num_batched_tokens: int,
        max_num_blocks_per_group: list[int],
        device: torch.device,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_interleave: int = 1,
        slot_mapping_enabled: list[bool] | None = None,
        dcp_sharded: list[bool] | None = None,
        sliding_window_reach: list[int] | None = None,
        persistent_group_seq_lens_groups: Sequence[int] = (),
    ):
        self.block_sizes = block_sizes
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device

        self.cp_size = cp_size
        self.cp_rank = cp_rank
        self.cp_interleave = cp_interleave

        self.num_kv_cache_groups = len(self.block_sizes)
        assert len(max_num_blocks_per_group) == self.num_kv_cache_groups
        if slot_mapping_enabled is None:
            slot_mapping_enabled = [True] * self.num_kv_cache_groups
        assert len(slot_mapping_enabled) == self.num_kv_cache_groups
        self._slot_mapping_enabled = slot_mapping_enabled
        if dcp_sharded is None:
            dcp_sharded = [True] * self.num_kv_cache_groups
        assert len(dcp_sharded) == self.num_kv_cache_groups
        self.dcp_sharded = torch.tensor(dcp_sharded, dtype=torch.bool, device=device)
        # Per group, how many tokens below a request's first scheduled position
        # attention can still read; 0 disables it for the group. Under context
        # parallelism a block-table column does not map to a contiguous token
        # range, so the masking in gather_block_tables is disabled.
        if sliding_window_reach is None or cp_size > 1:
            sliding_window_reach = [0] * self.num_kv_cache_groups
        assert len(sliding_window_reach) == self.num_kv_cache_groups
        self._sliding_window_reach = sliding_window_reach
        self.has_sliding_window_groups = any(r > 0 for r in sliding_window_reach)

        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.block_tables: list[StagedWriteTensor] = []
        for max_num_blocks in max_num_blocks_per_group:
            block_table = StagedWriteTensor(
                (self.max_num_reqs, max_num_blocks), dtype=torch.int32, device=device
            )
            self.block_tables.append(block_table)

        self.num_blocks = UvaBackedTensor(
            (self.num_kv_cache_groups, self.max_num_reqs), dtype=torch.int32
        )
        self._num_blocks_dirty = False
        # Per-(group, req) skipped unpopulated prefix token count for sparse KV
        # connectors (0 for all standard requests / populated groups).
        self.kv_pos_skip = UvaBackedTensor(
            (self.num_kv_cache_groups, self.max_num_reqs), dtype=torch.int32
        )
        self.has_sparse_kv_skips: bool = False
        self._kv_pos_skip_dirty: bool = False
        self._active_skip_groups: frozenset[int] = frozenset()
        persistent_groups = tuple(
            sorted(
                {
                    int(g)
                    for g in persistent_group_seq_lens_groups
                    if 0 <= int(g) < self.num_kv_cache_groups
                }
            )
        )
        self._persistent_group_seq_lens_groups: tuple[int, ...] = persistent_groups
        self._persistent_group_seq_lens_set: frozenset[int] = frozenset(
            persistent_groups
        )
        self._group_seq_lens_buf: torch.Tensor | None = None
        self._persistent_group_ids_tensor: torch.Tensor | None = None
        self._cached_group_ids_key: tuple[int, ...] | None = None
        self._cached_group_ids_dev: torch.Tensor | None = None
        if persistent_groups:
            # Pre-allocate persistent device buffer before CUDA/HIP graph
            # capture so FULL & PIECEWISE graphs bind stable addresses.
            self._group_seq_lens_buf = torch.zeros(
                (self.num_kv_cache_groups, self.max_num_reqs),
                dtype=torch.int32,
                device=device,
            )
            self._persistent_group_ids_tensor = torch.tensor(
                persistent_groups, dtype=torch.int32, device=device
            )
        self.fused_writer: FusedStagedWriter | None = None
        if self.num_kv_cache_groups > 1:
            # Only the multi-group path uses the fused writer.
            self.fused_writer = FusedStagedWriter(
                self.device, self.num_kv_cache_groups * self.max_num_reqs
            )

        # Block tables used for model's forward pass.
        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.input_block_tables: list[torch.Tensor] = [
            torch.zeros_like(b.gpu) for b in self.block_tables
        ]
        self._num_dirty_rows = 0

        self.slot_mappings = make_slot_mappings(
            self.num_kv_cache_groups, self.max_num_batched_tokens, self.device
        )

        self.init_block_table_layout_tensors()

    def _make_ptr_tensor(self, x: Iterable[torch.Tensor]) -> torch.Tensor:
        # NOTE(woosuk): Use uint64 instead of int64 to cover all possible addresses.
        return torch.tensor(
            [t.data_ptr() for t in x], dtype=torch.uint64, device=self.device
        )

    def init_block_table_layout_tensors(self) -> None:
        self.block_table_ptrs = self._make_ptr_tensor(
            [b.gpu for b in self.block_tables]
        )
        self.block_table_strides = torch.tensor(
            [b.gpu.stride(0) for b in self.block_tables],
            dtype=torch.int64,
            device=self.device,
        )
        self.block_sizes_tensor = torch.tensor(
            self.block_sizes, dtype=torch.int32, device=self.device
        )
        self.slot_mapping_enabled = torch.tensor(
            self._slot_mapping_enabled, dtype=torch.bool, device=self.device
        )
        self.sliding_window_reach = torch.tensor(
            self._sliding_window_reach, dtype=torch.int32, device=self.device
        )
        self.input_block_table_ptrs = self._make_ptr_tensor(self.input_block_tables)

    def _get_group_ids_tensor(
        self,
        target_groups: tuple[int, ...],
        persistent_groups: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        """Return a cached int32 device tensor for ``target_groups`` so steady-
        state sparse batches never trigger per-step host-to-device transfers."""
        persistent_tensor = getattr(self, "_persistent_group_ids_tensor", None)
        if (
            target_groups == persistent_groups
            and persistent_tensor is not None
            and persistent_tensor.device == device
        ):
            return persistent_tensor
        cached_dev = getattr(self, "_cached_group_ids_dev", None)
        if (
            getattr(self, "_cached_group_ids_key", None) == target_groups
            and cached_dev is not None
            and cached_dev.device == device
        ):
            return cached_dev
        group_ids_dev = torch.tensor(target_groups, dtype=torch.int32, device=device)
        self._cached_group_ids_key = target_groups
        self._cached_group_ids_dev = group_ids_dev
        return group_ids_dev

    @property
    def has_persistent_group_seq_lens(self) -> bool:
        return bool(getattr(self, "_persistent_group_seq_lens_groups", ()))

    @property
    def persistent_group_seq_lens_groups(self) -> tuple[int, ...]:
        return getattr(self, "_persistent_group_seq_lens_groups", ())

    def has_uncaptured_sparse_kv_skips(self) -> bool:
        """True iff any active sparse KV skip targets a group without a
        captured persistent ``_group_seq_lens_buf``."""
        if not self.has_sparse_kv_skips:
            return False
        persistent_set = getattr(self, "_persistent_group_seq_lens_set", frozenset())
        active_groups = getattr(self, "_active_skip_groups", None)
        if active_groups is None:
            group_any = self.kv_pos_skip.np.any(axis=1)
            active_groups = frozenset(
                int(g) for g, active in enumerate(group_any) if active
            )
        return bool(active_groups - persistent_set)

    def set_kv_pos_skip(
        self,
        req_index: int,
        group_skips: Mapping[int, int] | None,
    ) -> None:
        if not group_skips and not self.has_sparse_kv_skips:
            return
        self.kv_pos_skip.np[:, req_index] = 0
        if group_skips:
            for group_id, skip in group_skips.items():
                if 0 <= group_id < self.num_kv_cache_groups and skip > 0:
                    self.kv_pos_skip.np[group_id, req_index] = skip
        group_any = self.kv_pos_skip.np.any(axis=1)
        self.has_sparse_kv_skips = bool(group_any.any())
        self._active_skip_groups = frozenset(
            int(g) for g, active in enumerate(group_any) if active
        )
        self._kv_pos_skip_dirty = True

    def get_capture_group_seq_lens(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu_upper_bound: torch.Tensor | None,
        num_reqs_padded: int,
        max_seq_len: int,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor | None, int]] | None:
        """Bind persistent per-group seq_lens views for CUDA/HIP graph capture
        and dummy runs.

        Copies dummy ``seq_lens`` into ``_group_seq_lens_buf`` without
        reallocating so FULL graph capture (including ``seq_lens.fill_(1)``)
        and PIECEWISE capture record stable persistent buffer addresses.
        """
        persistent_groups = getattr(self, "_persistent_group_seq_lens_groups", ())
        if not persistent_groups or num_reqs_padded <= 0:
            return None
        buf = self._group_seq_lens_buf
        assert buf is not None
        assert num_reqs_padded <= buf.shape[1], (
            f"num_reqs_padded ({num_reqs_padded}) exceeds persistent "
            f"_group_seq_lens_buf width ({buf.shape[1]})"
        )
        src = seq_lens[:num_reqs_padded]
        cpu_ub = (
            seq_lens_cpu_upper_bound[:num_reqs_padded]
            if seq_lens_cpu_upper_bound is not None
            else None
        )
        result: dict[int, tuple[torch.Tensor, torch.Tensor | None, int]] = {}
        for g in persistent_groups:
            row = buf[g, :num_reqs_padded]
            row.copy_(src)
            if num_reqs_padded < buf.shape[1]:
                buf[g, num_reqs_padded:].zero_()
            result[g] = (row, cpu_ub, max_seq_len)
        return result

    def prepare_group_seq_lens(
        self,
        idx_mapping: torch.Tensor | None,
        idx_mapping_np: np.ndarray,
        seq_lens: torch.Tensor,
        seq_lens_cpu_upper_bound: torch.Tensor | None,
        num_reqs: int,
        num_reqs_padded: int | None = None,
        *,
        max_seq_len_upper_bound: int = 0,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor | None, int]] | None:
        """Refresh per-group adjusted ``seq_lens`` in ``_group_seq_lens_buf``.

        On CUDA/ROCm, launches a single Triton kernel
        ``_prepare_group_seq_lens_kernel`` across all target groups (zeroing
        padding rows and avoiding CPU->GPU copies or ``.max().item()`` GPU
        syncs). Refreshes EVERY step when persistent groups exist — including
        ordinary-only batches after sparse requests finish — so FULL CUDA/HIP
        graphs never read stale previous-step lengths.
        """
        num_rows = num_reqs if num_reqs_padded is None else num_reqs_padded
        persistent_groups = getattr(self, "_persistent_group_seq_lens_groups", ())
        active_groups = getattr(self, "_active_skip_groups", None)
        if active_groups is None:
            if self.has_sparse_kv_skips:
                group_any = self.kv_pos_skip.np.any(axis=1)
                active_groups = frozenset(
                    int(g) for g, active in enumerate(group_any) if active
                )
            else:
                active_groups = frozenset()
        if not persistent_groups and not self.has_sparse_kv_skips:
            return None
        if num_rows <= 0:
            return None

        target_groups = tuple(sorted(set(persistent_groups) | set(active_groups)))
        if not target_groups:
            return None

        if persistent_groups:
            buf = self._group_seq_lens_buf
            assert buf is not None
            assert (
                buf.device == seq_lens.device
                and buf.dtype == seq_lens.dtype
                and num_rows <= buf.shape[1]
            ), (
                f"Persistent _group_seq_lens_buf mismatch: buf=({buf.shape}, "
                f"{buf.dtype}, {buf.device}) vs req=({num_rows}, "
                f"{seq_lens.dtype}, {seq_lens.device})"
            )
        else:
            buf_cols = max(self.max_num_reqs, num_rows)
            if (
                self._group_seq_lens_buf is None
                or self._group_seq_lens_buf.device != seq_lens.device
                or self._group_seq_lens_buf.dtype != seq_lens.dtype
                or self._group_seq_lens_buf.shape[1] < buf_cols
            ):
                self._group_seq_lens_buf = torch.zeros(
                    (self.num_kv_cache_groups, buf_cols),
                    dtype=seq_lens.dtype,
                    device=seq_lens.device,
                )
            buf = self._group_seq_lens_buf

        if seq_lens.is_cuda:
            assert idx_mapping is not None, (
                "GPU prepare_group_seq_lens requires device idx_mapping tensor"
            )
            group_ids_dev = self._get_group_ids_tensor(
                target_groups, persistent_groups, seq_lens.device
            )
            _prepare_group_seq_lens_kernel[(len(target_groups),)](
                group_ids_dev,
                idx_mapping,
                seq_lens,
                self.kv_pos_skip.gpu,
                self.kv_pos_skip.gpu.stride(0),
                buf,
                buf.stride(0),
                num_reqs,
                num_rows,
                HAS_KV_POS_SKIP=self.has_sparse_kv_skips,
                BLOCK_SIZE=1024,
            )
        else:
            idx_batch = idx_mapping_np[:num_reqs]
            valid = idx_batch >= 0
            safe_idx = np.where(valid, idx_batch, 0)
            valid_t = torch.from_numpy(valid)
            for g in target_groups:
                row = buf[g, :num_rows]
                if num_reqs > 0:
                    if self.has_sparse_kv_skips:
                        skips_np = np.where(valid, self.kv_pos_skip.np[g, safe_idx], 0)
                        skips_t = torch.from_numpy(skips_np).to(dtype=seq_lens.dtype)
                        adj = torch.clamp(seq_lens[:num_reqs] - skips_t, min=0)
                    else:
                        adj = seq_lens[:num_reqs]
                    row[:num_reqs].copy_(torch.where(valid_t, adj, 0))
                if num_rows > num_reqs:
                    row[num_reqs:].zero_()

        # Build CPU upper bounds without any GPU->CPU synchronization.
        idx_batch = idx_mapping_np[:num_reqs]
        valid = idx_batch >= 0
        safe_idx = np.where(valid, idx_batch, 0)
        result: dict[int, tuple[torch.Tensor, torch.Tensor | None, int]] = {}
        for g in target_groups:
            g_seq_lens = buf[g, :num_rows]
            g_cpu_ub: torch.Tensor | None = None
            if seq_lens_cpu_upper_bound is not None:
                if self.has_sparse_kv_skips and num_reqs > 0:
                    skips_np = np.where(valid, self.kv_pos_skip.np[g, safe_idx], 0)
                    g_cpu_ub = torch.zeros(
                        num_rows, dtype=seq_lens_cpu_upper_bound.dtype
                    )
                    g_cpu_ub[:num_reqs] = torch.clamp(
                        seq_lens_cpu_upper_bound[:num_reqs]
                        - torch.from_numpy(skips_np).to(
                            dtype=seq_lens_cpu_upper_bound.dtype
                        ),
                        min=0,
                    )
                else:
                    g_cpu_ub = seq_lens_cpu_upper_bound[:num_rows]
                g_max = int(g_cpu_ub[:num_reqs].max().item()) if num_reqs > 0 else 0
            elif not seq_lens.is_cuda:
                g_max = int(g_seq_lens[:num_reqs].max().item()) if num_reqs > 0 else 0
            else:
                g_max = max_seq_len_upper_bound
            result[g] = (g_seq_lens, g_cpu_ub, g_max)
        return result or None

    def compute_group_seq_lens(
        self,
        idx_mapping_np: np.ndarray,
        seq_lens: torch.Tensor,
        seq_lens_cpu_upper_bound: torch.Tensor | None,
        num_reqs: int,
        for_capture: bool = False,
        idx_mapping: torch.Tensor | None = None,
        num_reqs_padded: int | None = None,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor | None, int]] | None:
        """Compute per-group adjusted seq_lens for groups with non-zero sparse
        KV prefix skips. Returns None (zero overhead) when no skips are active."""
        if not self.has_sparse_kv_skips or for_capture or num_reqs <= 0:
            return None
        return self.prepare_group_seq_lens(
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            num_reqs=num_reqs,
            num_reqs_padded=num_reqs_padded,
        )

    def append_block_ids(
        self,
        req_index: int,
        new_block_ids: tuple[Sequence[int], ...],
        overwrite: bool,
    ) -> None:
        for i in range(self.num_kv_cache_groups):
            start = self.num_blocks.np[i, req_index] if not overwrite else 0
            block_ids = new_block_ids[i]
            if self.redirect_writes_to_null_block:
                block_ids = [0] * len(block_ids)
            end = start + len(block_ids)
            row_capacity = self.block_tables[i].gpu.shape[1]
            if end > row_capacity:
                raise RuntimeError(
                    f"Block table write for request {req_index}, group {i} exceeds "
                    f"row capacity ({end} > {row_capacity})"
                )
            self.block_tables[i].stage_write(req_index, start, block_ids)
            self.num_blocks.np[i, req_index] = end
            self._num_blocks_dirty = True

    def apply_staged_writes(self) -> None:
        if self.num_kv_cache_groups == 0:
            return
        if self.num_kv_cache_groups == 1:
            # Single group: write directly, skipping the per-write group lookup.
            self.block_tables[0].apply_write()
        elif self.num_kv_cache_groups > 1:
            # Multiple groups: apply all block tables with one fused kernel.
            assert self.fused_writer is not None
            self.fused_writer.apply(
                self.block_tables, self.block_table_ptrs, self.block_table_strides
            )
        if self._num_blocks_dirty:
            self.num_blocks.copy_to_uva()
            self._num_blocks_dirty = False
        if self._kv_pos_skip_dirty:
            self.kv_pos_skip.copy_to_uva()
            self._kv_pos_skip_dirty = False

    def gather_block_tables(
        self,
        idx_mapping: torch.Tensor,
        num_reqs_padded: int,
        out: tuple[torch.Tensor, ...] | None = None,
        out_ptrs: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Gather the batch's block-table rows into the forward-pass tables.

        When num_computed_tokens ([max_num_reqs], indexed like the block tables)
        is given, sliding-window groups get every entry wholly below the window
        of the request's first scheduled token replaced by the null block. Those
        blocks may already have been freed by the sliding-window manager and
        reused, while attention kernels can still load them as part of a KV
        tile that straddles the window start: masked-out NaN in such a tile
        propagates into the output.
        """
        if self.num_kv_cache_groups == 0:
            return ()
        mask_sliding_window = (
            self.has_sliding_window_groups and num_computed_tokens is not None
        )
        if not mask_sliding_window:
            # Unused by the kernel; any int32 tensor satisfies the signature.
            num_computed_tokens = self.sliding_window_reach
        num_reqs = idx_mapping.shape[0]
        num_rows = num_reqs_padded
        if out is None:
            out = tuple(self.input_block_tables)
            out_ptrs = self.input_block_table_ptrs
            num_rows = max(num_rows, self._num_dirty_rows)
            self._num_dirty_rows = num_reqs
        else:
            assert out_ptrs is not None
            assert len(out) == self.num_kv_cache_groups
        # Also clear rows left by a larger batch in the shared buffer.
        _gather_block_tables_kernel[(self.num_kv_cache_groups, num_rows)](
            idx_mapping,
            self.block_table_ptrs,
            out_ptrs,
            self.block_table_strides,
            self.num_blocks.gpu,
            self.num_blocks.gpu.stride(0),
            num_reqs,
            num_computed_tokens,
            self.sliding_window_reach,
            self.block_sizes_tensor,
            self.kv_pos_skip.gpu,
            self.kv_pos_skip.gpu.stride(0),
            MASK_SLIDING_WINDOW=mask_sliding_window,
            HAS_KV_POS_SKIP=self.has_sparse_kv_skips,
            BLOCK_SIZE=1024,
        )
        return tuple(bt[:num_reqs_padded] for bt in out)

    def get_dummy_block_tables(self, num_reqs: int) -> tuple[torch.Tensor, ...]:
        # NOTE(woosuk): The output may be used for CUDA graph capture.
        # Therefore, this method must return the persistent tensor
        # with the same memory address as that used during the model's forward pass,
        # rather than allocating a new tensor.
        #
        # Zero the rows so dummy runs write mamba state to the reserved null
        # block rather than through the previous real step's (stale) block
        # ids, which may point at blocks since freed and reallocated.
        num_rows = max(num_reqs, self._num_dirty_rows)
        for block_table in self.input_block_tables:
            block_table[:num_rows].zero_()
        # Profiling may populate the returned rows with valid block IDs.
        self._num_dirty_rows = num_reqs
        return tuple(block_table[:num_reqs] for block_table in self.input_block_tables)

    def compute_slot_mappings(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        num_tokens_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.num_kv_cache_groups == 0:
            return (self.slot_mappings if out is None else out)[:, :num_tokens_padded]
        num_reqs = idx_mapping.shape[0]
        num_groups = self.num_kv_cache_groups
        slot_mappings = self.slot_mappings if out is None else out
        _compute_slot_mappings_kernel[(num_groups, num_reqs + 1)](
            slot_mappings.shape[1],
            idx_mapping,
            query_start_loc,
            positions,
            self.block_table_ptrs,
            self.block_table_strides,
            self.block_sizes_tensor,
            self.slot_mapping_enabled,
            self.dcp_sharded,
            slot_mappings,
            slot_mappings.stride(0),
            self.kv_pos_skip.gpu,
            self.kv_pos_skip.gpu.stride(0),
            self.cp_rank,
            CP_SIZE=self.cp_size,
            CP_INTERLEAVE=self.cp_interleave,
            PAD_ID=PAD_SLOT_ID,
            HAS_KV_POS_SKIP=self.has_sparse_kv_skips,
            TRITON_BLOCK_SIZE=1024,
        )
        return slot_mappings[:, :num_tokens_padded]

    def get_dummy_slot_mappings(self, num_tokens: int) -> torch.Tensor:
        # Fill the entire slot_mappings tensor, not just the first `num_tokens` entries.
        # This is because the padding logic is complex and kernels may access beyond
        # the requested range.
        self.slot_mappings.fill_(PAD_SLOT_ID)
        # NOTE(woosuk): The output may be used for CUDA graph capture.
        # Therefore, this method must return the persistent tensor
        # with the same memory address as that used during the model's forward pass,
        # rather than allocating a new tensor.
        return self.slot_mappings[:, :num_tokens]

    def warmup_sparse_kv_kernels(self) -> int:
        """Pre-compile sparse-KV Triton block-table, slot-mapping, and
        group-seq-lens kernels (including ``HAS_KV_POS_SKIP=True``) on tiny
        throwaway GPU buffers so the first sparse KV connector request incurs
        zero cold-start JIT compilation stall.

        Returns the number of Triton kernel launches issued (0 on CPU / empty /
        non-Triton environments).
        """
        if (
            not HAS_TRITON
            or not torch.cuda.is_available()
            or self.device.type != "cuda"
            or self.num_kv_cache_groups == 0
        ):
            return 0

        launched = 0
        dummy_idx = torch.tensor([-1], dtype=torch.int64, device=self.device)
        dummy_gids = torch.zeros((1,), dtype=torch.int32, device=self.device)
        dummy_seq = torch.ones((1,), dtype=torch.int32, device=self.device)
        dummy_gseq_out = torch.zeros(
            (self.num_kv_cache_groups, self.max_num_reqs),
            dtype=torch.int32,
            device=self.device,
        )
        for has_skip in (False, True):
            _prepare_group_seq_lens_kernel[(1,)](
                dummy_gids,
                dummy_idx,
                dummy_seq,
                self.kv_pos_skip.gpu,
                self.kv_pos_skip.gpu.stride(0),
                dummy_gseq_out,
                dummy_gseq_out.stride(0),
                1,
                1,
                HAS_KV_POS_SKIP=has_skip,
                BLOCK_SIZE=1024,
            )
            launched += 1

        dummy_bt_dst = [
            torch.zeros((1, b.gpu.shape[1]), dtype=torch.int32, device=self.device)
            for b in self.block_tables
        ]
        dummy_bt_ptrs = self._make_ptr_tensor(dummy_bt_dst)
        dummy_computed = torch.zeros(
            (self.max_num_reqs,), dtype=torch.int32, device=self.device
        )
        mask_modes = (False, True) if self.has_sliding_window_groups else (False,)
        for mask_sw in mask_modes:
            for has_skip in (False, True):
                _gather_block_tables_kernel[(self.num_kv_cache_groups, 1)](
                    dummy_idx,
                    self.block_table_ptrs,
                    dummy_bt_ptrs,
                    self.block_table_strides,
                    self.num_blocks.gpu,
                    self.num_blocks.gpu.stride(0),
                    0,
                    dummy_computed if mask_sw else self.sliding_window_reach,
                    self.sliding_window_reach,
                    self.block_sizes_tensor,
                    self.kv_pos_skip.gpu,
                    self.kv_pos_skip.gpu.stride(0),
                    MASK_SLIDING_WINDOW=mask_sw,
                    HAS_KV_POS_SKIP=has_skip,
                    BLOCK_SIZE=1024,
                )
                launched += 1

        dummy_slots = make_slot_mappings(
            self.num_kv_cache_groups, self.slot_mappings.shape[1], self.device
        )
        dummy_qsl = torch.tensor([0, 0], dtype=torch.int32, device=self.device)
        dummy_pos = torch.zeros((1,), dtype=torch.int64, device=self.device)
        for has_skip in (False, True):
            _compute_slot_mappings_kernel[(self.num_kv_cache_groups, 2)](
                dummy_slots.shape[1],
                dummy_idx,
                dummy_qsl,
                dummy_pos,
                self.block_table_ptrs,
                self.block_table_strides,
                self.block_sizes_tensor,
                self.slot_mapping_enabled,
                self.dcp_sharded,
                dummy_slots,
                dummy_slots.stride(0),
                self.kv_pos_skip.gpu,
                self.kv_pos_skip.gpu.stride(0),
                self.cp_rank,
                CP_SIZE=self.cp_size,
                CP_INTERLEAVE=self.cp_interleave,
                PAD_ID=PAD_SLOT_ID,
                HAS_KV_POS_SKIP=has_skip,
                TRITON_BLOCK_SIZE=1024,
            )
            launched += 1

        return launched


@triton.jit(do_not_specialize=["num_reqs"])
def _gather_block_tables_kernel(
    batch_idx_to_req_idx,  # [batch_size]
    src_block_table_ptrs,  # [num_kv_cache_groups]
    dst_block_table_ptrs,  # [num_kv_cache_groups]
    block_table_strides,  # [num_kv_cache_groups]
    num_blocks_ptr,  # [num_kv_cache_groups, max_num_reqs]
    num_blocks_stride,
    num_reqs,  # actual number of requests (for padding)
    num_computed_tokens_ptr,  # [max_num_reqs]
    sliding_window_reach_ptr,  # [num_kv_cache_groups]
    block_sizes_ptr,  # [num_kv_cache_groups]
    kv_pos_skip_ptr,  # [num_kv_cache_groups, max_num_reqs]
    kv_pos_skip_stride,
    MASK_SLIDING_WINDOW: tl.constexpr,
    HAS_KV_POS_SKIP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # kv cache group id
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)

    stride = tl.load(block_table_strides + group_id)
    max_num_blocks = stride  # stride equals max_num_blocks for this group.
    dst_block_table_ptr = _load_ptr(dst_block_table_ptrs + group_id, tl.int32)
    dst_row_ptr = dst_block_table_ptr + batch_idx * stride

    if batch_idx >= num_reqs:
        # Zero out padded rows.
        for i in tl.range(0, max_num_blocks, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < max_num_blocks)
        return

    req_idx = tl.load(batch_idx_to_req_idx + batch_idx)
    group_num_blocks_ptr = num_blocks_ptr + group_id * num_blocks_stride
    num_blocks = tl.load(group_num_blocks_ptr + req_idx)

    src_block_table_ptr = _load_ptr(src_block_table_ptrs + group_id, tl.int32)
    src_row_ptr = src_block_table_ptr + req_idx * stride

    # Leading entries no query of this step can attend: null them (see
    # BlockTables.gather_block_tables).
    num_null = 0
    if MASK_SLIDING_WINDOW:
        reach = tl.load(sliding_window_reach_ptr + group_id)
        first_pos = tl.load(num_computed_tokens_ptr + req_idx)
        if HAS_KV_POS_SKIP:
            skip = tl.load(kv_pos_skip_ptr + group_id * kv_pos_skip_stride + req_idx)
            first_pos = tl.maximum(first_pos - skip, 0)
        block_size = tl.load(block_sizes_ptr + group_id)
        num_null = tl.where(
            reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0
        )

    for i in tl.range(0, num_blocks, BLOCK_SIZE):
        offset = i + tl.arange(0, BLOCK_SIZE)
        block_ids = tl.load(
            src_row_ptr + offset,
            mask=(offset >= num_null) & (offset < num_blocks),
            other=0,
        )
        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)


@triton.jit
def _compute_slot_mappings_kernel(
    max_num_tokens,
    idx_mapping,  # [num_reqs]
    query_start_loc,  # [num_reqs + 1]
    pos,  # [num_tokens]
    block_table_ptrs,  # [num_kv_cache_groups]
    block_table_strides,  # [num_kv_cache_groups]
    block_sizes,  # [num_kv_cache_groups]
    slot_mapping_enabled,  # [num_kv_cache_groups]
    dcp_sharded,  # [num_kv_cache_groups]
    slot_mappings_ptr,  # [num_kv_cache_groups, max_num_tokens]
    slot_mappings_stride,
    kv_pos_skip_ptr,  # [num_kv_cache_groups, max_num_reqs]
    kv_pos_skip_stride,
    cp_rank,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    PAD_ID: tl.constexpr,
    HAS_KV_POS_SKIP: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    # kv cache group id
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)
    slot_mapping_ptr = slot_mappings_ptr + group_id * slot_mappings_stride

    if batch_idx == tl.num_programs(1) - 1:
        # Pad remaining slots to -1. This is needed for CUDA graphs.
        # Start from actual token count (not padded) to cover the gap
        # between actual tokens and padded tokens that can contain stale
        # valid slot IDs from previous chunks during chunked prefill.
        actual_num_tokens = tl.load(query_start_loc + batch_idx)
        for i in range(actual_num_tokens, max_num_tokens, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < max_num_tokens)
        return

    block_table_ptr = _load_ptr(block_table_ptrs + group_id, tl.int32)
    block_table_stride = tl.load(block_table_strides + group_id)
    kv_block_size = tl.load(block_sizes + group_id)
    mapping_enabled = tl.load(slot_mapping_enabled + group_id)
    if CP_SIZE != 1:
        sharded = tl.load(dcp_sharded + group_id)

    req_state_idx = tl.load(idx_mapping + batch_idx)
    # idx_mapping == -1 marks a dummy (or CUDA-graph padding) request that owns
    # no blocks: never read its block-table row and emit PAD for its tokens.
    is_real_req = req_state_idx >= 0
    start_idx = tl.load(query_start_loc + batch_idx)
    end_idx = tl.load(query_start_loc + batch_idx + 1)
    for i in range(start_idx, end_idx, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        positions = tl.load(pos + offset, mask=offset < end_idx, other=0)
        if HAS_KV_POS_SKIP:
            skip = tl.load(
                kv_pos_skip_ptr + group_id * kv_pos_skip_stride + req_state_idx,
                mask=is_real_req,
                other=0,
            )
            positions = tl.maximum(positions - skip, 0)

        if CP_SIZE == 1:
            # Common case: Context parallelism is not used.
            local_positions = positions
            is_local = True
        else:
            # Context parallelism is used.
            virtual_block_size = kv_block_size * CP_SIZE
            virtual_block_indices = positions // virtual_block_size
            virtual_block_offsets = positions % virtual_block_size
            is_local = virtual_block_offsets // CP_INTERLEAVE % CP_SIZE == cp_rank
            rounds = virtual_block_offsets // (CP_INTERLEAVE * CP_SIZE)
            remainder = virtual_block_offsets % CP_INTERLEAVE
            local_offsets = rounds * CP_INTERLEAVE + remainder
            local_positions = virtual_block_indices * kv_block_size + local_offsets
            local_positions = tl.where(sharded, local_positions, positions)
            is_local = ~sharded | is_local

        block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)
        block_offsets = local_positions % kv_block_size
        block_numbers = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + block_indices,
            mask=is_local & is_real_req,
            other=0,
        )
        slot_ids = block_numbers * kv_block_size + block_offsets
        if CP_SIZE != 1:
            slot_ids = tl.where(is_local, slot_ids, PAD_ID)

        slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offset, slot_ids, mask=offset < end_idx)


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_reqs_padded",
        "kv_pos_skip_stride",
        "out_stride",
    ]
)
def _prepare_group_seq_lens_kernel(
    group_ids_ptr,  # [num_active_groups]
    idx_mapping_ptr,  # [num_reqs]
    seq_lens_ptr,  # [num_reqs_padded]
    kv_pos_skip_ptr,  # [num_kv_cache_groups, max_num_reqs]
    kv_pos_skip_stride,
    out_ptr,  # [num_kv_cache_groups, max_num_reqs]
    out_stride,
    num_reqs,
    num_reqs_padded,
    HAS_KV_POS_SKIP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    active_idx = tl.program_id(0)
    group_id = tl.load(group_ids_ptr + active_idx)
    out_row_ptr = out_ptr + group_id * out_stride
    skip_row_ptr = kv_pos_skip_ptr + group_id * kv_pos_skip_stride

    for i in tl.range(0, num_reqs_padded, BLOCK_SIZE):
        row = i + tl.arange(0, BLOCK_SIZE)
        in_padded = row < num_reqs_padded
        in_real = row < num_reqs
        req_idx = tl.load(idx_mapping_ptr + row, mask=in_real, other=-1)
        is_valid = in_real & (req_idx >= 0)
        seq_len = tl.load(seq_lens_ptr + row, mask=is_valid, other=0)
        if HAS_KV_POS_SKIP:
            skip = tl.load(skip_row_ptr + req_idx, mask=is_valid, other=0)
            adj = tl.maximum(seq_len - skip, 0)
        else:
            adj = seq_len
        val = tl.where(is_valid, adj, 0)
        tl.store(out_row_ptr + row, val, mask=in_padded)
