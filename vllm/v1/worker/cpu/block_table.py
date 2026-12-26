# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

import torch

from vllm import _cpu_ops as ops
from vllm.v1.attention.backends.utils import PAD_SLOT_ID


_NYTRO_MASK_FN = None
_NYTRO_MASK_IS_DYN = False
_NYTRO_MASK_LOADED = False


def _load_nytro_mask():
    """Optionally load a SHA-256-verified Nytro C11 sliding-window mask kernel.

    Prefers the dynamic-shape ``mask_dyn`` kernel (handles any
    ``(num_reqs, num_blocks)`` shape) and falls back to the fixed ``128 x 256``
    ``mask`` kernel if only that manifest is present.
    """
    global _NYTRO_MASK_FN, _NYTRO_MASK_IS_DYN, _NYTRO_MASK_LOADED
    if _NYTRO_MASK_LOADED:
        return _NYTRO_MASK_FN
    _NYTRO_MASK_LOADED = True
    import ctypes
    import hashlib
    import json
    import os
    from pathlib import Path

    raw_dir = os.environ.get("VLLM_CPU_NYTRO_MASK_DIR", "").strip()
    if not raw_dir:
        return None
    d = Path(raw_dir)
    for stem, is_dyn in (("mask_dyn", True), ("mask", False)):
        manifest_path = d / f"{stem}.native-manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for field, filename in (
                ("pyvir", f"{stem}.pyvir"),
                ("pyrcert", f"{stem}.pyrcert"),
                ("shared_lib", manifest["shared_lib"]),
            ):
                if (
                    hashlib.sha256((d / filename).read_bytes()).hexdigest()
                    != manifest[f"{field}_sha256"]
                ):
                    raise ValueError(f"SHA-256 mismatch for {filename}")
            lib = ctypes.CDLL(str(d / manifest["shared_lib"]))
            fn = getattr(lib, f"{stem}_{stem}_rt")
            if is_dyn:
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int64,
                    ctypes.POINTER(ctypes.c_int64),
                ]
            else:
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_int64),
                ]
            fn.restype = ctypes.c_int
            _NYTRO_MASK_FN = fn
            _NYTRO_MASK_IS_DYN = is_dyn
            return _NYTRO_MASK_FN
        except Exception:
            continue
    return None


class CPUBlockTables:
    # Set by the elastic EP warmup so KV writes land in the null block.
    redirect_writes_to_null_block = False

    def __init__(
        self,
        block_sizes: list[int],
        max_num_reqs: int,
        max_num_batched_tokens: int,
        max_num_blocks_per_group: list[int],
        device: torch.device,
        slot_mapping_enabled: list[bool] | None = None,
        sliding_window_reach: list[int] | None = None,
    ):
        self.block_sizes = block_sizes
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device
        self.num_kv_cache_groups = len(self.block_sizes)
        assert len(max_num_blocks_per_group) == self.num_kv_cache_groups
        if slot_mapping_enabled is None:
            slot_mapping_enabled = [True] * self.num_kv_cache_groups
        assert len(slot_mapping_enabled) == self.num_kv_cache_groups
        self._slot_mapping_enabled = slot_mapping_enabled
        if sliding_window_reach is None:
            sliding_window_reach = [0] * self.num_kv_cache_groups
        assert len(sliding_window_reach) == self.num_kv_cache_groups
        self._sliding_window_reach = sliding_window_reach
        self.has_sliding_window_groups = any(r > 0 for r in sliding_window_reach)

        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.block_tables: list[torch.Tensor] = []
        for max_num_blocks in max_num_blocks_per_group:
            block_table = torch.zeros(
                (self.max_num_reqs, max_num_blocks),
                dtype=torch.int32,
                device=device,
            )
            self.block_tables.append(block_table)
        self.block_tables_np = [table.numpy() for table in self.block_tables]
        self.num_blocks = torch.zeros(
            (self.num_kv_cache_groups, self.max_num_reqs),
            dtype=torch.int32,
            device=device,
        )
        self.num_blocks_np = self.num_blocks.numpy()

        # Block tables used for model's forward pass.
        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.input_block_tables: list[torch.Tensor] = [
            torch.zeros_like(block_table) for block_table in self.block_tables
        ]
        self._num_dirty_rows = 0
        self.slot_mappings = torch.zeros(
            self.num_kv_cache_groups,
            self.max_num_batched_tokens,
            dtype=torch.int64,
            device=self.device,
        )

    def append_block_ids(
        self,
        req_index: int,
        new_block_ids: tuple[Sequence[int], ...],
        overwrite: bool,
    ) -> None:
        for i in range(self.num_kv_cache_groups):
            start = self.num_blocks_np[i, req_index] if not overwrite else 0
            block_ids = new_block_ids[i]
            if self.redirect_writes_to_null_block:
                block_ids = [0] * len(block_ids)
            end = start + len(block_ids)
            row_capacity = self.block_tables[i].shape[1]
            if end > row_capacity:
                raise RuntimeError(
                    f"Block table write for request {req_index}, group {i} exceeds "
                    f"row capacity ({end} > {row_capacity})"
                )
            self.block_tables_np[i][req_index, start:end] = block_ids
            self.num_blocks_np[i, req_index] = end

    def gather_block_tables(
        self,
        idx_mapping: torch.Tensor,
        num_reqs_padded: int,
        out: tuple[torch.Tensor, ...] | None = None,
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
        num_reqs = idx_mapping.shape[0]
        num_rows = num_reqs_padded
        if out is None:
            out = tuple(self.input_block_tables)
            num_rows = max(num_rows, self._num_dirty_rows)
            self._num_dirty_rows = num_reqs
        else:
            assert len(out) == self.num_kv_cache_groups

        for group_id, output in enumerate(out):
            output[:num_rows].zero_()
            ops.gather_block_table_cpu(
                self.block_tables[group_id],
                output,
                idx_mapping,
                self.num_blocks[group_id],
                num_rows,
            )
            reach = self._sliding_window_reach[group_id]
            if mask_sliding_window and reach > 0 and num_reqs > 0:
                assert num_computed_tokens is not None
                first_positions = num_computed_tokens[idx_mapping].sub(reach)
                num_masked_blocks = first_positions.clamp_min_(0).div(
                    self.block_sizes[group_id], rounding_mode="floor"
                )
                nytro_fn = _load_nytro_mask()
                num_blocks = output.shape[1]
                if (
                    nytro_fn is not None
                    and output.dtype == torch.int32
                    and output.device.type == "cpu"
                    and output[:num_reqs].is_contiguous()
                    and num_masked_blocks.dtype == torch.int32
                    and num_masked_blocks.device.type == "cpu"
                    and num_masked_blocks.is_contiguous()
                    and num_masked_blocks.numel() == num_reqs
                ):
                    import ctypes

                    expected = num_reqs * num_blocks
                    if (
                        _NYTRO_MASK_IS_DYN
                        and 1 <= num_reqs <= 1_000_000
                        and 1 <= num_blocks <= 1_000_000
                    ):
                        ret = ctypes.c_int64()
                        rc = nytro_fn(
                            num_masked_blocks.data_ptr(),
                            num_reqs,
                            output.data_ptr(),
                            expected,
                            num_blocks,
                            ctypes.byref(ret),
                        )
                        if rc == 0 and ret.value == expected:
                            continue
                    elif not _NYTRO_MASK_IS_DYN and num_reqs == 128 and num_blocks == 256:
                        ret = ctypes.c_int64()
                        rc = nytro_fn(
                            num_masked_blocks.data_ptr(),
                            num_reqs,
                            output.data_ptr(),
                            expected,
                            ctypes.byref(ret),
                        )
                        if rc == 0 and ret.value == expected:
                            continue
                block_indices = torch.arange(
                    output.shape[1], dtype=torch.int32, device=output.device
                )
                output[:num_reqs].masked_fill_(
                    block_indices.unsqueeze(0) < num_masked_blocks.unsqueeze(1), 0
                )
        return tuple(block_table[:num_reqs_padded] for block_table in out)

    def get_dummy_block_tables(self, num_reqs: int) -> tuple[torch.Tensor, ...]:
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
        slot_mappings = self.slot_mappings if out is None else out
        for group_id in range(self.num_kv_cache_groups):
            ops.compute_slot_mapping_cpu(
                self.block_tables[group_id],
                slot_mappings[group_id],
                idx_mapping,
                query_start_loc,
                positions,
                self.block_sizes[group_id],
                self._slot_mapping_enabled[group_id],
                PAD_SLOT_ID,
            )
        return slot_mappings[:, :num_tokens_padded]

    def get_dummy_slot_mappings(self, num_tokens: int) -> torch.Tensor:
        # Fill the entire slot_mappings tensor, not just the first `num_tokens` entries.
        # This is because the padding logic is complex and kernels may access beyond
        # the requested range.
        self.slot_mappings.fill_(PAD_SLOT_ID)
        return self.slot_mappings[:, :num_tokens]
