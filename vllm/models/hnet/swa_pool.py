# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Demand-paged circular block pool for H-Net Stage-1 local SWA KV caches."""

from collections import deque
from collections.abc import Sequence

import torch

from vllm.utils.math_utils import cdiv


class PagedSWACachePool:
    """Shared demand-paged circular block pool for Stage-1 local SWA KV."""

    def __init__(
        self,
        max_slots: int,
        ring_cap: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        block_size: int = 16,
        max_model_len: int = 4096,
    ) -> None:
        self.max_slots = int(max_slots)
        self.block_size = int(block_size)
        self.ring_blocks = max(1, cdiv(int(ring_cap), self.block_size))
        self.ring_cap = self.ring_blocks * self.block_size
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.device = device
        self.dtype = dtype
        self._is_cuda = device.type == "cuda"

        # Size shared block pool dynamically to avoid full static HBM allocation.
        full_blocks = self.max_slots * self.ring_blocks
        est_per_req = min(
            self.ring_blocks, max(16, cdiv(int(max_model_len) // 2, self.block_size))
        )
        pool_blocks = min(full_blocks, max(4096, self.max_slots * est_per_req))
        self.num_blocks = int(pool_blocks) + 1  # block 0 is permanent null/sink block

        self.kv_blocks = torch.zeros(
            (self.num_blocks, self.block_size, 2, self.num_heads, self.head_dim),
            device=device,
            dtype=dtype,
        )
        self.block_table = torch.zeros(
            (self.max_slots, self.ring_blocks), device=device, dtype=torch.int32
        )
        self.seq_lens = torch.zeros((self.max_slots,), device=device, dtype=torch.int32)
        self.free_blocks: deque[int] = deque(range(1, self.num_blocks))
        self.slot_blocks: list[list[int]] = [[] for _ in range(self.max_slots)]
        self.slot_upper: list[int] = [0] * self.max_slots
        self._stage_cpu = torch.zeros(
            (self.max_slots, self.ring_blocks),
            dtype=torch.int32,
            device="cpu",
            pin_memory=self._is_cuda,
        )

    @property
    def used_blocks(self) -> int:
        return (self.num_blocks - 1) - len(self.free_blocks)

    def ensure_capacity(self, slot_id: int, required_entries: int) -> None:
        """Allocate circular blocks up to `min(ring_cap, required_entries)`."""
        capped = min(self.ring_cap, max(1, int(required_entries)))
        needed = min(self.ring_blocks, cdiv(capped, self.block_size))
        owned = self.slot_blocks[slot_id]
        if len(owned) >= needed:
            self.slot_upper[slot_id] = max(self.slot_upper[slot_id], capped)
            return
        start = len(owned)
        count = needed - start
        row_cpu = self._stage_cpu[slot_id, start:needed]
        arr = row_cpu.numpy()
        for i in range(count):
            if not self.free_blocks:
                raise MemoryError(
                    f"PagedSWACachePool exhausted ({self.num_blocks - 1} blocks "
                    f"across {self.max_slots} slots)."
                )
            blk_id = self.free_blocks.popleft()
            owned.append(blk_id)
            arr[i] = blk_id
        self.block_table[slot_id, start:needed].copy_(row_cpu, non_blocking=True)
        self.slot_upper[slot_id] = max(self.slot_upper[slot_id], capped)

    def ensure_capacity_batch(self, slot_ids: Sequence[int], extra_steps: int) -> None:
        """Ensure circular capacity across `slot_ids` with at most one H2D copy."""
        step_inc = max(1, int(extra_steps))
        dirty_lo = self.max_slots
        dirty_hi = -1
        ring_cap = self.ring_cap
        ring_blocks = self.ring_blocks
        bs = self.block_size
        # Allocate in 4-block (64-entry) strides during decode to amortize copies.
        stride_blks = min(4, ring_blocks)
        stage_np = self._stage_cpu.numpy()

        for sid in slot_ids:
            s = int(sid)
            if s < 0 or s >= self.max_slots:
                continue
            nxt = self.slot_upper[s] + step_inc
            if nxt > ring_cap:
                nxt = ring_cap
            self.slot_upper[s] = nxt
            owned = self.slot_blocks[s]
            n_owned = len(owned)
            if n_owned >= ring_blocks or n_owned * bs >= nxt:
                continue
            needed = min(ring_blocks, max(cdiv(nxt, bs), n_owned + stride_blks))
            for col in range(n_owned, needed):
                if not self.free_blocks:
                    raise MemoryError(
                        f"PagedSWACachePool exhausted ({self.num_blocks - 1} blocks "
                        f"across {self.max_slots} slots)."
                    )
                blk_id = self.free_blocks.popleft()
                owned.append(blk_id)
                stage_np[s, col] = blk_id
            if s < dirty_lo:
                dirty_lo = s
            if s > dirty_hi:
                dirty_hi = s

        if dirty_hi >= dirty_lo:
            self.block_table[dirty_lo : dirty_hi + 1].copy_(
                self._stage_cpu[dirty_lo : dirty_hi + 1], non_blocking=True
            )

    def trim_to(self, slot_id: int, exact_entries: int) -> None:
        """Free excess prefill blocks above `min(ring_cap, exact_entries)`."""
        capped = min(self.ring_cap, max(0, int(exact_entries)))
        self.slot_upper[slot_id] = capped
        keep = (
            min(self.ring_blocks, cdiv(max(1, capped), self.block_size))
            if capped > 0
            else 0
        )
        owned = self.slot_blocks[slot_id]
        if len(owned) <= keep:
            return
        excess = owned[keep:]
        del owned[keep:]
        self.free_blocks.extend(excess)
        self._stage_cpu[slot_id, keep : keep + len(excess)].zero_()
        self.block_table[slot_id, keep : keep + len(excess)].zero_()

    def free_slot(self, slot_id: int) -> None:
        """Release all blocks held by `slot_id` back to the shared free list."""
        owned = self.slot_blocks[slot_id]
        if owned:
            n_old = len(owned)
            self.free_blocks.extend(owned)
            owned.clear()
            self._stage_cpu[slot_id, :n_old].zero_()
            self.block_table[slot_id, :n_old].zero_()
        self.slot_upper[slot_id] = 0
        self.seq_lens[slot_id].zero_()
