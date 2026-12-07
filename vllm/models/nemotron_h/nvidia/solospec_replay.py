# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The committed SSM state of a SoloSpec draft pass when the target runs
FlashInfer ReplaySSM.

ReplaySSM keeps a request's committed SSM state as a checkpoint plus a ring of
the inputs accepted since. A draft pass must not change either, so before the
pass one FlashInfer launch writes the committed state of every Mamba2 layer
to the request's second state block (SoloSpec reserves one,
`replayssm_draft_state_blocks`), and the read-only pass reads that block. The
checkpoint, the ring and the ring trackers stay as they are; the next
verification continues from them.
"""

from typing import Any

import torch

from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.replayssm_utils import (
    _cuda_i64_ptrs,
    _cuda_i64_slot_strides,
    _load_replayssm_materialize,
)


class ReplayDraftState:
    """Fills the second state block of each request with its committed SSM
    state, in one launch for all layers. `groups` holds the Mamba2 mixers of
    each KV cache group; the layers of a group share state blocks. The launch
    takes its geometry from the first layer, so all layers must have one
    geometry (as the ReplaySSM trackers also require)."""

    def __init__(
        self, groups: list[list[MambaMixer2]], max_num_reqs: int, num_cols: int
    ) -> None:
        mixers = [mixer for group in groups for mixer in group]
        first = mixers[0]
        geometry = [(t.shape[1:], t.dtype) for t in first.kv_cache[1:]]
        if any(
            [(t.shape[1:], t.dtype) for t in mixer.kv_cache[1:]] != geometry
            or mixer.A.dtype != first.A.dtype
            or mixer.replayssm_buffer_len != first.replayssm_buffer_len
            for mixer in mixers
        ):
            raise ValueError(
                "SoloSpec with ReplaySSM needs one SSM cache geometry for all "
                "Mamba2 layers."
            )
        device = first.kv_cache[1].device
        self.groups = groups
        self.mixers = mixers
        self.first = first
        assert first.replayssm_buffer_len is not None
        self.max_window = first.replayssm_buffer_len
        self.num_cols = num_cols
        # The rows of each group in the tables below.
        self.rows: list[slice] = []
        start = 0
        for group in groups:
            self.rows.append(slice(start, start + len(group)))
            start += len(group)
        self.cache_ptrs: list[int] = []
        self.tables: tuple[torch.Tensor, ...] = ()
        self._bind()
        self.src_slots = torch.full(
            (len(mixers), max_num_reqs), NULL_BLOCK_ID, dtype=torch.int32, device=device
        )
        self.dst_slots = torch.full_like(self.src_slots, NULL_BLOCK_ID)
        self.ring_start = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.prefix_len = torch.zeros_like(self.ring_start)
        self.active = torch.full_like(self.ring_start, -1)
        self.arange = torch.arange(max_num_reqs, dtype=torch.int32, device=device)
        # The SSM source blocks of each group's read-only pass, persistent so
        # that a FULL CUDA graph keeps reading one address.
        self.read_slots = [
            torch.full(
                (max_num_reqs, num_cols),
                NULL_BLOCK_ID,
                dtype=torch.int32,
                device=device,
            )
            for _ in groups
        ]
        self._materialize = _load_replayssm_materialize()
        # Loads the kernel now, not while a CUDA graph is captured.
        self.materialize()

    def _bind(self) -> None:
        """Builds the tables of the layers' state and ring addresses in the
        KV cache that the layers have now."""
        mixers = self.mixers
        device = self.first.kv_cache[1].device
        # The page: conv, ssm, x ring, B ring, dt ring, trackers.
        pages = [[m.kv_cache[i] for m in mixers] for i in range(1, 5)]
        self.tables = (
            *[
                f(page)
                for page in pages
                for f in (_cuda_i64_ptrs, _cuda_i64_slot_strides)
            ],
            _cuda_i64_ptrs([m.A for m in mixers]),
            torch.zeros(len(mixers), dtype=torch.int64, device=device),
            torch.zeros(len(mixers), dtype=torch.int64, device=device),
        )
        self.cache_ptrs = [m.kv_cache[1].data_ptr() for m in mixers]

    def materialize(self) -> None:
        """One FlashInfer launch: replays the ring of each active request on
        its checkpoint and writes the result to its destination block."""
        mamba_config = self.first.mamba_config
        rand_seed = None
        philox_rounds = 0
        if mamba_config.enable_stochastic_rounding:
            rand_seed = torch.randint(
                0, 2**32, (1,), device=self.active.device, dtype=torch.int64
            )
            philox_rounds = mamba_config.stochastic_rounding_philox_rounds or 10
        state, x_cache, B_cache = self.first.kv_cache[1:4]
        self._materialize(
            *self.tables,
            self.src_slots,
            self.dst_slots,
            self.ring_start,
            self.prefix_len,
            self.active,
            state_dtype=state.dtype,
            input_dtype=x_cache.dtype,
            matrixA_dtype=self.first.A.dtype,
            dim=state.size(2),
            dstate=state.size(3),
            num_heads=state.size(1),
            heads_per_group=state.size(1) // B_cache.size(1),
            max_window=self.max_window,
            ring_buffer_len=x_cache.size(2),
            pad_slot_id=NULL_BLOCK_ID,
            rand_seed=rand_seed,
            philox_rounds=philox_rounds,
        )

    def prepare(self, attn_metadata: dict[str, Any]) -> dict[int, torch.Tensor]:
        """Writes the committed state to the second block of each request and
        returns the SSM source blocks of the read-only pass, by `id` of each
        group's metadata."""
        # A new KV cache (CUDA graph memory profiling frees the first one)
        # moves the pages; the tables follow before its graphs are captured.
        if [m.kv_cache[1].data_ptr() for m in self.mixers] != self.cache_ptrs:
            self._bind()
        read_slots = {}
        num_rows = 0
        for i, group in enumerate(self.groups):
            metadata = attn_metadata[group[0].prefix]
            assert isinstance(metadata, BaseMambaAttentionMetadata)
            indices = metadata.state_indices_tensor_d
            assert indices is not None and indices.shape[1] == 2
            num_rows = indices.shape[0]
            live, second = indices[:, 0], indices[:, 1]
            self.src_slots[self.rows[i], :num_rows] = live
            self.dst_slots[self.rows[i], :num_rows] = second
            if i == 0:
                # The trackers of a group are indexed by its own blocks; the
                # groups share the same transitions. Padded rows have the null
                # block and replay nothing.
                live_slots = live.long()
                valid = live != NULL_BLOCK_ID
                start = self.first._replayssm_ring_start[live_slots]
                committed = self.first._replayssm_prev_num_accepted[live_slots]
                self.ring_start[:num_rows] = torch.where(valid, start, 0)
                self.prefix_len[:num_rows] = torch.where(valid, committed, 0)
            slots = self.read_slots[i][:num_rows]
            slots.copy_(second[:, None].expand(-1, self.num_cols))
            read_slots[id(metadata)] = slots
        self.active[:num_rows] = self.arange[:num_rows]
        self.active[num_rows:] = -1
        self.materialize()
        return read_slots
