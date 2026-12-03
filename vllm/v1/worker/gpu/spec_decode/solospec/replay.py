# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The committed SSM state of a draft pass when the target runs FlashInfer
ReplaySSM.

ReplaySSM keeps a request's committed SSM state as a checkpoint plus a ring of
the inputs accepted since. A draft pass must not change either, so before the
pass one FlashInfer launch writes the committed state of every Mamba-2 layer
to the request's second state slot (`MambaSpec.num_speculative_blocks` is 1),
and the draft's SSM reads that slot. The checkpoint, the ring and the ring
trackers stay as they are; the next verification continues from them.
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
    """Fills the second state slot of each request with its committed SSM
    state, in one launch for all layers. `groups` holds the Mamba-2 mixers of
    each KV cache group, in group order; the layers of a group share slots.
    The launch takes its geometry from the first layer, so all layers must
    have one geometry (as the ReplaySSM trackers also require)."""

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
                "Mamba-2 layers."
            )
        state = first.kv_cache[1]
        device = state.device
        self.groups = groups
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
        self.tables = (
            _cuda_i64_ptrs([m.kv_cache[1] for m in mixers]),
            _cuda_i64_slot_strides([m.kv_cache[1] for m in mixers]),
            _cuda_i64_ptrs([m.kv_cache[2] for m in mixers]),
            _cuda_i64_slot_strides([m.kv_cache[2] for m in mixers]),
            _cuda_i64_ptrs([m.kv_cache[3] for m in mixers]),
            _cuda_i64_slot_strides([m.kv_cache[3] for m in mixers]),
            _cuda_i64_ptrs([m.kv_cache[4] for m in mixers]),
            _cuda_i64_slot_strides([m.kv_cache[4] for m in mixers]),
            _cuda_i64_ptrs([m.A for m in mixers]),
            torch.zeros(len(mixers), dtype=torch.int64, device=device),
            torch.zeros(len(mixers), dtype=torch.int64, device=device),
        )
        self.src_slots = torch.full(
            (len(mixers), max_num_reqs), NULL_BLOCK_ID, dtype=torch.int32, device=device
        )
        self.dst_slots = torch.full_like(self.src_slots, NULL_BLOCK_ID)
        self.ring_start = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.prefix_len = torch.zeros_like(self.ring_start)
        self.active = torch.full_like(self.ring_start, -1)
        self.arange = torch.arange(max_num_reqs, dtype=torch.int32, device=device)
        # The draft's SSM source slots of each group, persistent so that a
        # full CUDA graph keeps reading one address.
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

    def materialize(self) -> None:
        mamba_config = self.first.mamba_config
        rand_seed = None
        philox_rounds = 0
        if mamba_config.enable_stochastic_rounding:
            rand_seed = torch.randint(
                0, 2**32, (1,), device=self.active.device, dtype=torch.int64
            )
            philox_rounds = mamba_config.stochastic_rounding_philox_rounds or 10
        # The ReplaySSM page: conv, ssm, x ring, B ring, dt ring, trackers.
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
        """Writes the committed state to the second slot of each request and
        returns the draft's SSM source slots, by `id` of each group's
        metadata."""
        read_slots = {}
        num_rows = 0
        for i, group in enumerate(self.groups):
            metadata = attn_metadata[group[0].prefix]
            assert isinstance(metadata, BaseMambaAttentionMetadata)
            indices = metadata.state_indices_tensor_d
            assert indices is not None and indices.shape[1] == 2
            num_rows = indices.shape[0]
            live, scratch = indices[:, 0], indices[:, 1]
            self.src_slots[self.rows[i], :num_rows] = live
            self.dst_slots[self.rows[i], :num_rows] = scratch
            if i == 0:
                # The trackers of a group are indexed by its own slots; the
                # groups share the same transitions. Padded rows have the null
                # slot and replay nothing.
                live_slots = live.long()
                valid = live != NULL_BLOCK_ID
                start = self.first._replayssm_ring_start[live_slots]
                committed = self.first._replayssm_prev_num_accepted[live_slots]
                self.ring_start[:num_rows] = torch.where(valid, start, 0)
                self.prefix_len[:num_rows] = torch.where(valid, committed, 0)
            slots = self.read_slots[i][:num_rows]
            slots.copy_(scratch[:, None].expand(-1, self.num_cols))
            read_slots[id(metadata)] = slots
        self.active[:num_rows] = self.arange[:num_rows]
        self.active[num_rows:] = -1
        self.materialize()
        return read_slots
