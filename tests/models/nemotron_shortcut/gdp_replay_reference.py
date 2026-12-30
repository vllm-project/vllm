# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch references of GDP replay's bookkeeping kernels: the CPU tests run
the trackers on them, and the GPU tests check the kernels against them."""

from collections.abc import Sequence

import torch

from vllm.models.nemotron_shortcut.nvidia.gdp_replay import (
    FLUSH_MIN,
    GdpReplayTrackers,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.mamba_utils import PrefixCachePublish


def _block_at(table: torch.Tensor, row: int, column: int) -> int:
    """The block id at `column` of `row`; the null block for column -1."""
    return int(table[row, column]) if column >= 0 else NULL_BLOCK_ID


class ReferenceTrackers(GdpReplayTrackers):
    """`GdpReplayTrackers` with its plan, commit and migration kernels done
    in PyTorch; the publish is planned but not materialized."""

    def _launch_plan(
        self, slots, loc, out, row, dst, batch_rows, tokens, batch, padded
    ):
        valid = (loc[1:] - loc[:-1]).to(torch.int32)
        index = slots[0].long()
        committed = (self.base[index], self.hist_len[index], self.ring_bank[index])
        self.prev_query_len[index] = valid
        self.step_slots[:batch] = slots[0]
        rows = torch.arange(batch) if batch_rows is None else batch_rows
        self.step_rows[:batch] = rows.to(torch.int32)
        self.step_batch[0] = batch
        out.zero_()
        for tensor, live in zip(out[:4], (valid, *committed), strict=True):
            tensor[:batch] = live
        out[4:] = NULL_BLOCK_ID
        for group_slots, tensor in zip(slots, out[4:], strict=True):
            tensor[:batch] = group_slots
        self.seeds[:, 0] = torch.randint(0, 2**32, (self.seeds.size(0),))
        if dst is not None:
            num_rows = dst.numel()
            repeats = (loc[1:] - loc[:-1]).long()
            request = torch.repeat_interleave(
                torch.arange(batch), repeats, output_size=num_rows
            )
            start = torch.repeat_interleave(
                loc[:batch].long(), repeats, output_size=num_rows
            )
            dst.copy_(request * tokens + torch.arange(num_rows) - start)

    def commit_sampled(
        self,
        num_sampled: torch.Tensor,
        num_rows: int,
        publish: PrefixCachePublish | None = None,
    ) -> None:
        if self.base.numel() == 0 or num_rows == 0:
            return
        batch = min(num_rows, int(self.step_batch[0]))
        index = self.step_slots[:batch].long()
        batch_rows = self.step_rows[:batch].long()
        committed = (self.prev_query_len[index] > 0) & (batch_rows < num_rows)
        rows = torch.arange(batch)[committed]
        index, batch_rows = index[committed], batch_rows[committed]
        accepted = num_sampled[batch_rows].clamp_min(1).to(torch.int32)
        hist_len = self.hist_len[index]
        flush = hist_len >= FLUSH_MIN
        base = torch.where(
            flush, (self.base[index] + hist_len) % self.base_modulus, self.base[index]
        )
        ring_bank = self.ring_bank[index] ^ flush.to(torch.int32)
        hist_len = torch.where(flush, 0, hist_len) + accepted
        self.base[index] = base
        self.ring_bank[index] = ring_bank
        self.hist_len[index] = hist_len
        self.prev_query_len[index] = 0
        if publish is None:
            return
        request = publish.idx_mapping[batch_rows].long()
        computed = publish.num_computed_tokens[request].to(torch.int32)
        boundary = computed // publish.block_size * publish.block_size
        crossed = boundary > computed - accepted
        dst_col = (boundary // publish.block_size - 1).long()
        live_col = publish.live_cols[request].long()
        groups = self._group_tables(publish.block_tables)
        tables = [groups[group] for group in self.layer_groups]
        dst = torch.where(
            crossed, tables[0][batch_rows, dst_col.clamp_min(0)], NULL_BLOCK_ID
        ).to(torch.int32)
        prefix = hist_len - (computed - boundary)
        go = (
            crossed
            & (dst != NULL_BLOCK_ID)
            & ((live_col != dst_col) | (prefix == hist_len))
        )
        buffers = self._publish_metadata()
        published, published_rows = rows[go], batch_rows[go]
        buffers["active"][: published.numel()] = published.to(torch.int32)
        buffers["num_active"][0] = published.numel()
        buffers["ring_start"][published] = base[go]
        buffers["prefix"][published] = prefix[go]
        buffers["ring_bank"][published] = ring_bank[go]
        for layer, table in enumerate(tables):
            buffers["src"][layer, published] = table[published_rows, live_col[go]]
            buffers["dst"][layer, published] = table[published_rows, dst_col[go]]
        self.trackers[:, dst[go].long()] = 0

    def migrate(
        self,
        idx_mapping: torch.Tensor,
        src_cols: torch.Tensor,
        dst_cols: torch.Tensor,
        block_tables: Sequence[torch.Tensor],
        num_rows: int,
    ) -> None:
        if self.base.numel() == 0 or num_rows == 0:
            return
        tables = self._group_tables(block_tables)
        for row in range(num_rows):
            request = int(idx_mapping[row])
            if request < 0:
                continue
            columns = int(src_cols[request]), int(dst_cols[request])
            src, dst = (_block_at(tables[0], row, column) for column in columns)
            if dst == NULL_BLOCK_ID or src == dst:
                continue
            if src == NULL_BLOCK_ID:
                self.trackers[:, dst] = 0
                continue
            self.trackers[:, dst] = self.trackers[:, src]
            for layer, pool in self.pools.items():
                table = tables[self.layer_groups[layer]]
                src, dst = (_block_at(table, row, column) for column in columns)
                if NULL_BLOCK_ID not in (src, dst):
                    for state in (*pool.page, *pool.metadata):
                        state[dst] = state[src]
