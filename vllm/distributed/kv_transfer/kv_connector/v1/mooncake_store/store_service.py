# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
from bisect import bisect_right
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.logger import init_logger

logger = init_logger(__name__)

MOONCAKE_OBJECT_ALREADY_EXISTS = -705


class Piece(NamedTuple):
    piece_index: int
    num_pieces: int


class _RangeBatch:
    """Range-read inputs grouped by registered base buffer."""

    __slots__ = (
        "buffers",
        "buffer_slots",
        "range_keys",
        "dst_offsets",
        "src_offsets",
        "lengths",
        "entry_pieces",
        "block_totals",
    )

    def __init__(self) -> None:
        self.buffers: list[int] = []
        self.buffer_slots: dict[int, int] = {}
        self.range_keys: list[list[str]] = []
        self.dst_offsets: list[list[list[int]]] = []
        self.src_offsets: list[list[list[int]]] = []
        self.lengths: list[list[list[int]]] = []
        self.entry_pieces: list[list[int]] = []
        self.block_totals: dict[int, int] = {}

    def new_slot(self, base: int) -> int:
        slot = len(self.buffers)
        self.buffers.append(base)
        self.range_keys.append([])
        self.dst_offsets.append([])
        self.src_offsets.append([])
        self.lengths.append([])
        self.entry_pieces.append([])
        return slot

    def extend_region(
        self,
        base: int,
        keys: list[str],
        dst: list[list[int]],
        src_row: list[int],
        len_row: list[int],
        pieces: list[int],
    ) -> None:
        n = len(pieces)
        slot = self.buffer_slots.get(base, -1)
        if slot < 0:
            self.buffer_slots[base] = len(self.buffers)
            self.buffers.append(base)
            self.range_keys.append(list(keys))
            self.dst_offsets.append(dst)
            self.src_offsets.append([src_row] * n)
            self.lengths.append([len_row] * n)
            self.entry_pieces.append(list(pieces))
        else:
            self.range_keys[slot].extend(keys)
            self.dst_offsets[slot].extend(dst)
            self.src_offsets[slot].extend([src_row] * n)
            self.lengths[slot].extend([len_row] * n)
            self.entry_pieces[slot].extend(pieces)


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain CUDA buffer ownership."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.save_queue: queue.Queue[ReqMeta | None] = queue.Queue()
        self.load_queue: queue.Queue[ReqMeta] = queue.Queue()
        self.pieces: dict[int, Piece] = {}
        self.write_id_prefix = ""
        # Sorted non-overlapping (base, end) ranges of Store-registered buffers.
        self._region_bases: list[int] = []
        self._region_ends: list[int] = []

    def set_registered_regions(self, regions: Sequence[tuple[int, int]]) -> None:
        """Record (base, length) of Store-registered KV buffers for range reads."""
        by_base: dict[int, int] = {}
        for base, length in regions:
            if length > 0:
                end = base + length
                if end > by_base.get(base, 0):
                    by_base[base] = end
        ordered = sorted(by_base.items())
        self._region_bases = [base for base, _ in ordered]
        self._region_ends = [end for _, end in ordered]

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def check_save_exists(self, keys: list[str]) -> list[int]:
        results = self.store.batch_is_exist(keys)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def _partition(self, groups: Sequence[int]) -> tuple[list[int], list[int]]:
        whole: list[int] = []
        pieces: list[int] = []
        for i, group in enumerate(groups):
            (pieces if group in self.pieces else whole).append(i)
        return whole, pieces

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
        *,
        groups: Sequence[int],
        tp_rank: int,
        store_job_id: int | None,
    ) -> list[int]:
        if not self.pieces:
            results = self.store.batch_put_from_multi_buffers(
                keys, addrs, sizes, replicate_config
            )
            return (
                results
                if self._validate_results(results, len(keys))
                else [-1] * len(keys)
            )

        assert len(groups) == len(keys)
        whole, pieces = self._partition(groups)
        group_ids = getattr(replicate_config, "group_ids", None)
        results = [-1] * len(keys)
        try:
            if whole:
                if group_ids:
                    replicate_config.group_ids = [group_ids[i] for i in whole]
                codes = self.store.batch_put_from_multi_buffers(
                    [keys[i] for i in whole],
                    [addrs[i] for i in whole],
                    [sizes[i] for i in whole],
                    replicate_config,
                )
                if self._validate_results(codes, len(whole)):
                    for i, code in zip(whole, codes, strict=True):
                        results[i] = code
            if pieces:
                from mooncake.store import PieceTarget, PutItem

                # TP ranks share a scheduler job. A retry after an aborted
                # assembly must use a fresh write ID for the same key.
                assert store_job_id is not None
                write_id = f"{self.write_id_prefix}:{store_job_id}"
                # Stagger TP writers contending for the same keys on the master.
                rotation = tp_rank % len(pieces)
                pieces = pieces[rotation:] + pieces[:rotation]
                if group_ids:
                    replicate_config.group_ids = [group_ids[i] for i in pieces]
                targets: dict[tuple[int, int], Any] = {}
                prev_sizes: list[int] | None = None
                prev_length = 0
                prev_item_sizes: int | list[int] = []
                items = []
                for i in pieces:
                    row_sizes = sizes[i]
                    if row_sizes != prev_sizes:
                        prev_sizes = row_sizes
                        prev_length = sum(row_sizes)
                        prev_item_sizes = (
                            row_sizes[0]
                            if row_sizes
                            and row_sizes.count(row_sizes[0]) == len(row_sizes)
                            else row_sizes
                        )
                    group = groups[i]
                    target_key = (group, prev_length)
                    target = targets.get(target_key)
                    if target is None:
                        index, count = self.pieces[group]
                        target = PieceTarget(
                            index * prev_length, count * prev_length, write_id
                        )
                        targets[target_key] = target
                    items.append(
                        PutItem(keys[i], addrs[i], prev_item_sizes, target=target)
                    )
                codes = self.store.batch_piece_put(items, replicate_config)
                if self._validate_results(codes, len(pieces)):
                    for i, code in zip(pieces, codes, strict=True):
                        # Only a published object returns OBJECT_ALREADY_EXISTS.
                        results[i] = (
                            0 if code == MOONCAKE_OBJECT_ALREADY_EXISTS else code
                        )
        finally:
            if group_ids:
                replicate_config.group_ids = group_ids
        return results

    def _try_pack_uniform_group(
        self,
        batch: _RangeBatch,
        bucket: list[int],
        group: int,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> bool:
        """Bulk-pack a uniform registered group into `batch`."""
        bases = self._region_bases
        if not bases:
            return False
        first_sizes = sizes[bucket[0]]
        num_slices = len(first_sizes)
        if num_slices == 0:
            return False
        for i in bucket:
            if sizes[i] != first_sizes or len(addrs[i]) != num_slices:
                return False

        ends = self._region_ends
        block_total = sum(first_sizes)
        offset = self.pieces[group].piece_index * block_total
        region_index: dict[int, int] = {}
        regions: list[tuple[int, int, list[int], list[int], list[int]]] = []
        for s_idx, (addr, size) in enumerate(
            zip(addrs[bucket[0]], first_sizes, strict=True)
        ):
            reg_idx = bisect_right(bases, addr) - 1
            if reg_idx < 0 or addr + size > ends[reg_idx]:
                return False
            base = bases[reg_idx]
            end = ends[reg_idx]
            pos = region_index.get(base)
            if pos is None:
                region_index[base] = len(regions)
                regions.append((base, end, [s_idx], [offset], [size]))
            else:
                _, _, s_idxs, src_row, len_row = regions[pos]
                s_idxs.append(s_idx)
                src_row.append(offset)
                len_row.append(size)
            offset += size

        bucket_addrs = [addrs[i] for i in bucket]
        bucket_dsts: list[list[list[int]]] = []
        if len(regions) == 1:
            base, end, _, _, _ = regions[0]
            max_size = max(first_sizes)
            for row in bucket_addrs:
                if min(row) < base or (
                    max(row) + max_size > end
                    and any(
                        a + sz > end for a, sz in zip(row, first_sizes, strict=True)
                    )
                ):
                    return False
            bucket_dsts.append([[a - base for a in row] for row in bucket_addrs])
        else:
            cols = list(zip(*bucket_addrs))
            for base, end, s_idxs, _, _ in regions:
                for s in s_idxs:
                    col = cols[s]
                    if min(col) < base or max(col) + first_sizes[s] > end:
                        return False
                if len(s_idxs) == 1:
                    col = cols[s_idxs[0]]
                    bucket_dsts.append([[a - base] for a in col])
                else:
                    bucket_dsts.append(
                        [[row[s] - base for s in s_idxs] for row in bucket_addrs]
                    )

        bucket_keys = [keys[i] for i in bucket]
        for (base, _, _, src_row, len_row), dst in zip(
            regions, bucket_dsts, strict=True
        ):
            batch.extend_region(base, bucket_keys, dst, src_row, len_row, bucket)
        for i in bucket:
            batch.block_totals[i] = block_total
        return True

    def _pack_piece_slices(
        self,
        batch: _RangeBatch,
        bucket: list[int],
        group: int,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> None:
        """General per-slice packer for non-uniform or unregistered blocks."""
        bases = self._region_bases
        ends = self._region_ends
        piece_index = self.pieces[group].piece_index
        for i in bucket:
            key = keys[i]
            block_total = sum(sizes[i])
            batch.block_totals[i] = block_total
            offset = piece_index * block_total
            block_entries: dict[int, int] = {}
            for addr, size in zip(addrs[i], sizes[i], strict=True):
                reg_idx = bisect_right(bases, addr) - 1 if bases else -1
                if reg_idx >= 0 and addr + size <= ends[reg_idx]:
                    base = bases[reg_idx]
                    slot = batch.buffer_slots.get(base, -1)
                    if slot < 0:
                        slot = batch.new_slot(base)
                        batch.buffer_slots[base] = slot
                else:
                    base = addr
                    slot = batch.new_slot(addr)

                dst_off = addr - base
                entry_idx = block_entries.get(slot)
                if entry_idx is None:
                    block_entries[slot] = len(batch.range_keys[slot])
                    batch.range_keys[slot].append(key)
                    batch.dst_offsets[slot].append([dst_off])
                    batch.src_offsets[slot].append([offset])
                    batch.lengths[slot].append([size])
                    batch.entry_pieces[slot].append(i)
                else:
                    batch.dst_offsets[slot][entry_idx].append(dst_off)
                    batch.src_offsets[slot][entry_idx].append(offset)
                    batch.lengths[slot][entry_idx].append(size)
                offset += size

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        groups: Sequence[int] = (),
    ) -> list[int]:
        if not self.pieces:
            results = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
            return (
                results
                if self._validate_results(results, len(keys))
                else [-1] * len(keys)
            )

        assert len(groups) == len(keys)
        whole, pieces = self._partition(groups)
        results = [-1] * len(keys)
        if whole:
            lengths = self.store.batch_get_into_multi_buffers(
                [keys[i] for i in whole],
                [addrs[i] for i in whole],
                [sizes[i] for i in whole],
            )
            if self._validate_results(lengths, len(whole)):
                for i, length in zip(whole, lengths, strict=True):
                    results[i] = length
        if not pieces:
            return results

        # Group slices by their registered base buffer so Mooncake resolves each
        # region once per batch instead of once per slice. Unregistered slices
        # fall back to interior pointers with zero destination offset.
        batch = _RangeBatch()
        by_group: dict[int, list[int]] = {}
        for i in pieces:
            by_group.setdefault(groups[i], []).append(i)
        for group, bucket in by_group.items():
            if not self._try_pack_uniform_group(
                batch, bucket, group, keys, addrs, sizes
            ):
                self._pack_piece_slices(batch, bucket, group, keys, addrs, sizes)

        if not batch.buffers:
            for i in pieces:
                results[i] = 0
            return results

        snapshot = self.store.prepare_get_into_ranges_snapshot(
            list(dict.fromkeys(keys[i] for i in pieces))
        )
        reads = self.store.get_into_ranges_from_snapshot(
            snapshot,
            batch.buffers,
            batch.range_keys,
            batch.dst_offsets,
            batch.src_offsets,
            batch.lengths,
        )
        if reads == batch.lengths:
            for i in pieces:
                results[i] = batch.block_totals[i]
            return results
        if len(reads) != len(batch.buffers):
            return results
        totals = {i: 0 for i in pieces}
        for buf_rows, buf_pieces, buf_sizes in zip(
            reads, batch.entry_pieces, batch.lengths, strict=True
        ):
            if len(buf_rows) != len(buf_pieces):
                for i in buf_pieces:
                    if totals[i] >= 0:
                        totals[i] = -1
                continue
            for row, i, expected_sizes in zip(
                buf_rows, buf_pieces, buf_sizes, strict=True
            ):
                if totals[i] < 0:
                    continue
                if len(row) != len(expected_sizes):
                    totals[i] = -1
                    continue
                for actual, expected in zip(row, expected_sizes, strict=True):
                    if actual != expected:
                        totals[i] = actual if actual < 0 else -1
                        break
                    totals[i] += expected
        for i in pieces:
            results[i] = totals[i]
        return results

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results
