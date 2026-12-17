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
                items = []
                for i in pieces:
                    index, count = self.pieces[groups[i]]
                    length = sum(sizes[i])
                    target = PieceTarget(index * length, count * length, write_id)
                    items.append(PutItem(keys[i], addrs[i], sizes[i], target=target))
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
        buffers: list[int] = []
        buffer_slots: dict[int, int] = {}
        range_keys: list[list[str]] = []
        dst_offsets: list[list[list[int]]] = []
        src_offsets: list[list[list[int]]] = []
        lengths_by_buffer: list[list[list[int]]] = []
        entry_pieces: list[list[int]] = []

        bases = self._region_bases
        ends = self._region_ends
        slice_hint: dict[tuple[int, int], tuple[int, int, int]] = {}

        for i in pieces:
            group = groups[i]
            key = keys[i]
            offset = self.pieces[group].piece_index * sum(sizes[i])
            block_entries: dict[int, int] = {}
            for s_idx, (addr, size) in enumerate(zip(addrs[i], sizes[i], strict=True)):
                hint = slice_hint.get((group, s_idx))
                if hint is not None and hint[0] <= addr and addr + size <= hint[1]:
                    base, _, slot = hint
                else:
                    reg_idx = bisect_right(bases, addr) - 1 if bases else -1
                    if reg_idx >= 0 and addr + size <= ends[reg_idx]:
                        base = bases[reg_idx]
                        end = ends[reg_idx]
                        slot = buffer_slots.get(base, -1)
                        if slot < 0:
                            slot = len(buffers)
                            buffer_slots[base] = slot
                            buffers.append(base)
                            range_keys.append([])
                            dst_offsets.append([])
                            src_offsets.append([])
                            lengths_by_buffer.append([])
                            entry_pieces.append([])
                        slice_hint[(group, s_idx)] = (base, end, slot)
                    else:
                        base = addr
                        slot = len(buffers)
                        buffers.append(addr)
                        range_keys.append([])
                        dst_offsets.append([])
                        src_offsets.append([])
                        lengths_by_buffer.append([])
                        entry_pieces.append([])

                dst_off = addr - base
                entry_idx = block_entries.get(slot)
                if entry_idx is None:
                    entry_idx = len(range_keys[slot])
                    block_entries[slot] = entry_idx
                    range_keys[slot].append(key)
                    dst_offsets[slot].append([dst_off])
                    src_offsets[slot].append([offset])
                    lengths_by_buffer[slot].append([size])
                    entry_pieces[slot].append(i)
                else:
                    dst_offsets[slot][entry_idx].append(dst_off)
                    src_offsets[slot][entry_idx].append(offset)
                    lengths_by_buffer[slot][entry_idx].append(size)
                offset += size

        if not buffers:
            for i in pieces:
                results[i] = 0
            return results

        snapshot = self.store.prepare_get_into_ranges_snapshot(
            list(dict.fromkeys(keys[i] for i in pieces))
        )
        reads = self.store.get_into_ranges_from_snapshot(
            snapshot,
            buffers,
            range_keys,
            dst_offsets,
            src_offsets,
            lengths_by_buffer,
        )
        if len(reads) != len(buffers):
            return results
        totals = {i: 0 for i in pieces}
        for buf_rows, buf_pieces, buf_sizes in zip(
            reads, entry_pieces, lengths_by_buffer, strict=True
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
