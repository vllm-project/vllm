# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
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
        group_ids = replicate_config.group_ids
        results = [-1] * len(keys)
        try:
            if whole:
                if group_ids is not None:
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
                if group_ids is not None:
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
            if group_ids is not None:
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

        # Mooncake accepts interior pointers into registered buffers. Each
        # slice has one source range and writes at offset zero in its view.
        buffers: list[int] = []
        range_keys: list[list[str]] = []
        offsets: list[list[list[int]]] = []
        lengths_by_buffer: list[list[list[int]]] = []
        for i in pieces:
            offset = self.pieces[groups[i]].piece_index * sum(sizes[i])
            for addr, size in zip(addrs[i], sizes[i], strict=True):
                buffers.append(addr)
                range_keys.append([keys[i]])
                offsets.append([[offset]])
                lengths_by_buffer.append([[size]])
                offset += size

        snapshot = self.store.prepare_get_into_ranges_snapshot(
            list(dict.fromkeys(keys[i] for i in pieces))
        )
        reads = self.store.get_into_ranges_from_snapshot(
            snapshot,
            buffers,
            range_keys,
            [[[0]]] * len(buffers),
            offsets,
            lengths_by_buffer,
        )
        if len(reads) != len(buffers):
            return results
        pos = 0
        for i in pieces:
            total = 0
            for size in sizes[i]:
                row = reads[pos]
                pos += 1
                if total < 0:
                    continue
                if len(row) != 1 or len(row[0]) != 1:
                    total = -1
                elif (actual := row[0][0]) != size:
                    total = actual if actual < 0 else -1
                else:
                    total += size
            results[i] = total
        return results

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results
