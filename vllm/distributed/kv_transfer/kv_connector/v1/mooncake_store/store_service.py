# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.logger import init_logger

logger = init_logger(__name__)

MOONCAKE_OBJECT_ALREADY_EXISTS = -705


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain CUDA buffer ownership."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.save_queue: queue.Queue[ReqMeta | None] = queue.Queue()
        self.load_queue: queue.Queue[ReqMeta] = queue.Queue()
        self._registered_regions: list[tuple[int, int]] = []
        self._region_starts: list[int] = []

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def set_registered_regions(self, regions: Mapping[int, int]) -> None:
        self._registered_regions = sorted(regions.items())
        self._region_starts = [base_addr for base_addr, _ in self._registered_regions]

    def _resolve_buffer_region(self, addr: int) -> tuple[int, int]:
        region_index = bisect_right(self._region_starts, addr) - 1
        if region_index >= 0:
            base_addr, region_len = self._registered_regions[region_index]
            if addr < base_addr + region_len:
                return base_addr, addr - base_addr
        return addr, 0

    def check_save_exists(self, keys: list[str]) -> list[int]:
        results = self.store.batch_is_exist(keys)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        results = self.store.batch_put_from_multi_buffers(
            keys, addrs, sizes, replicate_config
        )
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        results = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def piece_put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        piece_indices: Sequence[int],
        num_pieces: Sequence[int],
        replicate_config: Any,
        *,
        tp_rank: int = 0,
    ) -> list[int]:
        count = len(keys)
        if count == 0:
            return []
        group_ids = getattr(replicate_config, "group_ids", None)
        if group_ids is not None and len(group_ids) != count:
            raise ValueError(
                f"Mooncake PiecePut expects {count} group ids, got {len(group_ids)}"
            )
        from mooncake.store import PieceTarget, PutItem  # type: ignore

        rotation = tp_rank % count if count > 1 else 0
        order = list(range(rotation, count)) + list(range(rotation))

        items: list[Any] = []
        for index in order:
            key = keys[index]
            size_list = sizes[index]
            piece_bytes = sum(size_list)
            write_id = key.rsplit("@", 1)[-1]
            target = PieceTarget(
                piece_indices[index] * piece_bytes,
                num_pieces[index] * piece_bytes,
                write_id,
            )
            items.append(
                PutItem(
                    key,
                    addrs[index],
                    size_list,
                    target=target,
                )
            )

        original_group_ids = group_ids
        if group_ids is not None:
            replicate_config.group_ids = [group_ids[index] for index in order]
        try:
            raw_results = self.store.batch_piece_put(items, replicate_config)
        finally:
            if group_ids is not None:
                replicate_config.group_ids = original_group_ids

        if not self._validate_results(raw_results, count):
            return [-1] * count
        results = [0] * count
        for position, index in enumerate(order):
            results[index] = raw_results[position]

        already_exists_indices = [
            index
            for index, value in enumerate(results)
            if value == MOONCAKE_OBJECT_ALREADY_EXISTS
        ]
        if already_exists_indices:
            try:
                exists = self.check_save_exists(
                    [keys[index] for index in already_exists_indices]
                )
            except Exception as e:
                logger.warning("Mooncake existence check failed: %s", e)
            else:
                for position, index in enumerate(already_exists_indices):
                    if exists[position] == 1:
                        results[index] = 0
        return results

    def piece_get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        piece_indices: Sequence[int],
    ) -> list[int]:
        count = len(keys)
        if count == 0:
            return []

        buffers: list[int] = []
        all_keys: list[list[str]] = []
        all_dst_offsets: list[list[list[int]]] = []
        all_src_offsets: list[list[list[int]]] = []
        all_sizes: list[list[list[int]]] = []
        buffer_indices: dict[int, int] = {}
        entries: list[tuple[int, int, int, list[int]]] = []

        for key_index, key in enumerate(keys):
            size_list = sizes[key_index]
            source_offset = piece_indices[key_index] * sum(size_list)
            ranges_by_buffer: dict[int, list[tuple[int, int, int]]] = {}
            for addr, size in zip(addrs[key_index], size_list, strict=True):
                base_addr, dst_offset = self._resolve_buffer_region(addr)
                ranges_by_buffer.setdefault(base_addr, []).append(
                    (dst_offset, source_offset, size)
                )
                source_offset += size

            for base_addr, ranges in ranges_by_buffer.items():
                buffer_index = buffer_indices.get(base_addr)
                if buffer_index is None:
                    buffer_index = len(buffers)
                    buffer_indices[base_addr] = buffer_index
                    buffers.append(base_addr)
                    all_keys.append([])
                    all_dst_offsets.append([])
                    all_src_offsets.append([])
                    all_sizes.append([])
                key_pos = len(all_keys[buffer_index])
                all_keys[buffer_index].append(key)
                all_dst_offsets[buffer_index].append(
                    [dst_offset for dst_offset, _, _ in ranges]
                )
                all_src_offsets[buffer_index].append(
                    [source for _, source, _ in ranges]
                )
                range_sizes = [size for _, _, size in ranges]
                all_sizes[buffer_index].append(range_sizes)
                entries.append((key_index, buffer_index, key_pos, range_sizes))

        if callable(
            getattr(self.store, "prepare_get_into_ranges_snapshot", None)
        ) and callable(getattr(self.store, "get_into_ranges_from_snapshot", None)):
            unique_keys = list(dict.fromkeys(keys))
            snapshot = self.store.prepare_get_into_ranges_snapshot(unique_keys)
            raw_results = self.store.get_into_ranges_from_snapshot(
                snapshot,
                buffers,
                all_keys,
                all_dst_offsets,
                all_src_offsets,
                all_sizes,
            )
        else:
            raw_results = self.store.get_into_ranges(
                buffers,
                all_keys,
                all_dst_offsets,
                all_src_offsets,
                all_sizes,
            )

        failures: list[int | None] = [None] * count
        for key_index, buffer_index, key_pos, expected_sizes in entries:
            if failures[key_index] is not None:
                continue
            if buffer_index >= len(raw_results) or (
                key_pos >= len(raw_results[buffer_index])
            ):
                failures[key_index] = -1
                continue
            range_results = raw_results[buffer_index][key_pos]
            if len(range_results) != len(expected_sizes):
                failures[key_index] = -1
                continue
            for result, expected in zip(range_results, expected_sizes, strict=True):
                if result < 0:
                    failures[key_index] = result
                    break
                if result != expected:
                    failures[key_index] = -1
                    break

        return [
            failure if failure is not None else sum(sizes[key_index])
            for key_index, failure in enumerate(failures)
        ]

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results
