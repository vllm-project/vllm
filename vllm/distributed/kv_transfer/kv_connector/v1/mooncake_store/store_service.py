# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import queue
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.logger import init_logger

logger = init_logger(__name__)

_REPLICATE_SCALAR_ATTRS = (
    "replica_num",
    "with_soft_pin",
    "preferred_segment",
    "prefer_alloc_in_same_node",
)


def validate_io_config(
    io_subbatch_size: Any = 0, io_workers: Any = 1
) -> tuple[int, int]:
    """Validate `io_subbatch_size` and `io_workers` values."""
    if not (type(io_subbatch_size) is int and io_subbatch_size >= 0):
        raise ValueError("io_subbatch_size must be a non-negative integer")
    if not (type(io_workers) is int and io_workers >= 1):
        raise ValueError("io_workers must be a positive integer")
    return io_subbatch_size, io_workers


def resolve_io_config(extra_config: dict[str, Any]) -> tuple[int, int]:
    """Extract and validate sub-batch I/O settings from `extra_config`."""
    return validate_io_config(
        extra_config.get("io_subbatch_size", 0),
        extra_config.get("io_workers", 1),
    )


def _slice_replicate_config(
    replicate_config: Any, start: int, end: int, total: int
) -> Any:
    """Slice per-key sequence fields on `replicate_config` for `[start:end]`."""
    if replicate_config is None or (start == 0 and end == total):
        return replicate_config
    group_ids = getattr(replicate_config, "group_ids", None)
    preferred_segments = getattr(replicate_config, "preferred_segments", None)
    slice_groups = isinstance(group_ids, list) and len(group_ids) == total
    slice_segments = (
        isinstance(preferred_segments, list) and len(preferred_segments) == total
    )
    if not (slice_groups or slice_segments):
        return replicate_config
    try:
        sliced = copy.copy(replicate_config)
    except (TypeError, copy.Error):
        sliced = type(replicate_config)()
        for attr in _REPLICATE_SCALAR_ATTRS:
            if hasattr(replicate_config, attr):
                setattr(sliced, attr, getattr(replicate_config, attr))
    if slice_groups:
        assert isinstance(group_ids, list)
        sliced.group_ids = group_ids[start:end]
    if slice_segments:
        assert isinstance(preferred_segments, list)
        sliced.preferred_segments = preferred_segments[start:end]
    return sliced


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain CUDA buffer ownership."""

    def __init__(
        self,
        store: Any,
        *,
        io_subbatch_size: int = 0,
        io_workers: int = 1,
    ) -> None:
        validate_io_config(io_subbatch_size, io_workers)
        self.store = store
        self.io_subbatch_size = io_subbatch_size
        self.io_workers = io_workers
        self._io_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=io_workers,
                thread_name_prefix="mooncake-store-io",
            )
            if io_workers > 1
            else None
        )
        self.save_queue: queue.Queue[ReqMeta | None] = queue.Queue()
        self.load_queue: queue.Queue[ReqMeta] = queue.Queue()

    def close(self) -> None:
        """Shut down the sub-batch I/O executor idempotently."""
        executor = self._io_executor
        if executor is not None:
            self._io_executor = None
            executor.shutdown(wait=True)

    def _subbatch_ranges(self, count: int) -> list[tuple[int, int]]:
        if count == 0:
            return []
        if self.io_subbatch_size <= 0 or count <= self.io_subbatch_size:
            return [(0, count)]
        return [
            (i, min(i + self.io_subbatch_size, count))
            for i in range(0, count, self.io_subbatch_size)
        ]

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def _run_subbatches(
        self,
        total: int,
        ranges: list[tuple[int, int]],
        fn: Callable[[int, int], list[int]],
    ) -> list[int]:
        results = [-1] * total

        def run_one(start: int, end: int) -> list[int]:
            count = end - start
            sub_res = fn(start, end)
            return sub_res if self._validate_results(sub_res, count) else [-1] * count

        executor = self._io_executor
        if executor is None:
            for start, end in ranges:
                results[start:end] = run_one(start, end)
            return results

        futures: list[Future[list[int]]] = []
        try:
            for start, end in ranges:
                futures.append(executor.submit(run_one, start, end))
        finally:
            if futures:
                wait(futures)
        for (start, end), future in zip(ranges, futures, strict=True):
            results[start:end] = future.result()
        return results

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
        if not keys:
            return []
        total = len(keys)
        ranges = self._subbatch_ranges(total)
        if len(ranges) == 1:
            results = self.store.batch_put_from_multi_buffers(
                keys, addrs, sizes, replicate_config
            )
            return results if self._validate_results(results, total) else [-1] * total
        sub_configs = {
            (start, end): _slice_replicate_config(replicate_config, start, end, total)
            for start, end in ranges
        }
        return self._run_subbatches(
            total,
            ranges,
            lambda start, end: self.store.batch_put_from_multi_buffers(
                keys[start:end],
                addrs[start:end],
                sizes[start:end],
                sub_configs[(start, end)],
            ),
        )

    def get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        if not keys:
            return []
        total = len(keys)
        ranges = self._subbatch_ranges(total)
        if len(ranges) == 1:
            results = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
            return results if self._validate_results(results, total) else [-1] * total
        return self._run_subbatches(
            total,
            ranges,
            lambda start, end: self.store.batch_get_into_multi_buffers(
                keys[start:end], addrs[start:end], sizes[start:end]
            ),
        )

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results
