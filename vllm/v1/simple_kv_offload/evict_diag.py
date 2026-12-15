# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Diagnostics for GPU prefix-cache evictions without a CPU copy.

`EvictionDiagnostics` is attached to the GPU `BlockPool` as its eviction
observer by `SimpleCPUOffloadScheduler`. The pool calls it for every cached
block right before the block's hashes are removed, so the check sees the
block's current keys (primary and secondary, each with its group id) and the
CPU prefix cache as it is at that moment.

Modes (`kv_connector_extra_config["evict_diag"]`):
  "off"       not attached;
  "counters"  exact counters only (default), O(keys of the block) per eviction;
  "events"    counters plus one `KV_EVICT_WITHOUT_CPU_COPY` record per
              eviction without a full CPU copy. Records are kept in a bounded
              in-memory ring and, with `evict_diag_path`, appended to a JSONL
              file through a buffer written once per `_FLUSH_EVERY` records or
              per summary interval, never per event.

No CUDA call is made: everything is scheduler-side Python state.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    get_group_id,
    maybe_convert_block_hash,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

logger = init_logger(__name__)

EVENT_NAME = "KV_EVICT_WITHOUT_CPU_COPY"
VALID_MODES = ("off", "counters", "events")
REASONS = ("alloc", "invalidate", "reset")
_FLUSH_EVERY = 4096


def _hash_repr(key) -> int | str:
    h = maybe_convert_block_hash(get_block_hash(key))
    return h.hex() if isinstance(h, bytes) else h


class EvictionDiagnostics:
    def __init__(
        self,
        mode: str,
        gpu_pool: BlockPool,
        cpu_pool: BlockPool,
        group_labels: dict[int, str],
        context_fn: Callable[[], dict[str, Any]],
        selected_fn: Callable[[KVCacheBlock], bool],
        path: str | None = None,
        log_interval_s: float = 60.0,
        max_events: int = 100_000,
    ):
        assert mode in VALID_MODES, mode
        self.mode = mode
        self.events_enabled = mode == "events"
        self.gpu_pool = gpu_pool
        self.cpu_pool = cpu_pool
        # Only prefix-cacheable groups are tracked.
        self.group_labels = dict(group_labels)
        self.context_fn = context_fn
        self.selected_fn = selected_fn
        self.path = path
        self.log_interval_s = log_interval_s
        self._last_log = time.monotonic()
        self.events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self.num_events = 0
        self._buffer: list[str] = []
        # counters[reason][group] -> [evicted, with_cpu, without_cpu, partial]
        self.counters: dict[str, dict[int, list[int]]] = {
            r: {g: [0, 0, 0, 0] for g in self.group_labels} for r in REASONS
        }

    # ------------------------------------------------------------------
    def __call__(self, block: KVCacheBlock, reason: str) -> None:
        primary = block.block_hash
        if primary is None:
            return
        # Consume the block's offload-selection mark on every observed
        # eviction (any reason, with or without a CPU copy), so it never
        # outlives the hash lifetime it was taken for.
        selected = self.selected_fn(block)
        group = get_group_id(primary)
        if group not in self.group_labels:
            return  # not prefix-cacheable
        keys = [primary]
        keys.extend(self.gpu_pool.cached_block_hashes_by_block.get(block.block_id, ()))
        cpu_map = self.cpu_pool.cached_block_hash_to_block
        present = sum(1 for k in keys if cpu_map.get_one_block(k) is not None)
        c = self.counters[reason][group]
        c[0] += 1
        if present == len(keys):
            c[1] += 1
            return
        c[2] += 1
        if present:
            c[3] += 1
        if self.events_enabled and reason != "reset":
            self._record(block, reason, group, keys, present, selected)

    def _record(self, block, reason, group, keys, present, selected) -> None:
        ev = {
            "event": EVENT_NAME,
            "ts": time.time(),
            "block_id": block.block_id,
            "block_hash": _hash_repr(keys[0]),
            "group_id": group,
            "group_type": self.group_labels[group],
            "prefix_tokens": block.block_hash_num_tokens,
            "ref_cnt_before": block.ref_cnt,
            "num_keys": len(keys),
            "num_keys_on_cpu": present,
            "cpu_copy": False,
            "selected_for_offload": selected,
            "reason": reason,
        }
        ev.update(self.context_fn())
        self.events.append(ev)
        self.num_events += 1
        if self.path is not None:
            self._buffer.append(json.dumps(ev, default=str))
            if len(self._buffer) >= _FLUSH_EVERY:
                self.flush()

    # ------------------------------------------------------------------
    def flush(self) -> None:
        if self.path is None or not self._buffer:
            return
        try:
            with open(self.path, "a") as f:
                f.write("\n".join(self._buffer))
                f.write("\n")
        except OSError as e:  # diagnostics must never break serving
            logger.warning_once("evict_diag: cannot write %s: %s", self.path, e)
        self._buffer.clear()

    def summary(self, reason: str = "alloc") -> dict[str, Any]:
        """Aggregate counters for one eviction reason, total and per group."""
        per_group = {}
        tot = [0, 0, 0, 0]
        for g, c in self.counters[reason].items():
            tot = [a + b for a, b in zip(tot, c)]
            per_group[g] = self._fmt(c, self.group_labels[g])
        return {
            "reason": reason,
            "total": self._fmt(tot, "all"),
            "per_group": per_group,
        }

    @staticmethod
    def _fmt(c: list[int], label: str) -> dict[str, Any]:
        return {
            "group_type": label,
            "cached_evictions": c[0],
            "with_cpu_copy": c[1],
            "without_cpu_copy": c[2],
            "partial_cpu_copy": c[3],
            "pct_without_cpu_copy": round(100.0 * c[2] / c[0], 3) if c[0] else 0.0,
        }

    def maybe_log(self, force: bool = False) -> bool:
        """Log the counters once per interval (or now with force); returns
        whether it logged."""
        now = time.monotonic()
        if not force and now - self._last_log < self.log_interval_s:
            return False
        self._last_log = now
        s = self.summary("alloc")
        t = s["total"]
        logger.info(
            "%s counters: cached GPU evictions %d, with CPU copy %d, without "
            "%d (%.2f%%); per group %s",
            EVENT_NAME,
            t["cached_evictions"],
            t["with_cpu_copy"],
            t["without_cpu_copy"],
            t["pct_without_cpu_copy"],
            {
                g: (v["group_type"], v["cached_evictions"], v["without_cpu_copy"])
                for g, v in s["per_group"].items()
            },
        )
        self.flush()
        return True
