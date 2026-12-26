# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One prompt lookahead per disk table. The worker only sees CPU data."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import async_tensor_h2d

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

    from .ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding as DiskTable

logger = init_logger(__name__)


@dataclass
class PrefetchedRows:
    ids: torch.Tensor
    unique: torch.Tensor
    data: dict[str, torch.Tensor]
    packed: dict[str, torch.Tensor]


class Prediction(NamedTuple):
    ids: torch.Tensor
    offsets: torch.Tensor
    context: torch.Tensor


@lru_cache(maxsize=1)
def _worker() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple_prefetch")


def plan_prefetch(
    batch: InputBatch, states: RequestState, context_size: int, eos: int
) -> Prediction | None:
    """Construct a compact gather map for known prompt tokens only."""
    if not batch.has_prefill or batch.num_draft_tokens:
        return None
    slots, positions, bounds = [], [], [0]
    for i in range(batch.num_reqs):
        if not batch.is_prefilling_np[i]:
            continue
        n = int(batch.num_scheduled_tokens[i])
        if n <= 0:
            continue
        base = int(batch.num_computed_prefill_tokens_np[i])
        start = base + n
        count = min(n, int(batch.prefill_len_np[i]) - start)
        if count > 0:
            slots.append(batch.idx_mapping_np[i])
            positions.append(start)
            bounds.append(bounds[-1] + count)
    if not slots:
        return None

    table = states.all_token_ids.gpu

    def index(x: np.ndarray) -> torch.Tensor:
        return async_tensor_h2d(x, device=table.device)

    offsets = np.asarray(bounds, dtype=np.int32)
    owner = np.repeat(np.arange(len(slots)), np.diff(offsets))
    col = np.arange(bounds[-1]) + (np.asarray(positions) - offsets[:-1])[owner]
    slot = np.asarray(slots, dtype=np.int64)
    ids = table[index(slot[owner]), index(col)]
    ctx_pos = index(np.asarray(positions)[:, None] - np.arange(context_size, 0, -1))
    prev = table[index(slot)[:, None], ctx_pos.clamp_min(0)]
    ctx = prev.masked_fill(ctx_pos < 0, eos)
    return Prediction(ids, index(offsets), ctx)


def _fetch(table: DiskTable, keys: torch.Tensor) -> dict[str, torch.Tensor]:
    if keys.numel() and (keys[0] < 0 or keys[-1] >= table.org_vocab_size):
        raise IndexError("PLE lookup outside the checkpoint")
    shard = keys // table._shard_size
    local = keys.remainder(table._shard_size)
    out = {}
    for name, scratch in table._distinct_rows.items():
        dst = scratch.new_empty((keys.numel(), scratch.shape[-1]))
        if keys.numel():
            table._read_rows(name, shard, local, dst)
        out[name] = dst
    return out


@torch.inference_mode()
def _read(table: DiskTable, ids: torch.Tensor, pack: bool) -> PrefetchedRows:
    keys, order = ids.reshape(-1).unique(return_inverse=True)
    data = _fetch(table, keys)
    packed = {}
    if pack:
        for name, rows in data.items():
            packed[name] = rows.index_select(0, order).view(
                len(ids), -1, rows.shape[-1]
            )
    return PrefetchedRows(ids, keys, data, packed)


def _copy(
    table: DiskTable, ticket: PrefetchedRows, src: int, dst: int, size: int
) -> None:
    for name, buf in ticket.packed.items():
        table._planes[name][1][dst : dst + size].view(torch.uint8).copy_(
            buf[src : src + size]
        )


def _gaps(
    table: DiskTable,
    ids: torch.Tensor,
    ticket: PrefetchedRows,
) -> list[tuple[int, int]]:
    """Copy a verified whole batch, prefix or suffix; rematch other rows."""
    n, m = len(ids), len(ticket.ids)
    k = min(n, m)
    if not ticket.packed or not k:
        return [(0, n)]
    if torch.equal(ids[:k], ticket.ids[:k]):
        _copy(table, ticket, 0, 0, k)
        return [(k, n)] if k < n else []
    if n != m and torch.equal(ids[-k:], ticket.ids[-k:]):
        _copy(table, ticket, m - k, n - k, k)
        return [(0, n - k)] if k < n else []
    return [(0, n)]


class DiskPrefetch:
    def __init__(self, table: DiskTable, packed: bool) -> None:
        self.host = torch.empty_like(
            table._host_ids, pin_memory=table._host_ids.is_pinned()
        )
        self.packed = packed
        self.pending: Future[PrefetchedRows] | None = None

        self.predicted: torch.Tensor | None = None
        self.draining: Future[PrefetchedRows] | None = None

    def _discard(self, job: Future[PrefetchedRows]) -> None:
        if not job.cancel() and not job.done():
            # The worker owns its snapshot, buffers and a strong reference to
            # the table. Never queue another read behind an abandoned one.
            self.draining = job

    def submit(self, table: DiskTable, n: int) -> None:
        if self.pending is not None:
            self._discard(self.pending)
            self.pending = None
        if self.draining is not None:
            if not self.draining.done():
                return
            self.draining = None
        self.predicted = self.host[:n].clone()
        self.pending = _worker().submit(_read, table, self.predicted, self.packed)

    def consume(self, table: DiskTable, ids: torch.Tensor) -> bool:
        job, self.pending = self.pending, None
        predicted, self.predicted = self.predicted, None
        if self.draining is not None and self.draining.done():
            self.draining = None
        if job is None:
            return False
        if not job.done() and predicted is not None:
            k = min(len(predicted), len(ids))
            if not k or not (
                torch.equal(ids[:k], predicted[:k])
                or (
                    len(ids) != len(predicted) and torch.equal(ids[-k:], predicted[-k:])
                )
            ):
                self._discard(job)
                return False
        try:
            ticket = job.result()
        except Exception:
            logger.warning(
                "PLE lookahead failed; retrying the actual rows", exc_info=True
            )
            return False
        if not ticket.unique.numel():
            return False
        gaps = _gaps(table, ids, ticket)
        if not gaps:
            return True
        slices = [ids[a:b] for a, b in gaps]
        work = slices[0] if len(slices) == 1 else torch.cat(slices)
        keys, order = work.flatten().unique(return_inverse=True)
        pos = torch.searchsorted(ticket.unique, keys).clamp_max_(len(ticket.unique) - 1)
        missing = ticket.unique[pos] != keys
        rest = _fetch(table, keys[missing]) if missing.any() else {}
        for name, data in ticket.data.items():
            pool = data.index_select(0, pos)
            if rest:
                pool[missing] = rest[name]
            host = table._planes[name][1]
            cursor = 0
            for a, b in gaps:
                out = host[a:b].flatten(0, 1).view(torch.uint8)
                torch.index_select(pool, 0, order[cursor : cursor + len(out)], out=out)
                cursor += len(out)
        return True
