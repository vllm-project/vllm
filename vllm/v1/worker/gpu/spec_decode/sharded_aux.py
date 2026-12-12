# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Auxiliary hidden states kept on their sequence shards, for aux-state drafters.

Under sequence parallelism a target model ends its forward with one all-gather of
`[hidden | aux_1 .. aux_n]`, so every TP rank holds every row's aux states and the
drafter then projects all rows on every rank. A target model may instead gather
only its final hidden states and hand the drafter its local aux shards as a
`SequenceShardedAux`; each rank then projects its own shard's rows and the TP
group all-gathers the projected rows (a fraction of the bytes: the projection is
several times narrower than the aux states).

A target opts in through `enable_sp_local_aux()`, which the speculator calls at
load when it can consume them (`dflash.speculator`). Nothing changes otherwise.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch


class SequenceShardedAux(list):
    """The aux hidden states of a step as this rank's sequence shards (`[shard,
    hidden]` each: rows `[rank * shard, (rank + 1) * shard)` of the step's
    `num_rows` SP-padded rows)."""

    def __init__(self, shards: list[torch.Tensor], num_rows: int) -> None:
        super().__init__(shards)
        assert shards
        self.shard = shards[0].shape[0]
        self.num_rows = num_rows


def local_span(start: int, end: int, shard: int, rank: int) -> tuple[int, int]:
    """Rows of `[start, end)` on `rank`'s shard, as local indices `[lo, hi)`."""
    lo = max(start, rank * shard)
    hi = min(end, (rank + 1) * shard)
    if hi <= lo:
        return 0, 0
    return lo - rank * shard, hi - rank * shard


def head_counts(n: int, shard: int, world: int) -> list[int]:
    """Rows of the step's leading `n` rows on each rank's shard."""
    return [max(0, min(shard, n - r * shard)) for r in range(world)]


def _tp() -> tuple[int, int]:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    return get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()


def combine_rows(
    combine: Callable[[torch.Tensor], torch.Tensor],
    aux: SequenceShardedAux,
    start: int,
    end: int,
    out: torch.Tensor,
) -> None:
    """`out[:] = combine(cat(aux)[start:end])`: each rank combines its own shard's
    rows of the span, then the TP group all-gathers them."""
    from vllm.distributed import tensor_model_parallel_all_gather

    shard = aux.shard
    lo, hi = local_span(start, end, shard, _tp()[1])
    local = out.new_zeros((shard, out.shape[-1]))
    if hi > lo:
        local[lo:hi] = combine(torch.cat([h[lo:hi] for h in aux], dim=-1))
    out.copy_(tensor_model_parallel_all_gather(local, dim=0)[start:end])


def head_rows(aux: SequenceShardedAux, n: int, out: torch.Tensor) -> None:
    """`out[:n] = cat(aux)[:n]` (the unprojected rows): each rank sends its
    shard's part of the leading `n` rows."""
    from vllm.distributed import tensor_model_parallel_all_gather

    if n <= 0:
        return
    world, rank = _tp()
    shard = aux.shard
    counts = head_counts(n, shard, world)
    k = max(counts)
    piece = out.new_zeros((k, out.shape[-1]))
    mine = counts[rank]
    if mine:
        torch.cat([h[:mine] for h in aux], dim=-1, out=piece[:mine])
    gathered = tensor_model_parallel_all_gather(piece, dim=0)
    for r, c in enumerate(counts):
        if c:
            out[r * shard : r * shard + c].copy_(gathered[r * k : r * k + c])


def combine_kept_rows(
    combine: Callable[[torch.Tensor], torch.Tensor],
    aux: SequenceShardedAux,
    rows: np.ndarray,
    out: torch.Tensor,
) -> None:
    """`out[:len(rows)] = combine(cat(aux)[rows])`. `rows` is sorted and identical
    on every rank, so each rank combines the kept rows of its own shard (a
    contiguous run of the output) and the TP group all-gathers the runs (padded to
    the longest)."""
    from vllm.distributed import tensor_model_parallel_all_gather

    world, rank = _tp()
    shard = aux.shard
    n = int(rows.size)
    out = out[:n]
    bounds = np.searchsorted(rows, np.arange(world + 1) * shard)
    counts = np.diff(bounds)
    k = int(counts.max()) if counts.size else 0
    local = out.new_zeros((k, out.shape[-1]))
    lo, hi = int(bounds[rank]), int(bounds[rank + 1])
    if hi > lo:
        idx = torch.from_numpy(rows[lo:hi] - rank * shard).to(
            out.device, non_blocking=True
        )
        local[: hi - lo] = combine(
            torch.cat([h.index_select(0, idx) for h in aux], dim=-1)
        )
    gathered = tensor_model_parallel_all_gather(local, dim=0)
    for r in range(world):
        c = int(counts[r])
        if c:
            b = int(bounds[r])
            out[b : b + c].copy_(gathered[r * k : r * k + c])
