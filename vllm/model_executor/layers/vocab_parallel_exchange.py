# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collectives for vocabulary shards ordered by DP, PCP, then TP."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from vllm.distributed import GroupCoordinator

# Limit single-collective returns to measured vocabulary group sizes.
# Embedding uses the same padded input byte limits across these sizes.
_EMBED_ALL_REDUCE_BYTES = 32 << 20
_GRAPH_EMBED_ALL_REDUCE_BYTES = 2 << 20
# Inclusive LM head bytes per padded replica, calibrated on HCCL.
# Group size -> (eager all-gather, eager all-to-all, graph all-gather).
_VOCAB_RETURN_LIMITS = {
    4: (19_824_640, 39_649_280, 4_336_640),
    8: (8_673_280, 19_824_640, 2_168_320),
    16: (16_727_040, 39_649_280, 4_026_880),
}
# Minimum per-destination block worth padding on the two-stage eager path.
_LM_HEAD_DP_ALIGN_BYTES = 8 << 20

_vocab_graph: ContextVar[bool] = ContextVar("vocab_graph", default=False)


@contextmanager
def vocab_graph_context(enabled: bool) -> Generator[None, None, None]:
    """Use the same exchanges for draft graph warmup, capture and replay.

    Draft selection and follow-up lookups can be captured outside the model's
    forward context.
    """
    token = _vocab_graph.set(enabled)
    try:
        yield
    finally:
        _vocab_graph.reset(token)


def _reduce_scatter_embedding(
    partial: torch.Tensor,
    rows: int,
    token_group: "GroupCoordinator",
    tp_group: "GroupCoordinator",
) -> torch.Tensor:
    local = token_group.reduce_scatter(partial, dim=0)[:rows]
    if not rows:
        return partial.new_empty((0, partial.shape[1]))
    if tp_group.world_size > 1:
        local = tp_group.all_reduce(local)
    return local


def _all_reduce_embedding(
    partial: torch.Tensor,
    rows: int,
    token_group: "GroupCoordinator",
    vocab_group: "GroupCoordinator",
) -> torch.Tensor:
    # All TP columns gathered the same IDs, in token-group rank order. Slice
    # with the common stride rather than this replica's unpadded token count.
    stride = partial.shape[0] // token_group.world_size
    start = token_group.rank_in_group * stride
    result = vocab_group.all_reduce(partial)
    if not rows:
        return result.new_empty((0, partial.shape[1]))
    return result.narrow(0, start, rows)


def reduce_embedding(
    partial: torch.Tensor,
    rows: int,
    token_group: "GroupCoordinator",
    vocab_group: "GroupCoordinator",
    tp_group: "GroupCoordinator",
    *,
    graph: bool = False,
) -> torch.Tensor:
    """Return complete embeddings to each TP rank owning the input rows."""
    limit = (
        _GRAPH_EMBED_ALL_REDUCE_BYTES
        if graph or _vocab_graph.get()
        else _EMBED_ALL_REDUCE_BYTES
    )
    if (
        tp_group.world_size > 1
        and vocab_group.world_size in _VOCAB_RETURN_LIMITS
        and partial.numel() * partial.element_size() <= limit
    ):
        return _all_reduce_embedding(partial, rows, token_group, vocab_group)
    return _reduce_scatter_embedding(partial, rows, token_group, tp_group)


def _merge_columns(shards: torch.Tensor, rows: int) -> torch.Tensor:
    width = shards.shape[0] * shards.shape[2]
    if not rows:
        # A zero-row view would pin the entire collective output.
        return shards.new_empty((0, width))
    return shards[:, :rows].transpose(0, 1).reshape(rows, width)


def _gather_columns(
    columns: torch.Tensor,
    rows: int,
    vocab_group: "GroupCoordinator",
    dp_group: "GroupCoordinator",
) -> torch.Tensor:
    shards, dp = vocab_group.world_size, dp_group.world_size
    capacity, width = columns.shape[0] // dp, columns.shape[1]
    # [shard, destination DP, row, width] -> [local row, shard * width].
    gathered = vocab_group.all_gather(columns, dim=0)
    local = gathered.view(shards, dp, capacity, width)[:, dp_group.rank_in_group]
    return _merge_columns(local, rows)


def _scatter_columns(
    columns: torch.Tensor,
    rows: int,
    vocab_group: "GroupCoordinator",
    dp_group: "GroupCoordinator",
) -> torch.Tensor:
    shards, dp = vocab_group.world_size, dp_group.world_size
    capacity, width = columns.shape[0] // dp, columns.shape[1]
    # Each DP destination needs its rows on all of its PCP x TP ranks.
    # HCCL is sensitive to alignment of each destination block. Pad only
    # the tail of a whole block (at most 127 bytes), before replication.
    length = capacity * width
    extra = -length % (128 // columns.element_size())
    if extra:
        send = F.pad(columns.view(dp, 1, length), (0, extra))
        send = send.expand(dp, shards // dp, -1).reshape(shards, length + extra)
    else:
        send = columns.view(dp, 1, capacity, width).expand(dp, shards // dp, -1, -1)
        send = send.reshape(shards, capacity, width)
    received = vocab_group.all_to_all_single(send)
    del send
    if extra:
        received = received[:, :length].view(shards, capacity, width)
    return _merge_columns(received, rows)


def _exchange_columns(
    columns: torch.Tensor,
    rows: int,
    dp_group: "GroupCoordinator",
    pcp_tp_group: "GroupCoordinator | None",
    *,
    graph: bool = False,
) -> torch.Tensor:
    dp = dp_group.world_size
    capacity, width = columns.shape[0] // dp, columns.shape[1]
    pcp_tp = pcp_tp_group.world_size if pcp_tp_group is not None else 1
    # Use the same stride on all DP ranks, including short and idle replicas.
    # HCCL benefits from 128-byte alignment of large destination blocks.
    length = capacity * width
    extra = 0
    if (
        not graph
        and pcp_tp > 1
        and length * columns.element_size() >= _LM_HEAD_DP_ALIGN_BYTES
    ):
        extra = -length % (128 // columns.element_size())
    send = F.pad(columns.view(dp, length), (0, extra)) if extra else columns
    received = dp_group.all_to_all_single(send)
    del send
    if pcp_tp_group is None or pcp_tp == 1:
        return _merge_columns(received.view(dp, capacity, width), rows)
    if not rows:
        return received.new_empty((0, dp * pcp_tp * width))
    # Preserve alignment through AllGather for full replicas. All ranks in
    # this PCP x TP group have the same row count, so shorter replicas can
    # discard unused rows before their local collective.
    if rows < capacity:
        received = received.view(dp, -1)[:, : rows * width].contiguous()
    gathered = pcp_tp_group.all_gather(received, dim=0)
    del received
    if extra and rows == capacity:
        gathered = gathered[:, :length]
    return (
        gathered.view(pcp_tp, dp, rows, width)
        .permute(2, 1, 0, 3)
        .reshape(rows, dp * pcp_tp * width)
    )


def return_vocab_columns(
    columns: torch.Tensor,
    rows: int,
    vocab_group: "GroupCoordinator",
    dp_group: "GroupCoordinator | None",
    pcp_tp_group: "GroupCoordinator | None",
    *,
    graph: bool = False,
) -> torch.Tensor:
    """Deliver full logits or packed candidates to their originating DP rank."""
    columns = columns.contiguous()
    if dp_group is None or dp_group.world_size == 1:
        if not rows:
            return columns.new_empty((0, columns.shape[1] * vocab_group.world_size))
        return vocab_group.all_gather(columns, dim=-1)
    graph = graph or _vocab_graph.get()
    shards = vocab_group.world_size
    limits = _VOCAB_RETURN_LIMITS.get(shards)
    if shards > dp_group.world_size and limits is not None:
        eager_ag, eager_a2a, graph_ag = limits
        # Each shard holds all DP replicas. Use the full padded width for
        # one replica, independent of the local row count (possibly zero).
        replica_bytes = (
            columns.numel() * columns.element_size() * (shards // dp_group.world_size)
        )
        if replica_bytes <= (graph_ag if graph else eager_ag):
            return _gather_columns(columns, rows, vocab_group, dp_group)
        if not graph and replica_bytes <= eager_a2a:
            return _scatter_columns(columns, rows, vocab_group, dp_group)
    return _exchange_columns(columns, rows, dp_group, pcp_tp_group, graph=graph)
