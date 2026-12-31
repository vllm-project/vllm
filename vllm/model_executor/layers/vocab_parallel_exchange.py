# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collectives for vocabulary shards ordered by DP, PCP, then TP."""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.distributed import GroupCoordinator


def reduce_embedding(
    partial: torch.Tensor,
    rows: int,
    token_group: "GroupCoordinator",
    tp_group: "GroupCoordinator",
) -> torch.Tensor:
    """Return complete embeddings to each TP rank owning the input rows."""
    local = token_group.reduce_scatter(partial, dim=0)[:rows]
    if not rows:
        return partial.new_empty((0, partial.shape[1]))
    if tp_group.world_size > 1:
        local = tp_group.all_reduce(local)
    return local


def return_vocab_columns(
    columns: torch.Tensor,
    rows: int,
    vocab_group: "GroupCoordinator",
    dp_group: "GroupCoordinator | None",
    pcp_tp_group: "GroupCoordinator | None",
) -> torch.Tensor:
    """Return each replica's rows in global vocabulary order."""
    columns = columns.contiguous()
    if dp_group is None or dp_group.world_size == 1:
        if not rows:
            return columns.new_empty((0, columns.shape[1] * vocab_group.world_size))
        return vocab_group.all_gather(columns, dim=-1)

    dp = dp_group.world_size
    width = columns.shape[1]
    received = dp_group.all_to_all_single(columns)
    if not rows:
        return received.new_empty((0, width * vocab_group.world_size))
    # DP peers exchange padded blocks. Only ranks in the same replica
    # have equal row counts and can trim before their local all-gather.
    local = received.view(dp, -1, width)[:, :rows]
    if pcp_tp_group is None or pcp_tp_group.world_size == 1:
        return local.transpose(0, 1).reshape(rows, dp * width)
    gathered = pcp_tp_group.all_gather(local.contiguous(), dim=0)
    del local, received
    return (
        gathered.view(pcp_tp_group.world_size, dp, rows, width)
        .permute(2, 1, 0, 3)
        .reshape(rows, vocab_group.world_size * width)
    )
