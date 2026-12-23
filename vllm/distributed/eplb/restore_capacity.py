# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter
from heapq import heapify, heapreplace

import torch


def restore_capacity(
    placement: torch.Tensor, num_ranks: int, num_logical_experts: int
) -> torch.Tensor:
    """Fill inactive ranks in the CPU placement without moving live replicas."""
    slots = placement.reshape(placement.shape[0], num_ranks, -1)
    vacant = slots[0, :, 0] == -1
    if not torch.equal(slots == -1, vacant[None, :, None].expand_as(slots)):
        raise ValueError("Expected the same fully vacant ranks on every layer")

    # Break replica-count ties by alternating source ranks.
    sources = slots[:, ~vacant].transpose(1, 2).flatten(1)
    result = slots.clone()
    num_missing = placement.shape[1] - sources.shape[1]
    for layer, experts in enumerate(sources.tolist()):
        counts = Counter(experts)
        if counts.keys() != set(range(num_logical_experts)):
            raise ValueError(f"Incomplete expert coverage in layer {layer}")
        heap = [(counts[e], i, e) for i, e in enumerate(counts)]
        heapify(heap)
        replicas = []
        for _ in range(num_missing):
            count, order, expert = heap[0]
            replicas.append(expert)
            heapreplace(heap, (count + 1, order, expert))
        result[layer, vacant] = placement.new_tensor(replicas).view(-1, slots.shape[2])
    return result.flatten(1)
