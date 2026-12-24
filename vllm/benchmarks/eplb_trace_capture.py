# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Assemble replay traces from externally captured logical routing batches."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from vllm.benchmarks.eplb_replay import SourceExpertTrace


@dataclass(frozen=True)
class RoutingBatch:
    layer: int
    source_rank: int
    placement_epoch: int
    token_indices: np.ndarray
    topk_ids: np.ndarray


def capture_trace(
    batches: Iterable[RoutingBatch],
    physical_to_logical: np.ndarray,
    rank_to_node: np.ndarray,
    *,
    placement_epoch: int,
    num_experts: int,
    top_k: int,
    payload_bytes: int,
    max_samples: int,
    seed: int,
) -> SourceExpertTrace:
    """Count logical routes exactly and uniformly sample non-padding rows."""
    num_layers, num_slots = physical_to_logical.shape
    num_ranks = rank_to_node.size
    if not 0 < num_experts <= num_slots or top_k <= 0 or max_samples < 0:
        raise ValueError("invalid expert count, top-k width, or sample limit")
    counts = np.zeros((num_layers, num_ranks, num_experts), dtype=np.int64)
    metadata = []
    samples = []
    rng = np.random.default_rng(seed)
    seen = 0
    for batch in batches:
        if batch.placement_epoch != placement_epoch:
            raise ValueError("routing batch belongs to a different placement epoch")
        if not 0 <= batch.layer < num_layers or not 0 <= batch.source_rank < num_ranks:
            raise ValueError("routing batch has an invalid layer or source rank")
        ids, indices = batch.topk_ids, batch.token_indices
        if (
            ids.ndim != 2
            or ids.shape[1] != top_k
            or indices.shape != (len(ids),)
            or ids.dtype.kind != "i"
            or indices.dtype.kind != "i"
            or np.any((ids < -1) | (ids >= num_experts))
            or np.any(indices < 0)
        ):
            raise ValueError("routing batch has invalid expert IDs or token indices")
        valid = ids >= 0
        counts[batch.layer, batch.source_rank] += np.bincount(
            ids[valid], minlength=num_experts
        )
        if max_samples:
            for row in np.flatnonzero(valid.any(axis=1)):
                seen += 1
                slot = seen - 1 if seen <= max_samples else int(rng.integers(seen))
                if slot >= max_samples:
                    continue
                identity = (batch.layer, batch.source_rank, int(indices[row]))
                topk = ids[row].copy()
                if slot == len(samples):
                    metadata.append(identity)
                    samples.append(topk)
                else:
                    metadata[slot] = identity
                    samples[slot] = topk

    layers, ranks, tokens = np.asarray(metadata, dtype=np.int64).reshape(-1, 3).T
    return SourceExpertTrace(
        expert_counts=counts,
        rank_to_node=rank_to_node.copy(),
        physical_to_logical=physical_to_logical.copy(),
        sample_layer_ids=layers,
        sample_source_ranks=ranks,
        sample_token_indices=tokens,
        sample_topk_ids=np.asarray(samples, dtype=np.int64).reshape(-1, top_k),
        payload_bytes=payload_bytes,
    )
