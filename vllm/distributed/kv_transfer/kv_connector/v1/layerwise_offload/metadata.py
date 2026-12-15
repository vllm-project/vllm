# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler <-> Worker step metadata for LayerwiseOffloadConnector."""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)


@dataclass(slots=True)
class RequestLoadSpan:
    """Contiguous slice `[start_page, end_page)` in `GroupLoadPlan` for one request."""

    req_id: str
    start_page: int
    end_page: int
    history_tokens: int
    query_tokens: int
    force_full: bool = True
    first_logical_block: int = 0


@dataclass(slots=True)
class GroupLoadPlan:
    """Per-GPU-group H2D restore plan for one engine step."""

    gpu_group_idx: int
    src_ddr_blocks: list[int] = field(default_factory=list)
    dst_gpu_blocks: list[int] = field(default_factory=list)
    # Token-granularity partial restores: `(src_ddr_slot, dst_gpu_blk, tok0, tok1)`.
    partial_h2d_token_ranges: list[tuple[int, int, int, int]] = field(
        default_factory=list
    )
    request_spans: list[RequestLoadSpan] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.src_ddr_blocks and not self.partial_h2d_token_ranges

    @property
    def has_sparse_spans(self) -> bool:
        return any(not sp.force_full for sp in self.request_spans)


@dataclass(slots=True)
class GroupSavePlan:
    """Per-GPU-group D2H offload plan for one engine step."""

    gpu_group_idx: int
    src_gpu_blocks: list[int] = field(default_factory=list)
    dst_ddr_blocks: list[int] = field(default_factory=list)
    # Token-granularity partial saves: `(src_gpu_blk, dst_ddr_slot, tok0, tok1)`.
    partial_d2h_token_ranges: list[tuple[int, int, int, int]] = field(
        default_factory=list
    )
    commit_id: int = -1

    @property
    def is_empty(self) -> bool:
        return not self.src_gpu_blocks and not self.partial_d2h_token_ranges


@dataclass
class LayerwiseOffloadMetadata(KVConnectorMetadata):
    """Step-level transfer plan transmitted from Scheduler to Worker."""

    step_seq: int = 0
    group_loads: dict[int, GroupLoadPlan] = field(default_factory=dict)
    group_saves: dict[int, GroupSavePlan] = field(default_factory=dict)
    scheduled_req_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)
    require_step_d2h_sync: bool = False

    @property
    def has_loads(self) -> bool:
        return any(not p.is_empty for p in self.group_loads.values())

    @property
    def has_saves(self) -> bool:
        return any(not p.is_empty for p in self.group_saves.values())


@dataclass
class LayerwiseOffloadWorkerMetadata(KVConnectorWorkerMetadata):
    """Per-worker D2H commit counts aggregated across all TP/PP workers."""

    completed_commits: dict[int, int] = field(default_factory=dict)

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> LayerwiseOffloadWorkerMetadata:
        assert isinstance(other, LayerwiseOffloadWorkerMetadata)
        merged = dict(self.completed_commits)
        for cid, cnt in other.completed_commits.items():
            merged[cid] = merged.get(cid, 0) + cnt
        return LayerwiseOffloadWorkerMetadata(completed_commits=merged)
