# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler -> Worker step metadata for PrefillOffloadConnector."""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)


@dataclass(slots=True)
class ReqGroupLoadSpan:
    """Maps one request's query tokens to its candidate full-history pages in
    `GroupLoadPlan`.
    """

    req_id: str
    query_tokens: int
    history_tokens: int
    first_logical_block: int
    page_offset: int
    num_pages: int
    force_full_load: bool = False


@dataclass(slots=True)
class GroupLoadPlan:
    """H2D transfer plan for a single KV cache group in one step."""

    group_id: int
    # Whole-page H2D transfers (each block carries all states of the page).
    src_ddr_blocks: list[int] = field(default_factory=list)
    dst_gpu_blocks: list[int] = field(default_factory=list)
    # Partial leading-slice H2D transfers on unaligned chunked-prefill boundary
    # pages (copies only leading [0 .. valid_tokens) without touching [valid_tokens ..
    # B)).
    partial_src_ddr_blocks: list[int] = field(default_factory=list)
    partial_dst_gpu_blocks: list[int] = field(default_factory=list)
    partial_valid_tokens: list[int] = field(default_factory=list)
    # Per-request query->page spans within `src_ddr_blocks`.
    req_spans: list[ReqGroupLoadSpan] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.src_ddr_blocks and not self.partial_src_ddr_blocks


@dataclass(slots=True)
class GroupSavePlan:
    """D2H transfer plan for a single KV cache group in one step."""

    group_id: int
    # Whole-page D2H transfers (both newly filled blocks and merged boundary blocks).
    src_gpu_blocks: list[int] = field(default_factory=list)
    dst_ddr_blocks: list[int] = field(default_factory=list)
    # Partial trailing-slice D2H transfers (in-flight chunk tail or P->D handoff tail).
    partial_src_gpu_blocks: list[int] = field(default_factory=list)
    partial_dst_ddr_blocks: list[int] = field(default_factory=list)
    partial_valid_tokens: list[int] = field(default_factory=list)
    # Diagnostic count of whole-page entries that originated from merged boundary pages.
    merged_boundary_count: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.src_gpu_blocks and not self.partial_src_gpu_blocks


@dataclass(slots=True)
class ReqStepMeta:
    """Per-request summary carried in PrefillOffloadMetadata."""

    req_id: str
    history_tokens: int
    query_tokens: int
    is_external_hit: bool = False
    route_kind: str = "none"


@dataclass
class PrefillOffloadMetadata(KVConnectorMetadata):
    """Per-step load and save schedule bound on PrefillOffloadWorker."""

    reqs: list[ReqStepMeta] = field(default_factory=list)
    group_loads: dict[int, GroupLoadPlan] = field(default_factory=dict)
    group_saves: dict[int, GroupSavePlan] = field(default_factory=dict)

    @property
    def has_loads(self) -> bool:
        return any(not plan.is_empty for plan in self.group_loads.values())

    @property
    def has_saves(self) -> bool:
        return any(not plan.is_empty for plan in self.group_saves.values())


@dataclass
class PrefillOffloadWorkerMetadata(KVConnectorWorkerMetadata):
    """Per-step Worker -> Scheduler P-DDR send completion report.

    Reports completed `P-DDR -> D-GPU` transfers via `kv_connector_worker_meta`
    (keyed by `worker_id = pp_rank * tp_size + tp_rank`) rather than
    `finished_sending`, preserving `delay_free_blocks=False` immediate P-GPU
    block reclamation without violating upstream
    `Scheduler._update_from_kv_xfer_finished`.
    """

    completed_pd_sends_by_worker: dict[int, set[str]] = field(default_factory=dict)

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        assert isinstance(other, PrefillOffloadWorkerMetadata)
        merged: dict[int, set[str]] = {
            int(wk): set(reqs) for wk, reqs in self.completed_pd_sends_by_worker.items()
        }
        for wk, reqs in other.completed_pd_sends_by_worker.items():
            merged.setdefault(int(wk), set()).update(reqs)
        return PrefillOffloadWorkerMetadata(completed_pd_sends_by_worker=merged)
