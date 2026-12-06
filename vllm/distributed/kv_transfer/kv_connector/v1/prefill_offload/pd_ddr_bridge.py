# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-copy P-Host DDR -> D-GPU Disaggregated PD Bridge.

When `PrefillOffloadConnector` offloads KV blocks to P-Host DDR (`DDRStoragePool`):
- P-GPU HBM acts as transient forward scratchpad, so P-GPU blocks can be freed
  immediately (`delay_free_blocks=False`) after `wait_for_save()` completes!
- Meanwhile, P-Host DDR (`DDRStoragePool`) holds **100% dense, hole-free KV**
  covering `[0 .. H + Q)` across every registered layer (`MAIN`, `INDEXER`,
  live `SLIDING_WINDOW` window, and `CircularBufferManager` tail rings).

`SchedulerDDRBridge` and `WorkerDDRBridge` pin each finished request's DDR
blocks (`pin_counts[b] > 0`) until D-node RDMA/NIXL (`DRAM` mem_type) pull/push
completes, export zero-copy host virtual address descriptors, and release DDR
pins cleanly via `complete_pd_transfer(req_id)` or worker
`build_connector_worker_meta()`.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger

from .ddr_pool import (
    DDRBlockPoolIndex,
    DDRLayerBuffer,
    DDRStoragePool,
    OffloadGroupRole,
)

logger = init_logger(__name__)

if TYPE_CHECKING:
    pass


@dataclass(frozen=True, slots=True)
class DDRLayerRegionDescriptor:
    """Zero-copy host DRAM registration descriptor for one layer in `DDRStoragePool`."""

    layer_name: str
    group_id: int
    role: OffloadGroupRole
    base_ptr: int
    total_bytes: int
    num_ddr_blocks: int
    ddr_block_stride_bytes: int
    page_size_bytes: int
    unpadded_page_size_bytes: int
    block_size: int
    tokens_per_state: int
    num_heads: int
    num_states: int
    state_content_size_bytes: int
    split_scale_bytes: int
    is_circular: bool
    shared_across_tp: bool
    is_pinned: bool

    def block_byte_offset(self, ddr_block_id: int) -> int:
        if ddr_block_id < 0 or ddr_block_id >= self.num_ddr_blocks:
            raise IndexError(
                f"ddr_block_id={ddr_block_id} out of range [0, {self.num_ddr_blocks}) "
                f"for layer {self.layer_name!r}."
            )
        return ddr_block_id * self.ddr_block_stride_bytes

    def block_ptr(self, ddr_block_id: int) -> int:
        return self.base_ptr + self.block_byte_offset(ddr_block_id)


@dataclass(frozen=True, slots=True)
class GroupDDRExport:
    """Exported P-DDR block table for one transferable KV cache group of a request."""

    group_id: int
    role: str
    block_size: int
    is_circular: bool
    sliding_window: int | None
    logical_to_ddr_blocks: tuple[tuple[int, int], ...]
    partial_logical_block: int | None = None
    partial_ddr_block: int | None = None
    partial_valid_tokens: int = 0

    @property
    def ordered_ddr_block_ids(self) -> tuple[int, ...]:
        blks = [ddr_b for _, ddr_b in self.logical_to_ddr_blocks]
        if self.partial_ddr_block is not None:
            blks.append(self.partial_ddr_block)
        return tuple(blks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "role": self.role,
            "block_size": self.block_size,
            "is_circular": self.is_circular,
            "sliding_window": self.sliding_window,
            "logical_to_ddr_blocks": [
                [lb, db] for lb, db in self.logical_to_ddr_blocks
            ],
            "partial_logical_block": self.partial_logical_block,
            "partial_ddr_block": self.partial_ddr_block,
            "partial_valid_tokens": self.partial_valid_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroupDDRExport:
        pairs = tuple(
            (int(lb), int(db)) for lb, db in data.get("logical_to_ddr_blocks", [])
        )
        p_lb = data.get("partial_logical_block")
        p_db = data.get("partial_ddr_block")
        return cls(
            group_id=int(data["group_id"]),
            role=str(data["role"]),
            block_size=int(data["block_size"]),
            is_circular=bool(data.get("is_circular", False)),
            sliding_window=(
                int(data["sliding_window"])
                if data.get("sliding_window") is not None
                else None
            ),
            logical_to_ddr_blocks=pairs,
            partial_logical_block=(int(p_lb) if p_lb is not None else None),
            partial_ddr_block=(int(p_db) if p_db is not None else None),
            partial_valid_tokens=int(data.get("partial_valid_tokens", 0)),
        )


@dataclass(frozen=True, slots=True)
class RequestDDRExport:
    """Immutable P-DDR KV handoff manifest returned in `kv_transfer_params`."""

    engine_id: str
    req_id: str
    total_tokens: int
    groups: dict[int, GroupDDRExport]

    def to_kv_transfer_params(self) -> dict[str, Any]:
        payload = {
            "engine_id": self.engine_id,
            "req_id": self.req_id,
            "total_tokens": self.total_tokens,
            "groups": {
                str(gid): g_exp.to_dict() for gid, g_exp in sorted(self.groups.items())
            },
        }
        return {
            "prefill_offload_ddr_handoff": True,
            "prefill_offload_ddr_export": payload,
        }

    @classmethod
    def from_kv_transfer_params(cls, params: dict[str, Any]) -> RequestDDRExport:
        nested = params.get("prefill_offload_ddr_export")
        src = nested if isinstance(nested, dict) else params
        raw_groups = src.get("groups", {})
        groups = {
            int(gid): GroupDDRExport.from_dict(g_dict)
            for gid, g_dict in raw_groups.items()
        }
        return cls(
            engine_id=str(src.get("engine_id", "0")),
            req_id=str(src["req_id"]),
            total_tokens=int(src["total_tokens"]),
            groups=groups,
        )


@dataclass(slots=True)
class _HeldRequestPins:
    export: RequestDDRExport
    pinned_blocks_by_group: dict[int, list[int]]
    scratch_blocks_by_group: dict[int, list[int]]


class SchedulerDDRBridge:
    """Scheduler-side lease manager keeping exported P-DDR blocks pinned during PD
    pull.
    """

    def __init__(
        self,
        ddr_index: DDRBlockPoolIndex,
        *,
        engine_id: str = "0",
        max_held_requests: int = 1024,
    ) -> None:
        self.ddr_index = ddr_index
        self.engine_id = engine_id
        self.max_held_requests = max(1, int(max_held_requests))
        self._held: OrderedDict[str, _HeldRequestPins] = OrderedDict()
        self._completed_worker_ranks: dict[str, set[int]] = {}

    @property
    def num_held_requests(self) -> int:
        return len(self._held)

    def get_held_export(self, req_id: str) -> RequestDDRExport | None:
        entry = self._held.get(req_id)
        return entry.export if entry is not None else None

    def hold_request_export(
        self,
        export: RequestDDRExport,
        *,
        pinned_blocks_by_group: dict[int, list[int]],
        scratch_blocks_by_group: dict[int, list[int]],
    ) -> RequestDDRExport:
        """Take ownership of already-pinned DDR blocks for `export.req_id`."""
        if export.req_id in self._held:
            self.release_request(export.req_id)

        while len(self._held) >= self.max_held_requests:
            oldest_req_id = next(iter(self._held))
            logger.warning(
                "SchedulerDDRBridge reached max_held_requests=%d; force-releasing "
                "oldest held request %r (enable strict_admission_backpressure to "
                "apply backpressure instead of evicting in-flight PD leases).",
                self.max_held_requests,
                oldest_req_id,
            )
            self.release_request(oldest_req_id)

        self._held[export.req_id] = _HeldRequestPins(
            export=export,
            pinned_blocks_by_group=pinned_blocks_by_group,
            scratch_blocks_by_group=scratch_blocks_by_group,
        )
        return export

    def release_request(self, req_id: str) -> bool:
        """Unpin all DDR blocks held for `req_id` after D-node transfer completes."""
        self._completed_worker_ranks.pop(req_id, None)
        entry = self._held.pop(req_id, None)
        if entry is None:
            return False
        for gid, blk_list in entry.pinned_blocks_by_group.items():
            alloc = self.ddr_index.get_allocator(gid)
            for b in blk_list:
                alloc.unpin(b)
        for gid, s_list in entry.scratch_blocks_by_group.items():
            alloc = self.ddr_index.get_allocator(gid)
            for sb in s_list:
                alloc.invalidate_and_unpin(sb)
        return True

    def release_many(self, req_ids: set[str] | list[str] | tuple[str, ...]) -> int:
        released = 0
        for rid in req_ids:
            if self.release_request(rid):
                released += 1
        return released

    def record_worker_send_completions(
        self,
        completed_by_worker: dict[int, set[str]],
        *,
        expected_workers: int = 1,
    ) -> set[str]:
        """Accumulate per-worker completion reports and release once all local workers
        report.
        """
        need = max(1, int(expected_workers))
        released: set[str] = set()
        for wk_id, req_ids in completed_by_worker.items():
            for rid in req_ids:
                if rid not in self._held:
                    continue
                done_wks = self._completed_worker_ranks.setdefault(rid, set())
                done_wks.add(int(wk_id))
                if len(done_wks) >= need and self.release_request(rid):
                    released.add(rid)
        return released

    def release_all(self) -> int:
        self._completed_worker_ranks.clear()
        all_ids = list(self._held.keys())
        return self.release_many(all_ids)


class WorkerDDRBridge:
    """Worker-side zero-copy host DRAM region exporter & NIXL DRAM adapter."""

    def __init__(
        self,
        ddr_pool: DDRStoragePool | None,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        pp_rank: int = 0,
    ) -> None:
        self.ddr_pool = ddr_pool
        self.tp_rank = int(tp_rank)
        self.tp_size = max(1, int(tp_size))
        self.pp_rank = int(pp_rank)
        self._leader_covers_tp_group: bool = False
        self._completed_send_reqs_by_worker: dict[int, set[str]] = {}
        self._nixl_reg_handle: Any = None
        self._nixl_agent_ref: Any = None

    def export_layer_regions(self) -> dict[str, DDRLayerRegionDescriptor]:
        """Export zero-copy host DRAM memory descriptors for all registered layers."""
        if self.ddr_pool is None:
            return {}
        out: dict[str, DDRLayerRegionDescriptor] = {}
        for lname, buf in self.ddr_pool.layer_buffers.items():
            out[lname] = self._describe_buffer(buf)
        return out

    @staticmethod
    def _describe_buffer(buf: DDRLayerBuffer) -> DDRLayerRegionDescriptor:
        spec = buf.spec
        raw = buf.raw_2d
        return DDRLayerRegionDescriptor(
            layer_name=spec.layer_name,
            group_id=spec.group_id,
            role=spec.role,
            base_ptr=int(raw.data_ptr()),
            total_bytes=int(raw.numel() * raw.element_size()),
            num_ddr_blocks=int(raw.shape[0]),
            ddr_block_stride_bytes=spec.ddr_block_stride_bytes,
            page_size_bytes=spec.page_size_bytes,
            unpadded_page_size_bytes=spec.unpadded_page_size_bytes,
            block_size=spec.block_size,
            tokens_per_state=spec.tokens_per_state,
            num_heads=spec.num_heads,
            num_states=spec.num_states,
            state_content_size_bytes=spec.state_content_size_bytes,
            split_scale_bytes=spec.split_scale_bytes,
            is_circular=spec.is_circular,
            shared_across_tp=buf.shared_across_tp,
            is_pinned=bool(raw.is_pinned()),
        )

    def register_with_nixl_agent(
        self,
        nixl_agent: Any,
        *,
        dram_device_id: int = 0,
        backends: Any = None,
        skip_shared_on_tp_follower: bool = False,
    ) -> Any:
        """Register deduplicated/coalesced host DDR backing buffers with NIXL
        (`DRAM`).
        """
        regions = list(self.export_layer_regions().values())
        if (
            skip_shared_on_tp_follower
            and self.tp_rank == 0
            and regions
            and all(d.shared_across_tp for d in regions)
        ):
            self._leader_covers_tp_group = True

        raw_intervals: list[tuple[int, int]] = []
        for desc in regions:
            if (
                skip_shared_on_tp_follower
                and desc.shared_across_tp
                and self.tp_rank != 0
            ):
                continue
            raw_intervals.append((desc.base_ptr, desc.base_ptr + desc.total_bytes))

        if not raw_intervals:
            self._nixl_reg_handle = None
            self._nixl_agent_ref = None
            return None

        # Sort and merge adjacent/overlapping intervals (e.g. contiguous layers
        # carved out of a single `SharedOffloadRegion` `/dev/shm` mapping).
        coalesced: list[tuple[int, int]] = []
        for start, end in sorted(set(raw_intervals)):
            if coalesced and start <= coalesced[-1][1]:
                prev_s, prev_e = coalesced[-1]
                coalesced[-1] = (prev_s, max(prev_e, end))
            else:
                coalesced.append((start, end))

        caches_data: list[tuple[int, int, int, str]] = [
            (start, end - start, int(dram_device_id), "") for start, end in coalesced
        ]
        descs = nixl_agent.get_reg_descs(caches_data, "DRAM")
        if backends is not None:
            nixl_agent.register_memory(descs, backends=backends)
        else:
            nixl_agent.register_memory(descs)
        self._nixl_reg_handle = descs
        try:
            self._nixl_agent_ref = weakref.ref(nixl_agent)
        except TypeError:
            self._nixl_agent_ref = nixl_agent
        return descs

    def deregister_from_nixl_agent(self, nixl_agent: Any = None) -> None:
        if self._nixl_reg_handle is None:
            self._nixl_agent_ref = None
            return
        agent = nixl_agent
        if agent is None and self._nixl_agent_ref is not None:
            agent = (
                self._nixl_agent_ref()
                if isinstance(self._nixl_agent_ref, weakref.ReferenceType)
                else self._nixl_agent_ref
            )
        if agent is not None:
            agent.deregister_memory(self._nixl_reg_handle)
        self._nixl_reg_handle = None
        self._nixl_agent_ref = None

    def close(self) -> None:
        """Auto-deregister any active NIXL DRAM handles before unmapping DDR."""
        self.deregister_from_nixl_agent()

    def read_request_layer_states(
        self,
        layer_name: str,
        export: RequestDDRExport,
    ) -> torch.Tensor:
        """Materialize dense `[num_heads, num_valid_states, state_bytes]` KV from P-DDR.

        Handles both standard single-plane 4D pages (`view_4d`) and DeepSeek-V4
        `fp8_ds_mla` split `(data_576B, scale_8B)` pages (`split_planes_4d`),
        returning concatenated per-state bytes across all exported logical blocks
        and any partial tail block so D-node / verification callers can inspect
        100% dense `[0 .. total_tokens)` KV directly from Host DDR.
        """
        if self.ddr_pool is None:
            raise RuntimeError("DDRStoragePool is not initialized on this worker.")
        buf = self.ddr_pool.get_layer_buffer(layer_name)
        if buf is None:
            raise KeyError(f"Layer {layer_name!r} is not registered in DDRStoragePool.")
        spec = buf.spec
        g_exp = export.groups.get(spec.group_id)
        if g_exp is None:
            return torch.empty(
                (spec.num_heads, 0, spec.state_content_size_bytes), dtype=torch.uint8
            )

        chunks: list[torch.Tensor] = []
        for _, ddr_blk in g_exp.logical_to_ddr_blocks:
            chunks.append(self._extract_page_states(buf, ddr_blk, spec.num_states))

        if (
            g_exp.partial_ddr_block is not None
            and g_exp.partial_valid_tokens > 0
            and not spec.is_circular
        ):
            valid_states = g_exp.partial_valid_tokens // spec.tokens_per_state
            if valid_states > 0:
                chunks.append(
                    self._extract_page_states(
                        buf, g_exp.partial_ddr_block, valid_states
                    )
                )

        if not chunks:
            return torch.empty(
                (spec.num_heads, 0, spec.state_content_size_bytes), dtype=torch.uint8
            )
        return torch.cat(chunks, dim=1)

    @staticmethod
    def _extract_page_states(
        buf: DDRLayerBuffer, ddr_blk: int, valid_states: int
    ) -> torch.Tensor:
        valid_s = min(valid_states, buf.spec.num_states)
        if buf.split_planes_4d:
            data_part = buf.split_planes_4d[0][ddr_blk, :, :valid_s, :]
            scale_part = buf.split_planes_4d[1][ddr_blk, :, :valid_s, :]
            return torch.cat((data_part, scale_part), dim=-1).clone()
        return buf.view_4d[ddr_blk, :, :valid_s, :].clone()

    def mark_pd_send_completed(
        self, req_id: str, *, covers_tp_group: bool | None = None
    ) -> None:
        """Record that D-node finished pulling `req_id` from this worker's DDR."""
        use_tp_group = (
            self._leader_covers_tp_group
            if covers_tp_group is None
            else bool(covers_tp_group)
        )
        if use_tp_group:
            target_workers = range(
                self.pp_rank * self.tp_size, (self.pp_rank + 1) * self.tp_size
            )
        else:
            w_id = self.pp_rank * self.tp_size + self.tp_rank
            target_workers = range(w_id, w_id + 1)
        for wk in target_workers:
            self._completed_send_reqs_by_worker.setdefault(wk, set()).add(req_id)

    def drain_completed_pd_sends_by_worker(self) -> dict[int, set[str]]:
        if not self._completed_send_reqs_by_worker:
            return {}
        out = {wk: set(s) for wk, s in self._completed_send_reqs_by_worker.items() if s}
        self._completed_send_reqs_by_worker.clear()
        return out

    def drain_completed_pd_sends(self) -> set[str]:
        merged: set[str] = set()
        for reqs in self.drain_completed_pd_sends_by_worker().values():
            merged.update(reqs)
        return merged
