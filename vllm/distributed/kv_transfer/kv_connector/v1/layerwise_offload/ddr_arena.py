# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host DDR arena & deterministic cross-stage sizing for LayerwiseOffloadConnector."""

from __future__ import annotations

import contextlib
import ctypes
import mmap
import os
import socket
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.device_communicators.shm_broadcast import SHM_PATH
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import host_registration_ranges, pin_tensor, unpin_tensor
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.numa_utils import get_libnuma
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MultiComponentSpec,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer

from .certification import extract_decoder_unit_key
from .config import (
    DDRShareScope,
    LayerwiseOffloadConfig,
    OffloadGroupRole,
    classify_layer_role,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_MPOL_DEFAULT = 0
_MPOL_PREFERRED = 1
_MPOL_BIND = 2


@dataclass(frozen=True, slots=True)
class TPSyncContext:
    """Host-side collective hooks across a TP group for `/dev/shm` DDR sharing."""

    tp_rank: int
    tp_size: int
    engine_id: str
    dp_rank: int
    pp_rank: int
    host_id: str
    barrier: Callable[[], None]
    all_gather: Callable[[Any], list[Any]]


def _compute_local_host_id(shm_dir: str) -> str:
    host = socket.gethostname()
    ipc_ino = 0
    shm_dev = 0
    with contextlib.suppress(OSError):
        ipc_ino = os.stat("/proc/self/ns/ipc").st_ino
    with contextlib.suppress(OSError):
        shm_dev = os.stat(shm_dir).st_dev
    return f"{host}:{ipc_ino}:{shm_dev}"


def resolve_tp_sync_context(
    vllm_config: VllmConfig | None, *, shm_path: str | None = None
) -> TPSyncContext | None:
    """Build a `TPSyncContext` from vLLM's active TP CPU process group if >1 rank."""
    from vllm.distributed import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return None
    tp_grp = ps.get_tp_group()
    cpu_grp = getattr(tp_grp, "cpu_group", None)
    if tp_grp.world_size <= 1 or cpu_grp is None:
        return None
    pp_rank = ps.get_pp_group().rank_in_group if ps.get_pp_group() else 0
    p_cfg = getattr(vllm_config, "parallel_config", None) if vllm_config else None
    raw_dp_idx = getattr(p_cfg, "data_parallel_index", None) if p_cfg else None
    dp_rank = int(
        raw_dp_idx
        if raw_dp_idx is not None
        else (getattr(p_cfg, "data_parallel_rank", 0) or 0)
    )
    ktc = getattr(vllm_config, "kv_transfer_config", None) if vllm_config else None
    parent_ktc = (
        getattr(vllm_config, "_parent_kv_transfer_config", None)
        if vllm_config
        else None
    )
    raw_eid = (
        getattr(parent_ktc, "engine_id", None)
        or getattr(ktc, "engine_id", None)
        or "default"
    )
    safe_eid = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(raw_eid))

    def _barrier() -> None:
        torch.distributed.barrier(group=cpu_grp)

    def _all_gather(obj: Any) -> list[Any]:
        out: list[Any] = [None] * tp_grp.world_size
        torch.distributed.all_gather_object(out, obj, group=cpu_grp)
        return out

    return TPSyncContext(
        tp_rank=int(tp_grp.rank_in_group),
        tp_size=int(tp_grp.world_size),
        engine_id=safe_eid,
        dp_rank=dp_rank,
        pp_rank=int(pp_rank),
        host_id=_compute_local_host_id(shm_path or SHM_PATH),
        barrier=_barrier,
        all_gather=_all_gather,
    )


def _probe_platform_fn(name: str) -> Callable[..., Any] | None:
    inst_dict = getattr(current_platform, "__dict__", None)
    if isinstance(inst_dict, Mapping) and callable(fn := inst_dict.get(name)):
        return fn
    if hasattr(type(current_platform), name):
        fn = getattr(current_platform, name, None)
        return fn if callable(fn) else None
    return None


def resolve_device_numa_node(
    device: torch.device | None, vllm_config: VllmConfig | None = None
) -> int | None:
    """Resolve the local CPU NUMA node for `device` (or `None` if unavailable)."""
    if device is None or device.type == "cpu":
        return None
    vis_idx = 0
    if device.index is not None:
        vis_idx = int(device.index)
    elif hasattr(torch, "accelerator") and torch.accelerator.is_available():
        with contextlib.suppress(Exception):
            vis_idx = int(torch.accelerator.current_device_index())
    p_cfg = getattr(vllm_config, "parallel_config", None) if vllm_config else None
    log_idx = vis_idx
    assigned = (
        getattr(p_cfg, "assigned_physical_gpu_ids", None) if p_cfg is not None else None
    )
    log_to_vis = _probe_platform_fn("logical_device_id_to_visible_device_id")
    if isinstance(assigned, list | tuple) and assigned and log_to_vis is not None:
        matched: int | None = None
        for idx in range(len(assigned)):
            with contextlib.suppress(Exception):
                if int(log_to_vis(idx)) == vis_idx:
                    matched = idx
                    break
        if matched is None:
            return None
        log_idx = matched
    bind_nodes = getattr(p_cfg, "numa_bind_nodes", None) if p_cfg is not None else None
    if isinstance(bind_nodes, list | tuple) and 0 <= log_idx < len(bind_nodes):
        cand = bind_nodes[log_idx]
        if isinstance(cand, int) and not isinstance(cand, bool) and cand >= 0:
            return cand
    get_node = _probe_platform_fn("get_device_numa_node")
    if get_node is not None:
        with contextlib.suppress(Exception):
            cand = get_node(log_idx)
            if isinstance(cand, int) and not isinstance(cand, bool) and cand >= 0:
                return cand
    get_all = _probe_platform_fn("get_all_device_numa_nodes")
    if get_all is not None:
        with contextlib.suppress(Exception):
            nodes = get_all()
            if isinstance(nodes, list | tuple) and 0 <= log_idx < len(nodes):
                cand = nodes[log_idx]
                if isinstance(cand, int) and not isinstance(cand, bool) and cand >= 0:
                    return cand
    return None


@contextmanager
def bind_local_numa_mempolicy(
    numa_node: int | None, *, strict: bool = False
) -> Iterator[bool]:
    """Temporarily bind thread page allocation to `numa_node` when unbound."""
    if numa_node is None or isinstance(numa_node, bool) or numa_node < 0:
        yield False
        return
    libnuma = get_libnuma()
    if libnuma is None:
        yield False
        return
    try:
        if int(libnuma.numa_available()) < 0:
            yield False
            return
        cur_mode = ctypes.c_int(_MPOL_DEFAULT)
        ret = int(
            libnuma.get_mempolicy(
                ctypes.byref(cur_mode),
                None,
                ctypes.c_ulong(0),
                None,
                ctypes.c_ulong(0),
            )
        )
        if ret != 0:
            yield False
            return
        if cur_mode.value != _MPOL_DEFAULT:
            # Respect explicit external `numactl --membind` / `--preferred`.
            yield True
            return
    except Exception:
        yield False
        return

    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    n_ulongs = (numa_node // bits) + 2
    mask = (ctypes.c_ulong * n_ulongs)()
    mask[numa_node // bits] = 1 << (numa_node % bits)
    maxnode = ctypes.c_ulong(n_ulongs * bits)
    modes = (_MPOL_BIND, _MPOL_PREFERRED) if strict else (_MPOL_PREFERRED,)
    applied = False
    for mode in modes:
        try:
            if (
                int(
                    libnuma.set_mempolicy(
                        ctypes.c_int(mode), ctypes.byref(mask), maxnode
                    )
                )
                == 0
            ):
                applied = True
                break
        except Exception:
            continue
    try:
        yield applied
    finally:
        if applied:
            with contextlib.suppress(Exception):
                libnuma.set_mempolicy(
                    ctypes.c_int(_MPOL_DEFAULT), None, ctypes.c_ulong(0)
                )


def is_offloadable_group(group: KVCacheGroup) -> bool:
    """Return True for non-Mamba device KV groups eligible for Host DDR offload."""
    if (
        not group.kv_cache_specs
        or group.host_resident
        or not group.enable_kv_transfer
        or is_mamba_group(group)
        or issubclass(group.manager_cls, MambaManager)
    ):
        return False
    if issubclass(group.manager_cls, CircularBufferManager):
        raise ValueError("CircularBufferManager KV groups are unsupported.")
    return all(isinstance(s, AttentionSpec) for s in group.kv_cache_specs.values())


def group_required_ddr_blocks(
    group: KVCacheGroup, num_tokens: int, max_in_flight: int
) -> int:
    """Upper bound on live DDR blocks held concurrently by one request in `group`."""
    need = cdiv(num_tokens, int(group.block_size))
    cap = group.manager_cls.max_admission_blocks(
        group.manager_config, int(group.block_size), max_in_flight, num_tokens
    )
    return min(need, cap) if cap is not None else need


@dataclass(frozen=True, slots=True)
class LayerLayoutSpec:
    """Normalized logical & byte geometry for one offloaded Attention layer."""

    layer_name: str
    group_id: int
    role: OffloadGroupRole
    block_size: int
    tokens_per_state: int
    num_heads: int
    num_states: int
    state_bytes: int
    unpadded_page_bytes: int
    page_size_bytes: int
    dtype: torch.dtype
    kv_head_major_slots: bool = False


@dataclass(frozen=True, slots=True)
class OffloadGroupLayout:
    """Deterministic group metadata shared between Scheduler and Worker."""

    cpu_group_idx: int
    gpu_group_idx: int
    role: OffloadGroupRole
    block_size: int
    prefix_cacheable: bool
    page_size_bytes: int
    layer_specs: dict[str, LayerLayoutSpec]
    tp_replicated: bool = False


@dataclass(frozen=True, slots=True)
class DDRSizingPlan:
    """Cross-rank deterministic DDR block count & per-group layout."""

    num_ddr_blocks: int
    row_stride_bytes: int
    has_unoffloaded_mamba: bool
    groups: tuple[OffloadGroupLayout, ...]


def _build_layer_layout_spec(
    layer_name: str, group_id: int, group: KVCacheGroup, spec: AttentionSpec
) -> LayerLayoutSpec:
    if isinstance(spec, MultiComponentSpec):
        raise ValueError(f"Unsupported MultiComponentSpec on {layer_name!r}.")
    tps_raw = spec.tokens_per_state
    tps = int(tps_raw)
    if tps != tps_raw or tps <= 0 or spec.block_size % tps != 0:
        raise ValueError(f"Invalid tokens_per_state={tps_raw!r} on {layer_name!r}.")
    num_states = spec.num_states
    num_heads = int(getattr(spec, "num_heads", None) or spec.num_kv_heads)
    page_bytes = int(spec.page_size_bytes)
    head_v = int(getattr(spec, "head_size_v", None) or spec.head_size)
    elem_bytes = torch.empty((), dtype=spec.dtype).element_size()
    real_unpadded = int(getattr(spec, "real_page_size_bytes", page_bytes))
    denom = max(1, num_heads * num_states)
    if real_unpadded % denom == 0:
        state_bytes, unpadded = real_unpadded // denom, real_unpadded
    else:
        state_bytes = (int(spec.head_size) + head_v) * elem_bytes
        unpadded = num_heads * num_states * state_bytes
    if unpadded > page_bytes:
        raise ValueError(f"Invalid page geometry on {layer_name!r}.")
    return LayerLayoutSpec(
        layer_name=layer_name,
        group_id=group_id,
        role=classify_layer_role(layer_name, spec, group.manager_cls, group.role),
        block_size=int(spec.block_size),
        tokens_per_state=tps,
        num_heads=num_heads,
        num_states=num_states,
        state_bytes=state_bytes,
        unpadded_page_bytes=unpadded,
        page_size_bytes=page_bytes,
        dtype=spec.dtype,
        kv_head_major_slots=bool(getattr(spec, "kv_head_major_slots", False)),
    )


def compute_ddr_sizing(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    cfg: LayerwiseOffloadConfig,
    *,
    stage_layers: frozenset[str] | None = None,
) -> DDRSizingPlan:
    """Compute identical `num_ddr_blocks` across Scheduler and all TP/PP Workers."""
    global_groups = tuple(
        kv_cache_config.global_kv_cache_groups or kv_cache_config.kv_cache_groups
    )
    has_mamba = any(
        is_mamba_group(g) or issubclass(g.manager_cls, MambaManager)
        for g in global_groups
        if g.kv_cache_specs
    )
    stages = (
        tuple(s.layers for s in kv_cache_config.pipeline_stages)
        if kv_cache_config.pipeline_stages
        else (frozenset(lname for g in global_groups for lname in g.kv_cache_specs),)
    )

    def _stage_stride(layers_filter: frozenset[str]) -> int:
        max_row = max(
            (
                sum(int(s.page_size_bytes) for s in proj.kv_cache_specs.values())
                for g in global_groups
                if is_offloadable_group(proj := g.for_layers(layers_filter))
            ),
            default=0,
        )
        return round_up(max(max_row, 1), mmap.PAGESIZE)

    max_stage_stride = max((_stage_stride(st) for st in stages), default=mmap.PAGESIZE)
    offload_global = [g for g in global_groups if is_offloadable_group(g)]
    if cfg.num_ddr_blocks is not None:
        num_ddr_blocks = int(cfg.num_ddr_blocks)
    else:
        null_bytes = (
            max_stage_stride
            if getattr(cfg, "has_nixl_dram_export_sibling", False)
            else 0
        )
        usable_bytes = max(0, int(cfg.ddr_capacity_bytes) - null_bytes)
        raw_blocks = usable_bytes // max(1, max_stage_stride)
        if offload_global and raw_blocks < 1:
            raise ValueError(
                f"ddr_capacity_bytes={cfg.ddr_capacity_bytes} < 1 usable DDR block row "
                f"({max_stage_stride} bytes + {null_bytes} reserved null-row bytes)."
            )
        num_ddr_blocks = max(1, raw_blocks)

    model_cfg = getattr(vllm_config, "model_config", None)
    max_model_len = int(getattr(model_cfg, "max_model_len", 0) or 0)
    if cfg.strict_admission_backpressure and offload_global and max_model_len > 0:
        is_gen = getattr(model_cfg, "runner_type", "generate") == "generate"
        max_kv = max(1, max_model_len - 1) if is_gen else max_model_len
        sched_cfg = getattr(vllm_config, "scheduler_config", None)
        max_if = int(
            getattr(vllm_config, "max_in_flight_tokens", 0)
            or getattr(sched_cfg, "max_num_batched_tokens", 0)
            or max_kv
        )
        min_blks = sum(
            group_required_ddr_blocks(g, max_kv, max_if) for g in offload_global
        )
        if num_ddr_blocks < min_blks:
            raise ValueError(
                f"max_model_len={max_model_len} requires {min_blks} DDR blocks, "
                f"exceeding num_ddr_blocks={num_ddr_blocks}."
            )

    local_groups: list[OffloadGroupLayout] = []
    local_max_row = 0
    for g_idx, g in enumerate(global_groups):
        proj = g.for_layers(stage_layers) if stage_layers is not None else g
        if not is_offloadable_group(proj):
            continue
        ordered = [
            n
            for _, _, n in sorted(
                (extract_decoder_unit_key(n, i), i, n)
                for i, n in enumerate(proj.kv_cache_specs)
            )
        ]
        specs_map = {
            lname: _build_layer_layout_spec(
                lname,
                g_idx,
                proj,
                proj.kv_cache_specs[lname],  # type: ignore[arg-type]
            )
            for lname in ordered
        }
        roles = {s.role for s in specs_map.values()}
        g_bytes = sum(s.page_size_bytes for s in specs_map.values())
        local_max_row = max(local_max_row, g_bytes)
        tp_rep = bool(proj.kv_cache_specs) and all(
            isinstance(s, AttentionSpec)
            and s.max_tp_shards == 1
            and s.tokens_per_state == 1
            for s in proj.kv_cache_specs.values()
        )
        local_groups.append(
            OffloadGroupLayout(
                cpu_group_idx=len(local_groups),
                gpu_group_idx=g_idx,
                role=next(iter(roles)) if len(roles) == 1 else OffloadGroupRole.MAIN,
                block_size=proj.block_size,
                prefix_cacheable=proj.prefix_cacheable,
                page_size_bytes=g_bytes,
                layer_specs=specs_map,
                tp_replicated=tp_rep,
            )
        )

    return DDRSizingPlan(
        num_ddr_blocks=num_ddr_blocks,
        row_stride_bytes=round_up(max(local_max_row, 1), mmap.PAGESIZE),
        has_unoffloaded_mamba=has_mamba,
        groups=tuple(local_groups),
    )


@dataclass(slots=True)
class DDRLayerBuffer:
    """Host DDR views for one logical Attention layer (`0 .. num_ddr_blocks - 1`)."""

    spec: LayerLayoutSpec
    page_view_2d: torch.Tensor
    view_4d: torch.Tensor
    export_view: torch.Tensor = field(default=None)  # type: ignore[assignment]
    is_host_pinned: bool = field(default=False, kw_only=True)
    pinned_host_ptrs: tuple[int, ...] = field(default=(), kw_only=True)
    shared_across_ranks: bool = field(default=False, kw_only=True)
    is_d2h_writer: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if self.export_view is None:
            self.export_view = self.page_view_2d


def _pin_host_buffer(
    buf_i8: torch.Tensor,
    total_bytes: int,
    num_blocks: int,
    page_size: int,
) -> list[torch.Tensor]:
    if not PIN_MEMORY or total_bytes <= 0:
        return []
    registered: list[torch.Tensor] = []
    try:
        for start, end in host_registration_ranges(
            [total_bytes],
            num_blocks,
            buf_i8.nbytes,
            page_size=page_size,
        ):
            sub = buf_i8[start:end]
            pin_tensor(sub)
            registered.append(sub)
    except Exception:
        while registered:
            sub = registered.pop()
            unpin_tensor(sub)
            del sub
        raise
    return registered


class DDRArena:
    """Unified Host DDR backing storage overlaying all offloaded KV groups."""

    def __init__(
        self,
        plan: DDRSizingPlan,
        cfg: LayerwiseOffloadConfig,
        gpu_caches: Mapping[str, torch.Tensor],
        *,
        reserve_export_null_row: bool = False,
        token_major: bool = False,
        device: torch.device | None = None,
        vllm_config: VllmConfig | None = None,
        tp_sync: TPSyncContext | None = None,
    ) -> None:
        self.plan = plan
        self.cfg = cfg
        self.num_ddr_blocks = plan.num_ddr_blocks
        self.row_stride = plan.row_stride_bytes
        self._reserve_export_null_row = bool(
            reserve_export_null_row
            or getattr(cfg, "has_nixl_dram_export_sibling", False)
        )
        self.num_export_blocks = self.num_ddr_blocks + (
            1 if self._reserve_export_null_row else 0
        )
        self._data_row_offset = self.row_stride if self._reserve_export_null_row else 0
        self.total_bytes = self.num_export_blocks * self.row_stride

        self._pinned_ranges: list[torch.Tensor] = []
        self.is_host_pinned: bool = False
        self.layers: dict[str, DDRLayerBuffer] = {}
        self.numa_node: int | None = resolve_device_numa_node(device, vllm_config)
        self.numa_policy_applied: bool = False
        self._shared_region: SharedOffloadRegion | None = None
        self._shared_backing_u8: torch.Tensor | None = None
        self._shared_pinned_ptrs: tuple[int, ...] = ()
        self._backing_u8: torch.Tensor | None = None
        self._tp_sync: TPSyncContext | None = None
        self.shared_cohort_ranks: tuple[int, ...] = ()
        self.is_shared_writer: bool = True
        self._tp_collective_shared_active: bool = False
        self._tp_collective_shared_group_ids: frozenset[int] = frozenset()

        active_groups = [
            g for g in plan.groups if any(n in gpu_caches for n in g.layer_specs)
        ]
        rep_groups = [g for g in active_groups if g.tp_replicated]
        shared_groups_done: set[int] = set()

        if (
            cfg.share_tp_replicated_ddr
            and rep_groups
            and tp_sync is not None
            and tp_sync.tp_size > 1
        ):
            sh_stride = round_up(
                max(g.page_size_bytes for g in rep_groups), mmap.PAGESIZE
            )
            sh_data_offset = sh_stride if self._reserve_export_null_row else 0
            sh_bytes = self.num_export_blocks * sh_stride
            if self._try_init_shared_backing(
                rep_groups, sh_stride, sh_bytes, self.num_export_blocks, tp_sync
            ):
                assert self._shared_backing_u8 is not None
                for grp in rep_groups:
                    shared_groups_done.add(grp.gpu_group_idx)
                    self._bind_group_layers(
                        grp,
                        self._shared_backing_u8,
                        sh_stride,
                        sh_data_offset,
                        gpu_caches,
                        token_major=token_major,
                        is_pinned=self._shared_is_pinned,
                        pinned_ptrs=self._shared_pinned_ptrs,
                        shared_across_ranks=len(self.shared_cohort_ranks) > 1,
                        is_d2h_writer=self.is_shared_writer,
                    )

        priv_groups = [
            g for g in active_groups if g.gpu_group_idx not in shared_groups_done
        ]
        if priv_groups or not active_groups:
            priv_stride = (
                self.row_stride
                if not shared_groups_done
                else round_up(
                    max(g.page_size_bytes for g in priv_groups), mmap.PAGESIZE
                )
            )
            priv_data_offset = priv_stride if self._reserve_export_null_row else 0
            priv_bytes = self.num_export_blocks * priv_stride
            policy_node = self.numa_node if cfg.bind_local_numa else None
            try:
                with bind_local_numa_mempolicy(
                    policy_node, strict=cfg.numa_bind_strict
                ) as bound:
                    self.numa_policy_applied = self.numa_policy_applied or bound
                    if hasattr(mmap, "MADV_DONTFORK"):
                        buf_i8 = alloc_host_buffer(priv_bytes, cfg.cpu_hugepage_size)
                    else:
                        aligned = round_up(
                            max(priv_bytes, 1), cfg.cpu_hugepage_size or mmap.PAGESIZE
                        )
                        buf_i8 = torch.zeros(aligned, dtype=torch.int8, device="cpu")
                priv_pinned = _pin_host_buffer(
                    buf_i8,
                    priv_bytes,
                    self.num_export_blocks,
                    cfg.cpu_hugepage_size or mmap.PAGESIZE,
                )
            except Exception:
                self.close()
                raise
            self._pinned_ranges.extend(priv_pinned)
            priv_pinned_ptrs = tuple(int(sub.data_ptr()) for sub in priv_pinned)
            priv_is_pinned = bool(priv_pinned)
            self.is_host_pinned = self.is_host_pinned or priv_is_pinned
            self._backing_u8 = buf_i8.view(torch.uint8)
            if self._reserve_export_null_row and priv_stride > 0:
                self._backing_u8[:priv_stride].zero_()
            for grp in priv_groups:
                self._bind_group_layers(
                    grp,
                    self._backing_u8,
                    priv_stride,
                    priv_data_offset,
                    gpu_caches,
                    token_major=token_major,
                    is_pinned=priv_is_pinned,
                    pinned_ptrs=priv_pinned_ptrs,
                    shared_across_ranks=False,
                    is_d2h_writer=True,
                )

    def _try_init_shared_backing(
        self,
        rep_groups: list[OffloadGroupLayout],
        sh_stride: int,
        sh_bytes: int,
        num_blocks: int,
        tp_sync: TPSyncContext,
    ) -> bool:
        scope_key = (
            (self.numa_node if self.numa_node is not None else (-2 - tp_sync.tp_rank))
            if self.cfg.ddr_share_scope == DDRShareScope.NUMA
            else -1
        )
        gathered = tp_sync.all_gather((tp_sync.host_id, scope_key, tp_sync.tp_rank))
        cohorts: dict[tuple[str, int], list[int]] = {}
        for h_id, s_key, r_id in gathered:
            cohorts.setdefault((str(h_id), int(s_key)), []).append(int(r_id))
        for lst in cohorts.values():
            lst.sort()
        if not any(len(c) > 1 for c in cohorts.values()):
            return False

        my_cohort = cohorts[(tp_sync.host_id, scope_key)]
        region: SharedOffloadRegion | None = None
        local_ok = False
        local_err: str | None = None
        shm_dir = self.cfg.shm_path or SHM_PATH
        policy_node = self.numa_node if self.cfg.bind_local_numa else None
        try:
            if len(my_cohort) > 1:
                leader = my_cohort[0]
                c_idx = my_cohort.index(tp_sync.tp_rank)
                s_tag = f"n{scope_key}" if scope_key >= 0 else "tp"
                m_path = os.path.join(
                    shm_dir,
                    f"vllm_lw_{tp_sync.engine_id}_dp{tp_sync.dp_rank}"
                    f"_pp{tp_sync.pp_rank}_{s_tag}_r{leader}.mmap",
                )
                with bind_local_numa_mempolicy(
                    policy_node, strict=self.cfg.numa_bind_strict
                ) as bound:
                    self.numa_policy_applied = self.numa_policy_applied or bound
                    region = SharedOffloadRegion(
                        engine_id=tp_sync.engine_id,
                        num_chunks=1,
                        rank=None,
                        kv_bytes_per_chunk=sh_bytes,
                        cpu_page_size=sh_bytes,
                        barrier=tp_sync.barrier,
                        populate_shard=(c_idx, len(my_cohort)),
                        num_segments=1,
                        mmap_path=m_path,
                    )
            else:
                # Asymmetric singleton cohort: match the 2 collective barriers.
                tp_sync.barrier()
                tp_sync.barrier()
            local_ok = True
        except Exception as exc:
            local_err = str(exc)

        if not all(tp_sync.all_gather(local_ok)):
            if region is not None:
                with contextlib.suppress(Exception):
                    region.cleanup()
            logger.warning(
                "Shared DDR /dev/shm region unavailable across TP group (%s); "
                "falling back uniformly to private NUMA-local DDR buffers.",
                local_err or "peer rank failed",
            )
            return False

        sh_buf_i8: torch.Tensor | None = None
        sh_pinned: list[torch.Tensor] = []
        pin_ok = True
        if region is not None:
            sh_buf_i8 = region.base_tensor[:sh_bytes]
            try:
                sh_pinned = _pin_host_buffer(
                    sh_buf_i8, sh_bytes, num_blocks, mmap.PAGESIZE
                )
            except Exception as exc:
                pin_ok = False
                local_err = str(exc)
            if (
                pin_ok
                and self._reserve_export_null_row
                and sh_stride > 0
                and tp_sync.tp_rank == my_cohort[0]
            ):
                sh_buf_i8[:sh_stride].zero_()

        if not all(tp_sync.all_gather(pin_ok)):
            sh_buf_i8 = None
            while sh_pinned:
                sub = sh_pinned.pop()
                with contextlib.suppress(Exception):
                    unpin_tensor(sub)
                del sub
            if region is not None:
                with contextlib.suppress(Exception):
                    region.cleanup()
            logger.warning(
                "Failed to pin shared /dev/shm DDR region (%s); "
                "falling back uniformly to private DDR buffers.",
                local_err or "peer rank pin failed",
            )
            return False

        self._tp_sync = tp_sync
        self._tp_collective_shared_active = True
        self._tp_collective_shared_group_ids = frozenset(
            g.gpu_group_idx for g in rep_groups
        )
        self.shared_cohort_ranks = tuple(my_cohort)
        if region is None or sh_buf_i8 is None:
            self._shared_is_pinned = False
            self._shared_pinned_ptrs = ()
            return False

        self._pinned_ranges.extend(sh_pinned)
        self._shared_pinned_ptrs = tuple(int(sub.data_ptr()) for sub in sh_pinned)
        self._shared_is_pinned = bool(sh_pinned)
        self.is_host_pinned = self.is_host_pinned or self._shared_is_pinned
        self._shared_region = region
        self._shared_backing_u8 = sh_buf_i8.view(torch.uint8)
        self.is_shared_writer = tp_sync.tp_rank == my_cohort[0]
        return True

    def _bind_group_layers(
        self,
        grp: OffloadGroupLayout,
        backing_u8: torch.Tensor,
        row_stride: int,
        data_row_offset: int,
        gpu_caches: Mapping[str, torch.Tensor],
        *,
        token_major: bool,
        is_pinned: bool,
        pinned_ptrs: tuple[int, ...],
        shared_across_ranks: bool,
        is_d2h_writer: bool,
    ) -> None:
        cur_off = 0
        for lname, lspec in grp.layer_specs.items():
            if lname in gpu_caches:
                page_2d = torch.as_strided(
                    backing_u8,
                    size=(self.num_ddr_blocks, lspec.page_size_bytes),
                    stride=(row_stride, 1),
                    storage_offset=data_row_offset + cur_off,
                )
                view_4d = torch.as_strided(
                    backing_u8,
                    size=(
                        self.num_ddr_blocks,
                        lspec.num_heads,
                        lspec.num_states,
                        lspec.state_bytes,
                    ),
                    stride=(
                        row_stride,
                        lspec.num_states * lspec.state_bytes,
                        lspec.state_bytes,
                        1,
                    ),
                    storage_offset=data_row_offset + cur_off,
                )
                export_view = _build_matching_export_view(
                    backing_u8,
                    cur_off,
                    self.num_export_blocks,
                    row_stride,
                    lspec,
                    gpu_caches[lname],
                    token_major=token_major,
                )
                self.layers[lname] = DDRLayerBuffer(
                    spec=lspec,
                    page_view_2d=page_2d,
                    view_4d=view_4d,
                    export_view=export_view,
                    is_host_pinned=is_pinned,
                    pinned_host_ptrs=pinned_ptrs,
                    shared_across_ranks=shared_across_ranks,
                    is_d2h_writer=is_d2h_writer,
                )
            cur_off += lspec.page_size_bytes

    @property
    def has_collective_shared_groups(self) -> bool:
        return self._tp_collective_shared_active

    def has_collective_shared_saves(self, group_saves: Mapping[int, Any]) -> bool:
        if not self._tp_collective_shared_active:
            return False
        return any(
            gid in self._tp_collective_shared_group_ids and not sp.is_empty
            for gid, sp in group_saves.items()
        )

    def sync_shared_step(self) -> None:
        if self._tp_collective_shared_active and self._tp_sync is not None:
            self._tp_sync.barrier()

    def close(self) -> None:
        """Drop all tensor views before unpinning and closing `/dev/shm` mappings."""
        self.layers.clear()
        self._backing_u8 = None
        self._shared_backing_u8 = None
        self.is_host_pinned = False
        while self._pinned_ranges:
            sub = self._pinned_ranges.pop()
            try:
                unpin_tensor(sub)
            except RuntimeError as exc:
                logger.warning("Failed to unpin DDR host buffer range: %s", exc)
            del sub
        if self._shared_region is not None:
            self._shared_region.cleanup()
            self._shared_region = None
        self._tp_sync = None
        self._tp_collective_shared_active = False
        self._tp_collective_shared_group_ids = frozenset()


def _build_matching_export_view(
    backing_u8: torch.Tensor,
    byte_offset: int,
    num_export_blocks: int,
    row_stride_bytes: int,
    spec: LayerLayoutSpec,
    gpu_tensor: torch.Tensor,
    *,
    token_major: bool = False,
) -> torch.Tensor:
    """Build a zero-copy CPU DRAM view matching `gpu_tensor` for NIXL registration."""
    elem_size = gpu_tensor.element_size()
    if byte_offset % elem_size == 0 and row_stride_bytes % elem_size == 0:
        typed_raw = torch.empty(0, dtype=gpu_tensor.dtype, device="cpu").set_(
            backing_u8.untyped_storage()
        )
        if gpu_tensor.ndim in (2, 3, 4):
            norm_t = gpu_tensor
            if (
                norm_t.ndim == 4
                and norm_t.shape[2] == spec.num_heads
                and 0 < norm_t.shape[1] <= spec.num_states
                and spec.num_states % norm_t.shape[1] == 0
                and (
                    norm_t.shape[1] != spec.num_heads
                    or (token_major and norm_t.stride(1) >= norm_t.stride(2))
                )
            ):
                norm_t = norm_t.transpose(1, 2)
            sub_shape = norm_t.shape[1:]
            sub_strides = norm_t.stride()[1:]
            max_span = (
                sum(
                    (dim - 1) * st for dim, st in zip(sub_shape, sub_strides) if dim > 0
                )
                + 1
            )
            if max_span * elem_size <= spec.page_size_bytes:
                return torch.as_strided(
                    typed_raw,
                    size=(num_export_blocks, *sub_shape),
                    stride=(row_stride_bytes // elem_size, *sub_strides),
                    storage_offset=byte_offset // elem_size,
                )
        elif gpu_tensor.ndim == 5 and spec.state_bytes % elem_size == 0:
            c_elem = spec.state_bytes // elem_size
            return torch.as_strided(
                typed_raw,
                size=(num_export_blocks, spec.num_heads, spec.num_states, c_elem),
                stride=(
                    row_stride_bytes // elem_size,
                    spec.num_states * c_elem,
                    c_elem,
                    1,
                ),
                storage_offset=byte_offset // elem_size,
            )
    return torch.as_strided(
        backing_u8,
        size=(num_export_blocks, spec.page_size_bytes),
        stride=(row_stride_bytes, 1),
        storage_offset=byte_offset,
    )
