# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layerwise B-room KV cache config builder (`PR-1` Layerwise Slot Reuse).

Hooks cleanly into `Platform.get_kv_cache_config_builder_cls` without modifying
any file in `vllm/v1/core/`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _get_layer_block_stride,
    _group_layers_by_spec,
    may_override_num_blocks,
    validate_kv_cache_layout,
)
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    compute_layout_strides,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from .base_gate import extract_decoder_unit_key
from .config import PrefillOffloadConfig
from .ddr_pool import OffloadGroupRole, classify_layer_role

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def color_rotated_layers(
    layer_names: Sequence[str],
    target_rooms: int,
    shared_kv_layers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, int]]:
    """Color `layer_names` into physical HBM rooms (`0 .. num_rooms - 1`).

    - Without cross-layer KV sharing, assigns `seq % min(target_rooms, N)` in
      execution order, maximizing reuse distance (`B` layers apart).
    - When a target layer `T` is referenced by one or more consumer layers `C`
      via `kv_sharing_target_layer_name` (`shared_kv_layers[C] == T`), `T`'s
      room stays pinned over `[unit(T) .. max(unit(C))]` so no intermediate
      layer overwrites `T`'s KV before its last consumer finishes reading it.
      If pinning leaves fewer than 2 rotating rooms for subsequent layers, an
      extra room is opened automatically to prevent self-overwrite or stalls.
    """
    if not layer_names:
        return 0, {}
    if target_rooms < 2:
        raise ValueError(f"target_rooms must be >= 2, got {target_rooms}")

    ordered = sorted(
        (extract_decoder_unit_key(name, idx), idx, name)
        for idx, name in enumerate(layer_names)
    )
    total = len(ordered)
    if total <= target_rooms and not shared_kv_layers:
        return total, {name: seq for seq, (_, _, name) in enumerate(ordered)}

    consumers_by_target: dict[str, list[tuple[int, int]]] = {}
    if shared_kv_layers:
        for c_idx, (consumer_name, target_name) in enumerate(
            sorted(shared_kv_layers.items())
        ):
            c_key = extract_decoder_unit_key(consumer_name, 10**6 + c_idx)
            consumers_by_target.setdefault(target_name, []).append(c_key)

    initial_rooms = min(target_rooms, total)
    room_busy_until: list[tuple[int, int]] = [(-1, -1)] * initial_rooms
    room_last_used: list[int] = [-initial_rooms + r for r in range(initial_rooms)]

    layer_to_room: dict[str, int] = {}
    for seq, (u_key, _, t_name) in enumerate(ordered):
        end_key = max([u_key, *consumers_by_target.get(t_name, ())])
        avail = [r for r, busy in enumerate(room_busy_until) if busy < u_key]
        remaining = total - seq
        has_pinned_room = any(busy > u_key for busy in room_busy_until)
        min_rotating = min(2, remaining)

        if not avail or (
            has_pinned_room
            and len(avail) < min_rotating
            and len(room_busy_until) < total
        ):
            chosen = len(room_busy_until)
            room_busy_until.append(end_key)
            room_last_used.append(seq)
        else:
            chosen = min(avail, key=lambda r: (room_last_used[r], r))
            room_busy_until[chosen] = end_key
            room_last_used[chosen] = seq

        layer_to_room[t_name] = chosen

    return len(room_busy_until), layer_to_room


@dataclass(frozen=True, slots=True)
class _PlannedSpecRegion:
    spec: KVCacheSpec
    role: OffloadGroupRole
    layer_names: list[str]
    rotated: bool
    num_slots: int  # `num_rooms` if rotated else `len(layer_names)`
    layer_to_room: dict[str, int]
    consumer_aliases: tuple[tuple[str, str], ...] = ()  # (consumer_layer, target_layer)


def _plan_group_regions(
    group: KVCacheGroup,
    pf_cfg: PrefillOffloadConfig,
    shared_kv_layers: Mapping[str, str],
) -> list[_PlannedSpecRegion]:
    regions: list[_PlannedSpecRegion] = []
    group_spec_map = group.kv_cache_specs
    group_can_rotate = (
        group.enable_kv_transfer
        and not group.host_resident
        and not is_mamba_group(group)
        and not issubclass(group.manager_cls, MambaManager)
    )
    for spec, spec_layer_names in _group_layers_by_spec(group).items():
        spec_can_rotate = group_can_rotate and isinstance(spec, AttentionSpec)
        by_role: dict[OffloadGroupRole, list[str]] = {}
        consumers_by_role: dict[OffloadGroupRole, list[tuple[str, str]]] = {}
        for lname in spec_layer_names:
            role = classify_layer_role(lname, spec, group.manager_cls, group.role)
            if lname in shared_kv_layers:
                target = shared_kv_layers[lname]
                if (
                    target not in group_spec_map
                    or target in shared_kv_layers
                    or group_spec_map[target] != spec
                ):
                    raise ValueError(
                        f"kv_sharing_map consumer {lname!r} must reference an "
                        f"unshared target layer with identical spec in its KV "
                        f"cache group, got target={target!r}."
                    )
                consumers_by_role.setdefault(role, []).append((lname, target))
                continue
            by_role.setdefault(role, []).append(lname)

        for role, role_layers in by_role.items():
            role_consumers = tuple(consumers_by_role.get(role, ()))
            target_rooms = pf_cfg.rooms_for_role(role) if spec_can_rotate else None
            if target_rooms is not None:
                num_rooms, l2r = color_rotated_layers(
                    role_layers, target_rooms, shared_kv_layers
                )
                regions.append(
                    _PlannedSpecRegion(
                        spec=spec,
                        role=role,
                        layer_names=role_layers,
                        rotated=True,
                        num_slots=num_rooms,
                        layer_to_room=l2r,
                        consumer_aliases=role_consumers,
                    )
                )
            else:
                regions.append(
                    _PlannedSpecRegion(
                        spec=spec,
                        role=role,
                        layer_names=role_layers,
                        rotated=False,
                        num_slots=len(role_layers),
                        layer_to_room={},
                        consumer_aliases=role_consumers,
                    )
                )
    return regions


def _group_bytes_per_block(
    regions: Sequence[_PlannedSpecRegion], layout: KVCacheLayout
) -> int:
    if not regions:
        return 0
    if layout.is_block_outermost:
        return sum(r.num_slots * r.spec.page_size_bytes for r in regions)
    return sum(r.num_slots * _get_layer_block_stride(r.spec) for r in regions)


class LayerwiseKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """`KVCacheConfigBuilder` compressing rotated groups from `L` layers to `B`
    rooms.
    """

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        groups = super().get_kv_cache_groups(vllm_config, layer_configs)
        if not groups or vllm_config.attention_config.hisparse_config is not None:
            return groups

        pf_cfg = PrefillOffloadConfig.from_vllm_config(vllm_config)
        if not pf_cfg.any_layerwise_reuse:
            return groups

        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        shared_kv = pf_cfg.resolve_kv_sharing_map(vllm_config)

        planned_per_group = [_plan_group_regions(g, pf_cfg, shared_kv) for g in groups]
        has_any_rotated = any(r.rotated for regs in planned_per_group for r in regs)
        if not has_any_rotated:
            return groups

        splittable_state_managers = (
            MambaManager,
            CircularBufferManager,
            SlidingWindowManager,
        )
        rotated_anchor_bytes = max(
            (
                _group_bytes_per_block(regs, layout)
                for g, regs in zip(groups, planned_per_group)
                if not g.host_resident
                and regs
                and (
                    any(r.rotated for r in regs)
                    or not issubclass(g.manager_cls, splittable_state_managers)
                    or len(g.kv_cache_specs) <= 1
                )
            ),
            default=0,
        )
        if rotated_anchor_bytes <= 0:
            return groups

        # Split oversized unrotated state groups (Mamba / CircularBuffer / SWA)
        # so their all-layer per-block footprint does not dwarf the shrunken `B`-room
        # anchor in the shared BlockPool.
        out_groups: list[KVCacheGroup] = []
        for g, regs in zip(groups, planned_per_group):
            is_state_group = issubclass(g.manager_cls, splittable_state_managers)
            if (
                not is_state_group
                or any(r.rotated for r in regs)
                or g.host_resident
                or len(g.kv_cache_specs) <= 1
            ):
                out_groups.append(g)
                continue

            g_bytes = _group_bytes_per_block(regs, layout)
            unit_sizes = {
                (
                    s.page_size_bytes
                    if layout.is_block_outermost
                    else _get_layer_block_stride(s)
                )
                for s in g.kv_cache_specs.values()
            }
            if g_bytes <= rotated_anchor_bytes or len(unit_sizes) != 1:
                out_groups.append(g)
                continue

            unit_bytes = unit_sizes.pop()
            layers_per_sub = max(1, rotated_anchor_bytes // unit_bytes)
            names = list(g.layer_names)
            num_sub = cdiv(len(names), layers_per_sub)
            if num_sub <= 1:
                out_groups.append(g)
                continue

            for sub_idx in range(num_sub):
                sub_names = names[sub_idx::num_sub]
                out_groups.append(
                    replace(
                        g,
                        kv_cache_specs={n: g.kv_cache_specs[n] for n in sub_names},
                    )
                )

        return out_groups

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        if len(kv_cache_groups) == 0:
            return KVCacheConfig(
                num_blocks=1,
                kv_cache_tensors=[],
                kv_cache_groups=kv_cache_groups,
                prefix_cache_retention_interval=(
                    vllm_config.cache_config.prefix_cache_retention_interval
                ),
            )

        if vllm_config.attention_config.hisparse_config is not None:
            return super().get_kv_cache_config_from_groups(
                vllm_config, kv_cache_groups, num_blocks
            )

        pf_cfg = PrefillOffloadConfig.from_vllm_config(vllm_config)
        if not pf_cfg.any_layerwise_reuse:
            return super().get_kv_cache_config_from_groups(
                vllm_config, kv_cache_groups, num_blocks
            )

        device_groups = [g for g in kv_cache_groups if not g.host_resident]
        if len(device_groups) != len(kv_cache_groups):
            raise ValueError(
                "LayerwiseKVCacheConfigBuilder does not support host_resident KV cache "
                "groups."
            )
        non_empty_groups = [g for g in device_groups if g.kv_cache_specs]
        if not non_empty_groups:
            return KVCacheConfig(
                num_blocks=max(1, may_override_num_blocks(vllm_config, num_blocks)),
                kv_cache_tensors=[],
                kv_cache_groups=kv_cache_groups,
                prefix_cache_retention_interval=(
                    vllm_config.cache_config.prefix_cache_retention_interval
                ),
            )

        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        validate_kv_cache_layout(layout, non_empty_groups)

        shared_kv = pf_cfg.resolve_kv_sharing_map(vllm_config)
        planned_by_group = [
            _plan_group_regions(g, pf_cfg, shared_kv) for g in device_groups
        ]

        if not layout.is_block_outermost and len(non_empty_groups) > 1:
            strides_per_group = [
                [
                    _get_layer_block_stride(reg.spec)
                    for reg in regs
                    for _ in range(reg.num_slots)
                ]
                for regs in planned_by_group
                if regs
            ]
            longest = max(strides_per_group, key=len, default=[])
            if not all(
                strides == longest[: len(strides)] for strides in strides_per_group
            ):
                raise ValueError(
                    f"Layer-outermost KV cache layout {layout.name} cannot overlay "
                    "rotated and unrotated groups with mismatched per-room block "
                    "strides; use a block-outermost layout (e.g. BLNHC or BLHNC)."
                )

        raw_bytes_per_block = max(
            (_group_bytes_per_block(regs, layout) for regs in planned_by_group),
            default=0,
        )
        assert raw_bytes_per_block > 0

        if layout.is_block_outermost:
            alignments = [
                spec.get_block_stride_alignment()
                for g in non_empty_groups
                for spec in g.kv_cache_specs.values()
            ]
            bytes_per_block = round_up(raw_bytes_per_block, math.lcm(*alignments))
            interleaved_block_stride: int | None = bytes_per_block
        else:
            bytes_per_block = raw_bytes_per_block
            interleaved_block_stride = None

        num_blocks = may_override_num_blocks(vllm_config, num_blocks)
        if num_blocks <= 0:
            num_blocks = 1
        size = bytes_per_block * num_blocks

        kv_cache_tensors: list[KVCacheTensor] = []
        for regs in planned_by_group:
            byte_offset = 0
            for reg in regs:
                spec = reg.spec
                padded_page = _get_layer_block_stride(spec)
                fixed_b_stride = interleaved_block_stride
                if fixed_b_stride is None and padded_page != spec.page_size_bytes:
                    assert layout.is_block_compact, f"{layout.name} cannot pad pages"
                    fixed_b_stride = padded_page

                num_stride_layers = 1 if reg.rotated else len(reg.layer_names)
                seg_layer_stride, block_stride, _, _, _ = compute_layout_strides(
                    spec,
                    num_blocks,
                    num_stride_layers,
                    layout,
                    fixed_strides=(None, fixed_b_stride, None, None, None),
                )
                slot_step = (
                    spec.page_size_bytes
                    if layout.is_block_outermost
                    else seg_layer_stride
                )

                if reg.rotated:
                    slot_by_target = reg.layer_to_room
                    for lname in reg.layer_names:
                        kv_cache_tensors.append(
                            KVCacheTensor(
                                size=size,
                                layers=[lname],
                                layer_stride=seg_layer_stride,
                                block_stride=block_stride,
                                offset=byte_offset + slot_by_target[lname] * slot_step,
                            )
                        )
                    num_region_slots = reg.num_slots
                else:
                    slot_by_target = {
                        lname: idx for idx, lname in enumerate(reg.layer_names)
                    }
                    kv_cache_tensors.append(
                        KVCacheTensor(
                            size=size,
                            layers=list(reg.layer_names),
                            layer_stride=seg_layer_stride,
                            block_stride=block_stride,
                            offset=byte_offset,
                        )
                    )
                    num_region_slots = len(reg.layer_names)

                for c_name, t_name in reg.consumer_aliases:
                    t_slot = slot_by_target.get(t_name)
                    if t_slot is not None:
                        kv_cache_tensors.append(
                            KVCacheTensor(
                                size=size,
                                layers=[c_name],
                                layer_stride=seg_layer_stride,
                                block_stride=block_stride,
                                offset=byte_offset + t_slot * slot_step,
                            )
                        )
                byte_offset += num_region_slots * slot_step

        if not layout.is_block_outermost:
            seg_strides: dict[int, tuple[int, int]] = {}
            for t in kv_cache_tensors:
                prev = seg_strides.get(t.offset)
                cur = (t.layer_stride, t.block_stride)
                if prev is not None and prev != cur:
                    raise ValueError(
                        f"Layer-outermost KV cache layout {layout.name} produced "
                        f"conflicting segment strides {prev} vs {cur} at offset "
                        f"{t.offset}."
                    )
                seg_strides[t.offset] = cur

        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )
