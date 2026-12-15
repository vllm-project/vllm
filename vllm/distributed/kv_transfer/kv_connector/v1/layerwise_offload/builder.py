# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layerwise B-room KV cache config builder (`LayerwiseKVCacheConfigBuilder`)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _get_layer_block_stride,
    _group_layers_by_spec,
    validate_kv_cache_layout,
)
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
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

from .certification import extract_decoder_unit_key
from .config import LayerwiseOffloadConfig, OffloadGroupRole, classify_layer_role

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def color_rotated_layers(
    layer_names: Sequence[str],
    target_rooms: int,
    shared_kv_layers: Mapping[str, str] | None = None,
    independent_layers: Sequence[int] = (),
) -> tuple[int, dict[str, int]]:
    """Color `layer_names` into physical HBM rooms (`0 .. num_rooms - 1`)."""
    if not layer_names:
        return 0, {}
    if target_rooms < 2:
        raise ValueError(f"target_rooms must be >= 2, got {target_rooms}")

    ordered = sorted(
        (extract_decoder_unit_key(name, idx), idx, name)
        for idx, name in enumerate(layer_names)
    )
    indep_set = set(independent_layers)
    rotating = [item for item in ordered if item[0][0] not in indep_set]
    indep = [item for item in ordered if item[0][0] in indep_set]

    layer_to_room = {name: i for i, (_, _, name) in enumerate(indep)}
    base_room = len(indep)
    if not rotating:
        return base_room, layer_to_room

    total_rot = len(rotating)
    if total_rot <= target_rooms and not shared_kv_layers:
        for seq, (_, _, name) in enumerate(rotating):
            layer_to_room[name] = base_room + seq
        return base_room + total_rot, layer_to_room

    consumers_by_target: dict[str, list[tuple[int, int]]] = {}
    for c_idx, (c_name, t_name) in enumerate(sorted((shared_kv_layers or {}).items())):
        consumers_by_target.setdefault(t_name, []).append(
            extract_decoder_unit_key(c_name, 10**6 + c_idx)
        )

    init_rooms = min(target_rooms, total_rot)
    room_busy_until: list[tuple[int, int]] = [(-1, -1)] * init_rooms
    room_last_used: list[int] = [-init_rooms + r for r in range(init_rooms)]

    for seq, (u_key, _, t_name) in enumerate(rotating):
        end_key = max([u_key, *consumers_by_target.get(t_name, ())])
        avail = [r for r, busy in enumerate(room_busy_until) if busy < u_key]
        has_pinned = any(busy > u_key for busy in room_busy_until)
        min_rot = min(2, total_rot - seq)
        if not avail or (
            has_pinned and len(avail) < min_rot and len(room_busy_until) < total_rot
        ):
            chosen = len(room_busy_until)
            room_busy_until.append(end_key)
            room_last_used.append(seq)
        else:
            chosen = min(avail, key=lambda r: (room_last_used[r], r))
            room_busy_until[chosen] = end_key
            room_last_used[chosen] = seq
        layer_to_room[t_name] = base_room + chosen

    return base_room + len(room_busy_until), layer_to_room


def resolve_shared_kv_layers(
    vllm_config: VllmConfig,
    cfg: LayerwiseOffloadConfig,
    *,
    layer_configs: Mapping[str, KVCacheLayerConfig] | None = None,
    groups: Sequence[KVCacheGroup] | None = None,
    attn_layers: Mapping[str, Any] | None = None,
    kv_caches: Mapping[str, torch.Tensor] | None = None,
    groups_are_global: bool | None = None,
) -> dict[str, str]:
    """Collect and validate `consumer -> target` YOCO KV-sharing edges."""
    p_cfg = getattr(vllm_config, "parallel_config", None)
    pp_size = int(getattr(p_cfg, "pipeline_parallel_size", 1) or 1)
    full_scope = (
        (pp_size <= 1) if groups_are_global is None else bool(groups_are_global)
    )
    live = (
        attn_layers
        if attn_layers is not None
        else get_layers_from_vllm_config(
            vllm_config, cast(type[Any], AttentionLayerBase)
        )
    )
    auth: dict[str, str] = {
        lname: tgt
        for lname, mod in live.items()
        if (tgt := getattr(mod, "kv_sharing_target_layer_name", None))
    }
    if layer_configs:
        for target, lc in layer_configs.items():
            for consumer in getattr(lc, "shared_by_layers", ()):
                auth[consumer] = target
    if groups:
        for g in groups:
            auth.update(getattr(g, "shared_kv_layers", {}))

    stage_targets: set[str] = set()
    if layer_configs:
        stage_targets.update(layer_configs)
    if groups:
        for g in groups:
            stage_targets.update(g.kv_cache_specs)
    if kv_caches:
        stage_targets.update(kv_caches)

    shared = dict(auth)
    for c_name, t_name in cfg.kv_sharing_map.items():
        if c_name == t_name or t_name in auth or t_name in cfg.kv_sharing_map:
            raise ValueError(
                f"kv_sharing_map[{c_name!r}] = {t_name!r} must target an unshared "
                "layer."
            )
        if live:
            if c_name in live and (
                t_name not in live
                or (kv_caches and t_name not in kv_caches)
                or (not full_scope and stage_targets and t_name not in stage_targets)
            ):
                raise ValueError(
                    f"kv_sharing_map[{c_name!r}] = {t_name!r} crosses PP stages or "
                    "targets missing layer."
                )
            if (t_name in live or pp_size <= 1) and c_name not in live:
                raise ValueError(
                    f"kv_sharing_map[{c_name!r}] = {t_name!r} has unknown consumer."
                )
            if c_name in live and (
                getattr(live[c_name], "kv_sharing_target_layer_name", None) != t_name
            ):
                raise ValueError(
                    f"kv_sharing_map[{c_name!r}] = {t_name!r} contradicts model layer."
                )
        if not full_scope and stage_targets and t_name not in stage_targets:
            continue
        if c_name in auth and auth[c_name] != t_name:
            raise ValueError(
                f"kv_sharing_map[{c_name!r}] = {t_name!r} contradicts {auth[c_name]!r}."
            )
        if (layer_configs and c_name in layer_configs) or (
            c_name not in auth
            and groups
            and any(c_name in g.kv_cache_specs for g in groups)
        ):
            raise ValueError(
                f"kv_sharing_map[{c_name!r}] = {t_name!r} marks independent layer "
                "as shared consumer."
            )
        if full_scope and stage_targets and t_name not in stage_targets:
            raise ValueError(
                f"kv_sharing_map[{c_name!r}] = {t_name!r} targets unknown {t_name!r}."
            )
        if (
            kv_caches
            and c_name in kv_caches
            and t_name in kv_caches
            and kv_caches[c_name].data_ptr() != kv_caches[t_name].data_ptr()
        ):
            raise ValueError(
                f"kv_sharing_map[{c_name!r}] = {t_name!r} contradicts bound tensors."
            )
        shared[c_name] = t_name
    return shared


@dataclass(frozen=True, slots=True)
class _PlannedSpecRegion:
    spec: KVCacheSpec
    role: OffloadGroupRole
    layer_names: list[str]
    rotated: bool
    num_slots: int
    layer_to_room: dict[str, int]


def _plan_group_regions(
    group: KVCacheGroup,
    cfg: LayerwiseOffloadConfig,
    shared_kv_layers: Mapping[str, str],
) -> list[_PlannedSpecRegion]:
    if (
        group.enable_kv_transfer
        and not group.host_resident
        and issubclass(group.manager_cls, CircularBufferManager)
    ):
        raise ValueError(
            "LayerwiseOffloadConnector does not support CircularBufferManager groups."
        )
    group_can_rotate = (
        group.enable_kv_transfer
        and not group.host_resident
        and not is_mamba_group(group)
        and not issubclass(group.manager_cls, MambaManager)
    )
    regions: list[_PlannedSpecRegion] = []
    group_specs = group.kv_cache_specs
    for spec, spec_layers in _group_layers_by_spec(group).items():
        spec_can_rotate = group_can_rotate and isinstance(spec, AttentionSpec)
        by_role: dict[OffloadGroupRole, list[str]] = {}
        for lname in spec_layers:
            if lname in shared_kv_layers:
                tgt = shared_kv_layers[lname]
                if (
                    tgt not in group_specs
                    or tgt in shared_kv_layers
                    or group_specs[tgt] != spec
                ):
                    raise ValueError(
                        f"Shared consumer {lname!r} has invalid target {tgt!r}."
                    )
                continue
            role = classify_layer_role(lname, spec, group.manager_cls, group.role)
            by_role.setdefault(role, []).append(lname)

        for role, role_layers in by_role.items():
            target_rooms = cfg.rooms_for_role(role) if spec_can_rotate else None
            if target_rooms is not None:
                num_rooms, l2r = color_rotated_layers(
                    role_layers,
                    target_rooms,
                    shared_kv_layers=shared_kv_layers,
                    independent_layers=cfg.independent_layers,
                )
                regions.append(
                    _PlannedSpecRegion(spec, role, role_layers, True, num_rooms, l2r)
                )
            else:
                regions.append(
                    _PlannedSpecRegion(
                        spec, role, role_layers, False, len(role_layers), {}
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
    """`KVCacheConfigBuilder` compressing rotated groups from `L` layers to `B`."""

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        groups = super().get_kv_cache_groups(vllm_config, layer_configs)
        if not groups or vllm_config.attention_config.hisparse_config is not None:
            return groups
        cfg = LayerwiseOffloadConfig.from_vllm_config(vllm_config)
        if not cfg.any_layerwise_reuse:
            return groups

        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        pp_size = int(
            getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) or 1
        )
        live = get_layers_from_vllm_config(
            vllm_config, cast(type[Any], AttentionLayerBase)
        )
        is_global = (
            pp_size <= 1 or not live or not set(layer_configs).issubset(set(live))
        )
        shared_kv = resolve_shared_kv_layers(
            vllm_config,
            cfg,
            layer_configs=layer_configs,
            groups=groups,
            attn_layers=live,
            groups_are_global=is_global,
        )
        planned = [_plan_group_regions(g, cfg, shared_kv) for g in groups]
        if not any(r.rotated for regs in planned for r in regs):
            return groups

        splittable = () if cfg.has_nixl_dram_export_sibling else (MambaManager,)
        anchor_bytes = max(
            (
                _group_bytes_per_block(regs, layout)
                for g, regs in zip(groups, planned)
                if not g.host_resident
                and regs
                and (
                    any(r.rotated for r in regs)
                    or not issubclass(g.manager_cls, splittable)
                    or len(g.kv_cache_specs) <= 1
                )
            ),
            default=0,
        )
        if anchor_bytes <= 0:
            return groups

        out_groups: list[KVCacheGroup] = []
        for g, regs in zip(groups, planned):
            if (
                not issubclass(g.manager_cls, splittable)
                or any(r.rotated for r in regs)
                or g.host_resident
                or len(g.kv_cache_specs) <= 1
            ):
                out_groups.append(g)
                continue
            g_bytes = _group_bytes_per_block(regs, layout)
            unit_sizes = {
                s.page_size_bytes
                if layout.is_block_outermost
                else _get_layer_block_stride(s)
                for s in g.kv_cache_specs.values()
            }
            if g_bytes <= anchor_bytes or len(unit_sizes) != 1:
                out_groups.append(g)
                continue
            layers_per_sub = max(1, anchor_bytes // unit_sizes.pop())
            names = list(g.layer_names)
            num_sub = cdiv(len(names), layers_per_sub)
            if num_sub <= 1:
                out_groups.append(g)
                continue
            for sub_idx in range(num_sub):
                sub_names = names[sub_idx::num_sub]
                sub_set = set(sub_names)
                out_groups.append(
                    replace(
                        g,
                        kv_cache_specs={n: g.kv_cache_specs[n] for n in sub_names},
                        shared_kv_layers={
                            c: t for c, t in g.shared_kv_layers.items() if t in sub_set
                        },
                    )
                )
        return out_groups

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        if not kv_cache_groups:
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
        cfg = LayerwiseOffloadConfig.from_vllm_config(vllm_config)
        if not cfg.any_layerwise_reuse:
            return super().get_kv_cache_config_from_groups(
                vllm_config, kv_cache_groups, num_blocks
            )
        if any(g.host_resident for g in kv_cache_groups):
            raise ValueError(
                "LayerwiseKVCacheConfigBuilder does not support host_resident groups."
            )
        non_empty = [g for g in kv_cache_groups if g.kv_cache_specs]
        eff_blocks = max(1, int(num_blocks))
        if not non_empty:
            return KVCacheConfig(
                num_blocks=eff_blocks,
                kv_cache_tensors=[],
                kv_cache_groups=kv_cache_groups,
                prefix_cache_retention_interval=(
                    vllm_config.cache_config.prefix_cache_retention_interval
                ),
            )

        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        validate_kv_cache_layout(layout, non_empty)
        shared_kv = resolve_shared_kv_layers(vllm_config, cfg, groups=kv_cache_groups)
        planned = [_plan_group_regions(g, cfg, shared_kv) for g in kv_cache_groups]

        if not layout.is_block_outermost and len(non_empty) > 1:
            strides_per_group = [
                [
                    _get_layer_block_stride(reg.spec)
                    for reg in regs
                    for _ in range(reg.num_slots)
                ]
                for regs in planned
                if regs
            ]
            longest = max(strides_per_group, key=len, default=[])
            if not all(s == longest[: len(s)] for s in strides_per_group):
                raise ValueError(
                    f"Layout {layout.name} cannot overlay mismatched room strides."
                )

        raw_bpb = max(
            (_group_bytes_per_block(regs, layout) for regs in planned), default=0
        )
        assert raw_bpb > 0
        if layout.is_block_outermost:
            align = math.lcm(
                *(
                    spec.get_block_stride_alignment()
                    for g in non_empty
                    for spec in g.kv_cache_specs.values()
                )
            )
            bytes_per_block = round_up(raw_bpb, align)
            interleaved_b_stride: int | None = bytes_per_block
        else:
            bytes_per_block = raw_bpb
            interleaved_b_stride = None

        size = bytes_per_block * eff_blocks
        tensors: list[KVCacheTensor] = []
        for regs in planned:
            byte_offset = 0
            for reg in regs:
                spec = reg.spec
                padded = _get_layer_block_stride(spec)
                fixed_b = interleaved_b_stride
                if fixed_b is None and padded != spec.page_size_bytes:
                    assert layout.is_block_compact, f"{layout.name} cannot pad pages"
                    fixed_b = padded
                seg_l_stride, block_stride, _, _, _ = compute_layout_strides(
                    spec,
                    eff_blocks,
                    1 if reg.rotated else len(reg.layer_names),
                    layout,
                    fixed_strides=(None, fixed_b, None, None, None),
                )
                slot_step = (
                    spec.page_size_bytes if layout.is_block_outermost else seg_l_stride
                )
                if reg.rotated:
                    for lname in reg.layer_names:
                        tensors.append(
                            KVCacheTensor(
                                size=size,
                                layers=[lname],
                                layer_stride=seg_l_stride,
                                block_stride=block_stride,
                                offset=byte_offset
                                + reg.layer_to_room[lname] * slot_step,
                            )
                        )
                    byte_offset += reg.num_slots * slot_step
                else:
                    tensors.append(
                        KVCacheTensor(
                            size=size,
                            layers=list(reg.layer_names),
                            layer_stride=seg_l_stride,
                            block_stride=block_stride,
                            offset=byte_offset,
                        )
                    )
                    byte_offset += len(reg.layer_names) * slot_step

        if not layout.is_block_outermost:
            seg_strides: dict[int, tuple[int, int]] = {}
            for t in tensors:
                cur = (t.layer_stride, t.block_stride)
                prev = seg_strides.setdefault(t.offset, cur)
                if prev != cur:
                    raise ValueError(
                        f"Layout {layout.name} conflicting segment strides at "
                        f"{t.offset}."
                    )

        return KVCacheConfig(
            num_blocks=eff_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )
