# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validated configuration for LayerwiseOffloadConnector."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from vllm.config.kv_transfer import KVTransferConfig
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroupRole, KVCacheSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig

DEFAULT_DDR_CAPACITY_BYTES: int = 32 * (1 << 30)  # 32 GiB


class OffloadGroupRole(StrEnum):
    MAIN = "main"
    INDEXER = "indexer"
    SLIDING_WINDOW = "sliding_window"


class DDRShareScope(StrEnum):
    NUMA = "numa"
    TP = "tp"


def classify_layer_role(
    layer_name: str,
    spec: KVCacheSpec,
    manager_cls: type[SingleTypeKVCacheManager],
    group_role: KVCacheGroupRole = KVCacheGroupRole.DEFAULT,
) -> OffloadGroupRole:
    del spec
    if issubclass(manager_cls, CircularBufferManager):
        raise ValueError("CircularBufferManager KV groups are unsupported.")
    if issubclass(manager_cls, SlidingWindowManager | ChunkedLocalAttentionManager):
        return OffloadGroupRole.SLIDING_WINDOW
    if (
        group_role == KVCacheGroupRole.HISPARSE_INDEXER
        or ".indexer" in layer_name
        or layer_name.endswith(".k_cache")
    ):
        return OffloadGroupRole.INDEXER
    return OffloadGroupRole.MAIN


def _is_connector_kind(c_name: Any, c_mod: Any, target: str) -> bool:
    if c_name == target and not c_mod:
        return True
    if not isinstance(c_mod, str) or not c_mod:
        return False
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        cls = KVConnectorFactory.get_connector_class(
            KVTransferConfig(
                kv_connector=str(c_name or target),
                kv_connector_module_path=c_mod,
                kv_role="kv_producer",
            )
        )
        return isinstance(cls, type) and any(b.__name__ == target for b in cls.__mro__)
    except Exception:
        return c_name == target


def extract_layerwise_transfer_config(
    vllm_config: VllmConfig,
) -> KVTransferConfig | None:
    parent_ktc: KVTransferConfig | None = getattr(
        vllm_config, "_parent_kv_transfer_config", None
    )
    direct_ktc = vllm_config.kv_transfer_config
    if (
        parent_ktc is not None
        and direct_ktc is not None
        and _is_connector_kind(
            direct_ktc.kv_connector,
            direct_ktc.kv_connector_module_path,
            "MultiConnector",
        )
    ):
        raise ValueError("Nested MultiConnector is not supported.")
    ktc = parent_ktc or direct_ktc
    if ktc is None:
        return None
    if _is_connector_kind(
        ktc.kv_connector, ktc.kv_connector_module_path, "LayerwiseOffloadConnector"
    ):
        return ktc
    if not _is_connector_kind(
        ktc.kv_connector, ktc.kv_connector_module_path, "MultiConnector"
    ):
        return (
            direct_ktc
            if direct_ktc
            and _is_connector_kind(
                direct_ktc.kv_connector,
                direct_ktc.kv_connector_module_path,
                "LayerwiseOffloadConnector",
            )
            else None
        )

    found: KVTransferConfig | None = None
    siblings: list[Mapping[str, Any]] = []
    for raw in (ktc.kv_connector_extra_config or {}).get("connectors", ()):
        if not isinstance(raw, Mapping):
            continue
        c_name, c_mod = raw.get("kv_connector"), raw.get("kv_connector_module_path")
        if _is_connector_kind(c_name, c_mod, "LayerwiseOffloadConnector"):
            if found is not None:
                raise ValueError(
                    "MultiConnector cannot have multiple LayerwiseOffloadConnectors."
                )
            found = KVTransferConfig(
                **{
                    "engine_id": ktc.engine_id,
                    "kv_role": raw.get("kv_role", ktc.kv_role),
                    "enable_kv_checksum": raw.get(
                        "enable_kv_checksum", ktc.enable_kv_checksum
                    ),
                    **raw,
                }
            )
        elif _is_connector_kind(c_name, c_mod, "MultiConnector"):
            raise ValueError("Nested MultiConnector is not supported.")
        else:
            siblings.append(raw)

    if found is None:
        return None
    if siblings:
        s_name = siblings[0].get("kv_connector")
        s_mod = siblings[0].get("kv_connector_module_path")
        label = f"{s_mod}:{s_name}" if s_mod else str(s_name or "<unknown>")
        raise ValueError(f"Unsupported MultiConnector sibling {label!r}.")
    if direct_ktc and _is_connector_kind(
        direct_ktc.kv_connector,
        direct_ktc.kv_connector_module_path,
        "LayerwiseOffloadConnector",
    ):
        return direct_ktc
    return found


def is_cpu_attn_backend(val: Any) -> bool:
    if val is None:
        return False
    s = str(getattr(val, "name", val))
    return s.upper() == "CPU_ATTN" or str(val).endswith(".CPUAttentionBackend")


def is_rocm_shuffle_kv_enabled() -> bool:
    import vllm.envs as envs
    from vllm._aiter_ops import rocm_aiter_ops

    return bool(
        envs.VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT
        or rocm_aiter_ops.is_shuffle_kv_cache_enabled()
    )


def validate_common_vllm_config(vllm_config: VllmConfig) -> None:
    """Shared fail-fast checks across config parsing and startup certification."""
    p_cfg = getattr(vllm_config, "parallel_config", None)
    if p_cfg is not None:
        pcp = int(getattr(p_cfg, "prefill_context_parallel_size", 1) or 1)
        dcp = int(getattr(p_cfg, "decode_context_parallel_size", 1) or 1)
        if pcp > 1 or dcp > 1:
            raise ValueError(f"CP is unsupported (pcp={pcp}, dcp={dcp}).")
        if (
            bool(getattr(p_cfg, "use_ubatching", False))
            or int(getattr(p_cfg, "num_ubatches", 1) or 1) > 1
        ):
            raise ValueError("Eager microbatching (ubatching) is unsupported.")
        world_size = max(
            int(getattr(p_cfg, "world_size", 1) or 1),
            int(getattr(p_cfg, "tensor_parallel_size", 1) or 1)
            * int(getattr(p_cfg, "pipeline_parallel_size", 1) or 1),
        )
        if (
            getattr(p_cfg, "distributed_executor_backend", None) == "external_launcher"
            and world_size > 1
        ):
            raise ValueError("external_launcher with world_size > 1 is unsupported.")

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if spec_cfg is not None and (
        int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0) > 0
        or bool(getattr(spec_cfg, "method", None))
        or bool(getattr(spec_cfg, "prefill_context_kv_only", False))
    ):
        raise ValueError("Speculative decoding / MTP is unsupported.")

    attn_cfg = getattr(vllm_config, "attention_config", None)
    if attn_cfg is not None:
        if getattr(attn_cfg, "hisparse_config", None) is not None:
            raise ValueError("HiSparse cannot combine with LayerwiseOffloadConnector.")
        b_main = getattr(attn_cfg, "backend", None)
        b_map = getattr(attn_cfg, "backend_per_kind", None) or {}
        kinds = b_map.values() if isinstance(b_map, Mapping) else ()
        if is_cpu_attn_backend(b_main) or any(is_cpu_attn_backend(v) for v in kinds):
            raise ValueError("CPU_ATTN is unsupported.")
        if is_rocm_shuffle_kv_enabled():
            from vllm.platforms import current_platform

            if current_platform.is_rocm() or any(
                "AITER" in str(v).upper() for v in (b_main, *kinds) if v is not None
            ):
                raise ValueError("VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT is unsupported.")


def _parse_int(extra: Mapping[str, Any], key: str, default: int, min_val: int) -> int:
    raw = extra.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < min_val:
        raise ValueError(f"{key} must be an int >= {min_val}, got {raw!r}")
    return raw


def _parse_opt_int(extra: Mapping[str, Any], key: str, min_val: int) -> int | None:
    raw = extra.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < min_val:
        raise ValueError(f"{key} must be None or int >= {min_val}, got {raw!r}")
    return raw


@dataclass(frozen=True, slots=True)
class LayerwiseOffloadConfig:
    """Validated runtime settings for `LayerwiseOffloadConnector`."""

    ddr_capacity_bytes: int = DEFAULT_DDR_CAPACITY_BYTES
    num_ddr_blocks: int | None = None
    cpu_hugepage_size: int | None = None
    bind_local_numa: bool = True
    numa_bind_strict: bool = False
    share_tp_replicated_ddr: bool = False
    ddr_share_scope: str = DDRShareScope.NUMA.value
    tp_replicated_single_writer: bool = True
    shm_path: str | None = None

    enable_layerwise_reuse: bool = False
    num_layerwise_rooms: int = 3
    enable_indexer_layerwise_reuse: bool = False
    num_indexer_rooms: int = 3
    enable_swa_layerwise_reuse: bool = False
    num_swa_rooms: int = 3
    independent_layers: tuple[int, ...] = ()

    prefetch_window_layers: int = 2
    reload_chunk_history: bool = False
    strict_admission_backpressure: bool = False
    sync_d2h_on_step_end: bool = False
    kv_sharing_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ddr_capacity_bytes <= 0:
            raise ValueError("ddr_capacity_bytes must be > 0")
        if self.num_ddr_blocks is not None and self.num_ddr_blocks < 1:
            raise ValueError("num_ddr_blocks must be >= 1")
        if self.ddr_share_scope not in (
            DDRShareScope.NUMA.value,
            DDRShareScope.TP.value,
        ):
            raise ValueError(
                f"ddr_share_scope must be 'numa' or 'tp', got {self.ddr_share_scope!r}"
            )
        if self.share_tp_replicated_ddr and not self.tp_replicated_single_writer:
            raise ValueError(
                "share_tp_replicated_ddr=True requires "
                "tp_replicated_single_writer=True."
            )
        if self.shm_path is not None and (
            not isinstance(self.shm_path, str) or not self.shm_path.strip()
        ):
            raise ValueError("shm_path must be a non-empty string or None.")
        if (
            min(self.num_layerwise_rooms, self.num_indexer_rooms, self.num_swa_rooms)
            < 2
        ):
            raise ValueError("Room counts must all be >= 2.")
        if self.prefetch_window_layers < 1:
            raise ValueError("prefetch_window_layers must be >= 1")
        if any(idx < 0 for idx in self.independent_layers):
            raise ValueError("independent_layers must be non-negative")
        if self.any_layerwise_reuse and not self.reload_chunk_history:
            raise ValueError("Layerwise room reuse requires reload_chunk_history=True.")
        if self.reload_chunk_history and not self.strict_admission_backpressure:
            raise ValueError(
                "reload_chunk_history=True requires strict_admission_backpressure=True."
            )

    @property
    def any_layerwise_reuse(self) -> bool:
        return bool(
            self.enable_layerwise_reuse
            or self.enable_indexer_layerwise_reuse
            or self.enable_swa_layerwise_reuse
        )

    def rooms_for_role(self, role: OffloadGroupRole) -> int | None:
        if role == OffloadGroupRole.MAIN and self.enable_layerwise_reuse:
            return self.num_layerwise_rooms
        if role == OffloadGroupRole.INDEXER and self.enable_indexer_layerwise_reuse:
            return self.num_indexer_rooms
        if role == OffloadGroupRole.SLIDING_WINDOW and self.enable_swa_layerwise_reuse:
            return self.num_swa_rooms
        return None

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> LayerwiseOffloadConfig:
        validate_common_vllm_config(vllm_config)
        ktc = extract_layerwise_transfer_config(vllm_config)
        extra: Mapping[str, Any] = (
            ktc.kv_connector_extra_config if ktc else None
        ) or {}

        enable_reuse = bool(extra.get("enable_layerwise_reuse", False))
        enable_idx = bool(extra.get("enable_indexer_layerwise_reuse", False))
        enable_swa = bool(extra.get("enable_swa_layerwise_reuse", False))
        any_reuse = enable_reuse or enable_idx or enable_swa

        ddr_bytes = _parse_int(
            extra, "ddr_capacity_bytes", DEFAULT_DDR_CAPACITY_BYTES, 1
        )
        if "ddr_capacity_gb" in extra and "ddr_capacity_bytes" not in extra:
            gb = float(extra["ddr_capacity_gb"])
            if gb <= 0:
                raise ValueError("ddr_capacity_gb must be > 0")
            ddr_bytes = max(1, int(gb * (1 << 30)))

        num_rooms = _parse_int(extra, "num_layerwise_rooms", 3, 2)
        raw_indep = extra.get("independent_layers", ())
        if not isinstance(raw_indep, list | tuple):
            raise ValueError("independent_layers must be a sequence of ints")
        raw_sharing = extra.get("kv_sharing_map") or {}
        if not isinstance(raw_sharing, Mapping):
            raise ValueError("kv_sharing_map must be a dict")
        raw_scope = str(extra.get("ddr_share_scope", DDRShareScope.NUMA.value)).lower()
        raw_shm_path = extra.get("shm_path")
        if raw_shm_path is not None and not isinstance(raw_shm_path, str):
            raise ValueError("shm_path must be a string or None")

        from vllm.v1.simple_kv_offload.host_buffer import parse_hugepage_size

        reload_hist = bool(extra.get("reload_chunk_history", any_reuse))
        share_tp_ddr = bool(extra.get("share_tp_replicated_ddr", False))
        return cls(
            ddr_capacity_bytes=ddr_bytes,
            num_ddr_blocks=_parse_opt_int(extra, "num_ddr_blocks", 1),
            cpu_hugepage_size=parse_hugepage_size(extra.get("cpu_hugepage_block_size")),
            bind_local_numa=bool(extra.get("bind_local_numa", True)),
            numa_bind_strict=bool(extra.get("numa_bind_strict", False)),
            share_tp_replicated_ddr=share_tp_ddr,
            ddr_share_scope=raw_scope,
            tp_replicated_single_writer=bool(
                extra.get("tp_replicated_single_writer", True)
            ),
            shm_path=raw_shm_path,
            enable_layerwise_reuse=enable_reuse,
            num_layerwise_rooms=num_rooms,
            enable_indexer_layerwise_reuse=enable_idx,
            num_indexer_rooms=_parse_int(extra, "num_indexer_rooms", num_rooms, 2),
            enable_swa_layerwise_reuse=enable_swa,
            num_swa_rooms=_parse_int(extra, "num_swa_rooms", num_rooms, 2),
            independent_layers=tuple(sorted({int(x) for x in raw_indep})),
            prefetch_window_layers=_parse_int(extra, "prefetch_window_layers", 2, 1),
            reload_chunk_history=reload_hist,
            strict_admission_backpressure=bool(
                extra.get("strict_admission_backpressure", any_reuse or reload_hist)
            ),
            sync_d2h_on_step_end=bool(extra.get("sync_d2h_on_step_end", False)),
            kv_sharing_map={str(k): str(v) for k, v in raw_sharing.items()},
        )
