# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validated configuration for LayerwiseOffloadConnector."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
DEFAULT_ALLOWED_P2P_SIBLINGS: frozenset[str] = frozenset(
    {"NixlConnector", "NixlPullConnector"}
)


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


def _extract_layerwise_transfer_config_with_siblings(
    vllm_config: VllmConfig,
    *,
    allow_p2p_siblings: frozenset[str] = DEFAULT_ALLOWED_P2P_SIBLINGS,
) -> tuple[KVTransferConfig | None, tuple[str, ...]]:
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
        return None, ()
    if _is_connector_kind(
        ktc.kv_connector, ktc.kv_connector_module_path, "LayerwiseOffloadConnector"
    ):
        return ktc, ()
    if not _is_connector_kind(
        ktc.kv_connector, ktc.kv_connector_module_path, "MultiConnector"
    ):
        return (
            (
                direct_ktc
                if direct_ktc
                and _is_connector_kind(
                    direct_ktc.kv_connector,
                    direct_ktc.kv_connector_module_path,
                    "LayerwiseOffloadConnector",
                )
                else None
            ),
            (),
        )

    found: KVTransferConfig | None = None
    sibling_names: list[str] = []
    sibling_raws: list[Mapping[str, Any]] = []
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
            label = f"{c_mod}:{c_name}" if c_mod else str(c_name or "<unknown>")
            sibling_names.append(label)
            sibling_raws.append(raw)

    if found is None:
        return None, ()
    if disallowed := [n for n in sibling_names if n not in allow_p2p_siblings]:
        raise ValueError(f"Unsupported MultiConnector sibling(s) {disallowed}.")
    if len(sibling_names) > 1:
        raise ValueError(
            "LayerwiseOffloadConnector supports at most one NixlPullConnector sibling."
        )
    for sib_name, sib_raw in zip(sibling_names, sibling_raws):
        sib_extra = sib_raw.get("kv_connector_extra_config") or {}
        if (
            isinstance(sib_extra, Mapping)
            and str(sib_extra.get("transfer_mode", "pull")).lower() == "push"
        ):
            raise ValueError(
                f"Unsupported push-mode sibling {sib_name!r}; only pull-mode "
                "NixlPullConnector / NixlConnector DRAM export is supported."
            )
        if isinstance(sib_extra, Mapping) and (
            sib_extra.get("bidirectional_kv_xfer", False)
            or sib_extra.get("enable_bidirectional_kv_xfer", False)
        ):
            raise ValueError("DRAM export does not support bidirectional_kv_xfer=True.")
        sib_ktc = KVTransferConfig(
            **{
                "engine_id": ktc.engine_id,
                "kv_role": sib_raw.get("kv_role", ktc.kv_role),
                **sib_raw,
            }
        )
        if not sib_ktc.is_kv_producer or sib_ktc.is_kv_consumer:
            raise ValueError(
                "DRAM export requires kv_role='kv_producer' on the NIXL sibling "
                f"(got {sib_ktc.kv_role!r})."
            )
        from vllm.platforms import current_platform

        if (
            current_platform.device_type not in ("cpu", "")
            and sib_ktc.kv_buffer_device == "cpu"
        ):
            raise ValueError(
                "DRAM export registers DDRArena zero-copy views directly; "
                "do not set kv_buffer_device='cpu' on the NIXL sibling."
            )
    if direct_ktc and _is_connector_kind(
        direct_ktc.kv_connector,
        direct_ktc.kv_connector_module_path,
        "LayerwiseOffloadConnector",
    ):
        return direct_ktc, tuple(sibling_names)
    return found, tuple(sibling_names)


def extract_layerwise_transfer_config(
    vllm_config: VllmConfig,
    *,
    allow_p2p_siblings: frozenset[str] = DEFAULT_ALLOWED_P2P_SIBLINGS,
) -> KVTransferConfig | None:
    found, _ = _extract_layerwise_transfer_config_with_siblings(
        vllm_config, allow_p2p_siblings=allow_p2p_siblings
    )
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


def _parse_ratio(extra: Mapping[str, Any], key: str, default: float) -> float:
    raw = extra.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"{key} must be a float in [0.0, 1.0], got {raw!r}")
    val = float(raw)
    if math.isnan(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{key} must be in [0.0, 1.0], got {raw!r}")
    return val


_ROUTE_RULE_KEYS: frozenset[str] = frozenset(
    {
        "min_total_tokens",
        "max_total_tokens",
        "min_history_tokens",
        "min_hit_ratio",
        "max_hit_ratio",
        "force_full",
    }
)


@dataclass(frozen=True, slots=True)
class RouteThresholdRule:
    """Piecewise threshold rule evaluated in order before scalar route thresholds."""

    min_total_tokens: int = 0
    max_total_tokens: int | None = None
    min_history_tokens: int = 0
    min_hit_ratio: float = 0.0
    max_hit_ratio: float = 1.0
    force_full: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.force_full, bool):
            raise ValueError("RouteThresholdRule force_full must be a bool")
        for name, val in (
            ("min_total_tokens", self.min_total_tokens),
            ("min_history_tokens", self.min_history_tokens),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"RouteThresholdRule {name} must be an int >= 0")
        if self.max_total_tokens is not None and (
            isinstance(self.max_total_tokens, bool)
            or not isinstance(self.max_total_tokens, int)
            or self.max_total_tokens < self.min_total_tokens
        ):
            raise ValueError(
                "RouteThresholdRule max_total_tokens must be an int >= min_total_tokens"
            )
        if (
            isinstance(self.min_hit_ratio, bool)
            or isinstance(self.max_hit_ratio, bool)
            or not isinstance(self.min_hit_ratio, int | float)
            or not isinstance(self.max_hit_ratio, int | float)
            or math.isnan(self.min_hit_ratio)
            or math.isnan(self.max_hit_ratio)
            or not (0.0 <= self.min_hit_ratio <= 1.0)
            or not (0.0 <= self.max_hit_ratio <= 1.0)
            or self.max_hit_ratio < self.min_hit_ratio
        ):
            raise ValueError(
                "RouteThresholdRule hit_ratio bounds must satisfy "
                "0.0 <= min_hit_ratio <= max_hit_ratio <= 1.0"
            )

    def matches(self, total_tokens: int, history_tokens: int, hit_ratio: float) -> bool:
        return bool(
            total_tokens >= self.min_total_tokens
            and (self.max_total_tokens is None or total_tokens <= self.max_total_tokens)
            and history_tokens >= self.min_history_tokens
            and hit_ratio + 1e-12 >= self.min_hit_ratio
            and hit_ratio - 1e-12 <= self.max_hit_ratio
        )


def parse_route_threshold_rules(raw: Any) -> tuple[RouteThresholdRule, ...]:
    """Parse `sparse_route_rules` from config dicts or `RouteThresholdRule` items."""
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        raise ValueError("sparse_route_rules must be a sequence of rule dicts")
    out: list[RouteThresholdRule] = []
    for idx, item in enumerate(raw):
        if isinstance(item, RouteThresholdRule):
            out.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValueError(
                f"sparse_route_rules[{idx}] must be a dict or RouteThresholdRule"
            )
        unknown = set(item) - _ROUTE_RULE_KEYS
        if unknown:
            raise ValueError(
                f"Unknown keys in sparse_route_rules[{idx}]: {sorted(unknown)}"
            )
        raw_ff = item.get("force_full", False)
        if not isinstance(raw_ff, bool):
            raise ValueError(f"sparse_route_rules[{idx}].force_full must be a bool")
        out.append(
            RouteThresholdRule(
                min_total_tokens=_parse_int(item, "min_total_tokens", 0, 0),
                max_total_tokens=_parse_opt_int(item, "max_total_tokens", 0),
                min_history_tokens=_parse_int(item, "min_history_tokens", 0, 0),
                min_hit_ratio=_parse_ratio(item, "min_hit_ratio", 0.0),
                max_hit_ratio=_parse_ratio(item, "max_hit_ratio", 1.0),
                force_full=raw_ff,
            )
        )
    return tuple(out)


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

    enable_sparse_load: bool = False
    sparse_min_history_tokens: int = 256
    sparse_min_total_tokens: int = 0
    sparse_min_hit_ratio: float = 0.0
    sparse_route_rules: tuple[RouteThresholdRule, ...] = ()
    sparse_lookahead_delta: int | None = None
    sparse_init_blocks: int | None = None
    sparse_local_blocks: int | None = None
    sparse_block_size: int | None = None
    sparse_index_semantics: str | None = None
    sparse_producer_map: dict[str, str] = field(default_factory=dict)
    sparse_auto_full_when_topk_covers_history: bool = True
    collect_sparse_popcount_stats: bool = False
    has_nixl_dram_export_sibling: bool = False
    sync_d2h_on_dram_export: bool = True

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
        if self.sparse_min_history_tokens < 0 or self.sparse_min_total_tokens < 0:
            raise ValueError("sparse_min_*_tokens must be >= 0")
        if (
            isinstance(self.sparse_min_hit_ratio, bool)
            or not isinstance(self.sparse_min_hit_ratio, int | float)
            or math.isnan(self.sparse_min_hit_ratio)
            or not (0.0 <= self.sparse_min_hit_ratio <= 1.0)
        ):
            raise ValueError(
                "sparse_min_hit_ratio must be in [0.0, 1.0], "
                f"got {self.sparse_min_hit_ratio!r}"
            )
        if not isinstance(self.sparse_route_rules, tuple) or any(
            not isinstance(r, RouteThresholdRule) for r in self.sparse_route_rules
        ):
            raise ValueError("sparse_route_rules must be a tuple of RouteThresholdRule")
        for k, v, lo in (
            ("sparse_lookahead_delta", self.sparse_lookahead_delta, 0),
            ("sparse_init_blocks", self.sparse_init_blocks, 0),
            ("sparse_local_blocks", self.sparse_local_blocks, 0),
            ("sparse_block_size", self.sparse_block_size, 1),
        ):
            if v is not None and v < lo:
                raise ValueError(f"{k} must be >= {lo}, got {v}")
        if self.sparse_index_semantics not in (
            None,
            "token_row",
            "compressed_state_row",
            "block_kv_head",
        ):
            raise ValueError(
                f"Unsupported sparse_index_semantics={self.sparse_index_semantics!r}"
            )
        if self.has_nixl_dram_export_sibling:
            if not self.sync_d2h_on_dram_export:
                raise ValueError("DRAM export requires sync_d2h_on_dram_export=True.")
            if not self.strict_admission_backpressure:
                raise ValueError(
                    "DRAM export requires strict_admission_backpressure=True."
                )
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
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        *,
        allow_p2p_siblings: frozenset[str] = DEFAULT_ALLOWED_P2P_SIBLINGS,
    ) -> LayerwiseOffloadConfig:
        validate_common_vllm_config(vllm_config)
        parent_ktc = getattr(vllm_config, "_parent_kv_transfer_config", None)
        ktc, sibling_names = _extract_layerwise_transfer_config_with_siblings(
            vllm_config, allow_p2p_siblings=allow_p2p_siblings
        )
        has_nixl = any(n in DEFAULT_ALLOWED_P2P_SIBLINGS for n in sibling_names)
        if has_nixl:
            from vllm.distributed.kv_transfer.kv_checksum.checksum import (
                kv_checksum_enabled,
            )

            if (
                kv_checksum_enabled(vllm_config)
                or bool(getattr(parent_ktc, "enable_kv_checksum", False))
                or bool(getattr(ktc, "enable_kv_checksum", False))
            ):
                raise ValueError("DRAM export is incompatible with VLLM_KV_CHECKSUM.")
        extra: Mapping[str, Any] = (
            ktc.kv_connector_extra_config if ktc else None
        ) or {}

        enable_reuse = bool(extra.get("enable_layerwise_reuse", False))
        enable_idx = bool(extra.get("enable_indexer_layerwise_reuse", False))
        enable_swa = bool(extra.get("enable_swa_layerwise_reuse", False))
        enable_sparse = bool(extra.get("enable_sparse_load", False))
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
        raw_sem = extra.get("sparse_index_semantics")
        if raw_sem is not None and not isinstance(raw_sem, str):
            raise ValueError("sparse_index_semantics must be a string or None")
        raw_prod_map = extra.get("sparse_producer_map") or {}
        if not isinstance(raw_prod_map, Mapping):
            raise ValueError("sparse_producer_map must be a dict")
        route_rules = parse_route_threshold_rules(extra.get("sparse_route_rules"))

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
                extra.get(
                    "strict_admission_backpressure",
                    any_reuse or reload_hist or enable_sparse or has_nixl,
                )
            ),
            sync_d2h_on_step_end=bool(extra.get("sync_d2h_on_step_end", False)),
            kv_sharing_map={str(k): str(v) for k, v in raw_sharing.items()},
            enable_sparse_load=enable_sparse,
            sparse_min_history_tokens=_parse_int(
                extra, "sparse_min_history_tokens", 256, 0
            ),
            sparse_min_total_tokens=_parse_int(extra, "sparse_min_total_tokens", 0, 0),
            sparse_min_hit_ratio=_parse_ratio(extra, "sparse_min_hit_ratio", 0.0),
            sparse_route_rules=route_rules,
            sparse_lookahead_delta=_parse_opt_int(extra, "sparse_lookahead_delta", 0),
            sparse_init_blocks=_parse_opt_int(extra, "sparse_init_blocks", 0),
            sparse_local_blocks=_parse_opt_int(extra, "sparse_local_blocks", 0),
            sparse_block_size=_parse_opt_int(extra, "sparse_block_size", 1),
            sparse_index_semantics=raw_sem,
            sparse_producer_map={str(k): str(v) for k, v in raw_prod_map.items()},
            sparse_auto_full_when_topk_covers_history=bool(
                extra.get("sparse_auto_full_when_topk_covers_history", True)
            ),
            collect_sparse_popcount_stats=bool(
                extra.get("collect_sparse_popcount_stats", False)
            ),
            has_nixl_dram_export_sibling=has_nixl,
            sync_d2h_on_dram_export=bool(extra.get("sync_d2h_on_dram_export", True)),
        )
