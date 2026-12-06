# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared foundation configuration fields and validators for PrefillOffloadConnector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig

DEFAULT_DDR_CAPACITY_BYTES = 16 * (1024**3)  # 16 GiB server-wide default


def _parse_min_int(
    extra: dict[str, Any], key: str, default: int, *, min_val: int = 1
) -> int:
    raw = extra.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < min_val:
        label = "a positive integer" if min_val == 1 else f"an integer >= {min_val}"
        raise ValueError(f"{key} must be {label}, got {raw!r}")
    return raw


def _parse_optional_min_int(
    extra: dict[str, Any], key: str, *, min_val: int = 0
) -> int | None:
    raw = extra.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < min_val:
        raise ValueError(f"{key} must be an integer >= {min_val}, got {raw!r}")
    return raw


def _parse_unit_float(extra: dict[str, Any], key: str, default: float) -> float:
    raw = extra.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be a float in [0.0, 1.0], got {raw!r}")
    val = float(raw)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{key} must be in [0.0, 1.0], got {raw!r}")
    return val


def _parse_kv_sharing_map(extra: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    raw = extra.get("kv_sharing_map")
    if raw is None:
        return ()
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw.items()
    ):
        raise ValueError(
            "kv_sharing_map must be a dict[str, str] mapping consumer -> target, got "
            f"{raw!r}"
        )
    return tuple(sorted(raw.items()))


@dataclass(frozen=True, slots=True)
class BasePrefillOffloadConfig:
    """Shared foundation configuration for host-DDR layerwise offload & PD bridge."""

    ddr_capacity_bytes: int
    ddr_bytes_per_rank: int
    num_ddr_blocks: int | None
    fg_copy_num_blocks: int
    bg_copy_num_blocks: int
    prefetch_window_layers: int
    share_tp_replicated_ddr: bool
    tp_replicated_single_writer: bool
    reload_chunk_history: bool
    strict_admission_backpressure: bool
    keep_tail_for_pd_handoff: bool
    enable_ddr_prefix_caching: bool
    kv_sharing_map: tuple[tuple[str, str], ...] = ()
    enable_pd_ddr_bridge: bool = False
    pd_bridge_max_held_requests: int = 1024
    enable_transfer_diagnostics: bool = False

    def _validate_base_invariants(self) -> None:
        if self.enable_pd_ddr_bridge:
            if not self.keep_tail_for_pd_handoff:
                raise ValueError(
                    "enable_pd_ddr_bridge=True requires keep_tail_for_pd_handoff=True "
                    "so unaligned trailing tokens are exported to Host DDR."
                )
            if not self.strict_admission_backpressure:
                raise ValueError(
                    "enable_pd_ddr_bridge=True requires "
                    "strict_admission_backpressure=True "
                    "so P-DDR export pages are never dropped or evicted mid-RDMA."
                )

    def __post_init__(self) -> None:
        self._validate_base_invariants()

    def resolve_kv_sharing_map(self, vllm_config: VllmConfig) -> dict[str, str]:
        """Resolve `consumer_layer -> target_layer` cross-layer KV sharing pairs."""
        merged: dict[str, str] = {}
        try:
            from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers

            merged.update(get_shared_kv_cache_layers(vllm_config))
        except Exception:
            pass
        merged.update(dict(self.kv_sharing_map))
        return merged


def parse_base_config_kwargs(
    vllm_config: VllmConfig,
    *,
    force_reload_chunk_history: bool = False,
    force_strict_backpressure: bool = False,
    mode_label: str = "Active offload mode",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate parallel/PD constraints and return `(base_kwargs, extra_dict)`."""
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        raise ValueError(
            "kv_transfer_config must be configured for PrefillOffloadConnector."
        )

    parallel_config = vllm_config.parallel_config
    pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
    dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1)
    if pcp_size > 1 or dcp_size > 1:
        raise ValueError(
            "PrefillOffloadConnector does not support Context Parallelism "
            f"(got prefill_context_parallel_size={pcp_size}, "
            f"decode_context_parallel_size={dcp_size}). "
            "TP + PP + DP/EP are supported."
        )

    extra: dict[str, Any] = kv_transfer_config.kv_connector_extra_config or {}
    enable_pd_ddr_bridge = bool(extra.get("enable_pd_ddr_bridge", False))

    ddr_capacity_bytes = _parse_min_int(
        extra, "ddr_capacity_bytes", DEFAULT_DDR_CAPACITY_BYTES
    )
    world_size = max(1, int(getattr(parallel_config, "world_size", 1)))
    dp_local = max(1, int(getattr(parallel_config, "data_parallel_size_local", 1)))
    local_ranks = world_size * dp_local
    ddr_bytes_per_rank = max(1, ddr_capacity_bytes // local_ranks)
    if "ddr_bytes_per_rank" in extra and extra["ddr_bytes_per_rank"] is not None:
        ddr_bytes_per_rank = _parse_min_int(
            extra, "ddr_bytes_per_rank", ddr_bytes_per_rank
        )

    num_ddr_blocks: int | None = _parse_optional_min_int(
        extra, "num_ddr_blocks", min_val=1
    )
    pp_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1)))
    if pp_size > 1 and num_ddr_blocks is None:
        raise ValueError(
            "PrefillOffloadConnector with pipeline_parallel_size > 1 requires "
            "explicit 'num_ddr_blocks' in kv_connector_extra_config so uneven "
            "PP stages and the scheduler agree on DDR block capacity."
        )

    fg_copy_num_blocks = _parse_min_int(extra, "fg_copy_num_blocks", 32)
    bg_copy_num_blocks = _parse_min_int(extra, "bg_copy_num_blocks", 8)
    prefetch_window_layers = _parse_min_int(extra, "prefetch_window_layers", 2)

    share_tp_replicated_ddr = bool(extra.get("share_tp_replicated_ddr", True))
    tp_replicated_single_writer = bool(extra.get("tp_replicated_single_writer", True))
    kv_sharing_map = _parse_kv_sharing_map(extra)

    if (
        force_reload_chunk_history
        and "reload_chunk_history" in extra
        and not bool(extra["reload_chunk_history"])
    ):
        raise ValueError(
            f"{mode_label} requires reload_chunk_history=True "
            "so HBM state is restored across multi-chunk prefill steps."
        )

    if (
        (force_strict_backpressure or enable_pd_ddr_bridge)
        and "strict_admission_backpressure" in extra
        and not bool(extra["strict_admission_backpressure"])
    ):
        reason = (
            "enable_pd_ddr_bridge=True"
            if enable_pd_ddr_bridge and not force_strict_backpressure
            else mode_label
        )
        raise ValueError(
            f"{reason} requires strict_admission_backpressure=True so DDR "
            "offload blocks are never dropped or evicted while active."
        )

    reload_chunk_history = bool(
        extra.get("reload_chunk_history", force_reload_chunk_history)
    )
    strict_admission_backpressure = bool(
        extra.get(
            "strict_admission_backpressure",
            reload_chunk_history or force_strict_backpressure or enable_pd_ddr_bridge,
        )
    )
    keep_tail_for_pd_handoff = bool(
        extra.get("keep_tail_for_pd_handoff", enable_pd_ddr_bridge)
    )
    if enable_pd_ddr_bridge and not keep_tail_for_pd_handoff:
        raise ValueError(
            "enable_pd_ddr_bridge=True requires keep_tail_for_pd_handoff=True "
            "so unaligned trailing tokens are exported to Host DDR."
        )

    default_ddr_pc = bool(
        getattr(vllm_config.cache_config, "enable_prefix_caching", True)
    )
    enable_ddr_prefix_caching = bool(
        extra.get("enable_ddr_prefix_caching", default_ddr_pc)
    )
    pd_bridge_max_held_requests = _parse_min_int(
        extra, "pd_bridge_max_held_requests", 1024, min_val=1
    )
    enable_transfer_diagnostics = bool(extra.get("enable_transfer_diagnostics", False))

    base_kwargs: dict[str, Any] = dict(
        ddr_capacity_bytes=ddr_capacity_bytes,
        ddr_bytes_per_rank=ddr_bytes_per_rank,
        num_ddr_blocks=num_ddr_blocks,
        fg_copy_num_blocks=fg_copy_num_blocks,
        bg_copy_num_blocks=bg_copy_num_blocks,
        prefetch_window_layers=prefetch_window_layers,
        share_tp_replicated_ddr=share_tp_replicated_ddr,
        tp_replicated_single_writer=tp_replicated_single_writer,
        reload_chunk_history=reload_chunk_history,
        strict_admission_backpressure=strict_admission_backpressure,
        keep_tail_for_pd_handoff=keep_tail_for_pd_handoff,
        enable_ddr_prefix_caching=enable_ddr_prefix_caching,
        kv_sharing_map=kv_sharing_map,
        enable_pd_ddr_bridge=enable_pd_ddr_bridge,
        pd_bridge_max_held_requests=pd_bridge_max_held_requests,
        enable_transfer_diagnostics=enable_transfer_diagnostics,
    )
    return base_kwargs, extra
