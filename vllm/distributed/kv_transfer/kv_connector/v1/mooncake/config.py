# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Instance-local settings and their sources for the Mooncake P/D connectors."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig

EngineKind = Literal["te", "tent"]
_EXTRA = "kv_connector_extra_config"
_DEFAULT = "connector_default"
_DEFAULT_MODE = "request"
_DEFAULT_PROTOCOL = "rdma"


class ConfigMarker(Enum):
    UNSET = auto()
    EMPTY_MAPPING = auto()
    OPAQUE = auto()


@dataclass(frozen=True, slots=True)
class ConfigSource:
    source: str
    value: object
    raw_value: object = ConfigMarker.UNSET


Sources = Mapping[str, tuple[ConfigSource, ...]]


@dataclass(frozen=True, slots=True)
class PeermemEnvObservation:
    source: Literal["preexisting", "adapter_default"]
    enabled: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class _Snapshot:
    sources: Sources = field(repr=False)
    inactive_keys: frozenset[str]

    def is_active(self, key: str) -> bool:
        """Distinguish an inactive setting from an active setting set to None."""
        if key in self.inactive_keys:
            return False
        if key not in self.sources:
            raise KeyError(key)
        return True


@dataclass(frozen=True, slots=True, kw_only=True)
class MooncakeConnectorConfig(_Snapshot):
    transfer_mode: Literal["request", "layerwise"]
    kv_lease_duration: float | None
    layerwise_transfer_interval: int | None
    canonical_kv: bool
    mamba_checkpoint_backoff: bool

    @property
    def layerwise(self) -> bool:
        return self.transfer_mode == "layerwise"


@dataclass(frozen=True, slots=True, kw_only=True)
class MooncakeWorkerConfig(_Snapshot):
    connector: MooncakeConnectorConfig
    transfer_engine: EngineKind
    mooncake_protocol: str
    device_name: str
    num_workers: int | None
    bootstrap_server_address: str | None
    allowed_bootstrap_servers: tuple[str, ...]
    bootstrap_port: int | None
    connector_timeout: float
    abort_request_timeout: int
    transfer_timeout_s: float | None
    config_report_dir: str | None

    @property
    def protocol_explicit(self) -> bool:
        return self.sources["mooncake_protocol"][-1].source == _EXTRA

    def is_active(self, key: str) -> bool:
        # An omitted opaque input has neither a default nor a runtime field.
        if key == "tent_config":
            return key not in self.inactive_keys
        return _Snapshot.is_active(self, key)

    @property
    def needs_bootstrap_registration(self) -> bool:
        """An active address of None selects the embedded bootstrap server."""
        return self.is_active("bootstrap_server_address")

    @property
    def kv_retention_timeout(self) -> float:
        """How long P retains KV. D's wait still uses abort_request_timeout."""
        lease = self.connector.kv_lease_duration
        return lease if lease is not None else self.abort_request_timeout


def _scalar(value: object) -> object:
    if value is None or type(value) in (bool, int, float, str):
        return value
    return ConfigMarker.OPAQUE


class _ConfigResolver:
    """Collect candidates in ascending priority while reading each setting."""

    def __init__(self, extra: Mapping[str, Any]):
        self.extra = extra
        self._sources: dict[str, tuple[ConfigSource, ...]] = {}
        self._inactive: set[str] = set()

    def record(self, key: str, *entries: ConfigSource) -> None:
        assert entries and key not in self._sources
        self._sources[key] = entries

    def resolve(
        self,
        key: str,
        default: Any,
        normalize: Callable[[Any], Any] | None = None,
        *,
        default_source: str = _DEFAULT,
        none_means_unset: bool = False,
    ) -> Any:
        first = ConfigSource(default_source, default)
        raw = self.extra.get(key, ConfigMarker.UNSET)
        if raw is ConfigMarker.UNSET or (raw is None and none_means_unset):
            self.record(key, first)
            return default
        value = raw if normalize is None else normalize(raw)
        # Same-type normalizations leave raw_value unset, even if the value changes.
        original = _scalar(raw) if type(raw) is not type(value) else ConfigMarker.UNSET
        self.record(key, first, ConfigSource(_EXTRA, _scalar(value), original))
        return value

    def inactive(
        self, key: str, *, source: str = _EXTRA, raw: Any = ConfigMarker.UNSET
    ) -> None:
        assert key not in self._sources and key not in self._inactive
        self._inactive.add(key)
        if source == _EXTRA:
            raw = self.extra.get(key, ConfigMarker.UNSET)
        if raw is not ConfigMarker.UNSET:
            self.record(key, ConfigSource(source, _scalar(raw)))

    def tent_overrides(self, *, active: bool) -> Any:
        # Only the adapter consumes and validates the opaque subtree.
        key = "tent_config"
        if not active:
            self._inactive.add(key)
        raw = self.extra.get(key, ConfigMarker.UNSET)
        if raw is ConfigMarker.UNSET:
            return None
        marker = None if raw is None else ConfigMarker.OPAQUE
        if type(raw) is dict and not raw:
            marker = ConfigMarker.EMPTY_MAPPING
        self.record(key, ConfigSource(_EXTRA, marker))
        return raw if active else None

    @property
    def sources(self) -> Sources:
        return MappingProxyType(self._sources.copy())

    @property
    def inactive_keys(self) -> frozenset[str]:
        return frozenset(self._inactive)


def _parse_mode(mode: str) -> str:
    if mode not in ("request", "layerwise"):
        raise ValueError("Mooncake transfer_mode must be request or layerwise")
    return mode


def _parse_interval(interval: int) -> int:
    if type(interval) is not int or interval < 1:
        raise ValueError(
            "Mooncake layerwise_transfer_interval must be a positive integer"
        )
    return interval


def normalize_bootstrap_origin(value: str) -> str:
    """Normalize an HTTP origin used for a Mooncake bootstrap server."""
    if not isinstance(value, str):
        raise ValueError("allowed_bootstrap_servers entries must be strings")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(
            f"Invalid Mooncake bootstrap server origin: {value!r}"
        ) from exc
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Mooncake bootstrap server origins must be plain HTTP origins "
            "without credentials, paths, queries, or fragments"
        )
    if port == 0:
        raise ValueError("Mooncake bootstrap server origin port must be positive")
    host = parsed.hostname.rstrip(".").lower()
    if not host:
        raise ValueError("Mooncake bootstrap server origin must include a hostname")
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{80 if port is None else port}"


def _parse_allowed_bootstrap_servers(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("allowed_bootstrap_servers must be a list of HTTP origins")
    return tuple(normalize_bootstrap_origin(origin) for origin in value)


def _parse_lease(duration: Any) -> float | None:
    if duration is None:
        return None
    duration = float(duration)
    if duration <= 0:
        raise ValueError(f"kv_lease_duration must be positive, got {duration}.")
    return duration


def parse_transfer_timeout_s(value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise RuntimeError(
            "The TENT transfer timeout must be a finite non-negative number."
        )
    return float(value)


def _canonical(value: object) -> bool:
    return value is True


def only_restores_canonical_kv(kv: KVTransferConfig) -> bool:
    return _canonical(kv.kv_connector_extra_config.get("canonical_kv", False))


def supports_sleep_mode(kv: KVTransferConfig, environ: Mapping[str, str]) -> bool:
    extra = kv.kv_connector_extra_config
    if _parse_mode(extra.get("transfer_mode", _DEFAULT_MODE)) == "layerwise":
        return False
    # Sleep checks presence, even for switches the backend considers disabled.
    if any(
        name in environ
        for name in (
            "MC_FORCE_MNNVL",
            "MC_INTRANODE_NVLINK",
            "MC_USE_TENT",
            "MC_USE_TEV1",
        )
    ):
        return False
    return extra.get("mooncake_protocol", _DEFAULT_PROTOCOL) == "rdma"


def resolve_connector_config(kv: KVTransferConfig) -> MooncakeConnectorConfig:
    r = _ConfigResolver(kv.kv_connector_extra_config)
    mode = r.resolve("transfer_mode", _DEFAULT_MODE, _parse_mode)
    interval = None
    if mode == "layerwise":
        interval = r.resolve("layerwise_transfer_interval", 1, _parse_interval)
    else:
        r.inactive("layerwise_transfer_interval")
    return MooncakeConnectorConfig(
        transfer_mode=mode,
        layerwise_transfer_interval=interval,
        kv_lease_duration=r.resolve("kv_lease_duration", None, _parse_lease),
        canonical_kv=r.resolve("canonical_kv", False, _canonical),
        mamba_checkpoint_backoff=r.resolve("mamba_checkpoint_backoff", False, bool),
        sources=r.sources,
        inactive_keys=r.inactive_keys,
    )


def resolve_worker_config(
    extra: Mapping[str, Any],
    *,
    uses_worker_pool: bool,
    connector: MooncakeConnectorConfig,
    engine_sources: tuple[tuple[str, EngineKind], ...],
    needs_bootstrap_registration: bool,
    get_typed: Callable[[str], Any],
    is_set: Callable[[str], bool],
    get_raw: Callable[[str], str | None],
    tent_default_timeout_s: float,
) -> tuple[MooncakeWorkerConfig, Any]:
    """Return the snapshot and raw overrides for validation by the TENT adapter."""
    r = _ConfigResolver(extra)
    if uses_worker_pool:
        workers = r.resolve("num_workers", 10)
    else:
        r.inactive("num_workers")
        workers = None

    engine = engine_sources[-1][1]
    r.record("transfer_engine", *(ConfigSource(k, v) for k, v in engine_sources))

    def env(key: str, name: str) -> Any:
        source = name if is_set(name) else _DEFAULT
        value = get_typed(name)
        r.record(key, ConfigSource(source, value))
        return value

    address = None
    if needs_bootstrap_registration:
        address = r.resolve("bootstrap_server_address", None)
    else:
        r.inactive("bootstrap_server_address")
    name = "VLLM_MOONCAKE_BOOTSTRAP_PORT"
    port = None
    if needs_bootstrap_registration and address is None:
        port = env("bootstrap_port", name)
    else:
        raw = get_raw(name)
        r.inactive(
            "bootstrap_port",
            source=name,
            raw=ConfigMarker.UNSET if raw is None else raw,
        )

    timeout = None
    if engine == "tent":
        timeout = r.resolve(
            "transfer_timeout_s",
            tent_default_timeout_s,
            parse_transfer_timeout_s,
            default_source="adapter_default",
            none_means_unset=True,
        )
    else:
        r.inactive("transfer_timeout_s")
    overrides = r.tent_overrides(active=engine == "tent")
    key = "config_report_dir"
    report_dir = extra.get(key, ConfigMarker.UNSET)
    default = report_dir is ConfigMarker.UNSET
    if default:
        report_dir = get_typed("VLLM_CACHE_ROOT")
    # An empty string disables output. None flags an invalid path if a report exists.
    if not default and (report_dir is None or report_dir == ""):
        report_dir = ""
    elif (
        not isinstance(report_dir, str)
        or not os.path.isabs(report_dir)
        or any(c in report_dir for c in "\x00\r\n")
    ):
        report_dir = None
    elif default:
        report_dir = os.path.join(report_dir, "mooncake", "config_reports")
    r.record(key, ConfigSource(_DEFAULT if default else _EXTRA, report_dir))
    cfg = MooncakeWorkerConfig(
        connector=connector,
        transfer_engine=engine,
        mooncake_protocol=r.resolve("mooncake_protocol", _DEFAULT_PROTOCOL),
        device_name=r.resolve("device_name", ""),
        num_workers=workers,
        bootstrap_server_address=address,
        allowed_bootstrap_servers=r.resolve(
            "allowed_bootstrap_servers", (), _parse_allowed_bootstrap_servers
        ),
        bootstrap_port=port,
        connector_timeout=env("connector_timeout", "VLLM_MOONCAKE_CONNECTOR_TIMEOUT"),
        abort_request_timeout=env(
            "abort_request_timeout", "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT"
        ),
        transfer_timeout_s=timeout,
        config_report_dir=report_dir,
        sources=r.sources,
        inactive_keys=r.inactive_keys,
    )
    return cfg, overrides
