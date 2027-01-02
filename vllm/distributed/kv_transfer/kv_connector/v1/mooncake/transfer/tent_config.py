# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping
from typing import Any, TypeGuard

from vllm.logger import init_logger

logger = init_logger(__name__)

SUPPORTED_PROTOCOLS = ("rdma", "tcp", "memfabric")

# TENT installs these by itself depending on how it was built, so a deployment
# that asked for one transport would still serve the others. NVLink stays
# available next to RDMA and is picked for same-host peers.
DISABLED_TRANSPORTS = ("gds", "hp_tcp", "io_uring", "mnnvl", "shm")


_MISSING = object()
_CLEARED = object()
_WHITELIST = "topology.rdma_whitelist"


def _inputs(overrides: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Read both spellings of a known path, including replacements of a parent."""
    value: Any = overrides
    for part in key.split("."):
        if not isinstance(value, Mapping):
            value = _CLEARED
            break
        value = value.get(part, _MISSING)
        if value is _MISSING:
            break
    fields = {} if value is _MISSING else {key: value}
    flat = key.replace(".", "/")
    if flat != key and flat in overrides and key != "transports.hp_tcp.enable":
        fields[flat] = overrides[flat]
    return fields


def device_list(value: object) -> TypeGuard[list[str]]:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _same_devices(devices: list[str], value: object) -> bool:
    return device_list(value) and set(devices) == set(value)


def _check_inputs(
    overrides: Mapping[str, Any],
    protocol: str | None,
    devices: list[str],
) -> None:
    conflicts = []
    if protocol is not None:
        enable = f"transports.{protocol}.enable"
        for path, value in _inputs(overrides, enable).items():
            if value is not True:
                conflicts.append(
                    f"mooncake_protocol={protocol} requires tent_config.{path}=true"
                )
        for key in ("force_tcp", "force_fabric"):
            if key == "force_tcp" and protocol == "tcp":
                continue
            for path, value in _inputs(overrides, f"transports.{key}").items():
                if value is True:
                    conflicts.append(
                        f"mooncake_protocol={protocol} conflicts with "
                        f"tent_config.{path}=true"
                    )

    if devices:
        for path, value in _inputs(overrides, _WHITELIST).items():
            if not _same_devices(devices, value):
                conflicts.append(f"device_name conflicts with tent_config.{path}")
    if conflicts:
        for message in conflicts:
            logger.error("Mooncake configuration conflict: %s", message)
        raise RuntimeError("Conflicting Mooncake settings: " + ", ".join(conflicts))


def build_tent_config(
    *,
    hostname: str,
    protocol: str,
    device_name: str,
    overrides: Mapping[str, Any] | None = None,
    protocol_explicit: bool = False,
) -> tuple[dict[str, Any], dict[str, list[str]], list[str]]:
    """Return the native config, local sources and requested RDMA filter.

    The resolved protocol selects the defaults. Only an explicit protocol
    constrains what the caller may set in tent_config.
    """
    if protocol not in SUPPORTED_PROTOCOLS:
        raise RuntimeError(
            "The TENT transfer engine supports "
            f"{', '.join(SUPPORTED_PROTOCOLS)}, got protocol {protocol!r}."
        )
    disabled = set(DISABLED_TRANSPORTS)
    if protocol != "rdma":
        disabled.add("nvlink")
    base: dict[str, Any] = {
        # Peers are addressed through the connector, so no metadata service.
        "metadata_type": "p2p",
        "rpc_server_hostname": hostname,
        "transports": {
            **{name: {"enable": False} for name in disabled},
            **{name: {"enable": protocol == name} for name in SUPPORTED_PROTOCOLS},
        },
        "metrics": {"enabled": False},
    }
    devices = [name.strip() for name in device_name.split(",") if name.strip()]
    if devices:
        base["topology"] = {"rdma_whitelist": devices}
    if overrides is not None and not isinstance(overrides, Mapping):
        raise RuntimeError(
            f"tent_config must be a mapping of TENT settings, got {type(overrides)}."
        )
    overrides = overrides or {}
    required_protocol = protocol if protocol_explicit else None
    _check_inputs(overrides, required_protocol, devices)
    return _merge_overrides(base, overrides, required_protocol, devices)


def _merge_overrides(
    base: dict[str, Any],
    overrides: Mapping[str, Any],
    required_protocol: str | None,
    devices: list[str],
) -> tuple[dict[str, Any], dict[str, list[str]], list[str]]:
    """Track only adapter fields and leave other native settings untouched."""
    parents: dict[str, dict[str, Any] | None] = {
        "metadata_type": base,
        "rpc_server_hostname": base,
        "metrics.enabled": base["metrics"],
        **{
            f"transports.{name}.enable": transport
            for name, transport in base["transports"].items()
        },
    }
    if devices or _inputs(overrides, _WHITELIST):
        parents[_WHITELIST] = base.get("topology")

    # An empty list marks an adapter default, distinct from an unknown key.
    sources: dict[str, list[str]] = {key: [] for key in parents}
    if required_protocol is not None:
        sources[f"transports.{required_protocol}.enable"] = ["mooncake_protocol"]
    if devices:
        sources[_WHITELIST] = ["device_name"]

    whitelist = devices
    for key, parent in parents.items():
        values = _inputs(overrides, key)
        if not values or values.get(key) is _CLEARED:
            continue
        # Leave conflicting spellings to Mooncake without guessing the winner.
        value, *aliases = values.values()
        if key == _WHITELIST:
            if not device_list(value) or any(
                not _same_devices(value, other) for other in aliases
            ):
                continue
            whitelist = list(value)
        elif any(other != value for other in aliases):
            continue
        sources[key].append("tent_config")
        if parent is not None and key not in values:
            # A nested default would shadow the caller's flat key.
            del parent[key.rsplit(".", 1)[-1]]

    return merge_tent_config(base, overrides), sources, whitelist


def merge_tent_config(
    base: Mapping[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = merge_tent_config(current, value)
        else:
            merged[key] = value
    return merged
