# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Join the worker's startup settings with one optional Mooncake v1 snapshot."""

import os
import socket
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import regex as re
import torch.distributed as dist
import yaml

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    ConfigMarker,
    MooncakeWorkerConfig,
    PeermemEnvObservation,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    TransferBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.tent import (
    TentTransferBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.tent_config import (
    device_list,
)
from vllm.logger import init_logger
from vllm.utils.file_utils import atomic_writer

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)
_Record = dict[str, Any]
_Settings = dict[str, _Record]
_TENT = "mooncake.tent."
_TRANSPORT = _TENT + "transports."
_IMPLEMENTATION = "mooncake.engine.implementation"
_WHITELIST = _TENT + "topology.rdma_whitelist"
_DEVICE_LISTS = (_WHITELIST, _TENT + "topology.rdma_blacklist")
_AUTO = ("auto_selected", "auto_discovered", "dns_resolved", "p2p_generated")


def _settings(raw: _Record, caller_sources: dict[str, list[str]]) -> _Settings:
    """Preserve Mooncake's public v1 fields, including extensions."""
    settings: _Settings = {}
    for key, item in raw.items():
        if not (
            isinstance(key, str)
            and key.startswith("mooncake.")
            and isinstance(item, dict)
        ):
            continue
        row = item.copy()
        for name in ("history", "devices"):
            entries = row.pop(name, None)
            if isinstance(entries, list):
                row[name] = [e for e in entries if isinstance(e, dict)]
        sources = caller_sources.get(key.removeprefix(_TENT))
        if sources and any(
            r.get("source") == "caller_config" for r in [row, *row.get("history", [])]
        ):
            row["caller_sources"] = sources
        settings[key] = row
    return settings


def _local_settings(cfg: MooncakeWorkerConfig) -> _Settings:
    settings = {}
    for snapshot in (cfg.connector, cfg):
        for key, entries in snapshot.sources.items():
            if key in ("canonical_kv", "mamba_checkpoint_backoff", "config_report_dir"):
                continue
            selected = entries[-1]
            value = selected.value
            if value is ConfigMarker.EMPTY_MAPPING:
                resolved: Any = {}
            else:
                resolved = None if value is ConfigMarker.OPAQUE else value
            row: _Record = {
                "source": selected.source,
                "resolved": resolved,
                "effective": resolved,
            }
            if key in snapshot.inactive_keys:
                row.update(effective=None, reason="inactive")
            elif value is ConfigMarker.OPAQUE:
                row.update(effective=None, reason="opaque")
            elif key == "bootstrap_port" or (
                key == "bootstrap_server_address" and value is not None
            ):
                row.update(effective=None, reason="pending")
            if len(entries) > 1:
                row["history"] = [
                    {"source": e.source, "value": e.value} for e in entries[:-1]
                ]
            settings["vllm." + key] = row
    return settings


def _different(key: str, left: Any, right: Any) -> bool:
    if type(left) is not type(right) or "<redacted>" in (left, right):
        return False
    if key in _DEVICE_LISTS and device_list(left) and device_list(right):
        return set(left) != set(right)
    return type(left) in (bool, int, float, str) and left != right


def _competing_inputs(key: str, row: _Record, explicit_caller: bool) -> _Record:
    values: dict[str, Any] = {}
    for entry in [row, *row.get("history", [])]:
        source = entry.get("source")
        if (
            not isinstance(source, str)
            or source in values
            or source in ("<redacted>", "derived", "")
            or source.endswith("_default")
        ):
            continue
        if source == "caller_config" and not explicit_caller:
            continue
        value = entry.get("resolved" if entry is row else "value")
        for name, other in values.items():
            if _different(key, other, value):
                return {name: other, source: value}
        values[source] = value
    return {}


def _evidence(key: str, row: _Record) -> _Record:
    return {
        "key": key,
        **{f: row[f] for f in ("effective", "reason", "device") if f in row},
    }


def _changed(key: str, row: _Record) -> list[_Record]:
    def changed(item: _Record) -> bool:
        if "effective" not in item or item.get("reason") == "inactive":
            return False
        reason = item.get("reason")
        if item["effective"] is None:
            return reason in ("http_start_failed", "invalid_config")
        return reason not in _AUTO and _different(
            key, row.get("resolved"), item["effective"]
        )

    devices = [_evidence(key, d) for d in row.get("devices", []) if changed(d)]
    return devices or ([_evidence(key, row)] if changed(row) else [])


def validate_settings(
    cfg: MooncakeWorkerConfig,
    settings: _Settings,
    caller_sources: dict[str, list[str]],
    rdma_whitelist: list[str],
) -> _Record:
    """Compare independent evidence before deciding whether startup can continue."""
    errors: list[_Record] = []
    warnings: list[_Record] = []
    checked: list[str] = []
    consumed: set[str] = set()

    def effective(key: str) -> Any:
        return settings.get(key, {}).get("effective")

    def conflict(key: str, expected: Any, keys: list[str], fatal: bool = True) -> None:
        item: _Record = {
            "key": key,
            "expected": expected,
            "evidence": [_evidence(k, settings[k]) for k in keys],
        }
        if sources := settings.get(key, {}).get("caller_sources"):
            item["caller_sources"] = sources
        consumed.update(keys)
        if fatal:
            errors.append(item)
        else:
            item["changes"] = ["effective_change"]
            warnings.append(item)

    impl = effective(_IMPLEMENTATION)
    if impl in ("tent", "te"):
        checked.append("implementation")
        if impl != cfg.transfer_engine:
            conflict("vllm.transfer_engine", cfg.transfer_engine, [_IMPLEMENTATION])
    if cfg.transfer_engine == "tent":
        protocol = cfg.mooncake_protocol
        evidence = []
        enable = _TRANSPORT + protocol + ".enable"
        if isinstance(effective(enable), bool):
            checked.append("protocol_installation")
            if not effective(enable):
                evidence.append(enable)
        for mode in ("force_tcp", "force_fabric"):
            key = _TRANSPORT + mode
            if isinstance(effective(key), bool):
                checked.append(mode)
                if effective(key) and (mode == "force_fabric" or protocol != "tcp"):
                    evidence.append(key)
        if evidence:
            conflict(
                "vllm.mooncake_protocol", protocol, evidence, cfg.protocol_explicit
            )

        if rdma_whitelist and effective(_TRANSPORT + "rdma.enable") is True:
            row = settings.get(_WHITELIST, {})
            actual = row.get("effective")
            if device_list(actual) and "<redacted>" not in actual:
                checked.append("rdma_whitelist")
                if set(rdma_whitelist) != set(actual):
                    conflict(_WHITELIST, rdma_whitelist, [_WHITELIST])
            elif (
                "effective" in row
                and actual is None
                and row.get("reason") == "inactive"
            ):
                conflict(_WHITELIST, rdma_whitelist, [_WHITELIST], False)

    tent = cfg.sources.get("tent_config")
    has_overrides = bool(tent and tent[-1].value is ConfigMarker.OPAQUE)
    for key, row in settings.items():
        if key in consumed or row.get("reason") == "inactive":
            continue
        changes = []
        explicit_caller = (
            cfg.transfer_engine == "tent"
            and key.startswith(_TENT)
            and bool(caller_sources.get(key.removeprefix(_TENT), has_overrides))
        )
        inputs = _competing_inputs(key, row, explicit_caller)
        if inputs:
            changes.append("input_override")
        if changed := _changed(key, row):
            changes.append("effective_change")
        if changes:
            warnings.append(
                {
                    "key": key,
                    "changes": changes,
                    **({"inputs": inputs} if inputs else {}),
                    "evidence": changed or [_evidence(key, row)],
                }
            )
    return {
        "result": "failed" if errors else "no_conflict",
        "checked": checked,
        "errors": errors,
        "warnings": warnings,
    }


def _publish(cfg: MooncakeWorkerConfig, report: _Record) -> str:
    worker = report["worker"]
    instance = worker["instance_id"]
    if cfg.config_report_dir is None:
        logger.warning("Invalid Mooncake config_report_dir, skipping YAML")
        return "invalid_dir"
    if not cfg.config_report_dir:
        return "disabled"
    try:
        if not isinstance(instance, str) or not re.fullmatch(r"[\w.-]+", instance):
            raise ValueError("Invalid instance ID")
        directory = Path(cfg.config_report_dir) / f"instance-{instance}"
        directory.mkdir(parents=True, exist_ok=True)
        rank = worker["rank"]
        suffix = "rank-unknown" if rank is None else f"rank{rank}"
        path = (
            directory
            / f"{worker['kv_role']}-{suffix}-pid{worker['pid']}-{uuid4().hex}.yaml"
        )
        with atomic_writer(path, encoding="utf-8") as stream:
            yaml.safe_dump(report, stream, sort_keys=False)
        return str(path)
    except Exception:
        logger.warning("Failed to write Mooncake configuration report")
        return "write_failed"


def startup_report(
    backend: TransferBackend,
    cfg: MooncakeWorkerConfig,
    *,
    vllm_config: "VllmConfig",
    engine_id: str,
    pp_rank: int,
    tp_rank: int,
    pcp_rank: int,
    peermem_env: PeermemEnvObservation | None,
) -> str | None:
    """Report once. Return a failure description only for confirmed conflicts."""
    try:
        getter = backend.config_report_reader
        if getter is None:
            return None
        raw = getter()
    except Exception:
        raw = None
    if (
        not isinstance(raw, dict)
        or type(raw.get("schema_version")) is not int
        or raw["schema_version"] != 1
        or not isinstance(raw.get("settings"), dict)
    ):
        logger.warning(
            "Cannot read Mooncake configuration report, skipping native checks"
        )
        return None

    tent = backend if isinstance(backend, TentTransferBackend) else None
    sources = tent.caller_sources if tent else {}
    settings = _settings(raw["settings"], sources)
    validation = validate_settings(
        cfg, settings, sources, tent.rdma_whitelist if tent else []
    )
    kv = vllm_config.kv_transfer_config
    assert kv is not None
    parallel = vllm_config.parallel_config
    rank = dist.get_rank() if dist.is_initialized() else None
    instance = vllm_config.instance_id
    worker: _Record = {
        "instance_id": instance,
        "engine_id": engine_id,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "connector": kv.kv_connector,
        "kv_role": kv.kv_role,
        "rank": rank,
        "dp_rank": parallel.data_parallel_index,
        "local_dp_rank": parallel.data_parallel_rank_local,
        "pp_rank": pp_rank,
        "tp_rank": tp_rank,
        "pcp_rank": pcp_rank,
    }
    if peermem_env is not None:
        worker["peermem_env"] = asdict(peermem_env)
    errors = validation["errors"]
    warnings = validation["warnings"]
    for item in errors:
        logger.error(
            "Mooncake rank=%s key=%s expected=%s evidence=%s",
            rank,
            item["key"],
            item["expected"],
            item["evidence"],
        )
    settings.update(_local_settings(cfg))
    for item in warnings:
        key = item["key"]
        row = settings[key]
        logger.warning(
            "Mooncake rank=%s key=%s changes=%s inputs=%s evidence=%s",
            rank,
            key,
            item["changes"],
            item.get("inputs")
            or {"source": row.get("source"), "resolved": row.get("resolved")},
            item["evidence"],
        )

    report = {
        "report_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "worker": worker,
        "native": {"schema_version": raw["schema_version"]},
        "validation": validation,
        "settings": settings,
    }
    location = _publish(cfg, report)
    names = ", ".join(item["key"] for item in errors)
    logger.info(
        "Mooncake configuration instance=%s host=%s rank=%s adapter=%s "
        "checked=%s result=%s warnings=%d errors=%d keys=%s report=%s",
        instance,
        worker["hostname"],
        rank,
        cfg.transfer_engine,
        ",".join(validation["checked"]) or "none",
        validation["result"],
        len(warnings),
        len(errors),
        names or "none",
        location,
    )
    if errors:
        return (
            f"Mooncake configuration failed on rank={rank} "
            f"conflicts={len(errors)} ({names}) report={location}"
        )
    return None
