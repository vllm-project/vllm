# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CUDA device-map parsing, automatic bijection resolution, and env rewriting."""

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import regex as re

CRIU_PLUGIN_OPTION = "cuda_plugin.device-map"

# Match only full GPU UUIDs so MIG instances are rejected rather than rewritten.
_GPU_UUID = re.compile(
    r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z",
    re.IGNORECASE | re.ASCII,
)
_DEVICE_ENVIRONMENT = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")


class SnapshotDeviceMapError(RuntimeError):
    """The requested GPU mapping cannot be used for this snapshot."""


def _canonical_gpu_uuid(value: str) -> str | None:
    stripped = value.strip()
    if _GPU_UUID.match(stripped) is None:
        return None
    # nvidia-smi and NVML spell GPU UUIDs as "GPU-" plus lowercase hex.
    return f"GPU-{stripped[4:].lower()}"


def normalize_gpu_uuid(value: str) -> str:
    """Canonicalize a GPU UUID to lowercase hex, leaving non-UUIDs stripped."""
    return _canonical_gpu_uuid(value) or value.strip()


def _rewrite_device_list(
    value: str,
    mapping: dict[str, str] | None = None,
    *,
    canonicalize_unmapped: bool = False,
) -> str:
    entries = []
    for entry in value.split(","):
        stripped = entry.strip()
        canonical = _canonical_gpu_uuid(stripped)
        if mapping is None:
            replacement = canonical
        elif canonical is not None:
            replacement = mapping.get(
                canonical, canonical if canonicalize_unmapped else None
            )
        else:
            replacement = None
        if replacement is None or replacement == stripped:
            entries.append(entry)
        else:
            entries.append(entry.replace(stripped, replacement, 1))
    return ",".join(entries)


def normalize_device_environment_value(value: str) -> str:
    """Canonicalize GPU UUID entries in a comma-separated device list."""
    return _rewrite_device_list(value)


@dataclass(frozen=True, slots=True)
class DeviceMap:
    """Validated GPU UUID bijection passed to CRIU and applied to environments."""

    pairs: tuple[tuple[str, str], ...]

    @property
    def option(self) -> str:
        return ",".join(f"{source}={target}" for source, target in self.pairs)

    def target_for(self, gpu_uuid: str) -> str | None:
        """Return the mapped target UUID for `gpu_uuid`, or `None` if absent."""
        return dict(self.pairs).get(normalize_gpu_uuid(gpu_uuid))

    def as_captured(self, value: str) -> str | None:
        """Rewrite restore-host device names back to captured names.

        Returns `None` if `value` names a source GPU that was mapped away with
        no incoming pair.
        """
        reverse = {target: source for source, target in self.pairs}
        unmapped_sources = {source for source, _ in self.pairs} - set(reverse)
        if any(
            normalize_gpu_uuid(entry) in unmapped_sources for entry in value.split(",")
        ):
            return None
        return _rewrite_device_list(value, reverse, canonicalize_unmapped=True)

    def as_restored(self, value: str) -> str:
        """Rewrite captured device names to restore-host names."""
        return _rewrite_device_list(value, dict(self.pairs))


def _parse_pair(entry: str) -> tuple[str, str]:
    source_raw, separator, target_raw = entry.partition("=")
    if not separator:
        raise SnapshotDeviceMapError("--device-map must be OLD_UUID=NEW_UUID")
    parsed: list[str] = []
    for name, raw in (("source", source_raw), ("target", target_raw)):
        uuid = _canonical_gpu_uuid(raw)
        if uuid is None:
            raise SnapshotDeviceMapError(
                f"--device-map {name} is not a GPU UUID: {raw.strip()}"
            )
        parsed.append(uuid)
    return parsed[0], parsed[1]


def parse_device_map(spec: str) -> DeviceMap:
    """Parse one or more `OLD_UUID=NEW_UUID` pairs."""
    entries = spec.split(",")
    if any(not entry.strip() for entry in entries):
        raise SnapshotDeviceMapError("--device-map must be OLD_UUID=NEW_UUID")
    pairs = [_parse_pair(entry) for entry in entries]
    if all(source == target for source, target in pairs):
        raise SnapshotDeviceMapError("--device-map must name two different GPUs")
    sources = [source for source, _ in pairs]
    targets = [target for _, target in pairs]
    if len(set(sources)) != len(sources) or len(set(targets)) != len(targets):
        raise SnapshotDeviceMapError("--device-map must name each GPU once")
    return DeviceMap(tuple(pairs))


def _normalize_gpu_list(gpus: Sequence[str], *, label: str) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in gpus:
        uuid = _canonical_gpu_uuid(raw)
        if uuid is None:
            raise SnapshotDeviceMapError(
                f"--device-map auto found invalid {label} GPU UUID: {raw.strip()}"
            )
        if uuid in seen:
            raise SnapshotDeviceMapError(
                f"--device-map auto found duplicate {label} GPU UUID: {uuid}"
            )
        seen.add(uuid)
        normalized.append(uuid)
    return tuple(normalized)


def _target_uuid_from_cuda_visible_devices(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    entries = [entry.strip() for entry in value.split(",")]
    uuids: list[str] = []
    for entry in entries:
        canonical = _canonical_gpu_uuid(entry)
        if canonical is not None:
            uuids.append(canonical)
        elif entry.upper().startswith(("GPU-", "MIG-")):
            raise SnapshotDeviceMapError(
                f"CUDA_VISIBLE_DEVICES contains an invalid GPU UUID: {entry}"
            )
    if not uuids:
        return None
    if len(entries) != 1:
        raise SnapshotDeviceMapError(
            "--device-map auto requires a single GPU UUID in "
            "CUDA_VISIBLE_DEVICES, or an explicit --device-map"
        )
    return uuids[0]


def build_auto_device_map(
    captured_uuid: str,
    source_gpus: Sequence[str],
    target_gpus: Sequence[str],
    *,
    cuda_visible_devices: str | None = None,
) -> DeviceMap | None:
    """Build a full GPU bijection for `--device-map auto`, or `None` if unchanged."""
    captured = _canonical_gpu_uuid(captured_uuid)
    if captured is None:
        raise SnapshotDeviceMapError(
            f"captured GPU is not a GPU UUID: {captured_uuid.strip()}"
        )
    targets = _normalize_gpu_list(target_gpus, label="target")
    if not targets:
        raise SnapshotDeviceMapError(
            "--device-map auto could not find any visible GPU on this host"
        )
    if source_gpus:
        sources = _normalize_gpu_list(source_gpus, label="source")
        if captured not in sources:
            raise SnapshotDeviceMapError(
                "--device-map auto cannot map snapshot: captured GPU "
                f"{captured} is not in the manifest's gpu_inventory"
            )
    elif len(targets) == 1:
        sources = (captured,)
    else:
        raise SnapshotDeviceMapError(
            "--device-map auto on a multi-GPU host requires a manifest with "
            "gpu_inventory; recreate the snapshot or pass an explicit "
            "--device-map"
        )
    if len(sources) != len(targets):
        raise SnapshotDeviceMapError(
            "--device-map auto requires the same number of visible GPUs as "
            f"capture (captured {len(sources)}, found {len(targets)}); "
            "pass an explicit --device-map or match visible GPU count"
        )

    target_hint = _target_uuid_from_cuda_visible_devices(cuda_visible_devices)
    if target_hint is not None:
        if target_hint not in targets:
            raise SnapshotDeviceMapError(
                f"CUDA_VISIBLE_DEVICES names {target_hint}, which is not "
                "among the visible GPUs on this host"
            )
        target = target_hint
    else:
        target = targets[sources.index(captured)]

    mapping = {captured: target}
    rem_src = [gpu for gpu in sources if gpu != captured]
    rem_dst = [gpu for gpu in targets if gpu != target]
    shared = set(rem_src) & set(rem_dst)
    mapping.update((gpu, gpu) for gpu in shared)
    mapping.update(
        zip(
            (gpu for gpu in rem_src if gpu not in shared),
            (gpu for gpu in rem_dst if gpu not in shared),
            strict=True,
        )
    )

    pairs = tuple((source, mapping[source]) for source in sources)
    if all(source == destination for source, destination in pairs):
        return None
    return DeviceMap(pairs=pairs)


def resolve_device_map(spec: str | None, captured_uuid: str) -> DeviceMap | None:
    """Parse an explicit mapping and check it covers `captured_uuid`."""
    if spec is None:
        return None
    device_map = parse_device_map(spec)
    if device_map.target_for(captured_uuid) is None:
        raise SnapshotDeviceMapError(
            "--device-map does not map the GPU the snapshot was captured on: "
            f"{normalize_gpu_uuid(captured_uuid)}"
        )
    return device_map


def apply_device_map_environment(device_map: DeviceMap | str) -> None:
    """Rewrite GPU UUIDs in this process's device env and refresh `vllm.envs`."""
    resolved = (
        parse_device_map(device_map) if isinstance(device_map, str) else device_map
    )
    rewritten = False
    for name in _DEVICE_ENVIRONMENT:
        value = os.environ.get(name)
        if value is None:
            continue
        restored = resolved.as_restored(value)
        if restored != value:
            os.environ[name] = restored
            rewritten = True
    if rewritten and "vllm.envs" in sys.modules:
        import vllm.envs as envs_module

        if envs_module._is_envs_cache_enabled():
            envs_module.disable_envs_cache()
            envs_module.enable_envs_cache()
