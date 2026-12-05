# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Restore a snapshot onto a different GPU of the same model.

CRIU captures CUDA state together with the UUID of the GPU it came from. Since
CRIU 4.3 the CUDA plugin accepts `cuda_plugin.device-map` during restore, so
the controller passes the mapping to CRIU instead of wrapping the plugin. The
restored process tree also keeps naming the captured GPU in its own
environment, and every process has to rewrite that view for itself.

The CUDA checkpoint helper expects the map to cover every GPU visible to it.
A container that exposes one GPU needs one pair; a host or container that
exposes several needs the full map. One pair maps the captured GPU to the
target, and any remaining pairs cover the other visible GPUs. `--device-map
auto` builds that bijection from the manifest's `gpu_inventory` and the restore
host's visible GPUs.
"""

import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass

CRIU_PLUGIN_OPTION = "cuda_plugin.device-map"
AUTO_DEVICE_MAP = "auto"

# A full GPU UUID, so a MIG instance is rejected rather than substituted into a
# half-true environment.
_GPU_UUID = re.compile(
    r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z",
    re.IGNORECASE,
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


def _rewrite_device_list(
    value: str,
    mapping: dict[str, str] | None = None,
    *,
    canonicalize_unmapped: bool = False,
) -> str:
    # Environment values such as CUDA_VISIBLE_DEVICES are comma-separated
    # device lists. Replace whole UUID entries, keep their surrounding
    # whitespace, and leave anything else (an index, "all", an unmatched
    # non-UUID entry) untouched.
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
            continue
        leading = entry[: len(entry) - len(entry.lstrip())]
        trailing = entry[len(entry.rstrip()) :]
        entries.append(f"{leading}{replacement}{trailing}")
    return ",".join(entries)


def normalize_device_environment_value(value: str) -> str:
    """Canonicalize GPU UUID entries in a comma-separated device list."""
    return _rewrite_device_list(value)


@dataclass(frozen=True, slots=True)
class DeviceMap:
    """The captured GPU and the GPU map used to restore onto it.

    `source_uuid` and `target_uuid` identify the captured GPU's mapping.
    Additional pairs cover the other GPUs the CUDA checkpoint helper can see;
    all pairs are passed to CRIU unchanged and followed for environment
    rewrites.
    """

    pairs: tuple[tuple[str, str], ...]
    source_uuid: str
    target_uuid: str

    @property
    def option(self) -> str:
        return ",".join(f"{source}={target}" for source, target in self.pairs)

    def as_captured(self, value: str) -> str | None:
        """Rewrite this host's device names as the captured names.

        Returns `None` if `value` still names a source GPU that was mapped away
        and has no incoming pair, because no captured environment maps to it.
        """
        reverse = {target: source for source, target in self.pairs}
        unmapped_sources = {source for source, _ in self.pairs} - set(reverse)
        if any(
            (_canonical_gpu_uuid(entry.strip()) or entry.strip()) in unmapped_sources
            for entry in value.split(",")
        ):
            return None
        return _rewrite_device_list(value, reverse, canonicalize_unmapped=True)

    def as_restored(self, value: str) -> str:
        """Rewrite the captured device names as this host's names."""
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
    """Parse one or more `OLD_UUID=NEW_UUID` pairs.

    One pair maps the captured GPU to the target; additional pairs cover the
    other GPUs visible to the CUDA checkpoint helper.
    """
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
    source_uuid, target_uuid = next(
        (source, target) for source, target in pairs if source != target
    )
    return DeviceMap(tuple(pairs), source_uuid=source_uuid, target_uuid=target_uuid)


def is_auto_device_map(spec: str | None) -> bool:
    """Return whether the caller requested automatic GPU mapping."""
    return spec is not None and spec.strip().lower() == AUTO_DEVICE_MAP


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
    """Build a full GPU bijection for `--device-map auto`.

    Returns `None` when the captured GPU stays on the same physical GPU and the
    visible GPU set is unchanged, so restore can proceed without remapping.
    """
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
    elif len(targets) == 1:
        target = targets[0]
    else:
        target = targets[sources.index(captured)]

    mapping: dict[str, str] = {captured: target}
    remaining_sources = [gpu for gpu in sources if gpu != captured]
    remaining_targets = [gpu for gpu in targets if gpu != target]
    remaining_target_set = set(remaining_targets)
    unmatched_sources: list[str] = []
    for gpu in remaining_sources:
        if gpu in remaining_target_set:
            mapping[gpu] = gpu
            remaining_target_set.remove(gpu)
        else:
            unmatched_sources.append(gpu)
    unmatched_targets = [
        gpu for gpu in remaining_targets if gpu in remaining_target_set
    ]
    for source, destination in zip(unmatched_sources, unmatched_targets, strict=True):
        mapping[source] = destination

    pairs = tuple((source, mapping[source]) for source in sources)
    if all(source == destination for source, destination in pairs):
        return None
    return DeviceMap(pairs=pairs, source_uuid=captured, target_uuid=target)


def resolve_device_map(spec: str | None, captured_uuid: str) -> DeviceMap | None:
    """Parse the caller's mapping and check it against the captured GPU."""
    if spec is None:
        return None
    device_map = parse_device_map(spec)
    captured = _canonical_gpu_uuid(captured_uuid) or captured_uuid.strip()
    target = dict(device_map.pairs).get(captured)
    if target is None:
        raise SnapshotDeviceMapError(
            f"--device-map does not map the GPU the snapshot was captured on: "
            f"{captured}"
        )
    if target == captured:
        raise SnapshotDeviceMapError("--device-map must name two different GPUs")
    return DeviceMap(device_map.pairs, source_uuid=captured, target_uuid=target)


def apply_device_map_environment(device_map: DeviceMap) -> int:
    """Point this process's device visibility at the restored GPU.

    Assigning through `os.environ` goes through `putenv`, so both the
    interpreter's view and the C environment name the target. The initial
    environment block is left alone: it is the execve image, not the live
    environment. If `vllm.envs` has already enabled its process cache, refresh
    it so cached lookups such as `envs.CUDA_VISIBLE_DEVICES` see the target.
    """
    rewritten = 0
    for name in _DEVICE_ENVIRONMENT:
        value = os.environ.get(name)
        if value is None:
            continue
        restored = device_map.as_restored(value)
        if restored != value:
            os.environ[name] = restored
            rewritten += 1
    if rewritten:
        envs_module = sys.modules.get("vllm.envs")
        if envs_module is not None and envs_module._is_envs_cache_enabled():
            envs_module.disable_envs_cache()
            envs_module.enable_envs_cache()
    return rewritten
