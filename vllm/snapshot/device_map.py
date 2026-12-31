# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CUDA device-map parsing, automatic bijection resolution, and validation."""

from collections.abc import Sequence
from dataclasses import dataclass

import regex as re

CRIU_PLUGIN_OPTION = "cuda_plugin.device-map"

# Match only full GPU UUIDs so MIG instances are rejected rather than rewritten.
_GPU_UUID = re.compile(
    r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z",
    re.IGNORECASE | re.ASCII,
)
_SPEC_FORMAT = "--device-map must be 'auto', a GPU UUID, or OLD_UUID=NEW_UUID[,...]"


class SnapshotDeviceMapError(RuntimeError):
    """The requested GPU mapping cannot be used for this snapshot."""


def canonical_gpu_uuid(value: str) -> str | None:
    """Return a canonical lowercase-hex GPU UUID, or `None` if invalid."""
    stripped = value.strip()
    if _GPU_UUID.match(stripped) is None:
        return None
    # nvidia-smi and NVML spell GPU UUIDs as "GPU-" plus lowercase hex.
    return f"GPU-{stripped[4:].lower()}"


def normalize_gpu_uuid(value: str) -> str:
    """Canonicalize a GPU UUID to lowercase hex, leaving non-UUIDs stripped."""
    return canonical_gpu_uuid(value) or value.strip()


@dataclass(frozen=True, slots=True)
class DeviceMap:
    """Validated GPU UUID mapping passed to CRIU on snapshot restore."""

    pairs: tuple[tuple[str, str], ...]

    @property
    def option(self) -> str:
        return ",".join(f"{source}={target}" for source, target in self.pairs)

    def target_for(self, gpu_uuid: str) -> str | None:
        """Return the mapped target UUID for `gpu_uuid`, or `None` if absent."""
        return dict(self.pairs).get(normalize_gpu_uuid(gpu_uuid))


def _parse_pair(entry: str) -> tuple[str, str]:
    source_raw, separator, target_raw = entry.partition("=")
    if not separator:
        raise SnapshotDeviceMapError("--device-map must be OLD_UUID=NEW_UUID")
    parsed: list[str] = []
    for name, raw in (("source", source_raw), ("target", target_raw)):
        uuid = canonical_gpu_uuid(raw)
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
    sources = [source for source, _ in pairs]
    targets = [target for _, target in pairs]
    if len(set(sources)) != len(sources) or len(set(targets)) != len(targets):
        raise SnapshotDeviceMapError("--device-map must name each GPU once")
    return DeviceMap(tuple(pairs))


def _normalize_gpu_list(gpus: Sequence[str], *, label: str) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in gpus:
        uuid = canonical_gpu_uuid(raw)
        if uuid is None:
            raise SnapshotDeviceMapError(
                f"--device-map found invalid {label} GPU UUID: {raw.strip()}"
            )
        if uuid in seen:
            raise SnapshotDeviceMapError(
                f"--device-map found duplicate {label} GPU UUID: {uuid}"
            )
        seen.add(uuid)
        normalized.append(uuid)
    return tuple(normalized)


def build_auto_device_map(
    captured_uuid: str,
    source_gpus: Sequence[str],
    target_gpus: Sequence[str],
    *,
    target_uuid: str | None = None,
) -> DeviceMap | None:
    """Build a GPU UUID map for `auto` or a target GPU UUID.

    Returns `None` when the visible GPU inventory is unchanged and every
    mapped GPU already matches its captured UUID.
    """
    captured = canonical_gpu_uuid(captured_uuid)
    if captured is None:
        raise SnapshotDeviceMapError(
            f"captured GPU is not a GPU UUID: {captured_uuid.strip()}"
        )
    targets = _normalize_gpu_list(target_gpus, label="target")
    if not targets:
        raise SnapshotDeviceMapError(
            "--device-map could not find any visible GPU on this host"
        )
    if source_gpus:
        sources = _normalize_gpu_list(source_gpus, label="source")
        if captured not in sources:
            raise SnapshotDeviceMapError(
                "--device-map cannot map snapshot: captured GPU "
                f"{captured} is not in the manifest's gpu_inventory"
            )
    elif len(targets) == 1:
        sources = (captured,)
    else:
        raise SnapshotDeviceMapError(
            "--device-map on a multi-GPU host requires a manifest with "
            "gpu_inventory; recreate the snapshot or pass an explicit "
            "OLD_UUID=NEW_UUID[,...] map"
        )
    if len(sources) != len(targets) and not (
        target_uuid is not None and len(sources) == 1
    ):
        if target_uuid is None and len(sources) == 1:
            raise SnapshotDeviceMapError(
                "--device-map auto requires the same number of visible GPUs as "
                f"capture (captured 1, found {len(targets)}); pass "
                "--device-map GPU-<target> to choose a target GPU"
            )
        raise SnapshotDeviceMapError(
            "--device-map requires the same number of visible GPUs as "
            f"capture (captured {len(sources)}, found {len(targets)}); "
            "match the visible GPU count or pass an explicit "
            "OLD_UUID=NEW_UUID[,...] map"
        )

    if target_uuid is not None:
        canonical_target = canonical_gpu_uuid(target_uuid)
        if canonical_target is None:
            raise SnapshotDeviceMapError(
                f"--device-map target is not a GPU UUID: {target_uuid.strip()}"
            )
        if canonical_target not in targets:
            raise SnapshotDeviceMapError(
                f"--device-map target {canonical_target} is not among the "
                "visible GPUs on this host"
            )
        target = canonical_target
    else:
        target = targets[sources.index(captured)]

    mapping = {captured: target}
    if len(sources) > 1:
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
    if sources == targets and all(
        source == destination for source, destination in pairs
    ):
        return None
    return DeviceMap(pairs=pairs)


def _validate_explicit_device_map(
    device_map: DeviceMap,
    source_gpus: Sequence[str],
    target_gpus: Sequence[str],
) -> bool:
    """Validate an explicit map and return whether capture and restore see the
    same ordered GPU inventory.
    """
    targets = _normalize_gpu_list(target_gpus, label="target")
    if not targets:
        raise SnapshotDeviceMapError(
            "--device-map could not find any visible GPU on this host"
        )
    sources: tuple[str, ...] = ()
    if source_gpus:
        sources = _normalize_gpu_list(source_gpus, label="source")
        source_set = set(sources)
        extra_sources = [
            source for source, _ in device_map.pairs if source not in source_set
        ]
        if extra_sources:
            raise SnapshotDeviceMapError(
                "--device-map names source GPU(s) not in the manifest's "
                f"gpu_inventory: {', '.join(extra_sources)}"
            )
        mapped_sources = {source for source, _ in device_map.pairs}
        missing_sources = [gpu for gpu in sources if gpu not in mapped_sources]
        if missing_sources:
            raise SnapshotDeviceMapError(
                "--device-map must cover every GPU in the manifest's "
                f"gpu_inventory; missing source GPU(s): {', '.join(missing_sources)}"
            )
    target_set = set(targets)
    extra_targets = [
        target for _, target in device_map.pairs if target not in target_set
    ]
    if extra_targets:
        raise SnapshotDeviceMapError(
            "--device-map names target GPU(s) not visible on this host: "
            f"{', '.join(extra_targets)}"
        )
    if not source_gpus:
        mapped_targets = {target for _, target in device_map.pairs}
        missing_targets = [gpu for gpu in targets if gpu not in mapped_targets]
        if missing_targets:
            raise SnapshotDeviceMapError(
                "--device-map must cover every visible GPU on this host; "
                f"missing target GPU(s): {', '.join(missing_targets)}"
            )
        return len(targets) == 1
    return sources == targets


def resolve_device_map(
    spec: str | None,
    captured_uuid: str,
    source_gpus: Sequence[str],
    target_gpus: Sequence[str],
) -> DeviceMap | None:
    """Resolve `auto`, a single target GPU UUID, or an explicit GPU map."""
    if spec is None:
        return None
    stripped = spec.strip()
    if not stripped:
        raise SnapshotDeviceMapError(_SPEC_FORMAT)
    if stripped.lower() == "auto":
        return build_auto_device_map(captured_uuid, source_gpus, target_gpus)
    if "=" not in stripped:
        target_uuid = canonical_gpu_uuid(stripped)
        if target_uuid is None:
            raise SnapshotDeviceMapError(f"{_SPEC_FORMAT}; got: {stripped}")
        return build_auto_device_map(
            captured_uuid,
            source_gpus,
            target_gpus,
            target_uuid=target_uuid,
        )
    device_map = parse_device_map(stripped)
    if device_map.target_for(captured_uuid) is None:
        raise SnapshotDeviceMapError(
            "--device-map does not map the GPU the snapshot was captured on: "
            f"{normalize_gpu_uuid(captured_uuid)}"
        )
    same_inventory = _validate_explicit_device_map(device_map, source_gpus, target_gpus)
    if same_inventory and all(source == target for source, target in device_map.pairs):
        return None
    return device_map
