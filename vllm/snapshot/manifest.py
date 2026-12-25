# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math
import os
import stat
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from vllm.snapshot.device_map import (
    DeviceMap,
    canonical_gpu_uuid,
    normalize_gpu_uuid,
)


class SnapshotCompatibilityError(RuntimeError):
    """The snapshot identity does not match the requested runtime."""


class SnapshotSecurityError(RuntimeError):
    """The snapshot artifact does not meet the private-path contract."""


_MAX_PID = 2**31 - 1
# Manifest fields _backfill_legacy_fields fills in for artifacts written
# before the work-dir abstraction existed.
_WORK_DIR_FIELDS = frozenset({"portable", "work_dir", "cleanup_work_dir"})
_PositivePid = Annotated[int, Field(gt=0, le=_MAX_PID)]
_OracleTokenId = Annotated[int, Field(ge=0)]


class SnapshotRuntimeIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    vllm_version: str
    python_version: str
    torch_version: str
    cuda_runtime: str
    driver_version: str
    criu_version: str
    cuda_checkpoint_sha256: str
    kernel_release: str
    host_id: str
    gpu_name: str
    gpu_uuid: str
    environment: tuple[tuple[str, str], ...]


class SnapshotAttachment(BaseModel):
    """One generated file the artifact reproduces before CRIU reopens it.

    `digest` is the sha256 of the captured bytes, or `"cache"` for warm
    state the restore never verifies: a target that already has its own is
    left alone, and only a missing one is written back. `size` is the byte
    count of the copy the artifact holds, checked before a restore installs
    it, so a copy truncated in transit fails the restore and not the engine.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    path: str
    digest: str
    size: Annotated[int, Field(ge=0)]

    @field_validator("path")
    @classmethod
    def _require_absolute_path(cls, value: str) -> str:
        if not os.path.isabs(value) or os.path.normpath(value) != value:
            raise ValueError("attachment path must be absolute and normalized")
        return value


class SnapshotManifest(SnapshotRuntimeIdentity):
    schema_version: Literal[1]
    boundary: Literal["post-engine-init-reloadable-state-released"]
    created_at: str
    artifact_bytes: Annotated[int, Field(ge=0)]
    portable: Literal[True, False] = False
    work_dir: StrictStr
    # True if work_dir is removed when its owning run ends.
    # Always False for in-place artifacts because work_dir is also
    # the artifact directory.
    cleanup_work_dir: Literal[True, False]
    model: str
    served_model_name: str
    model_revision: str
    tokenizer_revision: str
    engine_argv: tuple[str, ...]
    gpu_inventory: tuple[str, ...] = ()
    process_tree: Annotated[tuple[_PositivePid, ...], Field(min_length=1)]
    cuda_holders: Annotated[tuple[_PositivePid, ...], Field(min_length=1)]
    external_cache_files: tuple[tuple[str, str], ...] = ()
    attachments: tuple[SnapshotAttachment, ...] = ()
    oracle_token_ids: Annotated[
        tuple[_OracleTokenId, ...], Field(min_length=1, max_length=1)
    ]
    oracle_text: str
    oracle_sampled_token_logprob: float

    @field_validator("schema_version", mode="before")
    @classmethod
    def _require_schema_version_one(cls, value: Any) -> Any:
        if type(value) is not int or value != 1:
            raise ValueError("schema version must be integer 1")
        return value

    @field_validator("oracle_sampled_token_logprob", mode="before")
    @classmethod
    def _require_finite_float(cls, value: Any) -> Any:
        if type(value) is not float or not math.isfinite(value):
            raise ValueError("sampled token log probability must be a finite float")
        return value

    @model_validator(mode="after")
    def _validate_process_relationships(self) -> Self:
        if len(set(self.process_tree)) != len(self.process_tree):
            raise ValueError("process_tree contains duplicate PIDs")
        if len(set(self.cuda_holders)) != len(self.cuda_holders):
            raise ValueError("cuda_holders contains duplicate PIDs")
        if not set(self.cuda_holders).issubset(self.process_tree):
            raise ValueError("cuda_holders must be a subset of process_tree")
        return self

    @model_validator(mode="after")
    def _validate_work_dir(self) -> Self:
        if not self.portable and self.cleanup_work_dir:
            raise ValueError("an in-place artifact's work dir is the artifact itself")
        if not os.path.isabs(self.work_dir):
            raise ValueError("work_dir must be an absolute path")
        return self

    @model_validator(mode="after")
    def _validate_gpu_inventory(self) -> Self:
        normalized = [normalize_gpu_uuid(gpu) for gpu in self.gpu_inventory]
        if any(not gpu for gpu in normalized):
            raise ValueError("gpu_inventory contains an empty GPU UUID")
        if len(set(normalized)) != len(normalized):
            raise ValueError("gpu_inventory contains duplicate GPU UUIDs")
        if normalized and normalize_gpu_uuid(self.gpu_uuid) not in normalized:
            raise ValueError("gpu_inventory must include gpu_uuid")
        return self


class ReleaseMarker(BaseModel):
    """Release marker the controller writes; unknown keys are ignored."""

    release: Literal[True]
    host: StrictStr | None = None
    port: Annotated[StrictInt, Field(ge=1, le=65535)]
    target_gpu_uuid: StrictStr | None = None

    @field_validator("release", mode="before")
    @classmethod
    def _require_json_true(cls, value: Any) -> Any:
        # A literal accepts 1 as True; the barrier requires JSON true itself.
        if value is not True:
            raise ValueError("release must be JSON true")
        return value

    @field_validator("target_gpu_uuid")
    @classmethod
    def _validate_target_gpu_uuid(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = canonical_gpu_uuid(value)
        if normalized is None:
            raise ValueError(f"target_gpu_uuid is not a GPU UUID: {value.strip()}")
        return normalized


class ReadyMarker(BaseModel):
    """Ready marker the child writes; unknown keys are ignored."""

    token_ids: tuple[StrictInt, ...]
    text: StrictStr
    sampled_token_logprob: StrictFloat | StrictInt


def _environment_without_cuda_visible_devices(
    environment: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (key, value) for key, value in environment if key != "CUDA_VISIBLE_DEVICES"
    )


def validate_identity(
    expected: SnapshotRuntimeIdentity,
    actual: SnapshotRuntimeIdentity,
    *,
    device_map: DeviceMap | None = None,
    ignore_cuda_visible_devices: bool = False,
) -> None:
    """Require an exact match for every field that can affect compatibility.

    With a device map, `expected.gpu_uuid` must match the mapped source GPU,
    `actual.gpu_uuid` must match the mapped target GPU, and
    `CUDA_VISIBLE_DEVICES` is excluded from the environment comparison; every
    other field still requires an exact match.
    """
    # `expected` may be a manifest, so compare the identity fields only.
    fields = set(SnapshotRuntimeIdentity.model_fields)
    expected_values = expected.model_dump(include=fields)
    actual_values = actual.model_dump(include=fields)
    skip_cvd = ignore_cuda_visible_devices or device_map is not None
    differing: list[str] = []
    for name in SnapshotRuntimeIdentity.model_fields:
        if name == "gpu_uuid":
            expected_uuid = (
                device_map.target_for(expected_values[name])
                if device_map is not None
                else normalize_gpu_uuid(expected_values[name])
            )
            if (
                expected_uuid is None
                or normalize_gpu_uuid(actual_values[name]) != expected_uuid
            ):
                differing.append(name)
        elif name == "environment" and skip_cvd:
            if _environment_without_cuda_visible_devices(
                expected_values[name]
            ) != _environment_without_cuda_visible_devices(actual_values[name]):
                differing.append(name)
        elif expected_values[name] != actual_values[name]:
            differing.append(name)
    if differing:
        raise SnapshotCompatibilityError(f"snapshot mismatch: {', '.join(differing)}")


def _existing_path_chain(path: Path):
    current = path
    while True:
        if current.exists() or current.is_symlink():
            yield current
        if current.parent == current:
            break
        current = current.parent


def _is_trusted_sticky_directory(path_stat: os.stat_result) -> bool:
    return (
        path_stat.st_uid == 0
        and stat.S_ISDIR(path_stat.st_mode)
        and bool(path_stat.st_mode & stat.S_ISVTX)
    )


def _require_trusted_path_chain(path: Path, *, what: str) -> None:
    """Reject paths whose components can be replaced by untrusted users."""
    effective_uid = os.geteuid()
    for component in _existing_path_chain(path):
        component_stat = component.lstat()
        if stat.S_ISLNK(component_stat.st_mode):
            raise SnapshotSecurityError(f"{what} contains a symlink: {component}")
        if component_stat.st_uid not in (0, effective_uid):
            raise SnapshotSecurityError(f"{what} has an untrusted owner: {component}")
        if component_stat.st_mode & (
            stat.S_IWGRP | stat.S_IWOTH
        ) and not _is_trusted_sticky_directory(component_stat):
            raise SnapshotSecurityError(
                f"{what} has a group- or world-writable ancestor: {component}"
            )


def validate_artifact_root(path: Path, *, creating: bool) -> None:
    """Validate that an artifact path cannot be replaced by another user."""
    path = Path(os.path.abspath(path))
    if path.is_symlink():
        raise SnapshotSecurityError(f"snapshot path is a symlink: {path}")
    if not creating and not path.exists():
        raise SnapshotSecurityError(f"snapshot path does not exist: {path}")

    effective_uid = os.geteuid()
    _require_trusted_path_chain(path, what="snapshot path")

    if path.exists():
        path_stat = path.lstat()
        if not stat.S_ISDIR(path_stat.st_mode):
            raise SnapshotSecurityError(f"snapshot path is not a directory: {path}")
        if path_stat.st_uid != effective_uid:
            raise SnapshotSecurityError(
                f"snapshot directory is not owned by the current user: {path}"
            )
        if stat.S_IMODE(path_stat.st_mode) & 0o077:
            raise SnapshotSecurityError(
                f"snapshot directory must have mode 0700: {path}"
            )


def _validation_path(error: ValidationError) -> str:
    detail = error.errors(include_url=False)[0]
    location = detail["loc"]
    if not location:
        return "JSON" if detail["type"] == "json_invalid" else "root"
    return ".".join(map(str, location))


def _fsync_directory(path: Path) -> None:
    directory_fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _write_json_atomic(path: Path, payload: object, *, overwrite: bool = False) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    if overwrite:
        temporary.unlink(missing_ok=True)
    elif path.exists() or path.is_symlink():
        raise FileExistsError(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            )
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_manifest_atomic(path: Path, manifest: SnapshotManifest) -> None:
    """Write a new private manifest and make its directory entry durable."""
    path = Path(path)
    validate_artifact_root(path, creating=False)
    destination = path / "manifest.json"
    try:
        _write_json_atomic(destination, manifest.model_dump(mode="json"))
    except FileExistsError as error:
        raise SnapshotSecurityError(
            f"manifest already exists: {destination}"
        ) from error


def _backfill_legacy_fields(payload: object, path: Path) -> dict[str, Any] | None:
    """Fill in manifest fields an artifact's era predates, or return None.

    An artifact from before the work-dir fields existed kept its control
    files in the artifact itself. A payload carrying some but not all of
    the fields is no format the feature ever wrote and returns None.
    """
    if not (isinstance(payload, dict) and not _WORK_DIR_FIELDS & payload.keys()):
        return None
    payload["work_dir"] = os.path.abspath(path)
    payload["cleanup_work_dir"] = False
    return payload


def read_manifest(path: Path) -> SnapshotManifest:
    """Read a snapshot published by atomically installing its manifest."""
    path = Path(path)
    validate_artifact_root(path, creating=False)
    manifest_path = path / "manifest.json"
    if manifest_path.is_symlink():
        raise SnapshotSecurityError(f"manifest is a symlink: {manifest_path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        file_descriptor = os.open(manifest_path, flags)
    except FileNotFoundError as error:
        raise SnapshotSecurityError(
            f"manifest does not exist: {manifest_path}"
        ) from error
    try:
        with os.fdopen(file_descriptor, encoding="utf-8") as manifest_file:
            raw = manifest_file.read()
    except UnicodeDecodeError as error:
        raise SnapshotCompatibilityError("invalid snapshot manifest: JSON") from error
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SnapshotCompatibilityError("invalid snapshot manifest: JSON") from error
    backfilled = _backfill_legacy_fields(payload, path)
    if backfilled is not None:
        raw = json.dumps(backfilled)
    try:
        return SnapshotManifest.model_validate_json(raw, strict=True)
    except ValidationError as error:
        raise SnapshotCompatibilityError(
            f"invalid snapshot manifest: {_validation_path(error)}"
        ) from error


def inspect_snapshot(path: Path) -> dict[str, object]:
    return read_manifest(path).model_dump(mode="json")
