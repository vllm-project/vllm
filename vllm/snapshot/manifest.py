# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import grp
import json
import math
import os
import pwd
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
    external_pid_namespace: Literal[True, False] = False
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
        if self.external_pid_namespace and not self.portable:
            raise ValueError("external_pid_namespace requires a portable snapshot")
        if self.external_pid_namespace and 1 in self.process_tree:
            raise ValueError("portable snapshot process_tree cannot contain PID 1")
        return self

    @model_validator(mode="after")
    def _validate_work_dir(self) -> Self:
        if not self.portable and self.cleanup_work_dir:
            raise ValueError("an in-place artifact's work dir is the artifact itself")
        if not os.path.isabs(self.work_dir):
            raise ValueError("work_dir must be an absolute path")
        return self


class ReleaseMarker(BaseModel):
    """Release marker the controller writes; unknown keys are ignored."""

    release: Literal[True]
    host: StrictStr | None = None
    port: Annotated[StrictInt, Field(ge=1, le=65535)]

    @field_validator("release", mode="before")
    @classmethod
    def _require_json_true(cls, value: Any) -> Any:
        # A literal accepts 1 as True; the barrier requires JSON true itself.
        if value is not True:
            raise ValueError("release must be JSON true")
        return value


class ReadyMarker(BaseModel):
    """Ready marker the child writes; unknown keys are ignored."""

    token_ids: tuple[StrictInt, ...]
    text: StrictStr
    sampled_token_logprob: StrictFloat | StrictInt


def validate_identity(
    expected: SnapshotRuntimeIdentity, actual: SnapshotRuntimeIdentity
) -> None:
    """Require an exact match for every field that can affect compatibility."""
    # ``expected`` may be a manifest, so compare the identity fields only.
    fields = set(SnapshotRuntimeIdentity.model_fields)
    expected_values = expected.model_dump(include=fields)
    actual_values = actual.model_dump(include=fields)
    differing = [
        name
        for name in SnapshotRuntimeIdentity.model_fields
        if expected_values[name] != actual_values[name]
    ]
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


def _is_user_private_group(uid: int, gid: int) -> bool:
    """Whether gid matches uid's primary user-private group entry (local NSS)."""
    if uid == 0 or uid != os.geteuid() or gid != os.getegid():
        return False
    try:
        user = pwd.getpwuid(uid)
        group = grp.getgrgid(gid)
    except KeyError:
        return False
    return (
        user.pw_gid == gid
        and group.gr_name == user.pw_name
        and all(member == user.pw_name for member in group.gr_mem)
        and all(entry.pw_uid == uid for entry in pwd.getpwall() if entry.pw_gid == gid)
    )


def _require_trusted_path_chain(
    path: Path,
    *,
    what: str,
    allow_user_private_group: bool = False,
    private_group_cache: dict[tuple[int, int], bool] | None = None,
) -> None:
    """Reject paths whose components can be replaced by untrusted users."""
    effective_uid = os.geteuid()
    cache = private_group_cache if private_group_cache is not None else {}
    for component in _existing_path_chain(path):
        component_stat = component.lstat()
        if stat.S_ISLNK(component_stat.st_mode):
            raise SnapshotSecurityError(f"{what} contains a symlink: {component}")
        if component_stat.st_uid not in (0, effective_uid):
            raise SnapshotSecurityError(f"{what} has an untrusted owner: {component}")
        writable = component_stat.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        if not writable or _is_trusted_sticky_directory(component_stat):
            continue
        if allow_user_private_group and writable == stat.S_IWGRP:
            key = (component_stat.st_uid, component_stat.st_gid)
            if key not in cache:
                cache[key] = _is_user_private_group(*key)
            if cache[key]:
                continue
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
