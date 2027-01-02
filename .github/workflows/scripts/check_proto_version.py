# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check vllm-proto against the PR base and the latest published schema."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.request import urlopen


def version_key(version: str) -> tuple[int, ...]:
    parts = version.split(".")
    if len(parts) != 3 or not all(part.isdecimal() for part in parts):
        raise ValueError(f"Expected a stable vllm-proto version, got {version!r}")
    return tuple(map(int, parts))


def published_schema() -> tuple[str, str]:
    with urlopen("https://index.crates.io/vl/lm/vllm-proto", timeout=30) as index:
        versions = (
            entry["vers"]
            for entry in map(json.loads, index)
            if not entry["yanked"] and "-" not in entry["vers"]
        )
        version = max(versions, key=version_key)
    # Buf can read the crate tarball directly. Drop its versioned root directory.
    return version, (
        f"https://static.crates.io/crates/vllm-proto/vllm-proto-{version}.crate"
        "#format=tar,compression=gzip,strip_components=1"
    )


def crate_version(directory: Path) -> str:
    with (directory / "Cargo.toml").open("rb") as manifest:
        return tomllib.load(manifest)["package"]["version"]


def schema(directory: Path) -> bytes:
    return subprocess.check_output(
        ["buf", "build", directory, "--exclude-source-info", "-o", "-"]
    )


def check_bump(current: Path, version: str, previous: str, against: Path | str) -> None:
    new, old = version_key(version), version_key(previous)
    if new <= old:
        raise ValueError(
            f"Schema changed. Bump vllm-proto above {previous} in "
            "rust/proto/Cargo.toml and update rust/Cargo.lock."
        )
    if new[:2] == old[:2]:
        print(
            f"Checking compatibility with {previous}. Breaking changes require "
            "at least a minor version bump.",
            flush=True,
        )
        subprocess.run(["buf", "breaking", current, "--against", against], check=True)


def check_version(base: Path, current: Path) -> None:
    previous, version = crate_version(base), crate_version(current)
    if version_key(version) < version_key(previous):
        raise ValueError(f"vllm-proto version decreased from {previous} to {version}")
    if schema(current) == schema(base):
        return
    # A bump in an earlier, unpublished PR cannot cover this schema change.
    check_bump(current, version, previous, base)
    check_bump(current, version, *published_schema())


if __name__ == "__main__":
    try:
        check_version(Path(sys.argv[1]), Path("rust/proto"))
    except ValueError as error:
        sys.exit(str(error))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
