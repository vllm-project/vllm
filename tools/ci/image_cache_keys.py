# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compute content-addressed cache keys for expensive CUDA Dockerfile stages.

Each key hashes only the Dockerfile stages in that stage's dependency closure
plus the exact source files those stages COPY or bind-mount. Buildkite CI
uses these keys as fallback `--cache-from` / `--cache-to` registry tags so
that PR skew, reverts, and skipped ancestor builds still hit prebuilt layers
instead of recompiling kernels or reinstalling test dependencies.

Usage:
    `image_cache_keys.py --repo-root . --dockerfile docker/Dockerfile --format shell`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

_FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?",
    re.IGNORECASE,
)
_COPY_FROM_RE = re.compile(r"--from=(\S+)", re.IGNORECASE)
_MOUNT_FROM_RE = re.compile(r"from=([^,\s]+)", re.IGNORECASE)

_TORCH_PIN_RE = re.compile(
    r"^(torch|torchaudio|torchvision|triton)([^a-z0-9_-]|$)",
    re.IGNORECASE,
)

# Explicit repo-relative inputs for each expensive stage group. Keep aligned
# with the COPY / bind-mount instructions in docker/Dockerfile.
STAGE_GROUPS: dict[str, dict[str, list[str]]] = {
    "csrc": {
        "target_stages": ["csrc-build"],
        "torch_pins_from": ["requirements/cuda.txt"],
        "paths": [
            "requirements/build/cuda.txt",
            "tools/use_existing_torch.py",
            "tools/build_rust.py",
            "tools/build_deepgemm_C.py",
            "pyproject.toml",
            "setup.py",
            "CMakeLists.txt",
            "cmake",
            "csrc",
            "vllm/envs.py",
            "vllm/__init__.py",
        ],
    },
    "deps": {
        "target_stages": ["test-deps"],
        "paths": [
            "requirements/common.txt",
            "requirements/cuda.txt",
            "requirements/dev.txt",
            "requirements/lint.txt",
            "requirements/test",
            "requirements/build/hybrid-test-deps.txt",
            "pyproject.toml",
            "tools/use_existing_torch.py",
            "tools/uv_install_cuda.sh",
            "tools/kv_connector_lock.py",
            "tools/install_gdrcopy.sh",
            "tools/install_snapshot_runtime.sh",
            "tools/build_hybrid_test_wheels.sh",
            "tools/ep_kernels",
            "docker/entrypoints/vllm-nonroot-entrypoint.sh",
            "tests/vllm_test_utils",
        ],
    },
    "rust": {
        "target_stages": ["rust-build-cache"],
        "paths": [
            "requirements/build/rust.txt",
            "rust",
            "rust-toolchain.toml",
            "tools/build_rust.py",
            "tools/build_rust.sh",
        ],
    },
}


def parse_dockerfile_stages(text: str) -> tuple[str, dict[str, tuple[str, set[str]]]]:
    """Splits a Dockerfile into global preamble and per-stage `(text, deps)`.

    Args:
        text: Full Dockerfile text.

    Returns:
        Tuple of `(global_preamble, stages)` where each entry in `stages` maps
        a stage name to `(stage_source_text, referenced_stage_names)`.

    """
    global_lines: list[str] = []
    stages: dict[str, list[str]] = {}
    stage_deps: dict[str, set[str]] = {}
    current_stage: str | None = None

    for line in text.splitlines():
        m = _FROM_RE.match(line)
        if m:
            base_ref = m.group(1)
            stage_name = m.group(2) or base_ref
            current_stage = stage_name
            stages[stage_name] = [line]
            stage_deps[stage_name] = {base_ref}
            continue

        if current_stage is None:
            global_lines.append(line)
        else:
            stages[current_stage].append(line)
            for dep in _COPY_FROM_RE.findall(line):
                stage_deps[current_stage].add(dep)
            for dep in _MOUNT_FROM_RE.findall(line):
                stage_deps[current_stage].add(dep)

    result: dict[str, tuple[str, set[str]]] = {}
    for name, lines in stages.items():
        result[name] = ("\n".join(lines), stage_deps[name])
    return "\n".join(global_lines), result


def stage_closure(
    stages: dict[str, tuple[str, set[str]]],
    roots: list[str],
) -> list[str]:
    """Computes the sorted transitive closure of internal stage dependencies.

    Args:
        stages: Parsed stages from `parse_dockerfile_stages`.
        roots: Target stage names to start from.

    Returns:
        Sorted list of stage names in the dependency closure.

    """
    visited: set[str] = set()
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in visited or name not in stages:
            continue
        visited.add(name)
        _, deps = stages[name]
        for dep in deps:
            if dep in stages and dep not in visited:
                stack.append(dep)
    return sorted(visited)


def _hash_path(hasher: hashlib._Hash, repo_root: Path, rel: str) -> None:
    """Feeds a file or directory tree deterministically into `hasher`."""
    target = repo_root / rel
    if not target.exists():
        hasher.update(f"MISSING:{rel}\n".encode())
        return
    if target.is_file():
        hasher.update(f"FILE:{rel}\n".encode())
        hasher.update(target.read_bytes())
        hasher.update(b"\n")
        return
    # Directory: walk in sorted order, skipping __pycache__ and .pyc noise.
    for path in sorted(target.rglob("*")):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_file():
            sub_rel = path.relative_to(repo_root).as_posix()
            hasher.update(f"FILE:{sub_rel}\n".encode())
            hasher.update(path.read_bytes())
            hasher.update(b"\n")


def compute_cache_keys(
    repo_root: Path,
    dockerfile_rel: str = "docker/Dockerfile",
) -> dict[str, str]:
    """Computes 12-character hex content keys for `csrc`, `deps`, and `rust`.

    Args:
        repo_root: Path to the vLLM repository root.
        dockerfile_rel: Relative path to the CUDA Dockerfile.

    Returns:
        Dict mapping `"csrc"`, `"deps"`, `"rust"` to 12-char hex digests.

    """
    df_text = (repo_root / dockerfile_rel).read_text(encoding="utf-8")
    preamble, stages = parse_dockerfile_stages(df_text)

    keys: dict[str, str] = {}
    for group_name, spec in STAGE_GROUPS.items():
        h = hashlib.sha256()
        h.update(b"PREAMBLE\n")
        h.update(preamble.encode("utf-8"))
        h.update(b"\n")
        closure = stage_closure(stages, spec["target_stages"])
        if not closure:
            raise ValueError(
                f"None of {spec['target_stages']} found in {dockerfile_rel}"
            )
        for stage_name in closure:
            stage_text, _ = stages[stage_name]
            h.update(f"STAGE:{stage_name}\n".encode())
            h.update(stage_text.encode("utf-8"))
            h.update(b"\n")
        for rel_path in spec.get("torch_pins_from", []):
            pin_file = repo_root / rel_path
            h.update(f"TORCH_PINS:{rel_path}\n".encode())
            if pin_file.is_file():
                for line in pin_file.read_text(encoding="utf-8").splitlines():
                    if _TORCH_PIN_RE.match(line):
                        h.update(line.encode("utf-8") + b"\n")
        for rel_path in spec["paths"]:
            _hash_path(h, repo_root, rel_path)
        keys[group_name] = h.hexdigest()[:12]
    return keys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--dockerfile", default="docker/Dockerfile")
    parser.add_argument(
        "--format",
        choices=("shell", "json"),
        default="shell",
    )
    args = parser.parse_args(argv)
    keys = compute_cache_keys(args.repo_root, args.dockerfile)
    if args.format == "json":
        print(json.dumps(keys, sort_keys=True))
    else:
        for group_name, digest in sorted(keys.items()):
            print(f"VLLM_CACHE_KEY_{group_name.upper()}={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
