# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The arm64 and x86 CUDA images share the ECR cache repos: image_build.sh must
give the arm64 image its own cache refs, or each image would evict the other's
cache and build cold."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
ECR = "936637512419.dkr.ecr.us-east-1.amazonaws.com"
FAKE_DOCKER = """#!/bin/bash
[[ $1 == --debug ]] && shift
case "$1 $2" in
  "manifest inspect") exit "${MANIFEST_STATUS:-1}" ;;
  "buildx inspect") [[ $3 == --bootstrap ]] || exit 1 ;;
  "buildx bake")
    [[ " $* " == *" --print "* ]] && exit 0
    for arg in "$@"; do
      if [[ $arg == kernel-symbol-map.output=* ]]; then
        out=${arg##*dest=}
        mkdir -p "$out"
        [[ $EMPTY_MAP == 1 ]] || echo map > "$out/kernel_symbol_map.json.gz"
      fi
    done
    echo "bake $* | $CACHE_TO $CACHE_FROM $CACHE_FROM_BASE_BRANCH $CACHE_FROM_MAIN" \
      >> "$CALLS" ;;
  "buildx build") echo "build $*" >> "$CALLS" ;;
esac
exit 0
"""
FAKE_AGENT = """#!/bin/bash
if [[ "$1 $2 $3" == "artifact upload kernel_symbol_map.json.gz" ]]; then
    [[ -s $3 ]] || echo missing >> "$CALLS"
    echo "upload $3" >> "$CALLS"
fi
"""
# Writes the file asked for with -o (ci.hcl); fails anything else (IMDS).
FAKE_CURL = """#!/bin/bash
while [[ $# -gt 0 ]]; do [[ $1 == -o ]] && { : > "$2"; exit 0; }; shift; done
exit 1
"""


def run_image_build(tmp_path: Path, tag: str, **env: str) -> tuple[int, list[str]]:
    for path in ("docker", ".buildkite"):
        (tmp_path / path).symlink_to(ROOT / path)
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, script in [
        ("docker", FAKE_DOCKER),
        ("curl", FAKE_CURL),
        ("aws", "#!/bin/bash\n"),
        ("buildkite-agent", FAKE_AGENT),
    ]:
        (fake / name).write_text(script)
        (fake / name).chmod(0o755)
    calls = tmp_path / "calls"
    calls.touch()
    result = subprocess.run(
        [
            "bash",
            str(ROOT / ".buildkite/image_build/image_build.sh"),
            *("R", "repo", "c1", "b", tag),
        ],
        cwd=tmp_path,
        env={
            "PATH": f"{fake}:{os.environ['PATH']}",
            "CALLS": str(calls),
            "CI_HCL_PATH": str(tmp_path / "ci.hcl"),
            "BUILDKITE_PULL_REQUEST": "7",
            "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "main",
            "BUILDKITE_BRANCH": "b",
            "PARENT_COMMIT": "p1",
            "VLLM_CACHE_MERGE_BASE_COMMIT": "mb",
            **env,
        },
        capture_output=True,
        text=True,
    )
    return result.returncode, calls.read_text().splitlines()


@pytest.mark.parametrize(
    "tag, env, bake_file, target, cache_refs",
    [
        ("R/repo:c1", {}, "zstd.hcl", "test-ci", "pr-7 pr-7 latest latest"),
        (
            "R/repo:c1-arm64",
            {},
            "arm64.hcl",
            "test-ci-arm64",
            "pr-7-arm64 pr-7-arm64 latest-arm64 latest-arm64",
        ),
        # A cached torch nightly install would be an older nightly.
        (
            "R/repo:c1-torch-nightly-arm64",
            {"TORCH_NIGHTLY": "1"},
            "arm64.hcl",
            "test-ci-arm64",
            "",
        ),
    ],
)
def test_cache_refs_per_image(tmp_path, tag, env, bake_file, target, cache_refs):
    status, calls = run_image_build(tmp_path, tag, **env)
    assert status == 0
    [call] = calls
    args, refs = call.split(" | ")
    assert args.split()[-1] == target
    assert f".buildkite/image_build/{bake_file}" in args.split()
    assert [ref.split(":")[-1] for ref in refs.split()] == cache_refs.split()
    assert all(ref.startswith(f"{ECR}/vllm-ci-") for ref in refs.split())


def test_unknown_tag_suffix_fails_before_building(tmp_path):
    status, calls = run_image_build(tmp_path, "R/repo:c1-aarch64")
    assert status == 1
    assert calls == []


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_kernel_map_bakes_once_and_uploads_only_if_present(tmp_path, cached, empty):
    status, calls = run_image_build(
        tmp_path,
        "R/repo:c1",
        MANIFEST_STATUS="0" if cached else "1",
        VLLM_KERNEL_SYMBOL_MAP="1",
        EMPTY_MAP="1" if empty else "0",
    )
    assert status == 0
    bake, *uploads = calls
    allowed = bake.split("--allow fs.write=")[1].split()[0]
    dest = bake.split("kernel-symbol-map.output=type=local,dest=")[1].split()[0]
    assert Path(dest).is_relative_to(allowed)
    assert ("test-ci" in bake.split()) is not cached
    assert uploads == ([] if empty else ["upload kernel_symbol_map.json.gz"])


@pytest.mark.parametrize("map_on", ["0", "1"])
def test_pypi_wheel_bakes_even_when_the_image_exists(tmp_path, map_on):
    status, calls = run_image_build(
        tmp_path,
        "R/repo:c1",
        PYPI_WHEEL="1",
        MANIFEST_STATUS="0",
        VLLM_KERNEL_SYMBOL_MAP=map_on,
    )
    assert status == 0
    [call] = calls
    args = call.split(" | ")[0].split()
    assert args[-1] == "pypi-wheel"
    assert ".buildkite/image_build/pypi_wheel.hcl" in args
    assert "kernel-symbol-map" not in args


@pytest.mark.parametrize(
    "tag, env",
    [("R/repo:c1-arm64", {}), ("R/repo:c1", {"TORCH_NIGHTLY": "1"})],
)
def test_pypi_wheel_skips_other_images(tmp_path, tag, env):
    status, calls = run_image_build(tmp_path, tag, PYPI_WHEEL="1", **env)
    assert status == 0
    assert calls == []


@pytest.mark.parametrize(
    ("filename", "option"),
    [("arm64.hcl", "cache-to ="), ("image_build_cpu.sh", "--cache-to ")],
)
def test_cache_converts_imported_gzip_layers(filename, option):
    # Metadata jobs have no Docker daemon. Check the cache exporter separately
    # from the image exporter, which can convert layers only for the image.
    script = ROOT / ".buildkite/image_build" / filename
    (cache_to,) = (
        line
        for line in script.read_text().splitlines()
        if line.lstrip().startswith(option)
    )
    assert "compression=zstd" in cache_to
    assert "force-compression=true" in cache_to
