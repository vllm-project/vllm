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
  "manifest inspect") exit 1 ;;
  "buildx inspect") [[ $3 == --bootstrap ]] || exit 1 ;;
  "buildx bake")
    [[ " $* " == *" --print "* ]] && exit 0
    echo "bake $* | $CACHE_TO $CACHE_FROM $CACHE_FROM_BASE_BRANCH $CACHE_FROM_MAIN" \
      >> "$CALLS" ;;
  "buildx build") echo "build $*" >> "$CALLS" ;;
esac
exit 0
"""
# Writes the file asked for with -o (ci.hcl); fails anything else (IMDS).
FAKE_CURL = """#!/bin/bash
while [[ $# -gt 0 ]]; do [[ $1 == -o ]] && { : > "$2"; exit 0; }; shift; done
exit 1
"""
# Variant that also stashes the generated cache-keys.hcl before the script's
# EXIT trap removes it.
CAPTURE_DOCKER = FAKE_DOCKER.replace(
    '  "buildx bake")',
    '  "buildx bake")\n'
    '    for a in "$@"; do\n'
    '      [[ $a == *cache-keys.hcl ]] && cp "$a" "$CAPTURE_HCL"\n'
    "    done",
)


def run_image_build(
    tmp_path: Path, tag: str, extra_bins: dict[str, str] | None = None, **env: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    for path in ("docker", ".buildkite"):
        (tmp_path / path).symlink_to(ROOT / path)
    fake = tmp_path / "bin"
    fake.mkdir()
    bins = {
        "docker": FAKE_DOCKER,
        "curl": FAKE_CURL,
        "aws": "#!/bin/bash\n",
        "buildkite-agent": "#!/bin/bash\n",
        **(extra_bins or {}),
    }
    for name, script in bins.items():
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
    return result, calls.read_text().splitlines()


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
    result, calls = run_image_build(tmp_path, tag, **env)
    assert result.returncode == 0
    [call] = calls
    args, refs = call.split(" | ")
    assert args.split()[-1] == target
    assert f".buildkite/image_build/{bake_file}" in args.split()
    assert [ref.split(":")[-1] for ref in refs.split()] == cache_refs.split()
    assert all(ref.startswith(f"{ECR}/vllm-ci-") for ref in refs.split())


def test_unknown_tag_suffix_fails_before_building(tmp_path):
    result, calls = run_image_build(tmp_path, "R/repo:c1-aarch64")
    assert result.returncode == 1
    assert calls == []


def test_content_cache_overlay_reads_on_pr_and_writes_on_main(tmp_path):
    # Full repo symlinks so tools/ci/image_cache_keys.py runs end-to-end.
    for path in (
        "tools",
        "requirements",
        "csrc",
        "cmake",
        "rust",
        "vllm",
        "tests",
        "pyproject.toml",
        "setup.py",
        "CMakeLists.txt",
        "rust-toolchain.toml",
    ):
        (tmp_path / path).symlink_to(ROOT / path)
    # Capture generated cache-keys.hcl before image_build.sh's EXIT trap removes it.
    capture_dir = tmp_path / "captured"
    capture_dir.mkdir()
    for path in ("docker", ".buildkite"):
        (tmp_path / path).symlink_to(ROOT / path)
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, script in [
        ("docker", CAPTURE_DOCKER),
        ("curl", FAKE_CURL),
        ("aws", "#!/bin/bash\n"),
        ("buildkite-agent", "#!/bin/bash\n"),
    ]:
        (fake / name).write_text(script)
        (fake / name).chmod(0o755)

    # 1. PR build: appends csrc/deps/rust to cache-from, NEVER writes cache-to.
    pr_hcl = capture_dir / "pr.hcl"
    calls = tmp_path / "calls_pr"
    calls.touch()
    res_pr = subprocess.run(
        [
            "bash",
            str(ROOT / ".buildkite/image_build/image_build.sh"),
            "R",
            "repo",
            "c1",
            "feat",
            "R/repo:c1",
        ],
        cwd=tmp_path,
        env={
            "PATH": f"{fake}:{os.environ['PATH']}",
            "CALLS": str(calls),
            "CAPTURE_HCL": str(pr_hcl),
            "CI_HCL_PATH": str(tmp_path / "ci.hcl"),
            "BUILDKITE_PULL_REQUEST": "7",
            "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "main",
            "BUILDKITE_BRANCH": "feat",
            "PARENT_COMMIT": "p1",
            "VLLM_CACHE_MERGE_BASE_COMMIT": "mb",
        },
        capture_output=True,
        text=True,
    )
    assert res_pr.returncode == 0, res_pr.stderr
    pr_text = pr_hcl.read_text()
    assert f"{ECR}/vllm-ci-postmerge-cache:csrc-" in pr_text
    assert f"{ECR}/vllm-ci-postmerge-cache:deps-" in pr_text
    assert f"{ECR}/vllm-ci-postmerge-cache:rust-" in pr_text
    assert "cache-to" not in pr_text

    # 2. Postmerge main build: also exports missing content-key tags with zstd L1.
    main_hcl = capture_dir / "main.hcl"
    calls_main = tmp_path / "calls_main"
    calls_main.touch()
    res_main = subprocess.run(
        [
            "bash",
            str(ROOT / ".buildkite/image_build/image_build.sh"),
            "R",
            "repo",
            "c1",
            "main",
            "R/repo:c1",
        ],
        cwd=tmp_path,
        env={
            "PATH": f"{fake}:{os.environ['PATH']}",
            "CALLS": str(calls_main),
            "CAPTURE_HCL": str(main_hcl),
            "CI_HCL_PATH": str(tmp_path / "ci.hcl"),
            "BUILDKITE_PULL_REQUEST": "false",
            "BUILDKITE_BRANCH": "main",
            "PARENT_COMMIT": "p1",
        },
        capture_output=True,
        text=True,
    )
    assert res_main.returncode == 0, res_main.stderr
    main_text = main_hcl.read_text()
    assert "cache-to = compact([" in main_text
    assert "compression=zstd,compression-level=1,ignore-error=true" in main_text


VALID_KEYS = (
    "VLLM_CACHE_KEY_CSRC=0123456789ab\n"
    "VLLM_CACHE_KEY_DEPS=0123456789ab\n"
    "VLLM_CACHE_KEY_RUST=0123456789ab\n"
)


def run_with_key_payload(tmp_path: Path, payload: str):
    (tmp_path / "tools").symlink_to(ROOT / "tools")
    key_payload = tmp_path / "payload"
    key_payload.write_text(payload)
    capture_hcl = tmp_path / "captured-cache-keys.hcl"
    result, calls = run_image_build(
        tmp_path,
        "R/repo:c1",
        extra_bins={
            "docker": CAPTURE_DOCKER,
            "python3": '#!/bin/bash\ncat "$KEY_PAYLOAD"\n',
        },
        CAPTURE_HCL=str(capture_hcl),
        KEY_PAYLOAD=str(key_payload),
    )
    return result, calls, capture_hcl


@pytest.mark.parametrize(
    "payload",
    [
        VALID_KEYS.replace("DEPS=0123456789ab", "DEPS=0123456789abc"),
        VALID_KEYS.replace("DEPS=0123456789ab", "DEPS=0123456789AB"),
        VALID_KEYS.replace("VLLM_CACHE_KEY_RUST=0123456789ab\n", ""),
    ],
    ids=["value-too-long", "non-lowercase-hex", "missing-key"],
)
def test_bad_cache_key_output_warns_and_builds_without_overlay(tmp_path, payload):
    # Robustness: if the key tool ever emits a missing or malformed value, the
    # build must warn and continue without the overlay, not abort.
    result, calls, capture_hcl = run_with_key_payload(tmp_path, payload)
    assert result.returncode == 0, result.stderr
    assert "malformed content cache key output" in result.stderr
    assert not capture_hcl.exists()
    [call] = calls
    assert call.startswith("bake ")


def test_unknown_cache_key_output_lines_do_not_disable_overlay(tmp_path):
    # A future fourth STAGE_GROUPS key, or any other extra line, must not
    # break the overlay for the keys this build understands.
    result, _, capture_hcl = run_with_key_payload(
        tmp_path, VALID_KEYS + "VLLM_CACHE_KEY_FUTURE=0123456789ab\n"
    )
    assert result.returncode == 0, result.stderr
    text = capture_hcl.read_text()
    for group in ("csrc", "deps", "rust"):
        assert f"{ECR}/vllm-ci-postmerge-cache:{group}-0123456789ab" in text
