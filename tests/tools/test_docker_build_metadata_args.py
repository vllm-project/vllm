# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / ".buildkite" / "scripts" / "docker-build-metadata-args.sh"


def run_helper(
    *args: str,
    env: dict[str, str] | None = None,
    path: str | None = None,
) -> list[str]:
    helper_env = {"PATH": path or os.environ["PATH"]}
    if env:
        helper_env.update(env)
    result = subprocess.run(
        ["bash", str(HELPER), *args],
        check=True,
        env=helper_env,
        stdout=subprocess.PIPE,
        text=True,
    )
    return shlex.split(result.stdout)


def option_values(args: list[str], option: str) -> list[str]:
    return [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == option]


def build_args(args: list[str]) -> dict[str, str]:
    values = {}
    for value in option_values(args, "--build-arg"):
        key, arg_value = value.split("=", 1)
        values[key] = arg_value
    return values


def test_release_metadata_args_prefer_pipeline_id() -> None:
    args = run_helper(
        "cu130-ubuntu2404",
        env={
            "BUILDKITE": "1",
            "BUILDKITE_COMMIT": "abc123",
            "BUILDKITE_PIPELINE_ID": "pipe-uuid",
            "BUILDKITE_PIPELINE_SLUG": "release",
            "BUILDKITE_BUILD_URL": "https://buildkite.example/vllm/builds/1",
            "RELEASE_VERSION": "v0.20.0",
        },
    )

    assert build_args(args) == {
        "VLLM_BUILD_COMMIT": "abc123",
        "VLLM_BUILD_PIPELINE": "pipe-uuid",
        "VLLM_BUILD_URL": "https://buildkite.example/vllm/builds/1",
        "VLLM_IMAGE_TAG": "vllm/vllm-openai:v0.20.0-cu130-ubuntu2404",
    }
    expected_tag = (
        "public.ecr.aws/q9t5s3a7/vllm-release-repo:"
        f"abc123-{os.uname().machine}-cu130-ubuntu2404"
    )
    assert option_values(args, "--tag") == [expected_tag]


def test_nightly_metadata_args_fall_back_to_pipeline_slug() -> None:
    args = run_helper(
        "ubuntu2404",
        env={
            "BUILDKITE": "1",
            "BUILDKITE_COMMIT": "def456",
            "BUILDKITE_PIPELINE_SLUG": "release",
            "BUILDKITE_BUILD_URL": "https://buildkite.example/vllm/builds/2",
            "NIGHTLY": "1",
        },
    )

    assert build_args(args) == {
        "VLLM_BUILD_COMMIT": "def456",
        "VLLM_BUILD_PIPELINE": "release",
        "VLLM_BUILD_URL": "https://buildkite.example/vllm/builds/2",
        "VLLM_IMAGE_TAG": "vllm/vllm-openai:nightly-def456-ubuntu2404",
    }
    expected_tag = (
        "public.ecr.aws/q9t5s3a7/vllm-release-repo:"
        f"def456-{os.uname().machine}-ubuntu2404"
    )
    assert option_values(args, "--tag") == [expected_tag]


@pytest.mark.parametrize(
    ("variant", "expected_image_tag"),
    [
        ("efa", "vllm/vllm-openai:efa-nightly-def456"),
        ("cu135-efa", "vllm/vllm-openai:cu135-nightly-def456-efa"),
    ],
)
def test_nightly_variant_tags_match_published_nightly_tags(
    variant: str, expected_image_tag: str
) -> None:
    """push-nightly-builds.sh <variant> publishes as <variant>-nightly-<commit>."""
    args = run_helper(
        variant,
        env={"BUILDKITE": "1", "BUILDKITE_COMMIT": "def456", "NIGHTLY": "1"},
    )

    assert build_args(args)["VLLM_IMAGE_TAG"] == expected_image_tag


def test_local_metadata_args_use_local_overrides() -> None:
    args = run_helper(
        env={
            "VLLM_IMAGE_TAG": "local/test:dev",
            "VLLM_BUILD_COMMIT": "localsha",
            "VLLM_BUILD_PIPELINE": "local-pipeline",
            "VLLM_BUILD_URL": "https://buildkite.example/local",
        },
    )

    assert build_args(args) == {
        "VLLM_BUILD_COMMIT": "localsha",
        "VLLM_BUILD_PIPELINE": "local-pipeline",
        "VLLM_BUILD_URL": "https://buildkite.example/local",
        "VLLM_IMAGE_TAG": "local/test:dev",
    }
    assert option_values(args, "--tag") == ["local/test:dev"]


def test_release_version_lookup_failure_falls_back_to_commit(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    buildkite_agent = fake_bin / "buildkite-agent"
    buildkite_agent.write_text("#!/bin/sh\nexit 1\n")
    buildkite_agent.chmod(0o755)

    args = run_helper(
        "cu129",
        env={
            "BUILDKITE": "1",
            "BUILDKITE_COMMIT": "fallback123",
            "BUILDKITE_PIPELINE_SLUG": "release",
        },
        path=f"{fake_bin}:{os.environ['PATH']}",
    )

    assert build_args(args)["VLLM_IMAGE_TAG"] == ("vllm/vllm-openai:vfallback123-cu129")


def test_vllm_openai_image_embeds_metadata_contract() -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text()

    for expected in (
        "ARG VLLM_BUILD_COMMIT",
        "ARG VLLM_BUILD_PIPELINE",
        "ARG VLLM_BUILD_URL",
        "ARG VLLM_IMAGE_TAG",
        "VLLM_BUILD_COMMIT=${VLLM_BUILD_COMMIT:-unknown}",
        "VLLM_BUILD_PIPELINE=${VLLM_BUILD_PIPELINE:-local}",
        "VLLM_BUILD_URL=${VLLM_BUILD_URL:-}",
        "VLLM_IMAGE_TAG=${VLLM_IMAGE_TAG:-local/vllm-openai:dev}",
        'ai.vllm.build.commit="${VLLM_BUILD_COMMIT}"',
        'ai.vllm.build.pipeline="${VLLM_BUILD_PIPELINE}"',
        'ai.vllm.build.url="${VLLM_BUILD_URL}"',
        'ai.vllm.image.tag="${VLLM_IMAGE_TAG}"',
    ):
        assert expected in dockerfile


@pytest.mark.parametrize(
    ("arch", "tag"),
    [
        ("x86", "vllm-cpu-release-repo:abc123-x86_64"),
        ("arm64", "vllm-arm64-cpu-release-repo:abc123-arm64"),
    ],
)
@pytest.mark.parametrize("failure", [None, "export", "mismatch"])
def test_cpu_image_uses_installed_version(
    tmp_path: Path, arch: str, tag: str, failure: str | None
) -> None:
    pipeline = yaml.safe_load(
        (REPO_ROOT / ".buildkite/release-pipeline.yaml").read_text()
    )
    step = next(
        step
        for group in pipeline["steps"]
        for step in group.get("steps", [])
        if step.get("key") == f"build-cpu-release-image-{arch}"
    )
    image = f"public.ecr.aws/q9t5s3a7/{tag}"
    version = "0.36.1.dev42+cpu"
    # Model a failed export that still wrote a valid archive, or a cache miss
    # that installed a different version in the final image.
    (tmp_path / "vllm-version.txt").write_text(version + "\n")
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/bin/bash
echo "$@" >> "$OUT/calls"
if [[ " $* " == *" --target vllm-version "* ]]; then
    tar -cf - -C "$OUT" vllm-version.txt
    exit "$STATUS"
elif [[ $1 == run ]]; then
    echo "$INSTALLED"
fi
"""
    )
    docker.chmod(0o755)
    cmd = next(
        c
        for c in step["commands"]
        if "build-cpu-release-image.sh" in c or "docker/Dockerfile.cpu" in c
    )
    result = subprocess.run(
        ["bash", "-c", cmd],
        cwd=REPO_ROOT,
        env={
            **step["env"],
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "BUILDKITE_COMMIT": "abc123",
            "RELEASE_VERSION": "v0.37.0" if arch == "x86" else "",
            "OUT": str(tmp_path),
            "STATUS": "1" if failure == "export" else "0",
            "INSTALLED": "0.37.0+cpu" if failure == "mismatch" else version,
        },
    )
    calls = (tmp_path / "calls").read_text().splitlines()
    assert option_values(calls[0].split(), "--target") == ["vllm-version"]
    assert (result.returncode != 0) == bool(failure)
    if failure == "export":
        assert len(calls) == 1
        return

    probe, build, check = (line.split() for line in calls)
    for args in (probe, build):
        assert option_values(args, "-f") == ["docker/Dockerfile.cpu"]
        assert ("VLLM_CPU_X86=true" in args) == (arch == "x86")
    assert option_values(probe, "--output") == ["type=tar,dest=-"]
    assert not option_values(probe, "--tag")
    assert option_values(build, "--target") == ["vllm-openai"]
    assert option_values(build, "--tag") == [image]
    assert build_args(build)["VLLM_BUILD_COMMIT"] == "abc123"
    assert build_args(build)["VLLM_VERSION"] == version
    assert check[0] == "run" and "--pull=never" in check
    assert option_values(check, "--network") == ["none"]
    assert option_values(check, "--entrypoint") == ["python"]
    assert check[check.index("-c") - 1] == image
    assert 'version("vllm")' in calls[-1]
    push = next(cmd for cmd in step["commands"] if cmd.startswith("docker push "))
    assert push.replace("$BUILDKITE_COMMIT", "abc123") == f"docker push {image}"


def test_cpu_image_overrides_base_metadata() -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile.cpu").read_text()
    assert "FROM vllm-installed AS version-calc" in dockerfile
    assert "FROM vllm-installed AS vllm-openai" in dockerfile
    assert 'version("vllm")' in dockerfile
    assert "COPY --from=version-calc /vllm-version.txt /" in dockerfile
    release = dockerfile.split(" AS vllm-openai\n", 1)[1]
    assert 'LABEL maintainer="vLLM Project"' in release
    assert 'LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}"' in release
    assert 'LABEL org.opencontainers.image.version="${VLLM_VERSION}"' in release
    assert "ARG VLLM_VERSION=unknown" in release


def test_rust_build_cache_excludes_git_metadata() -> None:
    import torch

    from vllm.platforms import current_platform

    dockerfile_names = ["Dockerfile", "Dockerfile.cpu"]
    # CPU jobs can reuse ROCm artifacts, which omit the XPU Dockerfile.
    if not current_platform.is_rocm() and (
        not current_platform.is_cpu() or torch.version.hip is None
    ):
        dockerfile_names.append("Dockerfile.xpu")
    for name in dockerfile_names:
        dockerfile = (REPO_ROOT / "docker" / name).read_text()
        cached_stage, exact_version_stage = dockerfile.split(
            "FROM rust-build-cache AS rust-build", maxsplit=1
        )
        exact_version_stage = exact_version_stage.split("\nFROM ", maxsplit=1)[0]
        cached_run = cached_stage.rsplit("RUN ", maxsplit=1)[1]

        assert 'SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+docker.cache"' in cached_run
        assert "source=.git,target=.git" not in cached_run
        assert "source=.git,target=.git" in exact_version_stage
        assert 'SETUPTOOLS_SCM_PRETEND_METADATA="{dirty=false}"' in exact_version_stage
        # Stamping keeps the cached binary; rebuilding it would relink per commit.
        assert "tools/build_rust.py --stamp vllm/vllm-rs" in exact_version_stage
        assert "build_rust.sh" not in exact_version_stage
