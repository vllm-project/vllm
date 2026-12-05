# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import shlex
import subprocess
from pathlib import Path

import pytest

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


def test_kv_connector_install_preserves_pytorch_family() -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text()
    connector_stage = dockerfile.split(
        "FROM vllm-base AS vllm-openai-base", maxsplit=1
    )[1].split("# Mooncake registers GPU memory", maxsplit=1)[0]

    assert connector_stage.count("-c /tmp/kv-constraints.txt") == 3
    for expected in (
        "KV_REQUIREMENTS=/tmp/vllm-requirements/kv_connectors.txt",
        "KV_REQUIREMENTS=/tmp/vllm-requirements/kv_connectors_cu12.txt",
        (
            "grep -E '^(torch|torchaudio|torchvision|triton|"
            "cuda-bindings|cuda-python|cuda-toolkit)=='"
        ),
        ('uv pip install --system -c /tmp/kv-constraints.txt -r "${KV_REQUIREMENTS}"'),
        (
            "uv pip install --system -c /tmp/kv-constraints.txt "
            '"mooncake-transfer-engine-cuda13==${MOONCAKE_VERSION}"'
        ),
        "rm -f /tmp/kv-installed.txt /tmp/kv-constraints.txt",
        'uv pip freeze --system | grep -i "^torch=\\|^torchvision=\\|^torchaudio="',
        "| diff -u /vllm-workspace/torch_lib_versions.txt -",
        "import torch, torchvision, torchvision.ops, torchaudio, vllm",
    ):
        assert expected in connector_stage


@pytest.mark.parametrize(
    ("changed_package", "import_status"),
    [(None, 0), ("torch", 0), ("torchvision", 0), ("torchaudio", 0), (None, 1)],
)
def test_kv_connector_validation_exit_status(
    tmp_path: Path, changed_package: str | None, import_status: int
) -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text()
    validation = dockerfile.split(
        "rm -f /tmp/kv-installed.txt /tmp/kv-constraints.txt;", maxsplit=1
    )[1].split("    fi\n", maxsplit=1)[0]
    versions = "torchaudio==1\ntorch==1\ntorchvision==1\n"
    expected = tmp_path / "expected.txt"
    expected.write_text(versions)
    installed = tmp_path / "installed.txt"
    installed.write_text(
        versions.replace(f"{changed_package}==1", f"{changed_package}==2")
        + "unrelated-package==2\n"
    )
    probe = tmp_path / "imports.txt"
    # Stub package discovery and the expensive imports, but execute the real
    # Dockerfile pipeline so its exit status and short-circuiting are tested.
    script = f"""
uv() {{ cat {shlex.quote(str(installed))}; }}
python3() {{ printf '%s\\n' "$*" > {shlex.quote(str(probe))}; return {import_status}; }}
""" + validation.replace(
        "/vllm-workspace/torch_lib_versions.txt", shlex.quote(str(expected))
    )
    result = subprocess.run(["sh", "-ec", script], capture_output=True, text=True)

    assert (result.returncode == 0) == (changed_package is None and import_status == 0)
    if changed_package is None:
        assert probe.read_text().strip() == (
            "-c import torch, torchvision, torchvision.ops, torchaudio, vllm"
        )
    else:
        assert f"{changed_package}==2" in result.stdout
        assert not probe.exists()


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
        assert "bash tools/build_rust.sh" in exact_version_stage
