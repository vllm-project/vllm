# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for tools/ci/image_cache_keys.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ci"))
import image_cache_keys  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_compute_cache_keys_on_real_repo():
    keys = image_cache_keys.compute_cache_keys(REPO_ROOT)
    assert set(keys) == {"csrc", "deps", "rust"}
    for digest in keys.values():
        assert len(digest) == 12
        assert all(c in "0123456789abcdef" for c in digest)


def test_stage_isolation_prevents_cross_group_invalidation(tmp_path: Path):
    df = """ARG CUDA_VERSION=13.2.1
FROM baseimg AS requirement-pins
RUN echo pins
FROM baseimg AS toolchain
RUN echo tc
FROM toolchain AS base
COPY --from=requirement-pins /pins/torch.txt req.txt
FROM base AS build-deps
RUN echo bdeps
FROM build-deps AS csrc-build
RUN echo csrc
FROM toolchain AS rust-build-cache
RUN echo rust
FROM baseimg AS vllm-runtime-base
COPY --from=requirement-pins /pins/torch.txt req.txt
FROM vllm-runtime-base AS test-deps
RUN echo tdeps
FROM test-deps AS test
RUN echo test-only
"""
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker/Dockerfile").write_text(df, encoding="utf-8")
    (tmp_path / "csrc").mkdir()
    (tmp_path / "csrc/kernel.cu").write_text("int a = 1;\n", encoding="utf-8")
    (tmp_path / "rust").mkdir()
    (tmp_path / "rust/lib.rs").write_text("fn f() {}\n", encoding="utf-8")
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements/cuda.txt").write_text(
        "torch==2.14.0\nopenai==1.0.0\n", encoding="utf-8"
    )

    k0 = image_cache_keys.compute_cache_keys(tmp_path)

    # Editing the `test` stage should not change any of csrc/deps/rust keys.
    (tmp_path / "docker/Dockerfile").write_text(
        df.replace("echo test-only", "echo test-only-v2"), encoding="utf-8"
    )
    assert image_cache_keys.compute_cache_keys(tmp_path) == k0

    # Editing csrc/ changes only `csrc`, leaving `deps` and `rust` intact.
    (tmp_path / "csrc/kernel.cu").write_text("int a = 2;\n", encoding="utf-8")
    k_csrc = image_cache_keys.compute_cache_keys(tmp_path)
    assert k_csrc["csrc"] != k0["csrc"]
    assert k_csrc["deps"] == k0["deps"]
    assert k_csrc["rust"] == k0["rust"]

    # Editing rust/ changes only `rust`.
    (tmp_path / "rust/lib.rs").write_text("fn f() { 1 }\n", encoding="utf-8")
    k_rust = image_cache_keys.compute_cache_keys(tmp_path)
    assert k_rust["rust"] != k0["rust"]
    assert k_rust["csrc"] == k_csrc["csrc"]
    assert k_rust["deps"] == k0["deps"]


def test_lint_requirements_change_rotates_deps_key_only(tmp_path: Path):
    """`test-deps` COPYs `requirements/lint.txt`, so a lint-only change must
    rotate the `deps` cache key while `csrc` and `rust` stay stable."""
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker/Dockerfile").write_text(
        "FROM baseimg AS csrc-build\n"
        "FROM baseimg AS test-deps\n"
        "FROM baseimg AS rust-build-cache\n",
        encoding="utf-8",
    )
    (tmp_path / "requirements").mkdir()
    lint = tmp_path / "requirements/lint.txt"
    lint.write_text("ruff==0.1.0\n", encoding="utf-8")

    k0 = image_cache_keys.compute_cache_keys(tmp_path)
    lint.write_text("ruff==0.2.0\n", encoding="utf-8")
    k1 = image_cache_keys.compute_cache_keys(tmp_path)

    assert k1["deps"] != k0["deps"]
    assert k1["csrc"] == k0["csrc"]
    assert k1["rust"] == k0["rust"]
