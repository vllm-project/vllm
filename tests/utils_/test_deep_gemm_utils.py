# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

import vllm.utils.deep_gemm as dg


def _make_exe(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o755)


@pytest.fixture
def default_cuda_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Hide any real toolkit and redirect /usr/local/cuda."""
    for var in (
        "CUDA_HOME",
        "CUDA_PATH",
        "DG_JIT_NVCC_COMPILER",
        "DJ_JIT_NVCC_COMPILER",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    home = tmp_path / "usr_local_cuda"
    monkeypatch.setattr(dg, "_DEFAULT_CUDA_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def deep_gemm_installed(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pretend DeepGEMM is importable on a GPU it supports."""
    monkeypatch.setattr(dg.current_platform, "support_deep_gemm", lambda: True)
    monkeypatch.setattr(dg, "has_deep_gemm", lambda: True)
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM", "1")
    dg.is_deep_gemm_supported.cache_clear()
    yield
    dg.is_deep_gemm_supported.cache_clear()


def test_deep_gemm_unsupported_without_nvcc(default_cuda_home: Path):
    """Wheel-only installs have no CUDA toolkit, so DeepGEMM's JIT cannot run
    and block FP8 must fall back to another kernel (#60261)."""
    assert not dg.is_deep_gemm_supported()


def test_deep_gemm_finds_toolkit_off_path(default_cuda_home: Path):
    _make_exe(default_cuda_home / "bin" / "nvcc")
    assert dg.is_deep_gemm_supported()


def test_deep_gemm_trusts_cuda_home(
    default_cuda_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """DeepGEMM's JIT does not look past CUDA_HOME, even when it is wrong."""
    _make_exe(default_cuda_home / "bin" / "nvcc")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "missing"))
    assert not dg.is_deep_gemm_supported()


@pytest.mark.parametrize(
    ("release", "supported"), [("12.8", False), ("12.9", True), ("13.0", True)]
)
def test_deep_gemm_needs_nvcc_12_9(
    default_cuda_home: Path, release: str, supported: bool
):
    """DeepGEMM's JIT aborts the engine below nvcc 12.9."""
    nvcc = default_cuda_home / "bin" / "nvcc"
    _make_exe(nvcc)
    nvcc.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release {release}'\n")
    assert dg.is_deep_gemm_supported() is supported


def test_alignment_torch_op_arity(monkeypatch: pytest.MonkeyPatch):
    lib = torch.library.Library("vllm_dg_alignment_test", "FRAGMENT")
    lib.define("legacy(int? rows=None) -> int")
    lib.define("modern(int? rows=None, int? groups=None) -> int")

    def legacy(rows=None):
        if rows == 13:
            raise RuntimeError("alignment backend failed")
        return 128 if rows is None else rows

    lib.impl("legacy", legacy, "CompositeExplicitAutograd")
    lib.impl(
        "modern",
        lambda rows, groups: 1000 * rows + groups,
        "CompositeExplicitAutograd",
    )
    monkeypatch.setattr(dg, "_lazy_init", lambda: None)
    symbol = "_get_theoretical_mk_alignment_for_contiguous_layout_impl"
    monkeypatch.setattr(dg, symbol, torch.ops.vllm_dg_alignment_test.legacy)
    query = dg.get_theoretical_mk_alignment_for_contiguous_layout
    assert query(65, 4) == 17
    assert query(None, 4) == 128
    assert query(7) == 7
    with pytest.raises(RuntimeError, match="alignment backend failed"):
        query(25, 2)

    monkeypatch.setattr(dg, symbol, torch.ops.vllm_dg_alignment_test.modern)
    assert query(65, 4) == 65004
