# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for Qwen4 NVFP4 backend selection (FlashInfer cake vs Triton)."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4
from vllm.platforms import current_platform

_PACKAGE = "flashinfer.experimental.cake_qsa_nvfp4"
_ARCH = "sm_120a"
# Four SM120 libraries, two CUDA sources each, as in FlashInfer's build.json.
_PROGRAMS = ("prog_a", "prog_b", "prog_c", "prog_d")


def _clear_caches() -> None:
    qsa_nvfp4.has_flashinfer_cake_qsa_nvfp4.cache_clear()
    qsa_nvfp4._flashinfer_cake_qsa_nvfp4_kernels_usable.cache_clear()


@pytest.fixture
def cake_wheel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Install a fake FlashInfer cake_qsa_nvfp4 package laid out like a wheel."""
    package_dir = tmp_path / "cake_qsa_nvfp4"
    package_dir.mkdir()
    libraries: list[dict[str, Any]] = []
    for program in _PROGRAMS:
        name = f"cake_qsa_nvfp4_{program}_{_ARCH}"
        libraries.append(
            {
                "arch": _ARCH,
                "name": name,
                "path": f"aot/{name}.so",
                "sources": [
                    f"csrc/cake_qsa_nvfp4_{program}_kernel.cu",
                    f"csrc/cake_qsa_nvfp4_{program}_binding.cu",
                ],
            }
        )

    cake_build = SimpleNamespace(
        __file__=str(package_dir / "cake_build.py"),
        manifest=lambda: {"libraries": libraries},
    )
    cake_jit = SimpleNamespace(
        arch_for_capability=lambda capability: (
            _ARCH if tuple(capability) == (12, 0) else None
        ),
    )
    for name in ("flashinfer", "flashinfer.experimental", _PACKAGE):
        if name not in sys.modules:
            parent = SimpleNamespace(__path__=[])
            monkeypatch.setitem(sys.modules, name, parent)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, f"{_PACKAGE}.cake_build", cake_build)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, f"{_PACKAGE}.cake_jit", cake_jit)  # type: ignore[arg-type]
    monkeypatch.setattr(
        current_platform,
        "get_device_capability",
        lambda: SimpleNamespace(major=12, minor=0),
    )
    monkeypatch.delenv("VLLM_QWEN4_NVFP4_BACKEND", raising=False)

    def add_sources(skip_last: bool = False) -> None:
        sources = [s for lib in libraries for s in lib["sources"]]
        if skip_last:
            sources = sources[:-1]
        for source in sources:
            (package_dir / source).parent.mkdir(exist_ok=True)
            (package_dir / source).write_text("// cake source\n")

    def add_prebuilt() -> None:
        (package_dir / "aot").mkdir(exist_ok=True)
        for lib in libraries:
            (package_dir / lib["path"]).write_bytes(b"")

    _clear_caches()
    yield SimpleNamespace(add_sources=add_sources, add_prebuilt=add_prebuilt)
    _clear_caches()


def test_auto_falls_back_to_triton_when_release_wheel_lacks_cake(cake_wheel):
    """The flashinfer-python 0.7.7 wheel ships neither SM120 libs nor sources."""
    assert qsa_nvfp4.has_flashinfer_cake_qsa_nvfp4() is False


def test_auto_falls_back_to_triton_when_some_cake_sources_are_missing(cake_wheel):
    cake_wheel.add_sources(skip_last=True)
    assert qsa_nvfp4.has_flashinfer_cake_qsa_nvfp4() is False


def test_auto_selects_cake_when_prebuilt_libraries_are_present(cake_wheel):
    cake_wheel.add_prebuilt()
    assert qsa_nvfp4.has_flashinfer_cake_qsa_nvfp4() is True


def test_auto_selects_cake_when_jit_sources_are_present(cake_wheel):
    cake_wheel.add_sources()
    assert qsa_nvfp4.has_flashinfer_cake_qsa_nvfp4() is True


def test_explicit_cake_raises_when_kernels_are_unavailable(
    cake_wheel, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("VLLM_QWEN4_NVFP4_BACKEND", "cake")
    with pytest.raises(RuntimeError, match="VLLM_QWEN4_NVFP4_BACKEND=cake"):
        qsa_nvfp4.has_flashinfer_cake_qsa_nvfp4()


def test_explicit_cake_is_kept_when_kernels_are_available(
    cake_wheel, monkeypatch: pytest.MonkeyPatch
):
    cake_wheel.add_prebuilt()
    monkeypatch.setenv("VLLM_QWEN4_NVFP4_BACKEND", "cake")
    assert qsa_nvfp4.has_flashinfer_cake_qsa_nvfp4() is True


def test_explicit_triton_wins_over_available_cake(
    cake_wheel, monkeypatch: pytest.MonkeyPatch
):
    cake_wheel.add_prebuilt()
    monkeypatch.setenv("VLLM_QWEN4_NVFP4_BACKEND", "triton")
    assert qsa_nvfp4.has_flashinfer_cake_qsa_nvfp4() is False
