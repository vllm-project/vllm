# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for cufile_bindings subprocess probe against exit(1) shims."""

from __future__ import annotations

import ctypes.util
import shutil
import subprocess
from pathlib import Path

import pytest

from vllm.v1.kv_offload.fs.gds import cufile_bindings
from vllm.v1.kv_offload.fs.gds.cufile_bindings import CUfileBoolConfigParameter

_STUB_EXIT_SRC = """
#include <stdio.h>
#include <stdlib.h>

typedef struct { int err; int cu_err; } CUfileError_t;

CUfileError_t cuFileGetVersion(int *version) {
    (void)version;
    fprintf(stderr, "cuFileGetVersion is not supported.\\n");
    exit(1);
}

CUfileError_t cuFileSetParameterBool(int param, int value) {
    (void)param;
    (void)value;
    fprintf(stderr, "cuFileSetParameterBool is not supported.\\n");
    exit(1);
}

CUfileError_t cuFileDriverOpen(void) {
    fprintf(stderr, "cuFileDriverOpen is not supported.\\n");
    exit(1);
}
"""

_HEALTHY_SRC = """
typedef struct { int err; int cu_err; } CUfileError_t;

CUfileError_t cuFileGetVersion(int *version) {
    if (version) { *version = 10140; }
    CUfileError_t ok = {0, 0};
    return ok;
}

CUfileError_t cuFileSetParameterBool(int param, int value) {
    (void)param;
    (void)value;
    CUfileError_t ok = {0, 0};
    return ok;
}

CUfileError_t cuFileDriverOpen(void) {
    CUfileError_t ok = {0, 0};
    return ok;
}

CUfileError_t cuFileDriverClose(void) {
    CUfileError_t ok = {0, 0};
    return ok;
}
"""

_DRIVER_ERR_SRC = """
typedef struct { int err; int cu_err; } CUfileError_t;

CUfileError_t cuFileGetVersion(int *version) {
    if (version) { *version = 10140; }
    CUfileError_t ok = {0, 0};
    return ok;
}

CUfileError_t cuFileDriverOpen(void) {
    CUfileError_t err = {5001, 0};
    return err;
}
"""


def _compile_mock_so(tmp_path: Path, name: str, src: str) -> Path:
    cc = shutil.which("cc") or shutil.which("gcc")
    assert cc is not None, "C compiler required to build mock libcufile.so"
    c_path = tmp_path / f"{name}.c"
    so_path = tmp_path / f"lib{name}.so"
    c_path.write_text(src, encoding="utf-8")
    subprocess.run(
        [cc, "-shared", "-fPIC", "-O2", str(c_path), "-o", str(so_path)],
        check=True,
    )
    return so_path


def _reset_lib(monkeypatch: pytest.MonkeyPatch, so_path: Path) -> None:
    monkeypatch.setattr(cufile_bindings, "_lib", None)
    monkeypatch.setattr(
        ctypes.util,
        "find_library",
        lambda name: str(so_path) if name == "cufile" else None,
    )


def test_stub_exit1_raises_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stub libcufile exiting with rc=1 must raise RuntimeError, not kill worker."""
    so_path = _compile_mock_so(tmp_path, "cufile_stub", _STUB_EXIT_SRC)
    _reset_lib(monkeypatch, so_path)

    param = CUfileBoolConfigParameter.CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE
    with pytest.raises(RuntimeError, match="cuFileGetVersion is not supported"):
        cufile_bindings.cuFileSetParameterBool(param, False)
    assert cufile_bindings._lib is None

    with pytest.raises(RuntimeError, match="exited with code 1"):
        cufile_bindings.cuFileDriverOpen()
    assert cufile_bindings._lib is None


def test_healthy_mock_libcufile_passes_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Healthy libcufile passes the subprocess probe and caches _lib."""
    so_path = _compile_mock_so(tmp_path, "cufile_ok", _HEALTHY_SRC)
    _reset_lib(monkeypatch, so_path)

    param = CUfileBoolConfigParameter.CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE
    cufile_bindings.cuFileSetParameterBool(param, False)
    cufile_bindings.cuFileDriverOpen()
    cufile_bindings.cuFileDriverClose()
    assert cufile_bindings._lib is not None


def test_driver_not_initialized_error_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real CU_FILE_DRIVER_NOT_INITIALIZED (5001) still surfaces from _check_error."""
    so_path = _compile_mock_so(tmp_path, "cufile_err5001", _DRIVER_ERR_SRC)
    _reset_lib(monkeypatch, so_path)

    with pytest.raises(
        RuntimeError,
        match=r"cuFileDriverOpen failed: err=5001 \(CU_FILE_DRIVER_NOT_INITIALIZED\)",
    ):
        cufile_bindings.cuFileDriverOpen()
