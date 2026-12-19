# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for cuFile error reporting; libcufile is never loaded.

``_check_error`` is called with a fabricated ``CUfileError_t``, so these run
without a GPU, libcufile, or the nvidia-fs kernel driver.
"""

import pytest

from vllm.v1.kv_offload.fs.gds.cufile_bindings import (
    CU_FILE_SUCCESS,
    CUfileError_t,
    CUfileOpError,
    _check_error,
)

_PREFIX = "cuFileDriverOpen failed: err=5001 (CU_FILE_DRIVER_NOT_INITIALIZED), cu_err=0"


def _error_message(error: int, cu_err: int = 0) -> str:
    with pytest.raises(RuntimeError) as exc_info:
        _check_error(CUfileError_t(error, cu_err), "cuFileDriverOpen")
    return str(exc_info.value)


def test_driver_not_initialized_hint_is_actionable():
    """err=5001 keeps its prefix and names the driver plus the alternatives."""
    message = _error_message(CUfileOpError.CU_FILE_DRIVER_NOT_INITIALIZED)
    assert message.startswith(_PREFIX)
    for expected in (
        "/dev/nvidia-fs",
        "lsmod | grep nvidia_fs",
        "gdscheck -p",
        "--device /dev/nvidia-fs",
        "--kv-offloading-backend native",
        "--kv-offloading-backend lmcache",
    ):
        assert expected in message


@pytest.mark.parametrize(
    ("error", "name"),
    [
        (CUfileOpError.CU_FILE_IO_NOT_SUPPORTED, "CU_FILE_IO_NOT_SUPPORTED"),
        (5999, "UNKNOWN(5999)"),
    ],
)
def test_other_errors_keep_their_message(error: int, name: str):
    """Only 5001 gets the hint; other codes stay byte-identical."""
    assert _error_message(error) == (
        f"cuFileDriverOpen failed: err={int(error)} ({name}), cu_err=0"
    )


def test_success_does_not_raise():
    _check_error(CUfileError_t(CU_FILE_SUCCESS, 0), "cuFileDriverOpen")
