# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ctypes bindings for the AMD hipFile synchronous API."""

import ctypes
import ctypes.util
import functools
import os
from ctypes import (
    POINTER,
    Structure,
    Union,
    c_char_p,
    c_int,
    c_size_t,
    c_ssize_t,
    c_void_p,
)

HIPFILE_HANDLE_TYPE_OPAQUE_FD = 1
HIPFILE_SUCCESS = 0


class hipFileError_t(Structure):
    _fields_ = [
        ("err", c_int),  # hipFileOpError_t
        ("hip_drv_err", c_int),  # hipError_t
    ]


class _HandleUnion(Union):
    _fields_ = [
        ("fd", c_int),  # POSIX fd
        ("hFile", c_void_p),  # Win32 handle
    ]


class hipFileDescr_t(Structure):
    _fields_ = [
        ("type", c_int),  # hipFileFileHandleType_t
        ("handle", _HandleUnion),
        ("fs_ops", c_void_p),  # const hipFileFSOps_t*
    ]


hipFileHandle_t = c_void_p

_lib: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib

    # use_errno so sync-API failures can report the real errno.
    candidates = [ctypes.util.find_library("hipfile"), "libhipfile.so.0"]
    for candidate in filter(None, candidates):
        try:
            _lib = ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL, use_errno=True)
            return _lib
        except OSError:
            continue
    raise OSError(
        "Cannot find libhipfile.so. Ensure ROCm's hipFile is installed "
        "and the library is on LD_LIBRARY_PATH."
    )


@functools.cache
def _get_function(name: str, restype, argtypes: tuple):
    try:
        fn = getattr(_get_lib(), name)
    except AttributeError as e:
        raise RuntimeError(
            f"libhipfile does not export {name}; a newer hipFile is required."
        ) from e
    fn.restype, fn.argtypes = restype, argtypes
    return fn


def _error_string(err: int) -> str:
    fn = _get_function("hipFileGetOpErrorString", c_char_p, (c_int,))
    return (fn(err) or b"unknown error").decode()


def _check_error(err: hipFileError_t, func_name: str) -> None:
    if err.err != HIPFILE_SUCCESS:
        raise RuntimeError(
            f"{func_name} failed: err={err.err} ({_error_string(err.err)}), "
            f"hip_drv_err={err.hip_drv_err}"
        )


def disable_compat_mode() -> None:
    """Leave hipFile with no POSIX fallback through bounce buffers.

    hipFile does not implement hipFileSetParameterBool; it takes compat mode
    from these variables on the process's first I/O, so this must be called
    before any. Only "true" and "false" are recognised, and forcing compat
    mode overrides disallowing it.
    """
    os.environ["HIPFILE_ALLOW_COMPAT_MODE"] = "false"
    os.environ["HIPFILE_FORCE_COMPAT_MODE"] = "false"


def hipFileDriverOpen() -> None:
    fn = _get_function("hipFileDriverOpen", hipFileError_t, ())
    _check_error(fn(), "hipFileDriverOpen")


def hipFileDriverClose() -> None:
    fn = _get_function("hipFileDriverClose", hipFileError_t, ())
    _check_error(fn(), "hipFileDriverClose")


def hipFileHandleRegister(fd: int) -> hipFileHandle_t:
    """Register a POSIX file descriptor for hipFile I/O."""
    fn = _get_function(
        "hipFileHandleRegister",
        hipFileError_t,
        (POINTER(hipFileHandle_t), POINTER(hipFileDescr_t)),
    )
    descr = hipFileDescr_t()
    descr.type = HIPFILE_HANDLE_TYPE_OPAQUE_FD
    descr.handle.fd = fd
    descr.fs_ops = None

    handle = hipFileHandle_t()
    _check_error(fn(ctypes.byref(handle), ctypes.byref(descr)), "hipFileHandleRegister")
    return handle


def hipFileHandleDeregister(handle: hipFileHandle_t) -> None:
    _get_function("hipFileHandleDeregister", None, (hipFileHandle_t,))(handle)


def _io(name: str, handle: hipFileHandle_t, dev_ptr: int, size: int, off: int) -> int:
    fn = _get_function(
        name, c_ssize_t, (hipFileHandle_t, c_void_p, c_size_t, c_ssize_t, c_ssize_t)
    )
    ctypes.set_errno(0)
    ret = fn(handle, dev_ptr, size, off, 0)
    if ret >= 0:
        return ret
    # Sync I/O returns -1 with errno set for OS errors, or the negated
    # hipFileOpError_t for hipFile errors.
    if ret != -1:
        raise RuntimeError(f"{name} failed: ret={ret} ({_error_string(-ret)})")
    err = ctypes.get_errno()
    raise RuntimeError(f"{name} failed: ret={ret}, errno={err} ({os.strerror(err)})")


def hipFileRead(
    handle: hipFileHandle_t, dev_ptr: int, size: int, file_offset: int = 0
) -> int:
    """Synchronous read from file to GPU memory. Returns bytes read."""
    return _io("hipFileRead", handle, dev_ptr, size, file_offset)


def hipFileWrite(
    handle: hipFileHandle_t, dev_ptr: int, size: int, file_offset: int = 0
) -> int:
    """Synchronous write from GPU memory to file. Returns bytes written."""
    return _io("hipFileWrite", handle, dev_ptr, size, file_offset)
