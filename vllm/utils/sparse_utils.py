# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safe deserialization helpers for client-supplied embedding tensors.

`check_sparse_tensor_invariants_threadsafe()` is a thread-safe wrapper for
sparse tensor invariant validation. `check_torch_archive_size()` bounds the
memory `torch.load` allocates for the tensor storages of a payload.
`load_torch_payload()` maps unreadable client bytes to a validation error.
`safe_to_dense()` bounds the memory a deserialized tensor may allocate when
densified. `check_numpy_payload_size()` bounds the array a `.npy` payload
declares.

PyTorch's `torch.sparse.check_sparse_tensor_invariants()` context manager
manipulates a **process-global** flag (save/enable/restore). When multiple
embedding-load operations run concurrently on a thread-pool executor, one
context can restore the flag to `False` while another thread is still inside
its guard, bypassing the invariant check.

All call sites MUST use `check_sparse_tensor_invariants_threadsafe()`
which serializes access behind a lock.
"""

import contextlib
import math
import threading
import zipfile
from io import BytesIO
from typing import Final

import torch
from numpy.lib import format as np_format

import vllm.envs as envs
from vllm.exceptions import VLLMValidationError
from vllm.utils.mem_constants import MiB_bytes

_SPARSE_LOAD_LOCK = threading.Lock()


class TensorDecodeBudget:
    """Reserve decoded bytes across tensors belonging to one request."""

    def __init__(self) -> None:
        self._reserved_bytes = 0
        self._lock = threading.Lock()

    def reserve(self, dense_bytes: int, *, parameter: str) -> None:
        max_bytes = envs.VLLM_MAX_EMBED_DECODE_BYTES
        if max_bytes <= 0:
            return
        with self._lock:
            total_bytes = self._reserved_bytes + dense_bytes
            if total_bytes > max_bytes:
                raise VLLMValidationError(
                    f"`{parameter}` parts would allocate {total_bytes} bytes "
                    f"({total_bytes / MiB_bytes:.0f} MiB) once densified, "
                    f"exceeding the {max_bytes} byte request limit. Set "
                    "VLLM_MAX_EMBED_DECODE_BYTES to increase this limit.",
                    parameter=parameter,
                    value=total_bytes,
                )
            self._reserved_bytes = total_bytes

    def release(self, bytes_to_release: int) -> None:
        if bytes_to_release <= 0 or envs.VLLM_MAX_EMBED_DECODE_BYTES <= 0:
            return
        with self._lock:
            self._reserved_bytes -= bytes_to_release
            assert self._reserved_bytes >= 0


# How much of torch's own reason is repeated back to the caller. The reason is
# built from bytes the caller sent, so it is bounded rather than echoed whole.
_MAX_EMBED_ERROR_REASON_CHARS: Final = 200


def _truncated_reason(exc: Exception) -> str:
    """Return `exc`'s message, capped with the omitted character count."""
    reason: Final = str(exc).strip() or type(exc).__name__
    omitted: Final = len(reason) - _MAX_EMBED_ERROR_REASON_CHARS
    if omitted <= 0:
        return reason
    return (
        f"{reason[:_MAX_EMBED_ERROR_REASON_CHARS]}"
        f"... ({omitted} more characters truncated)"
    )


@contextlib.contextmanager
def check_sparse_tensor_invariants_threadsafe():
    with _SPARSE_LOAD_LOCK, torch.sparse.check_sparse_tensor_invariants():
        yield


_ZIP_LOCAL_FILE_HEADER = b"PK\x03\x04"


def check_torch_archive_size(payload: bytes, *, parameter: str) -> int:
    """Bound the bytes `torch.load` inflates from a client-supplied payload.

    `torch.save` writes a zip archive, and `torch.load` reads each tensor
    storage entry into memory at the uncompressed size recorded in the
    archive. Entries may be deflate-compressed, so a few MiB of zeros can
    declare a storage of many GiB. That allocation happens inside
    `torch.load`, before `safe_to_dense()` sees the tensor, and a small view
    of a large storage keeps the whole storage alive. Reject archives whose
    entries add up to more than `VLLM_MAX_EMBED_DECODE_BYTES` before loading.
    """
    max_bytes = envs.VLLM_MAX_EMBED_DECODE_BYTES
    if max_bytes <= 0 or payload[:4] != _ZIP_LOCAL_FILE_HEADER:
        return 0

    try:
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            inflated_bytes = sum(info.file_size for info in archive.infolist())
    except (zipfile.BadZipFile, ValueError) as exc:
        raise VLLMValidationError(
            f"`{parameter}` payload is not a readable torch.save archive.",
            parameter=parameter,
        ) from exc

    if inflated_bytes > max_bytes:
        raise VLLMValidationError(
            f"`{parameter}` payload inflates to {inflated_bytes} bytes "
            f"({inflated_bytes / MiB_bytes:.0f} MiB) when loaded, exceeding "
            f"the {max_bytes} byte limit. Set VLLM_MAX_EMBED_DECODE_BYTES to "
            f"increase this limit.",
            parameter=parameter,
            value=inflated_bytes,
        )
    return inflated_bytes


def check_numpy_payload_size(payload: bytes, *, parameter: str) -> None:
    """Bound the array a `.npy` payload declares before `np.load` allocates it.

    `np.load` allocates the header's declared shape before reading any data,
    so a header-only payload can request an arbitrarily large array.
    """
    max_bytes = envs.VLLM_MAX_EMBED_DECODE_BYTES
    if max_bytes <= 0:
        return

    buffer = BytesIO(payload)
    # Format 3.0 differs from 2.0 only in the header text encoding, which
    # does not change the declared shape or dtype size.
    read_header = (
        np_format.read_array_header_1_0
        if np_format.read_magic(buffer) == (1, 0)
        else np_format.read_array_header_2_0
    )
    shape, _, dtype = read_header(buffer)
    nbytes = math.prod(shape) * dtype.itemsize
    if nbytes > max_bytes:
        raise VLLMValidationError(
            f"`{parameter}` declares shape {shape}, which would allocate "
            f"{nbytes} bytes ({nbytes / MiB_bytes:.0f} MiB) when loaded, "
            f"exceeding the {max_bytes} byte limit. Set "
            f"VLLM_MAX_EMBED_DECODE_BYTES to increase this limit.",
            parameter=parameter,
            value=nbytes,
        )


def load_torch_payload(
    payload: bytes,
    *,
    parameter: str,
    budget: TensorDecodeBudget | None = None,
) -> torch.Tensor:
    """Safely deserialize a tensor from client-supplied bytes.

    Payload storages are always mapped to CPU so checkpoint metadata cannot
    select a server device. Unreadable payloads are client validation errors.
    Memory exhaustion remains a server error because it can also be caused by
    server capacity.

    Args:
        payload: Bytes supplied by the client.
        parameter: Request parameter used in validation errors.
        budget: Optional request-level decoded-byte budget.

    Returns:
        The deserialized dense tensor.

    Raises:
        VLLMValidationError: If the payload cannot be deserialized as a tensor.
        MemoryError: If deserialization exhausts host memory.
        torch.OutOfMemoryError: If deserialization exhausts device memory.

    """
    archive_bytes = check_torch_archive_size(payload, parameter=parameter)
    if budget is not None:
        budget.reserve(archive_bytes, parameter=parameter)

    try:
        with check_sparse_tensor_invariants_threadsafe():
            try:
                tensor = torch.load(
                    BytesIO(payload),
                    weights_only=True,
                    map_location=torch.device("cpu"),
                )
            except (torch.OutOfMemoryError, MemoryError):
                raise
            except Exception as exc:
                raise VLLMValidationError(
                    f"`{parameter}` could not be deserialized as a torch tensor: "
                    f"{_truncated_reason(exc)}",
                    parameter=parameter,
                ) from exc

            dense = safe_to_dense(
                tensor,
                parameter=parameter,
                budget=budget,
                archive_reserved=archive_bytes,
            )
            archive_bytes = 0
            return dense
    finally:
        if budget is not None:
            budget.release(archive_bytes)


def safe_to_dense(
    tensor: object,
    *,
    parameter: str,
    budget: TensorDecodeBudget | None = None,
    archive_reserved: int = 0,
) -> torch.Tensor:
    """Densify a client-supplied embedding tensor within a memory budget.

    `torch.load(..., weights_only=True)` prevents arbitrary code execution but
    not memory amplification: a sparse COO tensor carries its own declared
    shape, so the dense allocation is bounded by that shape rather than by the
    request. A 2.6 KB payload declaring `(30000, 30000)` materializes 3.4 GiB,
    and the shape can be picked to fit whatever host is being targeted. The
    invariant checks only reject *invalid* tensors (indices outside the
    declared shape); a single non-zero element inside a `(2**20, 2**20)` shape
    is perfectly valid and passes them.

    So reject oversized payloads based on the dense size they declare, before
    `to_dense()` allocates anything.
    """
    if not isinstance(tensor, torch.Tensor):
        raise VLLMValidationError(
            f"`{parameter}` payload did not deserialize to a torch.Tensor.",
            parameter=parameter,
        )

    max_bytes = envs.VLLM_MAX_EMBED_DECODE_BYTES
    logical_bytes = tensor.numel() * tensor.element_size()
    if max_bytes > 0 and logical_bytes > max_bytes:
        raise VLLMValidationError(
            f"`{parameter}` declares shape {tuple(tensor.shape)}, which "
            f"would allocate {logical_bytes} bytes "
            f"({logical_bytes / MiB_bytes:.0f} MiB) once densified, "
            f"exceeding the {max_bytes} byte limit. Set "
            f"VLLM_MAX_EMBED_DECODE_BYTES to increase this limit.",
            parameter=parameter,
            value=logical_bytes,
        )

    if tensor.layout == torch.strided:
        retained_bytes = tensor.untyped_storage().nbytes()
    else:
        retained_bytes = logical_bytes

    if max_bytes > 0:
        if budget is not None:
            if tensor.layout == torch.strided:
                budget.reserve(
                    max(0, retained_bytes - archive_reserved), parameter=parameter
                )
            else:
                budget.reserve(retained_bytes, parameter=parameter)
        elif retained_bytes > max_bytes:
            raise VLLMValidationError(
                f"`{parameter}` declares shape {tuple(tensor.shape)}, which "
                f"would retain {retained_bytes} bytes "
                f"({retained_bytes / MiB_bytes:.0f} MiB), "
                f"exceeding the {max_bytes} byte limit. Set "
                f"VLLM_MAX_EMBED_DECODE_BYTES to increase this limit.",
                parameter=parameter,
                value=retained_bytes,
            )

    try:
        dense = tensor.to_dense()
    except BaseException:
        if budget is not None and max_bytes > 0 and tensor.layout != torch.strided:
            budget.release(retained_bytes)
        raise
    if budget is not None and max_bytes > 0:
        if tensor.layout == torch.strided:
            budget.release(max(0, archive_reserved - retained_bytes))
        else:
            budget.release(archive_reserved)
    return dense
