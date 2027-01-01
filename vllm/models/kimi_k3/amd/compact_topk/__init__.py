# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional single-row selector for the TP8 Kimi K3.1 DSA indexer."""

import ctypes
import functools
from pathlib import Path

import torch

_LIBRARY = Path(__file__).resolve().with_name("_gfx950.so")
_WORKSPACE_BYTES = 98560


@functools.cache
def _library() -> ctypes.CDLL | None:
    # Only load the manually built binary alongside this module, never a
    # library from the working directory or the process-wide search path.
    try:
        lib = ctypes.CDLL(str(_LIBRARY))
        lib.k31_mid16h8_workspace_size.argtypes = []
        lib.k31_mid16h8_workspace_size.restype = ctypes.c_size_t
        lib.k31_mid16h8.argtypes = [ctypes.c_void_p] * 5
        lib.k31_mid16h8.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    if lib.k31_mid16h8_workspace_size() != _WORKSPACE_BYTES:
        return None
    return lib


@functools.cache
def _gfx950(device: torch.device) -> bool:
    return (
        torch.version.hip is not None
        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        == "gfx950"
    )


@functools.cache
def _workspace(device: torch.device, stream: int) -> torch.Tensor:
    # Phase A initializes the counters before every use. Keep an allocation
    # alive per capture stream, as graphs may outlive the original call.
    from aiter.utility.graph_alloc import persistent_alloc

    with persistent_alloc(device):
        return torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)


def try_select(logits: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> bool:
    """Select one causal row with fixed start zero and model length 1,048,576.

    The caller checks the model length before dispatch. At a padded pitch,
    all phases still use just the logical 1,048,576 columns. Replay graphs
    sharing a workspace serially. Return False only before any kernel launch.
    """
    if not (
        logits.is_cuda
        and logits.device == out.device == lengths.device
        and logits.get_device() == torch.accelerator.current_device_index()
        and _gfx950(logits.device)
        and logits.ndim == 2
        and logits.shape[0] == 1
        and logits.shape[1] in (1048576, 1049600)
        and logits.stride() == (logits.shape[1], 1)
        and logits.dtype == torch.float32
        and logits.data_ptr() % 16 == 0
        and lengths.shape == (1,)
        and lengths.dtype == torch.int32
        and lengths.is_contiguous()
        and out.shape == (1, 2048)
        and out.is_contiguous()
        and out.dtype == torch.int32
    ):
        return False
    lib = _library()
    if lib is None:
        return False
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    scratch = _workspace(logits.device, stream)
    if scratch.data_ptr() % 256 != 0:
        return False
    status = lib.k31_mid16h8(
        logits.data_ptr(),
        lengths.data_ptr(),
        out.data_ptr(),
        scratch.data_ptr(),
        stream,
    )
    if status:
        raise RuntimeError(f"Kimi-K3.1 mid16h8 HIP launch failed with error {status}")
    return True
