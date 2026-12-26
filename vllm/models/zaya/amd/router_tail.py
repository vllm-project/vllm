# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA1 top-1 router tail on gfx950 (MI350X / MI355X) as one HIP kernel
(router_tail.hip): the math of nvidia/router.py's `_router_tail_kernel`, with
fc1 and fc2 held in registers rather than LDS."""

import ctypes
import functools

import torch

from vllm.platforms import current_platform

from . import hip

ROUTER_HIDDEN = 256
MAX_CLASSES = 32
# Up to this many rows the split path (router_tail.hip) runs: on MI355X it is
# faster than the one-workgroup kernel at 1 and 2 rows and slower at 4.
SPLIT_ROWS = 2

# Fragment-major copies of fc1 / fc2, keyed by the weight tensor
_PACKED: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


@functools.cache
def _library() -> ctypes.CDLL:
    lib = hip.load_library("router_tail")
    p, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.zaya_router_tail_forward.argtypes = [p] * 12 + [f32, i32, i32, i32, p]
    lib.zaya_router_tail_forward.restype = i32
    lib.zaya_router_tail_split_forward.argtypes = [p] * 13 + [f32, i32, i32, i32, p]
    lib.zaya_router_tail_split_forward.restype = i32
    lib.zaya_router_tail_split_partial_floats.restype = ctypes.c_long
    return lib


@functools.cache
def split_partials(device: torch.device) -> torch.Tensor:
    """The split path's FP32 fc2 slices [SPLITS, SPLIT_MAX_ROWS, R], which a
    `defer_head` call leaves for the consumer (`amd/moe_skinny.py`). Built on
    the first router call, which precedes graph capture (the profile run),
    like the packed weights."""
    return torch.empty(
        _library().zaya_router_tail_split_partial_floats(), device=device
    )


def _bf16(tensor: torch.Tensor) -> torch.Tensor:
    assert tensor.dtype == torch.bfloat16
    return tensor.contiguous()


def _packed(weight: torch.Tensor) -> torch.Tensor:
    """`weight` [256 out, 256 in] as the kernel's MFMA B fragments: for each
    16-column tile and 32-wide k step, 64 lanes x 8 contiguous values."""
    try:
        version = weight._version
    except RuntimeError:  # inference tensors have no version counter
        version = None
    key = (weight.data_ptr(), version)
    hit = _PACKED.get(key)
    if hit is None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "pack the router weights before CUDA graph capture"
        )
        packed = (
            weight.view(16, 16, 8, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(-1)
        )
        # Keep the source alive so its address is not reused for other weights
        hit = _PACKED[key] = (weight, packed)
    return hit[1]


def supports(hidden: torch.Tensor, out_weight: torch.Tensor) -> bool:
    return (
        hidden.dtype == torch.bfloat16
        and hidden.shape[1] == ROUTER_HIDDEN
        and out_weight.shape[0] <= MAX_CLASSES
    )


def router_tail(
    hidden: torch.Tensor,
    router_states: torch.Tensor | None,
    router_states_scale: torch.Tensor | None,
    norm_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc1_bias: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_bias: torch.Tensor,
    out_weight: torch.Tensor,
    balancing_biases: torch.Tensor,
    eps: float,
    routing: torch.Tensor,
    router_hidden: torch.Tensor,
    rows_per_workgroup: int | None = None,
    defer_head: bool = False,
) -> None:
    """Writes `routing` ([T, 2] column-major, `_new_routing`) and
    `router_hidden` as `_router_tail_kernel` does. Up to SPLIT_ROWS rows
    eight workgroups share fc1 / fc2 and a second launch finishes
    (router_tail.hip, `router_tail_split_kernel`); above it a
    workgroup takes 4 rows while that fits the batch on the CUs in one wave,
    else 16. With `defer_head` (split path only) the second launch is left to
    the consumer: `routing` stays unwritten and the fc2 slices stay in
    `split_partials`, from which the skinny MoE's stage 1 picks the routes."""
    num_tokens = hidden.shape[0]
    split = rows_per_workgroup is None and num_tokens <= SPLIT_ROWS
    assert split or not defer_head, "defer_head needs the split path"
    if rows_per_workgroup is None:
        cus = current_platform.num_compute_units(hidden.device.index)
        rows_per_workgroup = 4 if -(-num_tokens // 4) <= cus else 16
    assert (router_states is None) == (router_states_scale is None)
    assert hidden.dim() == 2 and hidden.shape[1] == ROUTER_HIDDEN
    assert out_weight.shape == (out_weight.shape[0], ROUTER_HIDDEN)
    assert out_weight.shape[0] <= MAX_CLASSES
    assert balancing_biases.dtype == torch.float32
    assert balancing_biases.is_contiguous()
    assert balancing_biases.numel() == out_weight.shape[0]
    columns = routing.T
    assert columns.dtype == torch.float32 and columns.is_contiguous()
    assert columns.shape == (2, num_tokens)
    assert router_hidden.dtype == torch.bfloat16 and router_hidden.is_contiguous()
    if router_states is not None:
        assert router_states.shape == hidden.shape
    states = None if router_states is None else _bf16(router_states)
    scale = None if router_states_scale is None else _bf16(router_states_scale)
    if split:
        split_tensors = (
            _bf16(hidden),
            states,
            scale,
            _bf16(norm_weight),
            _bf16(fc1_weight),
            _bf16(fc1_bias),
            _bf16(fc2_weight),
            _bf16(fc2_bias),
            _bf16(out_weight),
            balancing_biases,
            columns,
            router_hidden,
            split_partials(hidden.device),
        )
        hip.check(
            _library().zaya_router_tail_split_forward(
                *(hip.ptr(t) for t in split_tensors),
                eps,
                num_tokens,
                out_weight.shape[0],
                int(not defer_head),
                hip.stream(),
            ),
            "gfx950 router tail (split)",
        )
        return
    tensors = (
        _bf16(hidden),
        states,
        scale,
        _bf16(norm_weight),
        _packed(fc1_weight),
        _bf16(fc1_bias),
        _packed(fc2_weight),
        _bf16(fc2_bias),
        _bf16(out_weight),
        balancing_biases,
        columns,
        router_hidden,
    )
    hip.check(
        _library().zaya_router_tail_forward(
            *(hip.ptr(t) for t in tensors),
            eps,
            num_tokens,
            out_weight.shape[0],
            rows_per_workgroup,
            hip.stream(),
        ),
        "gfx950 router tail",
    )
