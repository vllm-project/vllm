# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA1 top-1 MoE for a few rows on gfx950 (MI350X / MI355X): two HIP GEMVs
(moe_skinny.hip) over the FusedMoE's BF16 experts as AITER preshuffles them,
read in place. Below MAX_ROWS rows it is faster than the FP8 kernels
(moe_fp8.py), whose 32-row tiles leave most of the GPU idle on a decode step."""

import ctypes
import functools

import torch

from . import hip

NUM_EXPERTS = 16
HIDDEN = 2048  # hidden and expert intermediate size
# Rows up to which the GEMVs beat moe_fp8 on MI355X
MAX_ROWS = 6


@functools.cache
def _library() -> ctypes.CDLL:
    lib = hip.load_library("moe_skinny")
    p, i64, i32 = ctypes.c_void_p, ctypes.c_long, ctypes.c_int
    args = [p, i64, p, p, p, i64, p, i64, p, i64]
    lib.zaya_moe_skinny_forward.argtypes = [*args, p, i64, i32, p]
    lib.zaya_moe_skinny_forward.restype = i32
    lib.zaya_moe_skinny_head_forward.argtypes = [*args, p, i64, i32, p, p, p, p, i32, p]
    lib.zaya_moe_skinny_head_forward.restype = i32
    return lib


class SkinnyExperts:
    """The experts of one layer, read from its FusedMoE's preshuffled BF16
    weights (no copy)."""

    @staticmethod
    def supports(w13: torch.Tensor, w2: torch.Tensor) -> bool:
        return (
            getattr(w13, "is_shuffled", False)
            and getattr(w2, "is_shuffled", False)
            and w13.dtype == w2.dtype == torch.bfloat16
            and tuple(w13.shape) == (NUM_EXPERTS, 2 * HIDDEN, HIDDEN)
            and tuple(w2.shape) == (NUM_EXPERTS, HIDDEN, HIDDEN)
            and w13.is_contiguous()
            and w2.is_contiguous()
        )

    def __init__(self, w13: torch.Tensor, w2: torch.Tensor):
        self.w13, self.w2 = w13, w2
        _library()

    def __call__(
        self,
        hidden: torch.Tensor,
        routing: torch.Tensor,
        head: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """The MoE output [T, K] for `hidden` [T, K] BF16 and `routing` [T, 2]
        (`_new_routing`: weights, then expert ids as int32 bits); T <= MAX_ROWS.
        With `head` = (fc2 slices, fc2 bias, out_proj weight, balancing biases)
        of a router call that deferred its head (`amd/router_tail.py`), stage 1
        picks the routes itself and writes them to `routing`."""
        columns = routing.T.contiguous()
        weights, ids = columns[0], columns[1].view(torch.int32)
        assert hidden.dtype == torch.bfloat16 and hidden.shape[1] == HIDDEN
        if hidden.stride(1) != 1 or hidden.stride(0) % 8 or hidden.data_ptr() % 16:
            hidden = hidden.contiguous()
        num_tokens = hidden.shape[0]
        assert num_tokens <= MAX_ROWS
        out = torch.empty_like(hidden)
        h = hidden.new_empty(num_tokens, HIDDEN)
        args = (
            hip.ptr(hidden),
            hidden.stride(0),
            hip.ptr(ids),
            hip.ptr(weights),
            hip.ptr(self.w13),
            self.w13.stride(0),
            hip.ptr(self.w2),
            self.w2.stride(0),
            hip.ptr(h),
            h.stride(0),
            hip.ptr(out),
            out.stride(0),
            num_tokens,
        )
        if head is None:
            hip.check(
                _library().zaya_moe_skinny_forward(*args, hip.stream()),
                "gfx950 skinny MoE",
            )
            return out
        partial, b2, wo, bias = head
        assert b2.is_contiguous() and wo.is_contiguous() and bias.is_contiguous()
        assert columns.data_ptr() == routing.data_ptr(), "routing must be column-major"
        hip.check(
            _library().zaya_moe_skinny_head_forward(
                *args,
                *(hip.ptr(t) for t in (partial, b2, wo, bias)),
                bias.numel(),
                hip.stream(),
            ),
            "gfx950 skinny MoE (router head)",
        )
        return out
