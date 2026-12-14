# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA1 top-1 MoE on gfx950 (MI350X / MI355X) in three HIP launches
(moe_fp8.hip): FP8 E4M3 experts with one scale per output column, quantized
once from the FusedMoE's BF16 weights, and MXFP8 activations (one E8M0 scale per
row and 64 columns)."""

import ctypes
import functools

import torch

from . import hip

NUM_EXPERTS = 16
HIDDEN = 2048  # hidden and expert intermediate size
FP8_MAX = 448.0


@functools.cache
def _library() -> ctypes.CDLL:
    lib = hip.load_library("moe_fp8")
    p, i64, i32 = ctypes.c_void_p, ctypes.c_long, ctypes.c_int
    for name in ("max_rows", "route_workspace_ints", "act_workspace_bytes"):
        getattr(lib, f"zaya_moe_fp8_{name}").restype = i64
    lib.zaya_moe_fp8_forward.argtypes = [p, i64, p, p, p, p, p, p, p, p, p, i64, i32, p]
    lib.zaya_moe_fp8_forward.restype = i32
    return lib


def max_rows() -> int:
    """Rows per call of the kernels."""
    return _library().zaya_moe_fp8_max_rows()


def unshuffle(weight: torch.Tensor) -> torch.Tensor:
    """Inverse of AITER's `shuffle_weight(w, layout=(16, 16))` on [E, N, K] BF16:
    element (n, k) sits at ((n // 16 * K // 32 + k // 32) * 4 + k % 32 // 8) * 128
    + n % 16 * 8 + k % 8 of its expert."""
    experts, n_dim, k_dim = weight.shape
    n = torch.arange(n_dim, device=weight.device).view(n_dim, 1)
    k = torch.arange(k_dim, device=weight.device).view(1, k_dim)
    index = (
        (((n // 16) * (k_dim // 32) + k // 32) * 4 + (k % 32) // 8) * 128
        + (n % 16) * 8
        + k % 8
    )
    flat = weight.reshape(experts, n_dim * k_dim)
    return flat[:, index.view(-1)].view(experts, n_dim, k_dim)


def interleave_gate_up(w13: torch.Tensor) -> torch.Tensor:
    """[E, 2I, K] gate|up rows reordered so that rows 128t..128t+127 are gate
    64t..64t+63 then up 64t..64t+63: one stage-1 workgroup's columns."""
    inter = w13.shape[1] // 2
    j = torch.arange(128, device=w13.device)
    t = torch.arange(inter // 64, device=w13.device).view(-1, 1)
    source = torch.where(j < 64, 64 * t + j, inter + 64 * t + j - 64)
    return w13[:, source.view(-1)]


def quantize_fragments(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`[E, N, K]` -> E4M3 bytes in the kernel's fragment layout
    `[E][N/32][K/64][2 halves][2 pieces][32 n][16 k]`, and FP32 scales `[E, N]`
    (column amax / 448)."""
    experts, n_dim, k_dim = weight.shape
    values = weight.float()
    scale = values.abs().amax(dim=2).clamp(min=1e-12) / FP8_MAX
    q = (values / scale.unsqueeze(2)).clamp(-FP8_MAX, FP8_MAX)
    q = q.to(torch.float8_e4m3fn).view(torch.uint8)
    fragments = (
        q.view(experts, n_dim // 32, 32, k_dim // 64, 2, 2, 16)
        .permute(0, 1, 3, 4, 5, 2, 6)
        .contiguous()
        .view(experts, n_dim * k_dim)
    )
    return fragments, scale.contiguous()


def dequantize_fragments(
    fragments: torch.Tensor, scale: torch.Tensor, n_dim: int, k_dim: int
) -> torch.Tensor:
    """FP32 [E, N, K] from `quantize_fragments`' output."""
    experts = scale.shape[0]
    q = fragments.view(torch.float8_e4m3fn).float()
    q = q.view(experts, n_dim // 32, k_dim // 64, 2, 2, 32, 16)
    q = q.permute(0, 1, 5, 2, 3, 4, 6).reshape(experts, n_dim, k_dim)
    return q * scale.unsqueeze(2)


@functools.cache
def _workspaces(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Routing tables and the FP8 activations, shared by every layer (the
    launches of one call run in order on one stream)."""
    assert not torch.cuda.is_current_stream_capturing(), (
        "allocate the MoE workspaces before CUDA graph capture"
    )
    lib = _library()
    return (
        torch.zeros(
            lib.zaya_moe_fp8_route_workspace_ints(), dtype=torch.int32, device=device
        ),
        torch.empty(
            lib.zaya_moe_fp8_act_workspace_bytes(), dtype=torch.uint8, device=device
        ),
    )


class Fp8Experts:
    """The experts of one layer as FP8 copies of its FusedMoE's BF16 weights."""

    @staticmethod
    def supports(w13: torch.Tensor, w2: torch.Tensor) -> bool:
        return (
            w13.dtype == w2.dtype == torch.bfloat16
            and tuple(w13.shape) == (NUM_EXPERTS, 2 * HIDDEN, HIDDEN)
            and tuple(w2.shape) == (NUM_EXPERTS, HIDDEN, HIDDEN)
        )

    def __init__(self, w13: torch.Tensor, w2: torch.Tensor):
        """`w13` [E, gate|up, K] and `w2` [E, K, I], as loaded or as shuffled
        for AITER (`is_shuffled`)."""
        assert not torch.cuda.is_current_stream_capturing(), (
            "quantize the experts before CUDA graph capture"
        )
        if getattr(w13, "is_shuffled", False):
            w13, w2 = unshuffle(w13), unshuffle(w2)
        self.w13, self.w13_scale = quantize_fragments(interleave_gate_up(w13))
        self.w2, self.w2_scale = quantize_fragments(w2)
        self.route_workspace, self.act_workspace = _workspaces(w13.device)

    def __call__(self, hidden: torch.Tensor, routing: torch.Tensor) -> torch.Tensor:
        """The MoE output [T, K] for `hidden` [T, K] BF16 and `routing` [T, 2]
        (`_new_routing`: weights, then expert ids as int32 bits)."""
        assert hidden.dtype == torch.bfloat16 and hidden.shape[1] == HIDDEN
        if hidden.stride(1) != 1:
            hidden = hidden.contiguous()
        columns = routing.T.contiguous()
        weights, ids = columns[0], columns[1].view(torch.int32)
        out = torch.empty_like(hidden)
        num_tokens = hidden.shape[0]
        if num_tokens == 0:
            return out
        lib = _library()
        # Equal chunks of at most max_rows() rows
        chunks = -(-num_tokens // max_rows())
        size = -(-num_tokens // chunks)
        for start in range(0, num_tokens, size):
            end = min(start + size, num_tokens)
            hip.check(
                lib.zaya_moe_fp8_forward(
                    hip.ptr(hidden[start:end]),
                    hidden.stride(0),
                    hip.ptr(ids[start:end]),
                    hip.ptr(weights[start:end]),
                    hip.ptr(self.w13),
                    hip.ptr(self.w13_scale),
                    hip.ptr(self.w2),
                    hip.ptr(self.w2_scale),
                    hip.ptr(self.route_workspace),
                    hip.ptr(self.act_workspace),
                    hip.ptr(out[start:end]),
                    out.stride(0),
                    end - start,
                    hip.stream(),
                ),
                "gfx950 FP8 MoE",
            )
        return out
