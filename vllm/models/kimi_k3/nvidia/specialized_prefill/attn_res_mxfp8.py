# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AttnRes with the next projection's MXFP8 input quantization fused in.

Under the nvfp4_modelopt Kimi K3.1 checkpoint the KDA `in_proj_qkvgfab` and
the shared experts' `gate_up_proj` are online MXFP8 and read the output of
the layer's AttnRes (pre-attention and post-attention respectively). Without
this kernel every such call re-reads the BF16 AttnRes output in a standalone
`mxfp8_quantize` pass (16384 x 7168 at DEP16 F16K: 161 extra passes per
step). `attn_res_mxfp8` writes the MXFP8 activation (E4M3 values + F8_128x4
swizzled E8M0 scales) from the AttnRes output-RMSNorm epilogue, and the BF16
output only when another consumer needs it (the MoE router / latent down
projection; the KDA in_proj is the only consumer of its layer's AttnRes).

Numerics: the kernel is `csrc/kimi_k3/attn_res_kernel.cu` (same source, same
`--use_fast_math` build) plus the quantization of the BF16-rounded output
with the bit-exact `mxfp8_quantize` primitives of `ops/mxfp8_act.py`, so
the result equals `mxfp8_quantize(kimi_k3_attn_res(...))` bit for bit.

The consumer warps exchange per-chunk partial sums and the output-norm sum of
squares through shared memory (`ws_stats`); a named barrier after each read keeps
a fast warp from overwriting it while a slower one still reads (the race fix of
the native kernel, also applied here).

Licensing: attn_res_mxfp8.cu carries an NVIDIA "All rights reserved" header with
no license grant. It ships for the reproduction branch only; relicense it with
its owner (Apache-2.0) or rewrite it before any upstream PR.
"""

import os
import threading

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform

HIDDEN = 7168
MXFP8_BLOCK = 32
_SRC = os.path.join(os.path.dirname(__file__), "attn_res_mxfp8.cu")
_lock = threading.Lock()
_mods: dict[int, object] = {}


def _module(chunk_depth: int = 2):
    """The extension built with row-load ring depth `chunk_depth` (first use per
    source digest, `vllm.utils.jit_extension`)."""
    mod = _mods.get(chunk_depth)
    if mod is not None:
        return mod
    with _lock:
        mod = _mods.get(chunk_depth)
        if mod is None:
            from vllm.utils.jit_extension import load_jit_extension

            # Same flags as the native kernel (CMakeLists.txt KIMI_K3_ATTN_RES).
            mod = load_jit_extension(
                f"k31pf_attn_res_mxfp8_d{chunk_depth}",
                os.path.dirname(_SRC),
                [os.path.basename(_SRC)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=[
                    "-O3",
                    "--use_fast_math",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    # The native build does not set torch's no-conversion macros.
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__",
                    f"-DK31PF_CHUNK_DEPTH={chunk_depth}",
                    "-gencode",
                    "arch=compute_100f,code=sm_100f",
                ],
            )
            _mods[chunk_depth] = mod
    return mod


def supported(prefix: torch.Tensor, num_blocks: int, has_output_norm: bool) -> bool:
    """Capability of `attn_res_mxfp8` (the native AttnRes contract)."""
    return (
        has_output_norm
        and prefix.dim() == 2
        and prefix.shape[1] == HIDDEN
        and prefix.dtype == torch.bfloat16
        and prefix.stride(0) == HIDDEN
        and 0 <= num_blocks <= 8
        and current_platform.is_device_capability_family(100)
    )


# Per-shape policy: prefill chunks (the decode steps keep the native AttnRes;
# the specialized decode backend has its own AttnRes path).
MIN_ROWS = 1024


def use_for(prefix: torch.Tensor) -> bool:
    """Policy + capability: run the fused kernel for this AttnRes call."""
    return prefix.shape[0] >= MIN_ROWS and supported(prefix, 0, True)


def ring_depth(num_blocks: int) -> int:
    """Per-shape row-load ring depth (measured at 16384 / 8192 rows on VR:
    depth 3 wins from 6 source blocks, depth 2 below)."""
    return 3 if num_blocks >= 6 else 2


def warmup() -> None:
    _module(2)
    _module(3)


def attn_res_mxfp8(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    bf16_out: bool,
    chunk_depth: int | None = None,
) -> tuple[torch.Tensor | None, QuantizedActivation]:
    """`kimi_k3_attn_res` (output RMSNorm applied) as MXFP8, and as BF16
    when `bf16_out`. Returns `(bf16 or None, QuantizedActivation)`."""
    rows = prefix.shape[0]
    padded_cols = HIDDEN // MXFP8_BLOCK
    q = torch.empty((rows, HIDDEN), dtype=torch.float8_e4m3fn, device=prefix.device)
    sf = torch.empty(
        (max(rows, 1) + 127) // 128 * 128 * padded_cols,
        dtype=torch.uint8,
        device=prefix.device,
    )
    out = torch.empty_like(prefix) if bf16_out else None
    if chunk_depth is None:
        chunk_depth = ring_depth(num_blocks)
    _module(chunk_depth).attn_res_mxfp8(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        out,
        q.view(torch.uint8),
        sf,
        num_blocks,
        block_write_idx,
        float(eps),
        float(output_norm_eps),
    )
    qa = QuantizedActivation(
        data=q,
        scale=sf,
        orig_dtype=prefix.dtype,
        orig_shape=torch.Size((rows, HIDDEN)),
        quant_key=kMxfp8Dynamic,
    )
    return out, qa
