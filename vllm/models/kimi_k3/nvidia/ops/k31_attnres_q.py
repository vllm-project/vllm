# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Kimi K3] K31_PF_ATTNRES (PF-K2,
on by role default): Kimi K3 AttnRes (+ output RMSNorm) with an MXFP8
epilogue.

The served native AttnRes kernel (csrc/kimi_k3/attn_res_kernel.cu, including
its shared-memory race fix a1d645a6ee) followed by the consumer's MXFP8
activation quantizer (`mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)`) in
one kernel: the same kernel source with the quantizer's arithmetic in its
output-norm store loop (`torch.ops._C.kimi_k3_attn_res_mxfp8`, QOUT
instantiations). Bitwise by construction (Q1): the BF16 values are the served
kernel's, the E4M3 bytes and the 128x4-swizzled UE8M0 scale bytes (padding rows
zero) are the quantizer's. The consumers quantize exactly this tensor this way
in the unfused path, so no precision changes. Two uses per decoder layer:
  - pre-attention norm of a KDA layer: E4M3 only, consumed by the KDA in_proj
    (plain MXFP8 linear or the KDA_CONV_IN_PROJ fused in_proj + conv);
  - post-attention norm of a MegaMoE layer: BF16 (router / MegaMoE) + E4M3 for
    the shared expert's gate_up (SHARED_GU fused kernel or the stock module).
Every (num_blocks, delta, block write, BF16 store) variant is enabled only
after a bitwise probe against the stock pair at M 37 / 1111 (decided on its
first eager call; graph captures before that keep the stock path).

Opt-in: K31_PF_ATTNRES=1, default ON only for K31P_POOL_ROLE=prefill
(vllm/k31_pool.py); K31_PF_ATTNRES=0 forces it off. Needs the compiled op (a
Python-only overlay without the _C rebuild keeps the stock path).
"""

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

H = 7168
MIN_TOKENS = int(os.environ.get("K31_PF_ATTNRES_MIN", "1"))


def enabled() -> bool:
    from vllm.k31_pool import prefill_default

    if not prefill_default("K31_PF_ATTNRES"):
        return False
    if not hasattr(torch.ops._C, "kimi_k3_attn_res_mxfp8"):
        logger.warning_once(
            "K31_PF_ATTNRES requested but this build has no "
            "_C.kimi_k3_attn_res_mxfp8 (rebuild csrc); stock AttnRes kept"
        )
        return False
    return True


def supported(prefix, delta, blocks, num_blocks: int, block_write_idx: int) -> bool:
    """Whether the fused op takes these inputs: the stock `attn_res` gate for its
    native kernel (vllm/models/kimi_k3/nvidia/ops/attn_res.py: hidden 7168,
    densely packed prefix / delta rows, num_blocks 0..min(8, slots), a valid
    block row, SM100 family), plus unit inner strides. Outside it the stock op
    falls back to Triton, so the caller keeps the stock path instead of
    hitting the kernel's "densely packed rows" check."""
    from vllm.platforms import current_platform

    return (
        prefix.dim() == 2
        and prefix.shape[1] == H
        and prefix.stride(-1) == 1
        and prefix.stride(0) == H
        and (
            delta is None
            or (
                delta.shape == prefix.shape
                and delta.stride(-1) == 1
                and delta.stride(0) == H
            )
        )
        and blocks.stride(-1) == 1
        and 0 <= int(num_blocks) <= 8
        and int(num_blocks) <= blocks.shape[1]
        and -1 <= int(block_write_idx) < blocks.shape[1]
        and current_platform.is_device_capability_family(100)
    )


def attn_res_mxfp8(
    prefix,
    delta,
    blocks,
    norm_weight,
    qk_weight,
    output_norm_weight,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    write_bf16: bool,
):
    from vllm import _custom_ops as ops

    return ops.kimi_k3_attn_res_mxfp8(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        int(num_blocks),
        int(block_write_idx),
        float(eps),
        float(output_norm_eps),
        bool(write_bf16),
    )


_PROBED: dict = {}


def _probe(key, eps: float, output_norm_eps: float, device) -> bool:
    """Bitwise check of one (num_blocks, has_delta, block_write, write_bf16)
    variant against the stock pair on synthetic inputs (M 37 / 1111): BF16
    output, E4M3 bytes, scale bytes, the in-place prefix and the blocks."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    nb, has_delta, bw, wb = key
    slots = max(nb, bw + 1, 1) + 1
    ok = True
    for m in (37, 1111):
        g = torch.Generator(device=device).manual_seed(4321 + m + 31 * nb)
        prefix = (torch.randn(m, H, device=device, generator=g) * 2).to(torch.bfloat16)
        delta = (
            torch.randn(m, H, device=device, generator=g).to(torch.bfloat16)
            if has_delta
            else None
        )
        blocks = (torch.randn(m, slots, H, device=device, generator=g) * 3).to(
            torch.bfloat16
        )
        nw = (torch.rand(H, device=device, generator=g) + 0.5).to(torch.bfloat16)
        qk = (torch.randn(H, device=device, generator=g) * 0.05).to(torch.bfloat16)
        onw = (torch.rand(H, device=device, generator=g) + 0.5).to(torch.bfloat16)
        pa, pb = prefix.clone(), prefix.clone()
        ba, bb = blocks.clone(), blocks.clone()
        ref = ops.kimi_k3_attn_res(pa, delta, ba, nw, qk, onw, nb, bw, eps, output_norm_eps)
        q0, s0 = mxfp8_e4m3_quantize(ref, is_sf_swizzled_layout=True)
        # Output buffers pre-filled with 0xFF so that bytes the kernel fails
        # to write (incl. the scale padding rows: M is not a multiple of 128)
        # show up as differences.
        q = torch.full((m, H), 0xFF, dtype=torch.uint8, device=device)
        sf = torch.full(
            (((m + 127) // 128) * 128 * (H // 32),), 0xFF, dtype=torch.uint8, device=device
        )
        out = torch.full_like(prefix, float("nan")) if wb else None
        torch.ops._C.kimi_k3_attn_res_mxfp8(
            pb, delta, bb, nw, qk, onw, out, q, sf, nb, bw, eps, output_norm_eps
        )
        s0f = s0.view(torch.uint8).reshape(-1)
        ok = ok and torch.equal(q.view(torch.uint8), q0.view(torch.uint8))
        ok = ok and s0f.numel() == sf.numel() and torch.equal(sf, s0f)
        ok = ok and torch.equal(pa.view(torch.int16), pb.view(torch.int16))
        ok = ok and torch.equal(ba.view(torch.int16), bb.view(torch.int16))
        if wb:
            ok = ok and torch.equal(out.view(torch.int16), ref.view(torch.int16))
    torch.cuda.synchronize(device)
    return bool(ok)


def ready(
    num_blocks: int,
    has_delta: bool,
    block_write_idx: int,
    write_bf16: bool,
    eps: float,
    output_norm_eps: float,
    device,
) -> bool:
    """Whether this variant may run fused. The first eager call per variant
    probes; under graph capture an unprobed variant keeps the stock path."""
    key = (int(num_blocks), bool(has_delta), int(block_write_idx), bool(write_bf16))
    r = _PROBED.get(key)
    if r is not None:
        return r
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        r = _probe(key, eps, output_norm_eps, device)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "K31_PF_ATTNRES off for %s: probe failed (%s: %s)",
            key,
            type(e).__name__,
            str(e)[:300],
        )
        r = False
    if r:
        logger.info(
            "K31_PF_ATTNRES on for (num_blocks, delta, block_write, bf16)=%s "
            "(probe bitwise equal to the stock pair)",
            key,
        )
    else:
        logger.warning(
            "K31_PF_ATTNRES off for %s: fused output differs from the stock pair", key
        )
    _PROBED[key] = r
    return r
