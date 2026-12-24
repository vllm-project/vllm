# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MFMA-native BF16 weight views for narrow Kimi K3.1 TP8 verification."""

import os

import torch

DSA_PROJECTIONS = ("w_qkv", "w_g", "w_ik", "w_iv", "w_qb", "w_iq")


def pack(weight: torch.Tensor) -> torch.Tensor:
    """(16 rows, 32 columns) -> (64 lanes, 8 adjacent bf16s per lane).

    The wave reads a contiguous 1 KiB tile. Lane l gets row l % 16,
    columns 8*(l // 16) through 8*(l // 16)+7. No arithmetic or conversion.
    Retain the outer shape for the launchers' tensor validation.
    """
    rows, cols = weight.shape
    if rows % 16 or cols % 128 or weight.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected 16x128-aligned BF16 matrix, got {weight.shape} {weight.dtype}"
        )
    return (
        weight.detach()
        .reshape(rows // 16, 16, cols // 32, 4, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(rows, cols)
    )


def prepare(kernels, config, dcp: int, logger) -> None:
    """Build the retained copies after loading and before graph capture."""
    mode = os.getenv("K31_TILE_BF16", "off")
    if mode == "off":
        return
    if mode not in ("kda", "dsa", "both"):
        raise ValueError("K31_TILE_BF16 must be off, kda, dsa or both")
    if dcp != 1 or config.q != 8 or tuple(config.widths) != (8,) or config.wide:
        raise ValueError("K31_TILE_BF16 requires DCP1, max_num_seqs=1 and K=7")
    from .dsa import DsaM1Layer, pre_weights
    from .layers import WholeLayer

    kda = [k for k in kernels[8].values() if isinstance(k, WholeLayer)]
    dsa = [k for k in kernels[8].values() if isinstance(k, DsaM1Layer) and k.pre]
    if mode != "kda" and not dsa:
        raise ValueError("DSA tiles require the D1a path (VLLM_KIMI_SD_DSA_PROLOGUE=1)")
    size = 0
    if mode != "dsa":
        for k in kda:
            k.tiled_w_in = pack(k.layer.self_attn.in_proj_qkvgfab.weight)
            size += k.tiled_w_in.nbytes
    if mode != "kda":
        for layer in dsa:
            weights = pre_weights(layer.wrapper)
            layer.tiled_pre = {name: pack(weights[name]) for name in DSA_PROJECTIONS}
            size += sum(w.nbytes for w in layer.tiled_pre.values())
    logger.info("K31_TILE_BF16=%s, retained %.3f GiB per rank", mode, size / 2**30)
