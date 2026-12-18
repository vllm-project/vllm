# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Repack NVFP4 checkpoint bytes and group scales into matching N64 K64 panels."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from vllm.utils.math_utils import cdiv


def prepare_nvfp4_weights(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n, half_k = weight.shape
    k = half_k * 2
    if not weight.is_cuda or weight.device != scales.device:
        raise ValueError("NVFP4 weights and scales must share a ROCm device")
    if weight.dtype != torch.uint8 or scales.dtype not in (
        torch.float8_e4m3fn,
        torch.uint8,
    ):
        raise ValueError("Expected packed uint8 weights and E4M3 group scales")
    if k % 16 or scales.shape != (n, k // 16):
        raise ValueError("Expected one NVFP4 scale per K16 group")
    if weight.storage_offset() % 8:
        weight = weight.clone()
    weight = weight.contiguous()
    scales = scales.contiguous().view(torch.uint8)
    shape = (cdiv(n, 64), cdiv(k, 64), 64)
    weights_out = weight.new_empty((*shape, 32))
    scales_out = weight.new_empty((*shape, 4))
    with torch.accelerator.device_index(weight.device.index):
        _launch_repack(
            weight,
            scales,
            weights_out,
            scales_out,
            n,
            k,
            fx.Stream(torch.cuda.current_stream()),
        )
    return weights_out, scales_out


@flyc.kernel
def _repack_impl(
    packed: fx.Tensor,
    scales: fx.Tensor,
    weights_out: fx.Tensor,
    scales_out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    # One block writes the 256 K16 groups of a complete 64 x 64 panel.
    pn, pk = fx.block_idx.y, fx.block_idx.x
    local_row, local_group = fx.thread_idx.x // 4, fx.thread_idx.x % 4
    row = pn * 64 + local_row
    group = pk * 4 + local_group
    source = fx.make_view(fx.get_iter(packed), fx.make_layout((n, k // 2), (k // 2, 1)))
    factors = fx.make_view(
        fx.get_iter(scales), fx.make_layout((n, k // 16), (k // 16, 1))
    )
    inputs = fx.flat_divide(source, (1, 8))
    groups = fx.flat_divide(factors, (1, 1))
    nt, kt = fx.ceildiv(n, 64).value, fx.ceildiv(k, 64).value
    weights_out = fx.make_view(
        fx.get_iter(weights_out),
        fx.make_layout((nt, kt, 64, 32), (kt * 2048, 2048, 32, 1)),
    )
    scales_out = fx.make_view(
        fx.get_iter(scales_out), fx.make_layout((nt, kt, 64, 4), (kt * 256, 256, 4, 1))
    )
    block = fx.slice(weights_out, (pn, pk, None, None))
    block_scales = fx.slice(scales_out, (pn, pk, None, None))
    dst = fx.slice(fx.flat_divide(block, (1, 8)), (0, None, local_row, local_group))
    dst_scale = fx.slice(
        fx.flat_divide(block_scales, (1, 1)), (0, None, local_row, local_group)
    )
    codes = fx.make_rmem_tensor(8, fx.Uint8)
    scale = fx.make_rmem_tensor(1, fx.Uint8)
    codes.fill(0)
    scale.fill(0)
    copy8 = fx.make_copy_atom(fx.UniversalCopy(8), fx.Uint8)
    copy64 = fx.make_copy_atom(fx.UniversalCopy(64), fx.Uint8)
    if (row < n) & (group < k // 16):
        fx.copy(copy64, fx.slice(inputs, (0, None, row, group)), codes)
        fx.copy(copy8, fx.slice(groups, (0, None, row, group)), scale)
    words = codes.load().bitcast(fx.Uint32)
    result = fx.make_rmem_tensor(2, fx.Uint32)
    for i in fx.range_constexpr(2):
        word = fx.Uint32(words[i])
        low = fx.Uint32(fx.rocdl.perm_b32(word >> 4, word, fx.Uint32(0x05010400)))
        high = fx.Uint32(fx.rocdl.perm_b32(word, word << 4, fx.Uint32(0x07030602)))
        result[i] = (low & 0x0F0F0F0F) | (high & fx.Uint32(0xF0F0F0F0))
    panel_bytes = fx.make_rmem_tensor(8, fx.Uint8)
    panel_bytes.store(result.load().bitcast(fx.Uint8))
    fx.copy(copy64, panel_bytes, dst)
    fx.copy(copy8, scale, dst_scale)


@flyc.jit
def _launch_repack(
    packed,
    scales,
    weights_out,
    scales_out,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
):
    _repack_impl(packed, scales, weights_out, scales_out, n, k).launch(
        grid=(fx.ceildiv(k, 64).value, fx.ceildiv(n, 64).value, 1),
        block=(256, 1, 1),
        stream=stream,
    )
