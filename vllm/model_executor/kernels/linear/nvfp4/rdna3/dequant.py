# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Decode repacked NVFP4 panels into dense BF16 or FP16 weights."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

_compiled_decoders: dict[
    tuple[torch.device, torch.dtype, int, int], Callable[..., None]
] = {}


def decode_palette_word(word, lo0, lo1, hi0, hi1, element_type, valid_k=None):
    ev = word & 0x07070707
    od = (word >> 4) & 0x07070707
    even_lo = fx.Uint32(fx.rocdl.perm_b32(lo1, lo0, ev))
    even_hi = fx.Uint32(fx.rocdl.perm_b32(hi1, hi0, ev)) ^ ((word << 4) & 0x80808080)
    odd_lo = fx.Uint32(fx.rocdl.perm_b32(lo1, lo0, od))
    odd_hi = fx.Uint32(fx.rocdl.perm_b32(hi1, hi0, od)) ^ (word & 0x80808080)
    decoded = fx.make_rmem_tensor(8, element_type)
    # Low nibbles encode K[0:4], high nibbles encode K[4:8].
    halves = fx.make_rmem_tensor(4, fx.Uint32)
    for index in fx.range_constexpr(2):
        interleave = fx.Uint32(0x05010400 + 0x02020202 * index)
        first = fx.Uint32(fx.rocdl.perm_b32(fx.Uint32(even_hi), even_lo, interleave))
        second = fx.Uint32(fx.rocdl.perm_b32(fx.Uint32(odd_hi), odd_lo, interleave))
        if valid_k is not None:
            first = valid_k.select(first, fx.Uint32(0))
            second = valid_k.select(second, fx.Uint32(0))
        halves[index] = first
        halves[index + 2] = second
    decoded.store(halves.load().bitcast(element_type))
    return decoded


@flyc.kernel
def _dequantize_nvfp4_tiles(
    weight: fx.Tensor,
    scales: fx.Tensor,
    table: fx.Tensor,
    out: fx.Tensor,
    n: fx.Constexpr,
    k: fx.Constexpr,
):
    # One workgroup per 64 x 64 panel, one K16 scale group per lane.
    tiles_k = fx.get_scalar(fx.ceil_div(k, 64))
    tile_n = fx.block_idx.x // tiles_k
    tile_k = fx.block_idx.x % tiles_k
    row = fx.thread_idx.x // 4
    group = fx.thread_idx.x % 4
    channel = tile_n * 64 + row
    first_k = tile_k * 64 + group * 16
    valid = True if n % 64 == 0 and k % 64 == 0 else (channel < n) & (first_k < k)
    if valid:
        packed = fx.rocdl.make_buffer_tensor(weight, max_size=False)
        scale_view = fx.rocdl.make_buffer_tensor(scales, max_size=False)
        palette = fx.rocdl.make_buffer_tensor(table, max_size=False)
        packed_groups = fx.flat_divide(
            fx.slice(packed, (tile_n, tile_k, row, None)), (8,)
        )
        source = fx.slice(packed_groups, (None, group))
        codes = fx.make_fragment_like(source)
        fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Uint8), source, codes)

        scale = fx.make_rmem_tensor(1, fx.Uint8)
        scale_groups = fx.flat_divide(
            fx.slice(scale_view, (tile_n, tile_k, row, None)), (1,)
        )
        fx.copy(
            fx.make_copy_atom(fx.rocdl.BufferCopy8b(), fx.Uint8),
            fx.slice(scale_groups, (None, group)),
            scale,
        )
        index = fx.Int32(scale[0]) & 255
        values = fx.make_rmem_tensor(4, fx.Int32)
        fx.copy(
            fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32),
            fx.slice(palette, (index, None)),
            values,
        )

        words = codes.load().bitcast(fx.Uint32)
        lut = values.load().bitcast(fx.Uint32)
        store = fx.make_copy_atom(fx.UniversalCopy128b(), out.element_type)
        output_words = fx.flat_divide(out, (1, 8))
        for slot in fx.range_constexpr(2):
            decoded = decode_palette_word(
                fx.Uint32(words[slot]), lut[0], lut[1], lut[2], lut[3], out.element_type
            )
            dst = fx.slice(output_words, (0, None, channel, first_k // 8 + slot))
            fx.copy(store, decoded, dst)


@flyc.jit
def _launch_dequant(
    weight, scales, table, out, n: fx.Constexpr, k: fx.Constexpr, stream: fx.Stream
):
    _dequantize_nvfp4_tiles(weight, scales, table, out, n, k).launch(
        grid=(fx.ceildiv(n, 64) * fx.ceildiv(k, 64), 1, 1),
        block=(256, 1, 1),
        stream=stream,
    )


def _dequantize(
    weight: torch.Tensor, scales: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> None:
    n, k = out.shape
    key = (out.device, out.dtype, n, k)
    stream = fx.Stream(torch.cuda.current_stream(out.device))
    args = (weight, scales, table, out)
    compiled = _compiled_decoders.get(key)
    if compiled is not None:
        compiled(*args, n, k, stream)
        return

    tensors = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in args]
    compiled = flyc.compile(_launch_dequant, *tensors, n, k, stream)
    if compiled is not None:
        _compiled_decoders[key] = compiled


def matmul_decoded(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    table: torch.Tensor,
    n: int,
    *,
    chunk_rows: int = 0,
    batched: bool = False,
) -> torch.Tensor:
    k = x.size(-1)
    decoded = x.new_empty((n, k))
    _dequantize(weight, scales, table, decoded)
    rhs = decoded.t()
    if not chunk_rows:
        return torch.matmul(x, rhs)
    if batched:
        rows = x.reshape(-1, chunk_rows, k)
        return torch.bmm(rows, rhs.expand(rows.size(0), -1, -1)).view(-1, n)

    out = x.new_empty((x.size(0), n))
    for rows, destination in zip(
        x.split(chunk_rows), out.split(chunk_rows), strict=True
    ):
        torch.mm(rows, rhs, out=destination)
    return out
