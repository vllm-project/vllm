# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernel for the KV block checksums (see `checksum.py`) of several
layers of one layout, in one launch."""

from typing import NamedTuple

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import dcp_local_to_global_index


class DCPLayout(NamedTuple):
    """Token distribution within a KV cache block."""

    rank: int
    size: int
    interleave: int


# One variant per layout; the output may have any number of columns.
@triton.jit(do_not_specialize=["out_stride", "cp_rank"])
def _layers_checksum_kernel(
    pieces_ptr,  # int [num_blocks, kernel_blocks, heads, tokens, pieces]
    stride_block,
    stride_kernel_block: tl.constexpr,
    stride_head: tl.constexpr,
    stride_token: tl.constexpr,
    stride_piece: tl.constexpr,
    layers_ptr,  # int64 [num_layers, 3]: base address, first slice, column
    block_ids_ptr,  # int64 [num_rows]
    first_tokens_ptr,  # int64 [num_rows]
    valid_tokens_ptr,  # int64 [num_rows]
    out_ptr,  # int64 [num_rows, num_columns], accumulated into
    out_stride,
    cp_rank,
    kernel_blocks: tl.constexpr,
    heads: tl.constexpr,
    tokens: tl.constexpr,
    num_pieces: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    PIECE_BITS: tl.constexpr,
    TILES_PER_BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    tile = tl.program_id(0)
    layer = tl.program_id(1)
    kernel_block = tile // TILES_PER_BLOCK % kernel_blocks
    row = tile // (TILES_PER_BLOCK * kernel_blocks)
    layer_ptr = tl.load(layers_ptr + 3 * layer).to(
        tl.pointer_type(pieces_ptr.dtype.element_ty)
    )
    if ALIGNED:
        layer_ptr = tl.multiple_of(layer_ptr, 16)
    first_slice = tl.load(layers_ptr + 3 * layer + 1).to(tl.uint64)
    column = tl.load(layers_ptr + 3 * layer + 2)
    block_id = tl.load(block_ids_ptr + row)
    first_token = tl.load(first_tokens_ptr + row).to(tl.uint64)
    valid_tokens = tl.load(valid_tokens_ptr + row)
    tile_in_block = tile % TILES_PER_BLOCK
    start = kernel_block * tokens
    base = (first_token + start.to(tl.uint64)) * num_pieces
    ptr = layer_ptr + block_id * stride_block
    ptr += kernel_block.to(tl.int64) * stride_kernel_block
    lane = tl.arange(0, BLOCK)
    if TILES_PER_BLOCK * BLOCK > 2**31:
        tile_in_block = tile_in_block.to(tl.int64)
    flat = tile_in_block * BLOCK + lane

    if CHANNELS:
        head = flat
        mask = (head < heads) & (start < valid_tokens)
        ptr += head.to(tl.int64) * stride_head
        # Up to four unsigned 16-bit values and their first moment fit in int32.
        values = tl.zeros((BLOCK,), dtype=tl.int32)
        moments = tl.zeros((BLOCK,), dtype=tl.int32)
        for p in tl.static_range(num_pieces):
            x = tl.load(ptr + p * stride_piece, mask=mask, other=0)
            val = x.to(tl.int32) & 0xFFFF
            values += val
            moments += val * p
        weighted = (2 * base + 1) * values.to(tl.uint64) + 2 * moments.to(tl.uint64)
    else:
        # Each tile spans BLOCK // WIDTH heads and WIDTH pieces per head.
        stripes: tl.constexpr = tl.cdiv(tokens * num_pieces, WIDTH)
        head = tile_in_block // stripes * (BLOCK // WIDTH)
        if WIDTH != BLOCK:
            head += lane // WIDTH
        offsets = tile_in_block % stripes * WIDTH + lane % WIDTH
        flat_load: tl.constexpr = (
            tokens == 1
            and num_pieces == WIDTH
            and stride_piece == 1
            and stride_head == WIDTH
        )
        if flat_load:
            ptr += flat.to(tl.int64)
        else:
            ptr += head.to(tl.int64) * stride_head
            ptr += (offsets // num_pieces).to(tl.int64) * stride_token
            ptr += (offsets % num_pieces).to(tl.int64) * stride_piece

        if CP_SIZE > 1:
            # Cache addresses are local. The valid prefix and weights are global.
            token = dcp_local_to_global_index(
                start + offsets // num_pieces, cp_rank, CP_SIZE, CP_INTERLEAVE
            )
            mask = (head < heads) & (offsets < tokens * num_pieces)
            mask &= token < valid_tokens
            position = (first_token + token.to(tl.uint64)) * num_pieces
            position += (offsets % num_pieces).to(tl.uint64)
        else:
            position = base + offsets.to(tl.uint64)
            if flat_load:
                mask = (flat < heads * WIDTH) & (start < valid_tokens)
            else:
                limit = tl.minimum(tokens, valid_tokens - start) * num_pieces
                mask = (offsets < limit) & (head < heads)
        x = tl.load(
            ptr,
            mask=mask,
            other=0,
            eviction_policy="evict_first" if PIECE_BITS == 64 else "",
        )
        # Pieces narrower than 64 bits count as unsigned.
        x = x.to(tl.int64)
        if PIECE_BITS < 64:
            x = x & ((1 << PIECE_BITS) - 1)
        weighted = x.to(tl.uint64, bitcast=True) * (2 * position + 1)

    slice_weight = 2 * (first_slice + head.to(tl.uint64)) + 1
    if WIDTH == BLOCK and not CHANNELS:
        total = tl.sum(weighted) * slice_weight
    else:
        total = tl.sum(weighted * slice_weight)
    # Tiles and layers add up in any order modulo 2**64.
    tl.atomic_add(
        out_ptr + row * out_stride + column,
        total.to(tl.int64, bitcast=True),
        sem="relaxed",
    )


def layers_checksum(
    pieces: torch.Tensor,
    layers: torch.Tensor,
    block_ids: torch.Tensor,
    first_tokens: torch.Tensor,
    valid_tokens: torch.Tensor,
    out: torch.Tensor,
    aligned: bool,
    dcp: DCPLayout,
) -> None:
    """Add each layer's weighted piece sum of each block row into its column
    of `out`.

    Args:
        pieces: The first layer's cache as integer pieces
            `[num_blocks, kernel_blocks, heads, tokens, pieces]`, read as
            unsigned. Every layer's cache has its shape, strides and dtype.
        layers: `[num_layers, 3]` int64 on the device: each layer's cache
            address, `layer * H + head` of its first head, and its column
            of `out`.
        block_ids: `[n]` int64 logical block ids.
        first_tokens: `[n]` int64 position in the request of each block's
            first token.
        valid_tokens: `[n]` int64 tokens to include from each block's start.
        out: `[n, num_columns]` int64 accumulator with unit column stride.
        aligned: Every address in `layers` is a multiple of 16 bytes.
        dcp: How this group distributes tokens across ranks.

    """
    _, kernel_blocks, heads, tokens, num_pieces = pieces.shape
    bits = pieces.element_size() * 8
    # One lane per short convolution channel, otherwise one lane per piece.
    channels = dcp.size == 1 and tokens == 1 and bits == 16 and num_pieces <= 4
    size = 1 if channels else tokens * num_pieces
    cap = 1024 if bits == 64 or channels else 4096
    block = min(triton.next_power_of_2(heads * size), cap)

    # Tile whole heads when they fit evenly. Otherwise use short contiguous
    # runs so the last partial tile does not waste a program per head.
    width = block
    if heads > 1:
        if pieces.stride(2) == 1:
            width = 1
        elif block % size == 0:
            width = size
        elif size % block:
            # Scale the run length with the head size to limit padding.
            width = triton.next_power_of_2(triton.cdiv(size, 8))
            width = min(width, 64 if bits == 64 else 16)
        width = max(width, block // triton.next_power_of_2(heads))
    tiles_per_block = triton.cdiv(heads, block // width) * triton.cdiv(size, width)
    warps = 4 if block > 1024 else 2
    if bits == 64 and heads == 1:
        warps = 1
    grid = (block_ids.shape[0] * kernel_blocks * tiles_per_block, len(layers))
    _layers_checksum_kernel[grid](
        pieces,
        *pieces.stride(),
        layers,
        block_ids,
        first_tokens,
        valid_tokens,
        out,
        out.stride(0),
        dcp.rank,
        kernel_blocks,
        heads,
        tokens,
        num_pieces,
        CP_SIZE=dcp.size,
        CP_INTERLEAVE=dcp.interleave,
        PIECE_BITS=bits,
        TILES_PER_BLOCK=tiles_per_block,
        WIDTH=width,
        CHANNELS=channels,
        BLOCK=block,
        ALIGNED=aligned,
        num_warps=warps,
    )
