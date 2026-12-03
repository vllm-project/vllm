# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 K/V token rows for the SDSA core under HiSparse.

HiSparse moves one token row at a time between its host source, hot and
resident caches, so an NVFP4 token is one contiguous row of uint8:

    [ K data | K scales | V data | V scales ]
      D / 2      D / 16    D / 2     D / 16        (D = head size; 288 B for D = 256)

Block scales are linear (not swizzled). Each of the four parts is a page-size-1
page of FlashInfer's NVFP4 K/V cache: its page stride is the row stride, so a
row id is a FlashInfer "page" id and FlashInfer's NVFP4 write and conversion
functions work on the rows without a new kernel.
"""

from dataclasses import dataclass

NVFP4_SCALE_BLOCK = 16  # values per FP8 block scale
FP4_PER_BYTE = 2
ROW_ALIGNMENT = 16  # HiSparse needs 16-byte aligned rows (HiSparseRuntime)


@dataclass(frozen=True)
class Nvfp4RowLayout:
    k_data: int
    k_scale: int
    v_data: int
    v_scale: int
    data_bytes: int
    scale_bytes: int
    row_bytes: int


def nvfp4_row_layout(head_size: int) -> Nvfp4RowLayout:
    """Byte offsets of the parts of one NVFP4 K/V token row."""
    data = head_size // FP4_PER_BYTE
    scale = head_size // NVFP4_SCALE_BLOCK
    return Nvfp4RowLayout(
        k_data=0,
        k_scale=data,
        v_data=data + scale,
        v_scale=2 * data + scale,
        data_bytes=data,
        scale_bytes=scale,
        row_bytes=2 * (data + scale),
    )


def nvfp4_row_views(rows, head_size: int):
    """FlashInfer views of NVFP4 token rows.

    `rows` is uint8 with the row (`row_bytes`) as its last dim, contiguous.
    Returns `((k_data, v_data), (k_scales, v_scales))`: data as uint8 and scales as
    float8_e4m3fn, HND with one head, as FlashInfer's NVFP4 K/V functions expect.

    - `(num_rows, row_bytes)`: page-size-1 pages, `(num_rows, 1, 1, width)`; the
      page stride is the row stride and the token stride the part's width, which
      FlashInfer's conversion (`gather_nvfp4_kv_cache_by_position`) requires.
      A row id is a page id.
    - `(blocks, block_size, row_bytes)`: pages of `block_size` rows,
      `(blocks, 1, block_size, width)`, the token stride the row stride. FlashInfer's
      slot-mapping write (`nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`)
      takes these strides; its slot is `block * block_size + row`.
    """
    import torch

    layout = nvfp4_row_layout(head_size)
    assert rows.dtype == torch.uint8 and rows.shape[-1] == layout.row_bytes
    assert rows.stride(-1) == 1

    def part(offset: int, width: int) -> torch.Tensor:
        if rows.ndim == 2:
            shape = (rows.shape[0], 1, 1, width)
            strides = (rows.stride(0), width, width, 1)
        else:
            blocks, block_size, _ = rows.shape
            shape = (blocks, 1, block_size, width)
            strides = (rows.stride(0), block_size * rows.stride(1), rows.stride(1), 1)
        return rows.as_strided(shape, strides, rows.storage_offset() + offset)

    data = (
        part(layout.k_data, layout.data_bytes),
        part(layout.v_data, layout.data_bytes),
    )
    scales = (
        part(layout.k_scale, layout.scale_bytes).view(torch.float8_e4m3fn),
        part(layout.v_scale, layout.scale_bytes).view(torch.float8_e4m3fn),
    )
    return data, scales
