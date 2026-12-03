# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Elias-Fano encoding of routed-experts (R3) rows.

A routed-experts row is the `topk` expert ids one token routes to in one MoE
layer. Routing replay only needs the set of experts, so a row is stored as a
sorted multiset in Elias-Fano form, padded to whole bytes:

  lb = floor(log2(num_experts // topk))  (0 when num_experts < 2 * topk)
  h  = topk + ((num_experts - 1) >> lb) + 1   high-vector bits
  w  = h + topk * lb                          row bits, at most 256
  rb = ceil(w / 8)                            row bytes

As a little-endian integer over its `rb` bytes, a row sets
  bit `(v_i >> lb) + i`                 for the i-th smallest id `v_i`, and
  bits `h + i * lb` to `h + (i+1) * lb - 1` to `v_i & (2**lb - 1)`.
A row with any id outside `[0, num_experts)` (the all `-1` row a consumer
uses for a missing route, in particular) is all zero bytes and decodes to all
`-1`; a valid row always has exactly `topk` high bits set.

A token's record is its MoE layers' rows back to back: `uint8 [num_layers *
rb]`. Records are fixed-size, so token ranges slice and concatenate as they
do unencoded. With 512 experts and top-10, a row is 76 bits in 10 bytes,
against 20 bytes of `uint16` ids.

This module holds the format and a PyTorch reference implementation; the
production encoder is a CUDA kernel with the same output.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

MISSING_EXPERT = -1
MAX_ROW_BITS = 256


@dataclass(frozen=True)
class EliasFanoFormat:
    """Layout of one Elias-Fano routed-experts row."""

    num_experts: int
    topk: int
    low_bits: int
    high_bits: int
    row_bits: int
    row_bytes: int

    @classmethod
    def create(cls, num_experts: int, topk: int) -> EliasFanoFormat:
        if num_experts < 1 or topk < 1:
            raise ValueError(
                f"Elias-Fano rows need num_experts >= 1 and topk >= 1, got "
                f"{num_experts=}, {topk=}."
            )
        ratio = num_experts // topk
        low_bits = ratio.bit_length() - 1 if ratio >= 1 else 0
        high_bits = topk + ((num_experts - 1) >> low_bits) + 1
        row_bits = high_bits + topk * low_bits
        if row_bits > MAX_ROW_BITS:
            raise ValueError(
                f"An Elias-Fano row of {topk} of {num_experts} experts takes "
                f"{row_bits} bits, more than the supported {MAX_ROW_BITS}."
            )
        return cls(
            num_experts, topk, low_bits, high_bits, row_bits, (row_bits + 7) // 8
        )

    def record_bytes(self, num_layers: int) -> int:
        """Bytes of one token's record of `num_layers` rows."""
        return num_layers * self.row_bytes


def encode_reference(ids: torch.Tensor, fmt: EliasFanoFormat) -> torch.Tensor:
    """Encode `[tokens, layers, topk]` ids into `uint8 [tokens, layers * rb]`."""
    if ids.dim() != 3 or ids.shape[2] != fmt.topk:
        raise ValueError(
            f"Expected routed-experts ids of shape [tokens, layers, {fmt.topk}], "
            f"got {tuple(ids.shape)}."
        )
    num_tokens, num_layers, topk = ids.shape
    device = ids.device
    lb, h = fmt.low_bits, fmt.high_bits
    x = ids.to(torch.int64)
    valid = ((x >= 0) & (x < fmt.num_experts)).all(dim=-1)
    s = torch.where(valid.unsqueeze(-1), x, torch.zeros_like(x)).sort(dim=-1).values
    bits = torch.zeros(
        num_tokens, num_layers, fmt.row_bytes * 8, dtype=torch.bool, device=device
    )
    bits.scatter_(2, (s >> lb) + torch.arange(topk, device=device), True)
    if lb:
        low = s & ((1 << lb) - 1)
        low_bits = (low.unsqueeze(-1) >> torch.arange(lb, device=device)) & 1
        bits[..., h : fmt.row_bits] = low_bits.bool().reshape(
            num_tokens, num_layers, topk * lb
        )
    bits[~valid] = False
    weights = 1 << torch.arange(8, device=device)
    packed = (
        bits.reshape(num_tokens, num_layers, fmt.row_bytes, 8).to(torch.int64) * weights
    ).sum(-1)
    return packed.to(torch.uint8).reshape(num_tokens, num_layers * fmt.row_bytes)


def decode_reference(
    records: torch.Tensor,
    fmt: EliasFanoFormat,
    num_layers: int,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Decode `uint8 [tokens, layers * rb]` into sorted `[tokens, layers, topk]`
    ids, `-1` for missing rows. Raises `ValueError` on a malformed record."""
    expected = fmt.record_bytes(num_layers)
    if records.dtype != torch.uint8 or records.dim() != 2:
        raise ValueError(
            f"Expected uint8 [tokens, {expected}] records, got "
            f"{records.dtype} {tuple(records.shape)}."
        )
    if records.shape[1] != expected:
        raise ValueError(
            f"Expected {expected} bytes per token for {num_layers} layers, got "
            f"{records.shape[1]}."
        )
    num_tokens = records.shape[0]
    device = records.device
    topk, lb, h, w = fmt.topk, fmt.low_bits, fmt.high_bits, fmt.row_bits
    bits = (records.to(torch.int64).unsqueeze(-1) >> torch.arange(8, device=device)) & 1
    bits = bits.bool().reshape(num_tokens, num_layers, fmt.row_bytes * 8)
    high = bits[..., :h]
    count = high.sum(-1)
    missing = count == 0
    if bool(((count != topk) & ~missing).any()):
        raise ValueError("Malformed routed-experts record: wrong high-bit count.")
    if bool(bits[missing].any() or bits[..., w:].any()):
        raise ValueError("Malformed routed-experts record: stray bits.")
    rank = high.to(torch.int64).cumsum(-1) - 1
    position = torch.arange(h, device=device).expand_as(rank)
    hi = torch.zeros(num_tokens, num_layers, topk + 1, dtype=torch.int64, device=device)
    # Unset high bits land in the spare slot ``topk``, which is dropped.
    slot = torch.where(high, rank, torch.full_like(rank, topk))
    hi.scatter_(2, slot, torch.where(high, position - rank, torch.zeros_like(rank)))
    hi = hi[..., :topk]
    if lb:
        low_bits = bits[..., h:w].reshape(num_tokens, num_layers, topk, lb)
        low = (low_bits.to(torch.int64) << torch.arange(lb, device=device)).sum(-1)
    else:
        low = torch.zeros_like(hi)
    ids = (hi << lb) | low
    if bool(((ids >= fmt.num_experts) & ~missing.unsqueeze(-1)).any()):
        raise ValueError("Malformed routed-experts record: expert id out of range.")
    ids = torch.where(missing.unsqueeze(-1), torch.full_like(ids, MISSING_EXPERT), ids)
    return ids.to(dtype)
