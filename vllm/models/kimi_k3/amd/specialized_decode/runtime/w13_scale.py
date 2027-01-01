# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional, exact copies of shuffled W13 scale bytes for scored joins."""

import os
from typing import NamedTuple

import torch


def agreed_mode(cpu, logger):
    """Every rank must request the same decoder before preparing any group."""
    from .peer import tp_agree, tp_min

    if cpu is None or cpu.size() != 8:
        return 0
    value = os.getenv("K31_W13_SCALE", "0")
    local = int(value) if value in ("0", "1") else 0
    mode = tp_min(local, cpu)
    if not tp_agree(mode == local and value == str(local), cpu):
        logger.warning("Invalid or inconsistent K31_W13_SCALE, keeping raw scales")
        return 0
    return mode


def pack_part(raw, mode):
    """Map AITER's seven 4-byte words to each lane's 14 original exponents.

    Return the candidate bytes and a scalar device validity flag. Source
    and scratch use uint8. A negative base offset wraps above 15, so the
    same unsigned check catches both ends of the encodable interval.
    """
    if mode != 1 or raw.dtype != torch.uint8 or not raw.is_contiguous():
        raise ValueError("Expected contiguous W13 bytes and a packed layout")
    e = len(raw)
    # The clone is private. Reuse it for the deltas without ever writing
    # a byte of the original prefill scales.
    delta = (
        raw.view(e, 24, 2, 7, 64, 2, 2)
        .permute(0, 1, 6, 2, 4, 3, 5)
        .clone(memory_format=torch.contiguous_format)
        .view(e, 48, 2, 64, 14)
    )
    base = delta.amin(dim=-1, keepdim=True)
    delta.sub_(base)
    header = base.sub_(109)
    valid = (header.amax() <= 15) & (delta.amax() <= 3)
    # Byte i contains every fourth delta. The two halves of the header take
    # the top bits of bytes 2 and 3.
    out = delta[..., :4] | (delta[..., 4:8] << 2)
    out[..., :2] |= delta[..., 12:] << 6
    out |= delta[..., 8:12] << 4
    out[..., 2:3] |= (header & 3) << 6
    out[..., 3:4] |= (header >> 2) << 6
    return out, valid


def _identity(t):
    version = None if t.is_inference() else t._version
    return (t.data_ptr(), tuple(t.shape), t.dtype, t.device, t.stride(), version)


def _source(layer, device):
    # weight_reasons already requires the AITER SiTU MXFP4 weight layout.
    m = layer.mlp.experts
    ex = getattr(m, "routed_experts", m)
    t = ex.w13_weight_scale
    if (
        t.device != device
        or t.dtype not in (torch.float8_e8m0fnu, torch.uint8)
        or not t.is_contiguous()
        or not t.data_ptr()
        or t.data_ptr() % 4
        or t.numel() != 896 * 768 * 112
    ):
        raise ValueError("Expected one TP8 shard of aligned E8M0 W13 scales")
    return t


class W13Scales(NamedTuple):
    """One allocation for four K2 rows. Originals stay live for other paths."""

    first: int
    mode: int
    sources: tuple[torch.Tensor, ...]
    data: torch.Tensor
    identities: tuple[tuple, ...]

    @classmethod
    def prepare(cls, layers, mode, device):
        if len(layers) != 4 or mode != 1:
            raise ValueError("Expected a joined W13 scale group and layout")
        first = layers[0].layer_idx
        if first not in range(3, 88, 4) or any(
            layer.layer_idx != first + i for i, layer in enumerate(layers)
        ):
            raise ValueError("Expected a DSA producer followed by three KDA layers")
        sources = tuple(_source(layer, device) for layer in layers)
        original = tuple(_identity(t) for t in sources)
        data = torch.empty(
            (4, 896, 48, 2, 64, 4),
            dtype=torch.uint8,
            device=device,
        )
        # Four 18.375 MiB chunks per row. Synchronize once per group.
        ok = torch.ones((), device=device, dtype=torch.bool)
        for src, dst in zip(sources, data):
            raw = src.detach().view(torch.uint8).view(896, -1)
            for i in range(0, 896, 224):
                part, valid = pack_part(raw[i : i + 224], mode)
                dst[i : i + 224].copy_(part)
                ok &= valid
                del part
        if not ok.item():
            raise ValueError("Loaded W13 exponents exceed requested layout")
        return cls(first, mode, sources, data, (*original, _identity(data)))

    def redirect(self, rows, mode, at):
        """Only called on private descriptor copies made by K2Tiles.rows."""
        if (
            len(rows) != 4
            or mode != self.mode
            or self.identities
            != tuple(_identity(t) for t in (*self.sources, self.data))
            or any(
                row[at("slot")] != self.first + i
                or row[at("skip_k1")] != int(i == 0)
                or row[at("w13s")] != self.identities[i][0]
                for i, row in enumerate(rows)
            )
        ):
            raise RuntimeError("Kimi W13 scale layout changed during capture")
        for i, row in enumerate(rows):
            row[at("w13s")] = self.data.data_ptr() + i * self.data.stride(0)
