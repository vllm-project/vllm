# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private copies of the three W2 scale bytes used by each lane of a C1 join."""

from typing import NamedTuple

import torch

from .w13_scale import _identity


def pack_part(raw):
    """Pair lanes in a single dword with the original three K steps in order."""
    if raw.dtype != torch.uint8 or not raw.is_contiguous():
        raise ValueError("Expected contiguous W2 bytes")
    e = len(raw)
    # AITER pairs adjacent groups in each byte pair. Split the lane
    # dimension and move group parity before it. Only mutate the clone.
    codes = (
        raw.view(e, 112, 2, 32, 2, 2, 2)
        .permute(0, 1, 6, 3, 4, 2, 5)
        .clone(memory_format=torch.contiguous_format)
        .view(e, 224, 32, 2, 4)
    )
    codes.sub_(112)
    # The fourth K step is padding. Any active exponent below 112 wraps
    # to a byte above 15, so one unsigned check covers both ends.
    codes[..., 3] = 0
    valid = codes.amax() <= 15
    out = codes[..., 1, :] << 4
    out |= codes[..., 0, :]
    return out, valid


def _source(layer, device):
    m = layer.mlp.experts
    ex = getattr(m, "routed_experts", m)
    t = ex.w2_weight_scale
    if (
        t.device != device
        or t.dtype not in (torch.float8_e8m0fnu, torch.uint8)
        or not t.is_contiguous()
        or not t.data_ptr()
        or t.data_ptr() % 4
        or t.numel() != 896 * 3584 * 16
    ):
        raise ValueError("Expected one TP8 shard of aligned E8M0 W2 scales")
    return t


def _disjoint(tensors):
    spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in tensors)
    return all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


class W2Scales(NamedTuple):
    """Keep four disjoint scale rows alive without changing prefill tensors."""

    first: int
    sources: tuple[torch.Tensor, ...]
    data: torch.Tensor
    identities: tuple[tuple, ...]

    @classmethod
    def prepare(cls, layers, w13, device):
        if (
            len(layers) != 4
            or w13.first not in range(3, 88, 4)
            or any(layer.layer_idx != w13.first + i for i, layer in enumerate(layers))
        ):
            raise ValueError("Expected the same four layers as the W13 group")
        sources = tuple(_source(layer, device) for layer in layers)
        if not _disjoint((*sources, *w13.sources, w13.data)):
            raise ValueError("Overlapping W2 or W13 scale tensors")
        original = tuple(_identity(t) for t in sources)
        data = torch.empty((4, 896, 224, 32, 4), dtype=torch.uint8, device=device)
        ok = torch.ones((), device=device, dtype=torch.bool)
        # Four 12.25 MiB chunks per source. One synchronization per group.
        for src, dst in zip(sources, data):
            raw = src.detach().view(torch.uint8).view(896, -1)
            for i in range(0, 896, 224):
                part, valid = pack_part(raw[i : i + 224])
                dst[i : i + 224].copy_(part)
                ok &= valid
                del part
        if not ok.item():
            raise ValueError("Loaded W2 exponents exceed the paired-lane layout")
        return cls(w13.first, sources, data, (*original, _identity(data)))

    def redirect(self, rows, at):
        """Validate all private K2 descriptor copies before changing any pointer."""
        if (
            len(rows) != 4
            or self.identities
            != tuple(_identity(t) for t in (*self.sources, self.data))
            or any(
                row[at("slot")] != self.first + i
                or row[at("skip_k1")] != int(i == 0)
                or row[at("w2s")] != self.identities[i][0]
                for i, row in enumerate(rows)
            )
        ):
            raise RuntimeError("Kimi W2 scale layout changed during capture")
        for i, row in enumerate(rows):
            row[at("w2s")] = self.data.data_ptr() + i * self.data.stride(0)
