# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MFMA-native BF16 weight views for narrow Kimi K3.1 TP8 verification."""

import os
from typing import NamedTuple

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
    if mode != "dsa":
        raise ValueError("K31_TILE_BF16 must be off or dsa")
    if dcp != 1 or config.q != 8 or tuple(config.widths) != (8,) or config.wide:
        raise ValueError("K31_TILE_BF16 requires DCP1, max_num_seqs=1 and K=7")
    from .dsa import DsaM1Layer, pre_weights

    dsa = [k for k in kernels[8].values() if isinstance(k, DsaM1Layer) and k.pre]
    if not dsa:
        raise ValueError("DSA tiles require the D1a path (VLLM_KIMI_SD_DSA_PROLOGUE=1)")
    size = 0
    for layer in dsa:
        weights = pre_weights(layer.wrapper)
        layer.tiled_pre = {name: pack(weights[name]) for name in DSA_PROJECTIONS}
        size += sum(w.nbytes for w in layer.tiled_pre.values())
    logger.info("K31_TILE_BF16=%s, retained %.3f GiB per rank", mode, size / 2**30)


# The entry and every KDA row use these K2 fields in the same slots.
_K2_SHAPES = {
    "w_gate": (896, 7168),
    "w_ld": (3584, 7168),
    "w_sgu": (1536, 7168),
}


_UP_SHAPE = (896, 3584)


class _K2Ref(NamedTuple):
    """Keep allocations alive and detect replacements while writing descriptors."""

    tensor: torch.Tensor
    address: int
    shape: tuple[int, int]
    version: int | None

    @classmethod
    def retain(cls, t, shape, device):
        if (
            t.device != device
            or t.dtype != torch.bfloat16
            or t.shape != shape
            or not t.is_contiguous()
            or not t.data_ptr()
            or t.data_ptr() % 16
        ):
            raise ValueError(f"Expected aligned contiguous BF16 {shape} on {device}")
        version = None if t.is_inference() else t._version
        return cls(t, t.data_ptr(), shape, version)

    def check(self, device):
        t = self.tensor
        if (
            t.device != device
            or t.dtype != torch.bfloat16
            or t.shape != self.shape
            or not t.is_contiguous()
            or t.data_ptr() != self.address
            or (self.version is not None and self.version != t._version)
        ):
            raise RuntimeError("K2 weight changed after tiling")
        return self.address


def _k2_weight(name, t, rank, device):
    # A raw descriptor points at the full, replicated gate and latent down.
    # The tiled readers start at row zero of their own contiguous TP eighth.
    shape = _K2_SHAPES[name]
    original = _K2Ref.retain(t, shape, device)
    if name in ("w_gate", "w_ld"):
        rows = shape[0] // 8
        t = t.narrow(0, rank * rows, rows)
    tile = _K2Ref.retain(pack(t), tuple(t.shape), device)
    return original, tile


def _up_shard(weight, rank, row_sharded):
    if row_sharded:
        return weight
    if weight.shape != (7168, 3584):
        raise ValueError("Expected replicated routed up weight")
    return weight.narrow(0, rank * 896, 896)


class K2Tiles(NamedTuple):
    """One joined exit's DSA and KDA rows, retained across graph replays."""

    first: int
    device: torch.device
    layers: list[dict[str, tuple[_K2Ref, _K2Ref]]]
    up_addresses: tuple[int, ...] = ()

    @classmethod
    def prepare(cls, layers, rank, device):
        if len(layers) != 4:
            raise ValueError("Expected one DSA and three KDA layers")
        first = layers[0].layer_idx
        if not 0 <= rank < 8 or [m.layer_idx for m in layers] != list(
            range(first, first + 4)
        ):
            raise ValueError("Expected one DSA and three KDA layers at TP8")
        tiles = []
        for layer in layers:
            m = layer.mlp
            weights = {
                "w_gate": m.gate.weight,
                "w_ld": m.routed_expert_down_proj.weight,
                "w_sgu": m.shared_experts.gate_up_proj.weight,
            }
            tiles.append(
                {name: _k2_weight(name, w, rank, device) for name, w in weights.items()}
            )
        return cls(first, device, tiles)

    def with_up(self, layers, rank):
        """Tile only this rank's original routed up shard, keeping the plain rows."""
        if (
            not 0 <= rank < 8
            or self.up_addresses
            or len(self.layers) != 4
            or [m.layer_idx for m in layers] != list(range(self.first, self.first + 4))
        ):
            raise ValueError("Expected a native four-layer K2 group")
        packed = []
        pointers: list[int] = []
        for layer, row in zip(layers, self.layers, strict=True):
            if row.keys() != _K2_SHAPES.keys():
                raise ValueError("Unexpected K2 tile layout")
            m = layer.mlp
            shard = _up_shard(
                m.routed_expert_up_proj.weight,
                rank,
                getattr(m.routed_output_transform, "row_sharded", False),
            )
            src = _K2Ref.retain(shard, _UP_SHAPE, self.device)
            dst = _K2Ref.retain(pack(shard), _UP_SHAPE, self.device)
            packed.append(dict(row, w_up=(src, dst)))
            pointers.extend((src.address, dst.address))
        return self._replace(layers=packed, up_addresses=tuple(pointers))

    def rows(self, rows, *, up_tiled: bool = False):
        """Only the captured, scored exit receives these private descriptors."""
        from vllm.models.kimi_k3.amd.specialized_decode.mono import run

        expected = _K2_SHAPES.keys()
        if bool(self.up_addresses) != up_tiled or (
            up_tiled and len(self.up_addresses) != 8
        ):
            raise RuntimeError("K2 up layout changed")
        if up_tiled:
            expected = expected | {"w_up"}  # type: ignore[assignment]
        if len(rows) != 4 or len(rows) != len(self.layers):
            raise RuntimeError("K2 tile group changed")
        at = run.ROW_FIELDS.index
        out = []
        for i, (row, tiles) in enumerate(zip(rows, self.layers)):
            if (
                tiles.keys() != expected
                or len(row) != run.ROW_WORDS
                or row[at("slot")] != self.first + i
                or row[at("skip_k1")] != int(i == 0)
            ):
                raise RuntimeError("K2 descriptor order changed")
            packed = row.copy()
            for name, (src, dst) in tiles.items():
                if row[at(name)] != src.check(self.device):
                    raise RuntimeError(f"K2 {name} source changed")
                if name == "w_up" and (
                    src.shape != _UP_SHAPE
                    or dst.shape != _UP_SHAPE
                    or self.up_addresses[2 * i : 2 * i + 2]
                    != (src.address, dst.address)
                ):
                    raise RuntimeError("K2 up tile changed")
                packed[at(name)] = dst.check(self.device)
            out.append(packed)
        return out

    @property
    def nbytes(self):
        return sum(dst.tensor.nbytes for row in self.layers for _, dst in row.values())
