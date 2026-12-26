# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
from safetensors.torch import load_file, save_file

FORMAT_NAME = "vecinfer"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class VecInferConfig:
    """Codec shape shared by every layer: `codebook_bits`-bit codes, one per
    `sub_vector_dim` elements, for both keys and values."""

    sub_vector_dim: int = 4
    codebook_bits: int = 8

    @property
    def num_centroids(self) -> int:
        return 1 << self.codebook_bits

    def codes_per_head(self, head_dim: int) -> int:
        if head_dim % self.sub_vector_dim:
            raise ValueError(
                f"head_dim={head_dim} is not divisible by "
                f"sub_vector_dim={self.sub_vector_dim}"
            )
        return head_dim // self.sub_vector_dim


@dataclass
class VecInferLayerParams:
    k_smooth: torch.Tensor
    """`[num_kv_heads, head_dim]` fp32."""
    k_codebook: torch.Tensor
    """`[num_centroids, sub_vector_dim]` fp32, in the transformed key space."""
    v_codebook: torch.Tensor
    """`[num_centroids, sub_vector_dim]` fp32."""


@dataclass
class VecInferCalibration:
    config: VecInferConfig
    head_dim: int
    num_kv_heads: int
    layers: dict[int, VecInferLayerParams]
    model: str = ""

    def save(self, path: str) -> None:
        tensors = {}
        for i, p in self.layers.items():
            tensors[f"layers.{i}.k_smooth"] = p.k_smooth.float().contiguous()
            tensors[f"layers.{i}.k_codebook"] = p.k_codebook.float().contiguous()
            tensors[f"layers.{i}.v_codebook"] = p.v_codebook.float().contiguous()
        metadata = {
            "format": FORMAT_NAME,
            "version": str(FORMAT_VERSION),
            "sub_vector_dim": str(self.config.sub_vector_dim),
            "codebook_bits": str(self.config.codebook_bits),
            "head_dim": str(self.head_dim),
            "num_kv_heads": str(self.num_kv_heads),
            "model": self.model,
        }
        save_file(tensors, path, metadata=metadata)

    @classmethod
    def load(cls, path: str) -> "VecInferCalibration":
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            metadata = f.metadata() or {}
        if metadata.get("format") != FORMAT_NAME:
            raise ValueError(f"{path} is not a VecInfer calibration file")
        if int(metadata["version"]) != FORMAT_VERSION:
            raise ValueError(
                f"{path} has VecInfer format version {metadata['version']}, "
                f"expected {FORMAT_VERSION}"
            )
        tensors = load_file(path)
        layer_ids = sorted({int(name.split(".")[1]) for name in tensors})
        layers = {
            i: VecInferLayerParams(
                k_smooth=tensors[f"layers.{i}.k_smooth"],
                k_codebook=tensors[f"layers.{i}.k_codebook"],
                v_codebook=tensors[f"layers.{i}.v_codebook"],
            )
            for i in layer_ids
        }
        return cls(
            config=VecInferConfig(
                sub_vector_dim=int(metadata["sub_vector_dim"]),
                codebook_bits=int(metadata["codebook_bits"]),
            ),
            head_dim=int(metadata["head_dim"]),
            num_kv_heads=int(metadata["num_kv_heads"]),
            layers=layers,
            model=metadata.get("model", ""),
        )
