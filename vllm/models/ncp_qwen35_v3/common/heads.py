# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed concept prediction heads with post-load codebook folding.

Purpose and Design
------------------
Each concept row is formed by concatenating ``num_codebooks`` slices of width
``hidden_size // num_codebooks``. Each slice is a linear combination of that
codebook's entries weighted directly by its prediction head's raw logits (with
bias, without softmax or normalization). Because the head projection and the
codebook contraction are two consecutive linear maps with no nonlinearity
between them, ``fold_absorbed()`` contracts them once after checkpoint loading
into a single ``[hidden_size, hidden_size]`` weight matrix and ``[hidden_size]``
bias vector. Runtime concept generation is then one ``F.linear`` call.

Public Classes
--------------
- ``PackedConceptHeads(config)``:
  - Interface:
    - ``fold_absorbed() -> None``: Contracts ``projection`` and ``codebooks``
      in float32 and stores the folded weight and bias in the model dtype.
    - ``concept(hidden: torch.Tensor) -> torch.Tensor``: Maps ``[rows, hidden]``
      predictor states to ``[rows, hidden]`` concept vectors.
  - Principles:
    - Checkpoint loading populates ``projection`` and ``codebooks`` directly;
      folding runs once outside CUDA graph capture.
    - Calling ``concept`` before ``fold_absorbed()`` raises ``RuntimeError``.
  - Usage::

      heads = PackedConceptHeads(config)
      # after loading weights:
      heads.fold_absorbed()
      concepts = heads.concept(concept_hidden)
"""

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear

from .config import NCPQwen35V3Config


class PackedConceptHeads(nn.Module):
    def __init__(self, config: NCPQwen35V3Config) -> None:
        super().__init__()
        self.num_codebooks = config.num_codebooks
        self.codebook_size = config.codebook_size
        self.entry_size = config.hidden_size // config.num_codebooks
        self.projection = ReplicatedLinear(
            config.hidden_size,
            config.num_codebooks * config.codebook_size,
            bias=True,
            return_bias=False,
        )
        self.codebooks = nn.Parameter(
            torch.empty(
                config.num_codebooks, config.codebook_size, self.entry_size
            )
        )
        self._folded_weight: torch.Tensor | None = None
        self._folded_bias: torch.Tensor | None = None

    def fold_absorbed(self) -> None:
        dtype = self.codebooks.dtype
        weight = self.projection.weight.data.float().view(
            self.num_codebooks, self.codebook_size, -1
        )
        bias = self.projection.bias.data.float().view(
            self.num_codebooks, self.codebook_size
        )
        books = self.codebooks.data.float()
        self._folded_weight = (
            torch.einsum("ced,ceh->cdh", books, weight)
            .reshape(-1, weight.shape[-1])
            .to(dtype)
            .contiguous()
        )
        self._folded_bias = (
            torch.einsum("ced,ce->cd", books, bias)
            .reshape(-1)
            .to(dtype)
            .contiguous()
        )

    def concept(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._folded_weight is None or self._folded_bias is None:
            raise RuntimeError(
                "PackedConceptHeads weights have not been folded; "
                "call fold_absorbed() after loading weights"
            )
        return F.linear(hidden, self._folded_weight, self._folded_bias)
