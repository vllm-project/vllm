# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The packed concept prediction heads, whose output is a codebook mixture.

A concept is `num_codebooks` slices concatenated back to the hidden width. Each
slice is that codebook's entries weighted by one head's logits, and v3 uses the
logits as they come where v2 took a softmax over each head's codes first. So
these are mixture weights that need not sum to one, and no normalization,
clipping, temperature or hard top-1 substitution belongs here.

The heads are one packed projection and the codebooks one stacked tensor, so a
step costs one GEMM and one contraction rather than one of each per codebook.
The checkpoint stores them the other way, as `prediction_heads.<i>.weight` with
a bias and `codebooks.<i>`, so the model concatenates them when loading: the
packing is a performance decision, which makes it the loader's job rather than
something a caller should have to arrange.

Public classes

`PackedConceptHeads` holds the projection and the codebooks. Interface:
constructed with the config; `concept(hidden)` takes `[rows, hidden]` and
returns `[rows, hidden]`. Principle: one launch for all heads with the codebook
axis inside the packed weight, and the mixture contracted in one call; never a
Python loop over codebooks.

Usage

    concept = heads.concept(concept_hidden)
"""

import torch
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear

from .config import NCPQwen35V3Config


class PackedConceptHeads(nn.Module):
    def __init__(self, config: NCPQwen35V3Config) -> None:
        super().__init__()
        self.num_codebooks = config.num_codebooks
        self.codebook_size = config.codebook_size
        self.entry_size = config.hidden_size // config.num_codebooks
        # One projection standing for the checkpoint's per-codebook heads, which
        # carry biases; `load_weights` concatenates them in order.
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

    def concept(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.projection(hidden).unflatten(
            -1, (self.num_codebooks, self.codebook_size)
        )
        return torch.einsum("rce,ced->rcd", logits, self.codebooks).flatten(-2)
