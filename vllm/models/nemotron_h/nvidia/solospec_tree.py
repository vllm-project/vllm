# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron-H layers for SoloSpec with a tree head: each layer runs the
SoloSpec draft pass and verifies draft trees.

A SoloSpec layer overrides the stock layer for the draft pass, and a
tree-verification layer for tree steps; each calls `super()` for every other
step. So the two combine by inheritance. The Mamba2 mixer runs the read-only
pass on draft metadata, else the tree path on tree steps, else the stock
path. The attention backend plans draft blocks with the SoloSpec builder and
runs tree steps with the tree-verification implementation.
"""

from vllm.models.nemotron_h.common.solospec_mamba import SoloSpecMambaMixer2
from vllm.models.nemotron_h.nvidia.solospec_attention import SoloSpecFlashInferBackend
from vllm.models.nemotron_h.nvidia.tree_attention import TreeVerifyFlashInferBackend
from vllm.models.nemotron_h.nvidia.tree_mamba import TreeMambaMixer2


class SoloSpecTreeMambaMixer2(SoloSpecMambaMixer2, TreeMambaMixer2):
    """Mamba2 mixer that runs the SoloSpec read-only pass on draft metadata
    and can verify its decode rows as a draft tree."""


class SoloSpecTreeFlashInferBackend(
    SoloSpecFlashInferBackend, TreeVerifyFlashInferBackend
):
    """FlashInfer backend with the SoloSpec metadata builder, which runs draft
    blocks on the decode kernel, and the implementation that verifies draft
    trees."""
