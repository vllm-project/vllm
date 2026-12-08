# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The attention backend of a Nemotron-H target that drafts with SoloSpec and
verifies draft trees."""

from vllm.models.nemotron_h.nvidia.solospec_attention import SoloSpecFlashInferBackend
from vllm.models.nemotron_h.nvidia.tree_attention import TreeVerifyFlashInferBackend


class SoloSpecTreeFlashInferBackend(
    SoloSpecFlashInferBackend, TreeVerifyFlashInferBackend
):
    """FlashInfer backend with the SoloSpec metadata builder, which runs draft
    blocks on the decode kernel, and the implementation that verifies draft
    trees."""
