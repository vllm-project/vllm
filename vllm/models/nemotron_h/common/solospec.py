# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft pass of a Nemotron-H target.

The method is described in `vllm/v1/worker/gpu/spec_decode/solospec/`. With
SoloSpec, Nemotron-H gives its attention layers the SoloSpec FlashInfer backend
(`model.py`). This module builds the rest from the adapter folder: the draft
model with the adapter's LoRA factors (`solospec_draft.py`) and the metadata of
the Mamba layers' read-only pass.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch.nn as nn

from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadata
from vllm.v1.worker.gpu.spec_decode.solospec.lora import SoloSpecLoRA
from vllm.v1.worker.gpu.spec_decode.solospec.mamba import SoloSpecMambaDraftBuffers

from .solospec_draft import NemotronHDraftModel, adapter_targets, kept_layers

if TYPE_CHECKING:
    from .model import NemotronHForCausalLM


class NemotronHSoloSpecDraft:
    """The SoloSpec draft pass of a Nemotron-H target (`SoloSpecDraft`): the
    draft model and the read-only metadata of its Mamba layers."""

    def __init__(
        self,
        target: "NemotronHForCausalLM",
        adapter_dir: str,
        skip_layers: Sequence[str],
    ) -> None:
        vllm_config = target.vllm_config
        layers = target.model.layers
        kept = kept_layers(len(layers), list(skip_layers))
        lora = SoloSpecLoRA(
            adapter_dir,
            target,
            adapter_targets(target.config.hybrid_override_pattern),
            vllm_config.model_config.dtype,
        )
        self.model: nn.Module = NemotronHDraftModel(target, lora, kept)
        self.mamba_buffers: SoloSpecMambaDraftBuffers | None = None
        if any(isinstance(m, MambaMixer2) for m in target.modules()):
            self.mamba_buffers = SoloSpecMambaDraftBuffers(
                vllm_config.scheduler_config.max_num_seqs,
                vllm_config.num_speculative_tokens,
                next(target.parameters()).device,
            )

    def read_only_metadata(self, attn_metadata: dict[str, Any]) -> dict[str, Any]:
        """The draft block's metadata, with each Mamba2 layer's metadata for a
        read-only pass. The layers of a KV cache group share one object."""
        read_only: dict[int, Any] = {}
        result = dict(attn_metadata)
        for name, metadata in attn_metadata.items():
            if isinstance(metadata, Mamba2AttentionMetadata):
                assert self.mamba_buffers is not None
                if id(metadata) not in read_only:
                    read_only[id(metadata)] = self.mamba_buffers.read_only(metadata)
                result[name] = read_only[id(metadata)]
            elif isinstance(metadata, BaseMambaAttentionMetadata):
                raise ValueError(
                    f"SoloSpec has no read-only pass for layer {name} "
                    f"({type(metadata).__name__})."
                )
        return result
