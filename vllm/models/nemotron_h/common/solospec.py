# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft pass of a Nemotron-H target.

The method is described in `vllm/v1/worker/gpu/spec_decode/solospec/`. With
SoloSpec, Nemotron-H builds its Mamba mixers as `SoloSpecMambaMixer2` and gives
its attention layers the SoloSpec FlashInfer backend (`model.py`). This module
builds the rest from the adapter folder: the draft model with the adapter's
LoRA factors (`solospec_draft.py`), the experts of its MoE layers with shared
routing (`solospec_moe.py`), and the metadata of the Mamba layers' read-only
pass (`solospec_mamba.py`).
"""

from typing import TYPE_CHECKING, Any

import torch.nn as nn

from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadata
from vllm.v1.worker.gpu.spec_decode.solospec.routing import SharedRouting

from .solospec_draft import NemotronHDraftModel, SoloSpecLoRA, kept_layers
from .solospec_mamba import SoloSpecMambaDraftBuffers, SoloSpecMambaMixer2

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.solospec.config import SoloSpecSettings

    from .model import NemotronHForCausalLM


class NemotronHSoloSpecDraft:
    """The SoloSpec draft pass of a Nemotron-H target (`SoloSpecDraft`): the
    draft model and the read-only metadata of its Mamba layers."""

    def __init__(
        self,
        target: "NemotronHForCausalLM",
        adapter_dir: str,
        settings: "SoloSpecSettings",
    ) -> None:
        vllm_config = target.vllm_config
        mixers = [m for m in target.modules() if isinstance(m, MambaMixer2)]
        # A stock mixer would store its state in the draft pass.
        if stock := [
            m.prefix for m in mixers if not isinstance(m, SoloSpecMambaMixer2)
        ]:
            raise ValueError(
                f"SoloSpec needs Mamba layers built for its draft pass; {stock} "
                "are not. Build the model with the SoloSpec speculative config."
            )
        layers = target.model.layers
        kept = kept_layers(len(layers), list(settings.skip_layers))
        lora = SoloSpecLoRA(adapter_dir, target, vllm_config.model_config.dtype)
        device = next(target.parameters()).device
        routing = None
        if settings.moe_routing == "shared":
            routing = SharedRouting(
                1 + vllm_config.num_speculative_tokens,
                device,
                top_k=settings.moe_top_k,
                row_weights=settings.moe_shared_row_weights,
                reserved=settings.moe_shared_reserved,
                weight_power=settings.moe_shared_weight_power,
            )
        self.model: nn.Module = NemotronHDraftModel(target, lora, kept, routing)
        self.mamba_buffers: SoloSpecMambaDraftBuffers | None = None
        if mixers:
            self.mamba_buffers = SoloSpecMambaDraftBuffers(
                vllm_config.scheduler_config.max_num_seqs,
                vllm_config.num_speculative_tokens,
                device,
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
