# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft pass of a Nemotron-H target.

The method is described in `vllm/v1/worker/gpu/spec_decode/solospec/`. With
SoloSpec, Nemotron-H builds its Mamba mixers as `SoloSpecMambaMixer2` and gives
its attention layers the SoloSpec FlashInfer backend (`model.py`). This module
builds the rest from the adapter folder: the draft model with the adapter's
LoRA factors (`solospec_draft.py`), the experts of its MoE layers with shared
routing (`solospec_moe.py`), and the metadata of the Mamba layers' read-only
pass (`solospec_mamba.py`), which with ReplaySSM reads the committed SSM state
that `nvidia/solospec_replay.py` writes before each draft pass.
"""

from typing import TYPE_CHECKING, Any

import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadata
from vllm.v1.worker.gpu.spec_decode.solospec.routing import SharedRouting

from .solospec_draft import NemotronHDraftModel, SoloSpecLoRA, kept_layers
from .solospec_mamba import SoloSpecMambaDraftBuffers, SoloSpecMambaMixer2

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.solospec.config import SoloSpecSettings

    from ..nvidia.solospec_replay import ReplayDraftState
    from .model import NemotronHForCausalLM

logger = init_logger(__name__)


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
        self.vllm_config = vllm_config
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
        # The Mamba layers that the draft pass runs.
        self.draft_mixers = [
            layers[i].mixer for i in kept if isinstance(layers[i].mixer, MambaMixer2)
        ]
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
        draft_model = NemotronHDraftModel(target, lora, kept, routing)
        self.model: nn.Module = draft_model
        replay = vllm_config.cache_config.use_replayssm and bool(self.draft_mixers)
        logger.info(
            "SoloSpec draft: %s; ReplaySSM %s.",
            draft_model.describe(),
            "on" if replay else "off",
        )
        self.mamba_buffers: SoloSpecMambaDraftBuffers | None = None
        # Built at the first draft pass, which has the KV cache.
        self.replay: ReplayDraftState | None = None
        if mixers:
            self.mamba_buffers = SoloSpecMambaDraftBuffers(
                vllm_config.scheduler_config.max_num_seqs,
                vllm_config.num_speculative_tokens,
                device,
            )

    def read_only_metadata(self, attn_metadata: dict[str, Any]) -> dict[str, Any]:
        """The draft block's metadata, with each Mamba2 layer's metadata for a
        read-only pass. The layers of a KV cache group share one object. With
        ReplaySSM, it first writes the committed SSM state of each request to
        its second state block."""
        ssm_state_indices: dict[int, Any] = {}
        if self.draft_mixers and self.vllm_config.cache_config.use_replayssm:
            ssm_state_indices = self._replay(attn_metadata).prepare(attn_metadata)
        read_only: dict[int, Any] = {}
        result = dict(attn_metadata)
        for name, metadata in attn_metadata.items():
            if isinstance(metadata, Mamba2AttentionMetadata):
                assert self.mamba_buffers is not None
                if id(metadata) not in read_only:
                    read_only[id(metadata)] = self.mamba_buffers.read_only(
                        metadata, ssm_state_indices.get(id(metadata))
                    )
                result[name] = read_only[id(metadata)]
            elif isinstance(metadata, BaseMambaAttentionMetadata):
                raise ValueError(
                    f"SoloSpec has no read-only pass for layer {name} "
                    f"({type(metadata).__name__})."
                )
        return result

    def _replay(self, attn_metadata: dict[str, Any]) -> "ReplayDraftState":
        """The ReplaySSM draft state, built at the first draft pass: the KV
        caches are bound by then. Its groups are the mixers that share a
        metadata object."""
        if self.replay is None:
            from ..nvidia.solospec_replay import ReplayDraftState

            groups: dict[int, list[MambaMixer2]] = {}
            for mixer in self.draft_mixers:
                groups.setdefault(id(attn_metadata[mixer.prefix]), []).append(mixer)
            self.replay = ReplayDraftState(
                list(groups.values()),
                self.vllm_config.scheduler_config.max_num_seqs,
                1 + self.vllm_config.num_speculative_tokens,
            )
        return self.replay
