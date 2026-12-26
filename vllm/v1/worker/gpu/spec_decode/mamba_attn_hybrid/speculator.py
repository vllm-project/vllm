# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


def _target_attention_name(names: set[str], layer_id: int) -> str:
    # Multimodal models wrap the decoder under a language model prefix.
    suffix = f".layers.{layer_id}.self_attn.attn"
    matches = [name for name in names if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one target attention layer for index {layer_id}, "
            f"found {sorted(matches)}"
        )
    return matches[0]


class MambaAttnHybridSpeculator(DSparkSpeculator):
    _speculator_name = "MambaAttnHybrid"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        hf_config = self.draft_model_config.hf_config
        width = len(hf_config.eagle_aux_hidden_state_layer_ids) * (
            vllm_config.model_config.get_hidden_size()
        )
        self.hidden_states = torch.zeros(
            self.max_num_tokens, width, dtype=self.dtype, device=device
        )
        self._num_rejected = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        for layer, target_layer_id in zip(
            model.attention_layers(), model.config.attn_kv_layer_ids, strict=True
        ):
            layer.self_attn.attn.kv_sharing_target_layer_name = _target_attention_name(
                target_attn_layer_names, target_layer_id
            )
        return model

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        assert num_rejected is not None
        starts = query_start_loc[:num_reqs]
        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        indices = (ends - 1).clamp_min(0).long()
        self.model.model.latent_seed[:num_reqs].copy_(
            self.hidden_states[indices] * (ends > starts)[:, None]
        )
