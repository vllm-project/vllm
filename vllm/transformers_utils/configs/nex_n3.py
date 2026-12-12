# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for Nex-N3 checkpoints."""

from huggingface_hub.dataclasses import strict
from transformers import DeepseekV4Config


@strict
class NexN3Config(DeepseekV4Config):
    """Native configuration for `model_type="nex_n3"`."""

    model_type = "nex_n3"
    attribute_map = {
        "num_local_experts": "n_routed_experts",
    }
    default_num_hash_layers = 0

    first_k_dense_replace: int = 3
    intermediate_size: int = 14336
    expert_dtype: str = "bfloat16"
    enable_hyper_connection: bool = True
    hc_residual_mode: str = "identity"
    enable_attnres: bool = False
    topk_method: str = "noaux_tc"
    csa_stage_mode: str = "sparse"
    num_hash_layers: int = 0

    def __post_init__(self, **kwargs):
        # Forward `num_hash_layers` so `DeepseekV4Config` derives
        # `mlp_layer_types` consistently while preserving the attribute for
        # `NexN3MoE`.
        num_hash_layers = self.num_hash_layers
        super().__post_init__(num_hash_layers=num_hash_layers, **kwargs)
        self.num_hash_layers = num_hash_layers
