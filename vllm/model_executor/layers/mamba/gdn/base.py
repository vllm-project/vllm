# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from dataclasses import replace

import torch
from transformers import PreTrainedConfig

from vllm.config import (
    VllmConfig,
)
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    create_conv_component_spec,
    create_conv_temporal_state_spec,
    create_head_sharded_state_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import ComponentSpec, MambaSpec


def gdn_state_spec(spec: MambaSpec) -> MambaSpec:
    """Declare the TP layout of a plain or ReplaySSM GDN page."""
    if spec.tp_replicated or len(spec.shapes) not in (2, 6):
        return spec
    # Conv packs Q | K | V. The temporal state is [v_heads, v_dim, k_dim].
    conv, temporal = spec.shapes[:2]
    value = temporal[0] * temporal[1]
    key = (conv[0 if is_conv_state_dim_first() else 1] - value) // 2
    parts = {"q": key, "k": key, "v": value}
    if len(spec.shapes) == 2:
        return create_conv_temporal_state_spec(spec, parts)

    # Each rank holds both tracker fields for its slot.
    tracker = ComponentSpec(
        block_size=spec.block_size,
        state_content_bytes=math.prod(spec.shapes[-1]) * spec.dtypes[-1].itemsize,
        max_tp_shards=1,
    )
    return replace(
        spec,
        component_specs=(
            ("conv", create_conv_component_spec(spec, parts)),
            ("checkpoint", create_head_sharded_state_spec(spec, 1)),
            ("d_ring", create_head_sharded_state_spec(spec, 2)),
            ("k_ring", create_head_sharded_state_spec(spec, 3)),
            ("g_ring", create_head_sharded_state_spec(spec, 4)),
            ("tracker", tracker),
        ),
    )


class GatedDeltaNetAttention(PluggableLayer, MambaBase):
    """Base class for GatedDeltaNet attention layer."""

    def __init__(
        self,
        config: PreTrainedConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.layer_idx = extract_layer_index(prefix)
        self.hidden_size = config.hidden_size
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.quant_config = vllm_config.quant_config
        self.speculative_config = vllm_config.speculative_config
        self.num_spec = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config
            else 0
        )

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        return gdn_state_spec(super().get_kv_cache_spec(vllm_config))

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )
