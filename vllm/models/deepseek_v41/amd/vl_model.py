# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 multimodal model for AMD GPUs."""

from vllm.model_executor.models.utils import WeightsMapper

from ..common.vl_model import VL_PREFIX_MAPPING, DeepseekV41VLBase
from .model import DeepseekV41LLMForCausalLM


class DeepseekV41ForCausalLM(DeepseekV41VLBase):
    language_model_cls = DeepseekV41LLMForCausalLM

    # Quark resolves per-layer specs on the class before __init__ builds
    # the instance mapper used for weight loading.
    packed_modules_mapping = DeepseekV41LLMForCausalLM.packed_modules_mapping
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix=dict(VL_PREFIX_MAPPING),
        orig_to_new_substr={".shared_experts.w2": ".shared_experts.down_proj"},
    )

    @staticmethod
    def get_model_state_cls():
        return DeepseekV41LLMForCausalLM.get_model_state_cls()
