# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 multimodal model for NVIDIA GPUs."""

from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.model_executor.models.module_mapping import MultiModelKeys

from ..common.vl_model import DeepseekV41VLBase
from .model import DeepseekV41LLMForCausalLM


class DeepseekV41ForCausalLM(DeepseekV41VLBase, SupportsLoRA):
    language_model_cls = DeepseekV41LLMForCausalLM

    packed_modules_mapping = {
        "gate_up_proj": ["w1", "w3"],
        "fused_wqa_wkv": ["wq_a", "wkv"],
        "fused_wkv_wgate": ["wkv", "wgate"],
    }

    # The MTP draft head is not LoRA-adapted.
    lora_skip_prefixes = ["mtp."]

    def get_model_state_cls(self):
        return self.language_model.get_model_state_cls()

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefixes in the multimodal model."""
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="aligner",
            tower_model="vision.",
        )
