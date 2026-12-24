# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch.nn as nn
from transformers import Glm5NextProcessor

from vllm.config import VllmConfig
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.glm4_1v import (
    Glm4vForConditionalGeneration,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsEagle3
from vllm.model_executor.models.utils import (
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.models.glm5next.common.multimodal import (
    Glm5NextProcessingInfo,
    Glm5NextProfilingInputsBuilder,
    Glm5NextProfilingProcessor,
    Glm5NextVisionTransformer,
)
from vllm.multimodal import MULTIMODAL_REGISTRY


class GlmLoopProcessingInfo(Glm5NextProcessingInfo):
    def get_hf_processor(self, **kwargs: object):
        return self.ctx.get_hf_processor(Glm5NextProcessor, **kwargs)

    def _get_processor_class_name(self) -> str:
        return "Glm5NextProcessor"


@MULTIMODAL_REGISTRY.register_processor(
    Glm5NextProfilingProcessor,
    info=GlmLoopProcessingInfo,
    dummy_inputs=Glm5NextProfilingInputsBuilder,
)
class GlmLoopForConditionalGeneration(
    Glm4vForConditionalGeneration, MixtureOfExperts, SupportsEagle3
):
    supports_mm_device_do_normalize = False

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "model.language_model.": "language_model.model.",
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
            "loop_region_gate_": "language_model.loop_region_gate_",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        self.model_config = vllm_config.model_config
        self.multimodal_config = self.model_config.multimodal_config
        assert self.multimodal_config is not None
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = (
            self.multimodal_config.is_multimodal_pruning_enabled()
        )
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Glm5NextVisionTransformer(
                self.config.text_config,
                self.config.vision_config,
                norm_eps=self.config.vision_config.rms_norm_eps,
                quant_config=None,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
                use_swiglu_clamp=False,
            )
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=self.config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["GlmLoopForCausalLM"],
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        for name in (
            "moe_mlp_layers",
            "moe_layers",
            "num_moe_layers",
            "num_expert_groups",
            "num_logical_experts",
            "num_physical_experts",
            "num_local_physical_experts",
            "num_routed_experts",
            "num_shared_experts",
            "num_redundant_experts",
        ):
            setattr(self, name, getattr(self.language_model, name))

    def get_model_state_cls(self):
        get_cls = getattr(self.language_model, "get_model_state_cls", None)
        if get_cls is not None:
            return get_cls()
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        return DefaultModelState

    def make_sharded_verify(self, rejection_sampler):
        make = getattr(self.language_model, "make_sharded_verify", None)
        return make(rejection_sampler) if make is not None else None

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # The decoder is not an EagleModelMixin; its causal LM sets the layers.
        self.language_model.set_aux_hidden_state_layers(layers)

    def get_encoder_cudagraph_config(self):
        config = super().get_encoder_cudagraph_config()
        config.buffer_keys.remove("pos_embeds")
        return config
