# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.transformers_utils.configs.cohere_dspark import CohereDSparkConfig
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class CohereDSparkSpeculatorConfig(DSparkSpeculatorConfig):
    speculator_class = "vllm.model_executor.models.cohere_dspark.CohereDSparkSpeculator"
    supports_shared_gumbel_noise = False

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        target = spec.target_model_config
        assert target is not None
        draft_config = spec.draft_model_config
        draft = draft_config.hf_config
        if not isinstance(draft, CohereDSparkConfig):
            raise ValueError("Cohere DSpark requires model_type='cohere_dspark'.")
        if (
            "Cohere2MoeForCausalLM" not in target.architectures
            or draft.vocab_size != target.get_vocab_size()
            or draft.target_hidden_size != target.get_hidden_size()
            or draft.hidden_size != target.get_hidden_size()
            or draft.target_layer_ids[-1] >= target.get_total_num_hidden_layers()
        ):
            raise ValueError("Incompatible Cohere DSpark target model.")
        if draft_config.quantization is not None:
            raise ValueError("Cohere DSpark requires an unquantized draft.")
        if (
            spec.target_parallel_config.pipeline_parallel_size != 1
            or spec.draft_tensor_parallel_size
            != spec.target_parallel_config.tensor_parallel_size
        ):
            raise ValueError("Cohere DSpark requires PP1 and matching TP.")
        if not 1 <= spec.num_speculative_tokens <= draft.block_size:
            raise ValueError("Cohere DSpark width must be within the draft block_size.")
