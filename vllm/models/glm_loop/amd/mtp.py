# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 MTP predictor on ROCm."""

from collections.abc import Iterable

import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.deepseek_v32.amd.mtp import (
    DeepseekV32MTP,
    DeepseekV32MultiTokenPredictor,
    DeepseekV32MultiTokenPredictorLayer,
)
from vllm.models.deepseek_v32.common.kernels import fused_eh_norm
from vllm.models.glm_loop.common.mrope import GlmLoopTextMRoPE
from vllm.models.glm_loop.common.mxfp8 import remap_mxfp8_scales
from vllm.platforms import current_platform

from .attention import GlmLoopROCmStepCache
from .model import GlmLoopROCmDecoderLayer
from .pcp_exchange import pcp_exchange


class GlmLoopROCmMultiTokenPredictorLayer(DeepseekV32MultiTokenPredictorLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        quant_config = vllm_config.quant_config

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)

        topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        self.shared_head = SharedHead(
            config=config, prefix=prefix, quant_config=quant_config
        )
        self.mtp_block = GlmLoopROCmDecoderLayer(
            vllm_config,
            f"{prefix}.mtp_block",
            config=config,
            topk_indices_buffer=topk_indices_buffer,
        )
        self.mtp_block.self_attn.loop_step_cache = GlmLoopROCmStepCache()
        self.pcp_exchange = pcp_exchange(vllm_config, [self.mtp_block.self_attn])

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert inputs_embeds is not None
        # Mask position-0 tokens using the first MRoPE axis; attention keeps all
        # three axes.
        input_positions = positions[0] if positions.ndim == 2 else positions
        eh_input = fused_eh_norm(
            input_positions,
            inputs_embeds,
            previous_hidden_states,
            self.enorm.weight,
            self.hnorm.weight,
            self.enorm.variance_epsilon,
        )
        hidden_states = self.eh_proj(eh_input)
        hidden_states, residual = self.mtp_block(
            positions=positions, hidden_states=hidden_states, residual=None
        )
        hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        hidden_states = residual + hidden_states
        if self.pcp_exchange is not None:
            self.pcp_exchange.exchange_step(positions.shape[-1])
        hidden_states = self.shared_head.norm(hidden_states)
        return hidden_states, hidden_states


class GlmLoopROCmMultiTokenPredictor(DeepseekV32MultiTokenPredictor):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): GlmLoopROCmMultiTokenPredictorLayer(
                    vllm_config, f"{prefix}.layers.{idx}"
                )
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)


class GlmLoopMTP(DeepseekV32MTP, GlmLoopTextMRoPE):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        vllm_config = replace(vllm_config, model_config=draft_model_config)
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = GlmLoopROCmMultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.set_moe_parameters()
        from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE
        from vllm.model_executor.models.utils import (
            get_fused_shared_expert_layers,
            make_empty_intermediate_tensors_factory,
        )

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], self.config.hidden_size
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            DeepseekV2MoE,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )

    @staticmethod
    def _checkpoint_name(name: str) -> str:
        return name.replace("model.language_model.", "model.", 1)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return super().is_unused_checkpoint_weight(self._checkpoint_name(name))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            (
                self._checkpoint_name(name).replace(
                    ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
                ),
                tensor,
            )
            for name, tensor in remap_mxfp8_scales(weights, self.quant_config)
        )
