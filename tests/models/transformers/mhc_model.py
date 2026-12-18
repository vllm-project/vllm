# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiny offline checkpoint combining real mHC modules with Llama attention."""

import torch
from torch import nn
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4HyperConnection,
    DeepseekV4HyperHead,
)
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextHyperHead
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)


class MHCDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.attn_hc = DeepseekV4HyperConnection(config)
        self.ffn_hc = DeepseekV4HyperConnection(config)

    def forward(self, hidden_states, position_embeddings=None, **kwargs):
        residual = hidden_states
        post, comb, collapsed = self.attn_hc(hidden_states)
        collapsed, _ = self.self_attn(
            self.input_layernorm(collapsed),
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = (
            comb.transpose(-1, -2) @ residual.float()
            + post.unsqueeze(-1) * collapsed.unsqueeze(2)
        ).to(residual.dtype)
        residual = hidden_states
        post, comb, collapsed = self.ffn_hc(hidden_states)
        collapsed = self.mlp(self.post_attention_layernorm(collapsed))
        return (
            comb.transpose(-1, -2) @ residual.float()
            + post.unsqueeze(-1) * collapsed.unsqueeze(2)
        ).to(residual.dtype)


class MHCModel(LlamaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            MHCDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.hc_head = (
            Glm5NextTextHyperHead() if config.mean_head else DeepseekV4HyperHead(config)
        )
        self.post_init()

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        attention_mask=None,
        use_cache=False,
        return_dict=True,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if self.config.mutate_inputs:
            inputs_embeds.mul_(1.25)
        if position_ids is None:
            position_ids = torch.arange(
                inputs_embeds.shape[1], device=inputs_embeds.device
            )[None]
        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=None,
        )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = (
            inputs_embeds.unsqueeze(2)
            .expand(-1, -1, self.config.hc_mult, -1)
            .contiguous()
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask,
            )
        hidden_states = self.norm(self.hc_head(hidden_states))
        if not return_dict:
            return (hidden_states,)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states)


class MHCForCausalLM(LlamaForCausalLM):
    def __init__(self, config):
        LlamaPreTrainedModel.__init__(self, config)
        self.model = MHCModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
