# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DNeo parallel drafter (arXiv:2611.21925) on the DFlash runtime: a MoFA feature
encoder, DFlash-2 convolutions, prefix-only attention and a causal head."""

import torch
import torch.nn as nn

from vllm import ir
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.v1.worker.gpu.spec_decode.dneo.config import DNeoSpeculatorConfig

from .qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model
from .qwen3_dflash2 import DFlash2Qwen3DecoderLayer
from .utils import maybe_prefix


class DNeoFeatureEncoder(nn.Module):
    """MoFA over the target's normalized attention inputs."""

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        eps: float,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.num_layers, self.hidden_size, self.eps = num_layers, hidden_size, eps
        self.layer_logits = nn.Parameter(
            torch.zeros(num_layers, dtype=torch.float32), requires_grad=False
        )
        self.input_norm_weight = nn.Parameter(
            torch.ones(num_layers, hidden_size, dtype=dtype),
            requires_grad=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """`[..., num_layers * hidden]` target features -> `[..., hidden]`."""
        gain = self.input_norm_weight
        x = hidden_states.reshape(-1, self.hidden_size).to(gain.dtype)
        # Each layer's own RMSNorm, rounded to the model dtype before its gain,
        # as the target does: one kernel over all layers. This runs eagerly over
        # whole prefill chunks, where the native op would keep fp32 copies of
        # every layer, so prefer the vLLM kernel.
        with ir.ops.rms_norm.set_priority(["vllm_c", "native"]):
            normed = ir.ops.rms_norm(x, None, self.eps)
        normed = normed.view(-1, self.num_layers, self.hidden_size).mul_(gain)
        weights = self.layer_logits.float().softmax(-1).to(normed.dtype)
        out = torch.matmul(weights, normed)  # fp32 accumulation
        return out.view(*hidden_states.shape[:-1], self.hidden_size)


class DNeoCausalHead(nn.Module):
    """DNeo's folded causal head:
    `(a + b) * base + W2(a * E[prev] + b * W_lat(C[prev] * P(h)))`."""

    def __init__(
        self,
        *,
        vocab_size: int,
        draft_vocab_size: int,
        hidden_size: int,
        rank: int,
        block_size: int,
        params_dtype: torch.dtype,
        prefix: str = "",
    ) -> None:
        super().__init__()
        # Embeddings are indexed by the previous token, in the target vocabulary.
        self.markov_w1 = VocabParallelEmbedding(
            vocab_size, rank, prefix=maybe_prefix(prefix, "markov_w1")
        )
        self.predecessor_codebook = VocabParallelEmbedding(
            vocab_size, rank, prefix=maybe_prefix(prefix, "predecessor_codebook")
        )
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )
        self.latent_projection = ReplicatedLinear(
            rank,
            rank,
            bias=False,
            params_dtype=params_dtype,
            prefix=maybe_prefix(prefix, "latent_projection"),
            return_bias=False,
        )
        self.markov_w2 = ParallelLMHead(
            draft_vocab_size, rank, prefix=maybe_prefix(prefix, "markov_w2")
        )
        self.markov_scale = nn.Parameter(
            torch.ones(block_size, dtype=params_dtype), requires_grad=False
        )
        self.context_scale = nn.Parameter(
            torch.zeros(block_size, dtype=params_dtype), requires_grad=False
        )

    def step_logits(
        self,
        base_logits: torch.Tensor,
        projected: torch.Tensor,
        prev_token_ids: torch.Tensor,
        slot: int,
        logits_processor: LogitsProcessor,
    ) -> torch.Tensor:
        """Corrected logits of draft slot `slot`, one row per request."""
        a = self.markov_scale[slot]
        b = self.context_scale[slot]
        interaction = self.predecessor_codebook(prev_token_ids) * projected
        latent = a * self.markov_w1(prev_token_ids) + b * self.latent_projection(
            interaction
        )
        correction = logits_processor(self.markov_w2, latent)
        return ((a + b) * base_logits + correction).to(base_logits.dtype)


class DNeoQwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        config = self.config
        dneo = config.dneo_config
        dtype = vllm_config.model_config.dtype
        self.causal_head = DNeoCausalHead(
            vocab_size=config.vocab_size,
            draft_vocab_size=getattr(config, "draft_vocab_size", None)
            or config.vocab_size,
            hidden_size=config.hidden_size,
            rank=int(dneo["causal_head_rank"]),
            block_size=int(config.block_size),
            params_dtype=dtype,
            prefix=maybe_prefix(prefix, "causal_head"),
        )
        # DSparkSpeculator reads it; DNeo has none
        self.confidence_head = None

    def _make_fc(self, vllm_config: VllmConfig, prefix: str) -> nn.Module:
        return DNeoFeatureEncoder(
            len(self.config.eagle_aux_hidden_state_layer_ids),
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
            dtype=vllm_config.model_config.dtype,
        )

    def _make_hidden_norm(self) -> None:
        # the encoder output feeds the context K/V projection as is
        return None


class DNeoQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    speculator_config_class = DNeoSpeculatorConfig
    model_cls = DNeoQwen3Model

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        encoder: DNeoFeatureEncoder = self.model.fc
        expected = encoder.num_layers * encoder.hidden_size
        if hidden_states.shape[-1] != expected:
            raise ValueError(
                f"DNeo drafter expects {expected} concatenated target features "
                f"but received {hidden_states.shape[-1]}; check that its "
                "aux_hidden_state_layer_ids exist in the target model."
            )
        return encoder(hidden_states)

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Draft-vocab logits of the backbone, before the causal head."""
        return self.logits_processor(self.lm_head, hidden_states)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        if self.draft_id_to_target_id is None:
            return draft_ids
        return draft_ids + self.draft_id_to_target_id[draft_ids]

    def project_head_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.causal_head.hidden_projection(hidden_states)

    def head_step_logits(
        self,
        base_logits: torch.Tensor,
        projected: torch.Tensor,
        prev_token_ids: torch.Tensor,
        slot: int,
    ) -> torch.Tensor:
        return self.model.causal_head.step_logits(
            base_logits, projected, prev_token_ids, slot, self.logits_processor
        )
