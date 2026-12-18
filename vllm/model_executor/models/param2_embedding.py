# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Param2-Embedding-1.4B: a bidirectional Llama encoder with a
latent-attention pooling head.

Inputs are `BOS + "<instruction>: " + text`, and only the text tokens are
pooled. `PoolingParams.extra_kwargs["pool_start"]` is the index of the first
text token; it defaults to 1 (skip BOS), which is right for inputs without an
instruction.
"""

from collections.abc import Iterable, Set
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler import Pooler
from vllm.model_executor.layers.pooler.tokwise.methods import AllPool
from vllm.tasks import PoolingTask
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.outputs import PoolerOutput
from vllm.v1.pool.metadata import PoolingMetadata

from .adapters import as_embedding_model
from .llama import LlamaForCausalLM
from .utils import AutoWeightsLoader


class _GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class LatentAttentionPooler(Pooler):
    """Cross-attention from every token to learned latents, a GEGLU MLP, then
    a mean over the text tokens."""

    def __init__(
        self,
        hidden_size: int,
        num_latents: int = 512,
        num_heads: int = 8,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        inner = hidden_size * num_heads
        self.num_heads = num_heads
        self.norm_x = nn.LayerNorm(hidden_size)
        self.norm_ctx = nn.LayerNorm(hidden_size)
        self.to_q = nn.Linear(hidden_size, inner, bias=False)
        self.to_kv = nn.Linear(hidden_size, 2 * inner, bias=False)
        self.to_out = nn.Linear(inner, hidden_size, bias=False)
        self.norm_ff = nn.LayerNorm(hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, 2 * ff_mult * hidden_size),
            _GEGLU(),
            nn.Linear(ff_mult * hidden_size, hidden_size),
        )
        self.latents = nn.Parameter(torch.zeros(num_latents, hidden_size))
        self.pooling = AllPool()

    def get_supported_tasks(self) -> Set[PoolingTask]:
        return {"embed"}

    def _pool(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.num_heads
        q = self.to_q(self.norm_x(x)).view(b, n, h, d).transpose(1, 2)
        k, v = self.to_kv(self.norm_ctx(self.latents)).view(1, -1, 2, h, d).unbind(2)
        k, v = (t.transpose(1, 2).expand(b, -1, -1, -1) for t in (k, v))
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.to_out(attn.transpose(1, 2).reshape(b, n, h * d))
        x = x + self.ff(self.norm_ff(x))
        m = mask.unsqueeze(-1).float()
        return (x.float() * m).sum(1) / m.sum(1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pooling_metadata: PoolingMetadata,
    ) -> PoolerOutput:
        seqs = self.pooling(hidden_states, pooling_metadata)
        outputs: list[torch.Tensor | None] = [None] * len(seqs)
        done = [i for i, seq in enumerate(seqs) if seq is not None]
        if not done:
            return outputs

        params = [pooling_metadata.pooling_params[i] for i in done]
        lens = [seqs[i].shape[0] for i in done]
        mask = torch.zeros(len(done), max(lens), dtype=torch.bool)
        for row, (p, n) in enumerate(zip(params, lens)):
            start = int((p.extra_kwargs or {}).get("pool_start", 1))
            mask[row, min(max(start, 0), n - 1) : n] = True

        x = nn.utils.rnn.pad_sequence([seqs[i] for i in done], batch_first=True)
        pooled = self._pool(x, async_tensor_h2d(mask, x.device))
        for row, (i, p) in enumerate(zip(done, params)):
            out = pooled[row, : p.dimensions]
            if p.use_activation is not False:
                out = F.normalize(out, dim=-1)
            outputs[i] = out
        return outputs


if TYPE_CHECKING:
    _Param2EmbeddingBase = LlamaForCausalLM
else:
    _Param2EmbeddingBase = as_embedding_model(LlamaForCausalLM)


class Param2EmbeddingModel(_Param2EmbeddingBase):
    """Bidirectional through `is_causal: false` in the model config."""

    def _init_pooler(self, vllm_config: VllmConfig, prefix: str = "") -> Pooler:
        config = vllm_config.model_config.hf_config
        return LatentAttentionPooler(
            config.hidden_size, **getattr(config, "latent_pooler", {})
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Backbone weights are saved without the `model.` prefix, the head
        # weights as `pooler.*`.
        loader = AutoWeightsLoader(self, ignore_unexpected_prefixes=["lm_head."])
        return loader.load_weights(
            (n if n.startswith("pooler.") else f"model.{n}", w) for n, w in weights
        )
