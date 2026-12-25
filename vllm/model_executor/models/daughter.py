# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EIM-1 Daughter with shifted keys and a pointer distribution."""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.platforms import current_platform

from .utils import AutoWeightsLoader, maybe_prefix


def _rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def _scores(q, keys, bias):
    # Shift the first half of each key by one, zero-filling position zero.
    left, right = keys.chunk(2, dim=-1)
    shifted = F.pad(left[:, :-1], (0, 0, 0, 0, 1, 0))
    keys = torch.cat((shifted, right), dim=-1)
    return torch.einsum("bhd,bshd->bhs", q, keys) * q.size(-1) ** -0.5 + bias


def _copy_logits(vocab, pointer, ids):
    probs = torch.cat((vocab, pointer), dim=-1).float().softmax(-1)
    words, copies = probs.split((vocab.size(-1), pointer.size(-1)), dim=-1)
    logits = words.scatter_add(1, ids, copies).log()
    logits[:, 1] = -torch.inf  # The sampler excludes the unknown character.
    return logits


class DaughterLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * heads * width, bias=False)
        self.out = nn.Linear(heads * width, width, bias=False)
        self.first = nn.Linear(width, width, bias=False)
        self.second = nn.Linear(width, width, bias=False)

    def forward(self, x, cache, write, read, bias):
        qkv = self.qkv(_rms(x)).view(len(x), 3, -1, x.size(-1))
        q, k, v = qkv.unbind(1)
        cache[write] = torch.cat((k, v), dim=-1)
        keys, values = cache[read].chunk(2, dim=-1)
        weights = _scores(q, keys, bias).softmax(-1)
        attn = torch.einsum("bhs,bshd->bhd", weights, values)
        x = x + self.out(attn.flatten(1))
        return x + self.second(F.relu(self.first(_rms(x))))


class DaughterForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        width, heads = config.hidden_size, config.num_attention_heads
        period, vocab = config.max_position_embeddings, config.vocab_size
        if vllm_config.parallel_config.world_size != 1:
            raise ValueError("Daughter requires a single device")
        if vllm_config.cache_config.cache_dtype != "auto":
            raise ValueError("Daughter requires the default KV cache dtype")
        self.input = nn.Embedding(vocab, width)
        self.output = nn.Linear(width, vocab, bias=False)
        self.bias = nn.Parameter(torch.empty(period, vocab))
        self.position = nn.Parameter(torch.empty(period, heads + 1, period))
        self.layers = nn.ModuleList(
            DaughterLayer(width, heads) for _ in range(config.num_hidden_layers)
        )
        self.pointer = nn.Linear(width, 2 * width, bias=False)
        # All heads share one page allocation. The pointer stores token IDs
        # in place of values, so cached prefixes also support copying.
        # The paged lookup needs query_start_loc and block_table metadata.
        backend = None
        if current_platform.is_cuda_alike():
            from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

            backend = TritonAttentionBackend
        self.cache = Attention(
            num_heads=len(self.layers) * heads + 1,
            head_size=width,
            scale=width**-0.5,
            cache_config=vllm_config.cache_config,
            attn_backend=backend,
            prefix=maybe_prefix(prefix, "layers.0.attn"),
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.input(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        if input_ids is None or inputs_embeds is not None:
            raise ValueError("Daughter's pointer requires token IDs")
        meta, _, cache, slots = get_attention_context(self.cache.layer_name)
        if meta is None:
            return self.bias.new_zeros(len(positions), self.bias.size(1))

        # Address the causal history of each packed query through its block table.
        cache = cache.transpose(1, 2)
        size = cache.size(1)
        rows = torch.arange(len(positions), device=positions.device)
        req = torch.searchsorted(meta.query_start_loc[1:], rows, right=True)
        cols = torch.arange(self.position.size(-1), device=positions.device)
        future = cols > positions[:, None]
        history = cols.masked_fill(future, 0)
        blocks = meta.block_table[req[:, None], history // size]
        read = (blocks, history % size)
        slots = slots.clamp_min(0)  # Redirect padding to the null block.
        write = (slots // size, slots % size)
        bias = self.position[positions].masked_fill(future[:, None], -torch.inf)

        x = self.embed_input_ids(input_ids)
        heads = bias.size(1) - 1
        for i, layer in enumerate(self.layers):
            pages = cache[:, :, i * heads : (i + 1) * heads]
            x = layer(x, pages, write, read, bias[:, :-1])

        x = _rms(x)
        vocab = self.output(x) + self.bias[positions]
        q, k = self.pointer(x).chunk(2, dim=-1)
        pointer = cache[:, :, -1]
        pointer[..., : x.size(-1)][write] = k
        # Center the 384 IDs so each integer is exact even in bfloat16.
        center = vocab.size(-1) // 2
        pointer[..., -1][write] = (input_ids - center).to(x.dtype)
        keys = pointer[..., : x.size(-1)][read]
        ids = pointer[..., -1][read].long() + center
        scores = _scores(q[:, None], keys[:, :, None], bias[:, -1:])
        return _copy_logits(vocab, scores.squeeze(1), ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(weights)
