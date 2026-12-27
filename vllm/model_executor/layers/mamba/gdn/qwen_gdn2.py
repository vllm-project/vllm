# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference for the Qwen3.5 GDN-2 conversion."""

from collections.abc import Iterable

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.mamba.gdn.gdn2 import GatedDeltaNet2Attention
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


@triton.jit
def _gdn2_gates(
    X,
    A_LOG,
    BIAS,
    G,
    B,
    W,
    Z,
    WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < WIDTH
    # Packed order: Q, K, V, decay, erase, write, output gate.
    src = row * (7 * WIDTH) + 3 * WIDTH + col
    dst = row * WIDTH + col
    f = tl.load(X + src, mask, 0.0).to(tl.float32)
    f += tl.load(BIAS + col, mask, 0.0).to(tl.float32)
    a = tl.load(A_LOG + col // DIM, mask, 0.0).to(tl.float32)
    b = tl.load(X + src + WIDTH, mask, 0.0).to(tl.float32)
    w = tl.load(X + src + 2 * WIDTH, mask, 0.0).to(tl.float32)
    z = tl.load(X + src + 3 * WIDTH, mask, 0.0)
    # Match PyTorch expf and division near BF16 rounding boundaries.
    sp = tl.where(f > 20.0, f, tldevice.log1p(tldevice.exp(f)))
    tl.store(G + dst, -tldevice.exp(a) * sp, mask)
    tl.store(B + dst, tl.div_rn(1.0, 1.0 + tldevice.exp(-b)), mask)
    tl.store(W + dst, tl.div_rn(1.0, 1.0 + tldevice.exp(-w)), mask)
    tl.store(Z + dst, z, mask)


def fused_gdn2_gates(x: torch.Tensor, a_log: torch.Tensor, bias: torch.Tensor):
    tokens = x.size(0)
    width = bias.numel()
    shape = (tokens, a_log.numel(), width // a_log.numel())
    g = x.new_empty(shape, dtype=torch.float32)
    b, w, z = (x.new_empty(shape) for _ in range(3))
    if tokens:
        block = 128 if tokens <= 4 else 512
        _gdn2_gates[(tokens, triton.cdiv(width, block))](
            x,
            a_log,
            bias,
            g,
            b,
            w,
            z,
            width,
            shape[-1],
            block,
            num_warps=1 if block == 128 else 4,
        )
    return g, b, w, z


class QwenGDN2Core(GatedDeltaNet2Attention):
    def _should_chunk(
        self, m: GDNAttentionMetadata, offsets_cpu: torch.Tensor | None
    ) -> bool:
        if not super()._should_chunk(m, offsets_cpu):
            return False
        if m.num_prefills == 1:
            return True
        # Keep short prompts on scan even when batched with long prompts.
        # Chunk reductions can change BF16 greedy decisions on short sequences.
        if offsets_cpu is None:
            return False
        assert self.chunk_threshold is not None
        starts = offsets_cpu[m.num_decodes : m.num_decodes + m.num_prefills + 1]
        return int(starts.diff().min()) >= self.chunk_threshold


class QwenGDN2(nn.Module):
    def __init__(self, config: PreTrainedConfig, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        model = vllm_config.model_config
        mm = model.multimodal_config
        if (
            vllm_config.parallel_config.tensor_parallel_size != 1
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.cache_config.use_replayssm
            or vllm_config.speculative_config
            or vllm_config.quant_config
            or (mm and not mm.language_model_only)
        ):
            raise NotImplementedError(
                "Qwen3.5 GDN2 requires unquantized text-only inference "
                "with TP=1, no prefix caching, ReplaySSM or speculation."
            )
        self.hidden_size = config.hidden_size
        self.heads = config.linear_num_key_heads
        self.dim = config.linear_key_head_dim
        self.width = config.linear_conv_kernel_dim
        if (self.heads, self.dim) != (
            config.linear_num_value_heads,
            config.linear_value_head_dim,
        ):
            raise ValueError("Qwen GDN2 requires equal key and value head shapes")
        size = self.heads * self.dim
        # All seven projections consume the same hidden states and have equal width.
        self.in_proj = nn.Linear(self.hidden_size, 7 * size, bias=False)
        extra = vllm_config.additional_config
        threshold = (
            extra.get("gdn2_chunk_threshold") if isinstance(extra, dict) else None
        )
        if threshold is not None and type(threshold) is not int:
            raise ValueError("gdn2_chunk_threshold must be a positive integer")
        self.core = QwenGDN2Core(
            num_heads=self.heads,
            key_dim=self.dim,
            value_dim=self.dim,
            vllm_config=vllm_config,
            prefix=f"{prefix}.core",
            dtype=model.dtype,
            conv_kernel_size=self.width,
            chunk_threshold=threshold,
            normalize_qk=True,
        )
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.dt_bias = nn.Parameter(torch.empty(size))
        self.o_norm = RMSNormGated(
            self.dim, eps=config.rms_norm_eps, norm_before_gate=True, activation="silu"
        )
        self.o_proj = nn.Linear(size, self.hidden_size, bias=False)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def packed():
            groups = {
                "in_proj.weight": (
                    "query.weight",
                    "key.weight",
                    "value.weight",
                    "f_proj.weight",
                    "b_proj.weight",
                    "w_proj.weight",
                    "g_proj.weight",
                ),
                "core.conv1d.weight": (
                    "q_conv1d.weight",
                    "k_conv1d.weight",
                    "v_conv1d.weight",
                ),
            }
            targets = {n: dst for dst, names in groups.items() for n in names}
            parts = {}
            for name, weight in weights:
                if name not in targets:
                    yield name, weight
                    continue
                if name in parts:
                    raise ValueError(f"Duplicate GDN2 weight {name}")
                parts[name] = weight
            for target, names in groups.items():
                missing = set(names) - parts.keys()
                if missing:
                    raise ValueError(f"Missing GDN2 weights {missing}")
                yield target, torch.cat([parts[n] for n in names])

        return AutoWeightsLoader(self).load_weights(packed())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = (hidden_states.size(0), self.heads, self.dim)
        packed = self.in_proj(hidden_states)
        q, k, v = packed.chunk(7, dim=-1)[:3]
        g, b, w, z = fused_gdn2_gates(packed, self.A_log, self.dt_bias)
        y = self.core(q.view(shape), k.view(shape), v.view(shape), g, b, w)
        y = self.o_norm(y, z)
        return self.o_proj(y.flatten(1))
