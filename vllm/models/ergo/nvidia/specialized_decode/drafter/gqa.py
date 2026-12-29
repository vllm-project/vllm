# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K3's specialized GQA DSpark drafter with this package's collectives
(`comm.build`) and sharded Markov sampling (`markov.sample_sequential`)."""

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.ergo.nvidia.ops.fc1_mma_sync import FC1_MMA_SYNC_JIT, MMA_SYNC_ROWS
from vllm.models.ergo.nvidia.ops.small_m_tcgen05 import SMALL_M_TCGEN05_JIT
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import linears
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.comm import ROWS_CAP
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.gqa import (
    DRAFT_ARCH,
    SpecializedQwen3DSparkForCausalLM,
    SpecializedQwen3DSparkModel,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.model import (
    EMBED_ROWS,
    _prepared_embedding,
)

from . import comm, markov

__all__ = ["DRAFT_ARCH", "ErgoQwen3DSparkForCausalLM"]


def _is_unquantized(proj) -> bool:
    return (
        type(proj.quant_method) in (UnquantizedLinearMethod, linears.DraftLinearMethod)
        and proj.bias is None
    )


class SwigluGemm:
    """`silu(x @ gate^T) * (x @ up^T)` in one kernel, weight = [gate; up]."""

    # Largest size measured faster on B300; cuBLAS + SiLU wins at 512.
    MAX_ROWS = 448

    def __init__(self, weight: torch.Tensor, rows: range):
        """Compiles the kernels for every row count in `rows`."""
        n, k = weight.shape
        self.weight = weight
        self.sms = torch.cuda.get_device_properties(weight.device).multi_processor_count
        FC1_MMA_SYNC_JIT.warmup([m for m in rows if m <= MMA_SYNC_ROWS], n, k)
        SMALL_M_TCGEN05_JIT.warmup(
            [m for m in rows if MMA_SYNC_ROWS < m <= self.MAX_ROWS],
            n,
            k,
            self.sms,
            None,
            swiglu=True,
        )

    @staticmethod
    def supports(proj) -> bool:
        return (
            _is_unquantized(proj)
            and proj.weight.dtype == torch.bfloat16
            and proj.weight.shape == (4096, 8192)  # TP8; not measured elsewhere
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_empty(x.shape[0], self.weight.shape[0] // 2)
        if x.shape[0] <= MMA_SYNC_ROWS:
            FC1_MMA_SYNC_JIT(x, self.weight, out)
        else:
            SMALL_M_TCGEN05_JIT(x, self.weight, out, None, None, self.sms, swiglu=True)
        return out


class ErgoQwen3DSparkModel(SpecializedQwen3DSparkModel):
    """K3's drafter backbone with this package's fused kernels."""

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        drafter_comm = self._comm
        rows = input_ids.shape[0] if input_embeds is None else input_embeds.shape[0]
        first_norm = self.layers[0].input_layernorm
        embed = None
        if (
            drafter_comm is not None
            and input_embeds is None
            and not self.has_separate_mask_embedding
            and 1 <= rows <= min(EMBED_ROWS, ROWS_CAP)
            and first_norm.weight.dtype == torch.bfloat16
        ):
            if not self._embed:
                self._embed.append(_prepared_embedding(self, self._tp))
            embed = self._embed[0]
        if embed is not None:
            partial = torch.empty(
                (rows, embed.weight.shape[1]),
                dtype=embed.weight.dtype,
                device=input_ids.device,
            )
            embed.kernels[input_ids.dtype](
                input_ids, embed.weight, partial, embed.start, embed.vocab
            )
            out = drafter_comm.ar_norm(partial, None, first_norm, 0)
            assert out is not None, (tuple(partial.shape), partial.dtype)
            hidden, residual = out
        else:
            if input_embeds is None:
                input_embeds = self.embed_input_ids(input_ids)
            residual = input_embeds
            hidden = first_norm(input_embeds)
        for index, layer in enumerate(self.layers):
            if index > 0:
                hidden, residual = fused_allreduce_rms_norm(
                    hidden, residual, layer.input_layernorm
                )
            hidden = layer.self_attn(positions=positions, hidden_states=hidden)
            hidden, residual = fused_allreduce_rms_norm(
                hidden, residual, layer.post_attention_layernorm
            )
            swiglu = layer.mlp.swiglu_gemm
            if swiglu is None or not 1 <= rows <= swiglu.MAX_ROWS:
                hidden = layer.mlp(hidden)
            else:
                hidden, _ = layer.mlp.down_proj(swiglu(hidden))
        hidden, _ = fused_allreduce_rms_norm(hidden, residual, self.norm)
        return hidden


class ErgoQwen3DSparkForCausalLM(SpecializedQwen3DSparkForCausalLM):
    model_cls = ErgoQwen3DSparkModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._vllm_config = vllm_config

    def sample_sequential(self, speculator, num_reqs, head_hidden) -> bool:
        return markov.sample_sequential(speculator, self, num_reqs, head_hidden)

    def process_weights_after_loading(self) -> None:
        """K3's `_after_loading` with this package's collectives."""
        from vllm.distributed import get_tp_group
        from vllm.logger import init_logger

        Qwen3DSparkForCausalLM.process_weights_after_loading(self)
        backbone = self.model
        n = linears.install(backbone)
        weight = backbone._fused_kv_weight
        if weight is not None and backbone._fused_kv_bias is None:
            gemm = linears.DraftGemm(weight)
            if gemm.eligible:
                backbone._context_kv_gemm = gemm
                n += 1
        tp = get_tp_group()
        drafter_comm = comm.build(self, tp)
        if drafter_comm is not None:
            if hasattr(type(backbone.fc), "comm"):
                backbone.fc.comm = drafter_comm
            self._drafter_comm = drafter_comm
            backbone._comm, backbone._tp = drafter_comm, tp
        cfg = self._vllm_config
        spec = cfg.speculative_config
        prefill_only = (
            spec.prefill_context_kv_only or spec.prefill_skip_draft_verification
        )
        # One more than the draft tokens for drafts that don't sample from the anchor.
        step = spec.speculator_config.num_query_tokens
        rows = range(step, step * cfg.scheduler_config.max_num_seqs + 1, step)
        for layer in backbone.layers:
            gate_up = layer.mlp.gate_up_proj
            layer.mlp.swiglu_gemm = (
                SwigluGemm(gate_up.weight, rows)
                if not prefill_only and SwigluGemm.supports(gate_up)
                else None
            )
        init_logger(__name__).info_once(
            "Ergo GQA DSpark drafter: %d linears on DraftGemm, collectives %s",
            n,
            "mailbox" if drafter_comm is not None else "stock",
        )
