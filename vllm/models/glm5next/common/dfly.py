# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash DFly2 draft model (`DFlyGlm53DraftModel`).

Implements the standalone DFly2 drafter released for GLM-5.3-Flash:
- Slot-0 MTP fusion injecting the target's final hidden state into the anchor.
- Delayed-mHC decoder layers (matching AngelSpec's `dsv41_mhc` / `DFlashDecoderLayer`)
  with NoPE sparse MLA reading the paired target layers' KV caches and kpool
  indexer picks, and MoE FFNs with SwiGLU clamping.
- Per-slot hidden-states correction combining TreeFlash's SwiGLU update with
  gated attentive correction over the paired source layer's context KV cache
  and the drafted block prefix.
"""

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mhc import (
    MHCPostOp,
    MHCPreDelayedOp,
    hc_expand,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

from .attention import Glm5NextMLAAttention
from .dfly_config import (
    _MAX_BLOCK_SLOTS,
    Glm5NextDFlyConfig,
    Glm5NextDFlySpeculatorConfig,
)
from .model import (
    _MHC_POST_MULT_VALUE,
    Glm5NextMLP,
    Glm5NextMoE,
)


def _sharded_head_weight_loader(
    param: nn.Parameter, loaded_weight: torch.Tensor
) -> None:
    """Load the local TP head slice along dim 0 into `param`."""
    tp_rank = get_tensor_model_parallel_rank()
    shard_size = param.shape[0]
    start = tp_rank * shard_size
    param.data.copy_(loaded_weight.narrow(0, start, shard_size))


class Glm5NextDFlyFusion(nn.Module):
    """Slot-0 MTP fusion: `anchor + gate * eh_proj([enorm(anchor); hnorm(h)])`."""

    def __init__(
        self,
        hidden_size: int,
        rms_norm_eps: float,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.enorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.hnorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden_size,
            hidden_size,
            bias=False,
            prefix=f"{prefix}.eh_proj",
            quant_config=quant_config,
        )
        self.gate = nn.Parameter(torch.zeros(hidden_size), requires_grad=False)

    def forward(
        self, anchors: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        fused, _ = self.eh_proj(
            torch.cat(
                (self.enorm(anchors), self.hnorm(target_hidden.to(anchors.dtype))), -1
            )
        )
        return anchors + self.gate.to(fused.dtype) * fused


class Glm5NextDFlyAttentiveCorrection(nn.Module):
    """NoPE MLA context attention + gated block-prefix attention per draft slot."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        tp_size = get_tensor_model_parallel_world_size()
        assert self.num_heads % tp_size == 0
        self.num_local_heads = self.num_heads // tp_size
        self.q_lora_rank = int(config.q_lora_rank)
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        assert self.qk_rope_head_dim == 0, "GLM-5.3 DFly attentive correction is NoPE"
        self.v_head_dim = int(config.v_head_dim)
        self.scaling = self.qk_nope_head_dim**-0.5

        self.q_in = ReplicatedLinear(
            2 * self.hidden_size,
            self.q_lora_rank,
            bias=False,
            prefix=f"{prefix}.q_in",
            quant_config=quant_config,
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_nope_head_dim,
            bias=False,
            prefix=f"{prefix}.q_b_proj",
            quant_config=quant_config,
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            prefix=f"{prefix}.kv_b_proj",
            quant_config=quant_config,
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            prefix=f"{prefix}.o_proj",
            quant_config=quant_config,
        )

        # Block-prefix projections (block_mode='gated', block_kv_in='hidden_embed').
        self.kv_in = ReplicatedLinear(
            2 * self.hidden_size,
            self.kv_lora_rank,
            bias=False,
            prefix=f"{prefix}.kv_in",
            quant_config=quant_config,
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.block_sink = nn.Parameter(
            torch.zeros(self.num_local_heads), requires_grad=False
        )
        self.block_sink.weight_loader = _sharded_head_weight_loader  # type: ignore[attr-defined]
        self.block_rel_bias = nn.Parameter(
            torch.zeros(self.num_local_heads, _MAX_BLOCK_SLOTS), requires_grad=False
        )
        self.block_rel_bias.weight_loader = _sharded_head_weight_loader  # type: ignore[attr-defined]
        self.block_gate = ColumnParallelLinear(
            2 * self.hidden_size,
            self.num_heads,
            bias=False,
            prefix=f"{prefix}.block_gate",
            quant_config=quant_config,
        )
        self.block_gate_bias = nn.Parameter(
            torch.zeros(self.num_local_heads, _MAX_BLOCK_SLOTS), requires_grad=False
        )
        self.block_gate_bias.weight_loader = _sharded_head_weight_loader  # type: ignore[attr-defined]

        self.mla_attn = MLAAttention(
            num_heads=self.num_local_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=0,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            use_sparse=True,
            indexer=None,
            topk_indices_buffer=topk_indices_buffer,
            shardq_eligible=False,
        )
        self.register_buffer(
            "_slot_back_offsets",
            torch.arange(_MAX_BLOCK_SLOTS, dtype=torch.long),
            persistent=False,
        )

    def _w_uk_t_and_w_uv(self) -> tuple[torch.Tensor, torch.Tensor]:
        for holder in (self.mla_attn, getattr(self.mla_attn, "impl", None)):
            if holder is None:
                continue
            w_uk_t = getattr(holder, "W_UK_T", None)
            w_uv = getattr(holder, "W_UV", None)
            if w_uk_t is not None and w_uv is not None:
                return w_uk_t, w_uv
        weight = self.kv_b_proj.weight.view(
            self.num_local_heads,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        )
        w_uk = weight[:, : self.qk_nope_head_dim, :]  # [H, P, L]
        w_uv = weight[:, self.qk_nope_head_dim :, :].transpose(1, 2)  # [H, L, V]
        return w_uk, w_uv

    def compute_block_key(self, inputs: torch.Tensor) -> torch.Tensor:
        """Project `[B, 2*D]` normalized `[h; e]` to `[B, kv_lora_rank]` latent."""
        latent, _ = self.kv_in(inputs)
        return self.kv_a_layernorm(latent)

    def _attend_block_gated(
        self,
        q_nope: torch.Tensor,
        block_keys: torch.Tensor,
        inputs: torch.Tensor,
        slot: int,
        w_uk_t: torch.Tensor,
        w_uv: torch.Tensor,
    ) -> torch.Tensor:
        """Gated causal attention over block slots `0..slot`, returned as `[B, H*V]`."""
        batch = q_nope.shape[0]
        # q_nope: [B, H, P], w_uk_t: [H, P, L] -> q_latent: [B, H, L]
        q_latent = torch.bmm(q_nope.transpose(0, 1), w_uk_t).transpose(0, 1)
        keys = block_keys[:, : slot + 1]  # [B, slot+1, L]
        logits = (
            torch.einsum("bhl,bkl->bhk", q_latent.float(), keys.float()) * self.scaling
        )
        # Distance back from `slot`: [slot, slot-1, ..., 0].
        back = slot - self._slot_back_offsets[: slot + 1]
        logits = logits + self.block_rel_bias.float()[:, back].unsqueeze(0)
        total = torch.logaddexp(
            torch.logsumexp(logits, dim=-1, keepdim=True),
            self.block_sink.float().view(1, -1, 1),
        )
        read = torch.einsum("bhk,bkl->bhl", torch.exp(logits - total), keys.float())
        gate_proj, _ = self.block_gate(inputs)
        gate = torch.tanh(
            gate_proj.float() + self.block_gate_bias.float()[:, slot].unsqueeze(0)
        )
        read_gated = (read * gate.unsqueeze(-1)).to(w_uv.dtype)
        # [B, H, L] x [H, L, V] -> [B, H, V] -> [B, H*V]
        block_out = torch.bmm(read_gated.transpose(0, 1), w_uv).transpose(0, 1)
        return block_out.reshape(batch, self.num_local_heads * self.v_head_dim)

    def forward_slot(
        self,
        inputs: torch.Tensor,
        block_keys: torch.Tensor,
        slot: int,
        ctx_alive: torch.Tensor,
    ) -> torch.Tensor:
        """Compute context + gated-block attentive correction for one block slot."""
        batch = inputs.shape[0]
        block_keys[:, slot].copy_(self.compute_block_key(inputs))

        q_c, _ = self.q_in(inputs)
        q_c = self.q_a_layernorm(q_c)
        q, _ = self.q_b_proj(q_c)
        q = q.view(batch, self.num_local_heads, self.qk_nope_head_dim)

        # Context attention over the target source layer's KV cache (read-only:
        # kv_sharing_target_layer_name stays set on self.mla_attn).
        self.mla_attn.impl.record_logical_topk_ready()  # type: ignore[attr-defined]
        dummy_kv_c = q.new_empty((batch, self.kv_lora_rank))
        dummy_k_pe = q.new_empty((batch, 1, 0))
        ctx_out = self.mla_attn(
            q,
            dummy_kv_c,
            dummy_k_pe,
            output_shape=(batch, self.num_local_heads * self.v_head_dim),
        )
        ctx_out = torch.where(
            ctx_alive.unsqueeze(-1), ctx_out, torch.zeros_like(ctx_out)
        )

        w_uk_t, w_uv = self._w_uk_t_and_w_uv()
        block_out = self._attend_block_gated(q, block_keys, inputs, slot, w_uk_t, w_uv)
        out, _ = self.o_proj(ctx_out + block_out)
        return out


class Glm5NextDFlyHiddenCorrection(nn.Module):
    """Per-slot SwiGLU + attentive hidden-states correction."""

    def __init__(
        self,
        config: Any,
        dfly_config: Glm5NextDFlyConfig,
        vllm_config: VllmConfig,
        prefix: str,
        acorr_topk_indices: torch.Tensor,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        d = int(config.hidden_size)
        intermediate = dfly_config.hidden_correction_intermediate_size
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            quant_config=quant_config,
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            d,
            bias=False,
            prefix=f"{prefix}.down_proj",
            quant_config=quant_config,
        )
        self.attention = Glm5NextDFlyAttentiveCorrection(
            config=config,
            vllm_config=vllm_config,
            prefix=f"{prefix}.attention",
            topk_indices_buffer=acorr_topk_indices,
            quant_config=quant_config,
        )

    def _normalize_inputs(
        self, hidden: torch.Tensor, prev_embed: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat(
            (
                self.hidden_norm(hidden),
                self.embed_norm(prev_embed.to(hidden.dtype)),
            ),
            dim=-1,
        )

    def write_slot0_block_key(
        self,
        hidden0: torch.Tensor,
        anchor_embed: torch.Tensor,
        block_keys: torch.Tensor,
    ) -> None:
        """Populate slot 0's block key from `[norm(h_0); norm(E(x_a))]`."""
        inputs = self._normalize_inputs(hidden0, anchor_embed)
        block_keys[:, 0].copy_(self.attention.compute_block_key(inputs))

    def forward_slot(
        self,
        hidden: torch.Tensor,
        prev_embed: torch.Tensor,
        block_keys: torch.Tensor,
        slot: int,
        ctx_alive: torch.Tensor,
    ) -> torch.Tensor:
        inputs = self._normalize_inputs(hidden, prev_embed)
        gate_up, _ = self.gate_up_proj(inputs)
        delta, _ = self.down_proj(self.act(gate_up))
        attn_delta = self.attention.forward_slot(inputs, block_keys, slot, ctx_alive)
        return hidden + delta + attn_delta


class Glm5NextDFlyDecoderLayer(nn.Module):
    """Delayed-mHC decoder layer matching AngelSpec's `DFlashDecoderLayer`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Any,
        layer_idx: int,
        prefix: str,
        topk_indices_buffer: torch.Tensor,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = int(config.hidden_size)
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.hc_mult = int(config.hc_mult)
        self.hc_eps = float(config.hc_eps)
        self.hc_sinkhorn_iters = int(config.hc_sinkhorn_iters)
        self.hc_post_mult_value = _MHC_POST_MULT_VALUE

        self.self_attn = Glm5NextMLAAttention(
            vllm_config=vllm_config,
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            skip_rope=True,
            shardq_eligible=False,
            external_topk=True,
        )

        mlp_layer_types = getattr(config, "mlp_layer_types", None) or []
        mlp_type = (
            mlp_layer_types[layer_idx] if layer_idx < len(mlp_layer_types) else "sparse"
        )
        if getattr(config, "n_routed_experts", None) and mlp_type == "sparse":
            # Keep the draft shared expert as a separate MLP: (1) DFly draft
            # checkpoints use `shared_expert_swiglu_clamp=False` while routed
            # experts clamp, and (2) AITER fused shared-expert metadata is a
            # process-wide singleton keyed to the target's expert count.
            self.mlp: nn.Module = Glm5NextMoE(
                config=config,
                parallel_config=vllm_config.parallel_config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                allow_fused_shared_experts=False,
            )
            if (
                not getattr(config, "shared_expert_swiglu_clamp", True)
                and self.mlp.shared_experts is not None
            ):
                self.mlp.shared_experts.swiglu_limit = None
                self.mlp.shared_experts.act_fn = SiluAndMul()
        else:
            self.mlp = Glm5NextMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                swiglu_limit=getattr(config, "swiglu_limit", None),
            )

        self.input_layernorm = RMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(self.hidden_size, eps=self.rms_norm_eps)

        mix = (2 + self.hc_mult) * self.hc_mult
        width = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix, width, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix, width, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

        self.mhc_pre_delayed_op = MHCPreDelayedOp()
        self.mhc_post_op = MHCPostOp()

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        pre_mix: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one delayed-mHC layer; returns `(updated_residual, next_pre_mix)`."""
        residual, attn_post, attn_comb, attn_in, attn_pre = self.mhc_pre_delayed_op(
            residual=residual,
            fn=self.hc_attn_fn,
            hc_scale=self.hc_attn_scale,
            hc_base=self.hc_attn_base,
            rms_eps=self.rms_norm_eps,
            hc_pre_eps=self.hc_eps,
            hc_sinkhorn_eps=self.hc_eps,
            hc_post_mult_value=self.hc_post_mult_value,
            sinkhorn_repeat=self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=self.input_layernorm.weight.data,
            norm_eps=self.input_layernorm.variance_epsilon,
        )
        attn_out = self.self_attn(hidden_states=attn_in, positions=positions)
        residual, ffn_post, ffn_comb, ffn_in, ffn_pre = self.mhc_pre_delayed_op(
            residual=residual,
            fn=self.hc_ffn_fn,
            hc_scale=self.hc_ffn_scale,
            hc_base=self.hc_ffn_base,
            rms_eps=self.rms_norm_eps,
            hc_pre_eps=self.hc_eps,
            hc_sinkhorn_eps=self.hc_eps,
            hc_post_mult_value=self.hc_post_mult_value,
            sinkhorn_repeat=self.hc_sinkhorn_iters,
            pre_mix=attn_pre,
            norm_weight=self.post_attention_layernorm.weight.data,
            norm_eps=self.post_attention_layernorm.variance_epsilon,
            sublayer_out=attn_out,
            post_layer_mix=attn_post,
            comb_res_mix=attn_comb,
        )
        ffn_out = self.mlp(ffn_in)
        residual = self.mhc_post_op(ffn_out, residual, ffn_post, ffn_comb)
        return residual, ffn_pre


class Glm5NextDFlyModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None
        config = deepcopy(spec.draft_model_config.hf_text_config)
        dfly_config = Glm5NextDFlyConfig.from_hf_config(config)
        self.config = config
        self.dfly_config = dfly_config
        self.query_width = spec.num_speculative_tokens + 1
        self.hc_mult = int(config.hc_mult)

        target_text = (
            spec.target_model_config.hf_text_config
            if spec.target_model_config is not None
            else vllm_config.model_config.hf_text_config
        )
        target_kpool = int(getattr(target_text, "index_kpool", 1) or 1)
        self.target_history_width = dfly_config.target_index_topk + target_kpool - 1
        self.backbone_topk_width = round_up(
            self.target_history_width
            + dfly_config.context_local_window
            + self.query_width,
            128,
        )
        # Match `config.index_topk` so sparse attention backends allocate
        # identically sized top-k buffers for backbone and attentive correction.
        self.acorr_topk_width = self.backbone_topk_width
        config.index_topk = self.backbone_topk_width

        quant_config = vllm_config.quant_config
        self.quant_config = quant_config

        self.embed_tokens: VocabParallelEmbedding | None = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )

        max_rows = vllm_config.scheduler_config.max_num_batched_tokens
        max_reqs = vllm_config.scheduler_config.max_num_seqs
        self.register_buffer(
            "topk_indices",
            torch.full(
                (config.num_hidden_layers, max_rows, self.backbone_topk_width),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "acorr_topk_indices",
            torch.full(
                (max_reqs, self.acorr_topk_width),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )

        self.layers = nn.ModuleList(
            [
                Glm5NextDFlyDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    layer_idx=i,
                    prefix=f"{prefix}.layers.{i}",
                    topk_indices_buffer=self.topk_indices[i],
                    quant_config=quant_config,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mtp_fusion = Glm5NextDFlyFusion(
            hidden_size=config.hidden_size,
            rms_norm_eps=config.rms_norm_eps,
            prefix=f"{prefix}.mtp_fusion",
            quant_config=quant_config,
        )
        self.hidden_correction = Glm5NextDFlyHiddenCorrection(
            config=config,
            dfly_config=dfly_config,
            vllm_config=vllm_config,
            prefix=f"{prefix}.hidden_correction",
            acorr_topk_indices=self.acorr_topk_indices,
            quant_config=quant_config,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert self.embed_tokens is not None, "DFly embedding is not bound"
            inputs_embeds = self.embed_tokens(input_ids)
        residual = hc_expand(inputs_embeds, self.hc_mult)
        pre_mix: torch.Tensor | None = None
        for layer in self.layers:
            residual, pre_mix = layer(positions, residual, pre_mix)
        assert pre_mix is not None
        collapsed = (
            (pre_mix.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype)
        )
        return self.final_norm(collapsed)


class Glm5NextDFlyForCausalLM(nn.Module):
    speculator_config_class = Glm5NextDFlySpeculatorConfig
    has_own_lm_head = False
    draft_id_to_target_id = None
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if not current_platform.is_cuda_alike():
            raise NotImplementedError("GLM-5.3 DFly requires CUDA or ROCm")
        self.model = Glm5NextDFlyModel(vllm_config, maybe_prefix(prefix, "model"))
        self.config = self.model.config
        self.dfly_config = self.model.dfly_config
        self.has_own_embed_tokens = False
        self.lm_head: ParallelLMHead | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True
        self.use_mega_moe = any(
            isinstance(layer.mlp, Glm5NextMoE) and layer.mlp.use_mega_moe
            for layer in self.model.layers
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.model.embed_tokens is not None, "DFly embedding is not bound"
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def apply_hidden_correction(
        self,
        hidden: torch.Tensor,
        prev_embed: torch.Tensor,
        block_keys: torch.Tensor,
        slot: int,
        ctx_alive: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.hidden_correction.forward_slot(
            hidden, prev_embed, block_keys, slot, ctx_alive
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing top tokens"
            )
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def get_backbone_kv_cache_layer_names(self) -> list[str]:
        return [
            layer.self_attn.mla_attn.mla_attn.layer_name for layer in self.model.layers
        ]

    def get_acorr_kv_cache_layer_name(self) -> str:
        return self.model.hidden_correction.attention.mla_attn.layer_name

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [
            *self.get_backbone_kv_cache_layer_names(),
            self.get_acorr_kv_cache_layer_name(),
        ]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
            (".fused_qkv_a_proj", ".q_a_proj", 0),
            (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
        ]
        expert_params_mapping: list[tuple[str, str, int, str]] = []
        if getattr(self.config, "n_routed_experts", None):
            expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=self.config.n_routed_experts,
                routed_experts_prefix="" if self.use_mega_moe else "routed_experts",
            )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        seen_embed = False

        for name, loaded_weight in weights:
            if name == "model.embed_tokens.weight":
                seen_embed = True
            if name.startswith("confidence_head.") or name.startswith(
                "model.confidence_head."
            ):
                continue
            if self.use_mega_moe and ".shared_experts." in name:
                mlp = self.get_submodule(name.partition(".shared_experts.")[0])
                loaded_params.add(
                    mlp.experts.load_shared_expert_weight(name, loaded_weight)
                )
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "mlp.experts." in name and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                if param_name == ".fused_qkv_a_proj" and name_mapped not in params_dict:
                    continue
                param = params_dict[name_mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name_mapped)
                break
            else:
                is_expert_weight = False
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    success = param.weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        expert_id=expert_id,
                        shard_id=expert_shard_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                        break
                else:
                    if is_expert_weight:
                        continue
                    if name not in params_dict:
                        raise ValueError(
                            f"Unexpected GLM-5.3 DFly weight {name!r}, "
                            f"shape={tuple(loaded_weight.shape)}"
                        )
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)

        self.has_own_embed_tokens = seen_embed
        if not self.has_own_embed_tokens:
            self.model.embed_tokens = None
        return loaded_params

    def process_weights_after_loading(self) -> None:
        for layer in self.model.layers:
            if isinstance(layer.mlp, Glm5NextMoE):
                layer.mlp.finalize_mega_moe_weights()
