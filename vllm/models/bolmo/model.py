# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native vLLM implementation of Bolmo-1B, Bolmo-7B, and Bwen-8B (`BolmoForCausalLM`).

Integrates the post-decode boundary dynamic-chunking architecture directly into vLLM V1:
  - Local Byte Encoder (`1` mLSTM block) and Local Byte Decoder (`4` mLSTM blocks) run
  on
    fused single-launch Triton kernels (`fused_mlstm_step_norm_gate` and
    `mlstm_sequence_scan`)
    paired with `GPUReverseTrie` subword expansion — zero external `xlstm` dependency
    and
    zero CPU dictionary loops.
  - Global Transformer Backbone (`16`, `32`, or `36` layers) uses vLLM's tensor-parallel
    `QKVParallelLinear`, `RowParallelLinear`, `MergedColumnParallelLinear`,
    `SiluAndMul`,
    and `ChunkClockAttention`, supporting `TP = 1, 2, 4, 8` out of the box.
  - Exact RMSNorm rounding parity: honors `config.norm_type == "qwen_rms"` (casting
  normalized
    activations to BF16 before affine weight multiplication, as in Bwen-8B / Qwen-3)
    versus
    `config.norm_type == "rms"` (multiplying in FP32 before casting, as in Bolmo-1B/7B /
    OLMo-2).
  - Seam-exact multi-slice chunked prefill: preserves the 1-byte lookahead boundary
  decision
    across arbitrary chunked-prefill slice boundaries via `pending_seam_byte[slot]`.

Public components
    BolmoForCausalLM
        vLLM causal LM implementing `DualClockModel` and returning
        `DynamicChunkModelState`
        from `get_model_state_cls()`.
        Example: `llm = LLM(model="/path/to/allenai__Bolmo-7B")`.
"""

import math
import os
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_dp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import is_pp_missing_parameter
from vllm.models.bolmo.configs import BolmoConfig
from vllm.models.bolmo.ops import (
    GPUReverseTrie,
    fused_mlstm_step_norm_gate,
    fused_sample_bolmo_byte,
    mlstm_sequence_scan,
    mlstm_varlen_sequence_scan,
)
from vllm.v1.core.chunk_clock_kv_manager import ChunkClockAttention
from vllm.v1.worker.gpu.dynamic_chunk.config import DynamicChunkConfig
from vllm.v1.worker.gpu.dynamic_chunk.ops import (
    fused_exact_rmsnorm,
    fused_qk_neox_rope,
)
from vllm.v1.worker.gpu.dynamic_chunk.protocol import (
    GlobalDecodeRunner,
    GlobalPrefillRunner,
)
from vllm.v1.worker.gpu.model_states.dynamic_chunk import DynamicChunkModelState


class _ExactRMSNorm(nn.Module):
    """RMSNorm preserving either OLMo-2 (`fp32_mul`) or Qwen-3 (`bf16_mul`) rounding."""

    def __init__(
        self, hidden_size: int, eps: float = 1e-6, qwen_rounding: bool = False
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.qwen_rounding = bool(qwen_rounding)
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_exact_rmsnorm(x, self.weight, self.eps, self.qwen_rounding)


def _sample_byte_and_boundary(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rng_step: torch.Tensor,
    bpe_end_id: int,
    boundary_offset: int,
    eos_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(clean_byte, is_boundary, is_eos)` from 520-way Bolmo logits via 1 fused
    Triton kernel.
    """
    return fused_sample_bolmo_byte(
        logits, temperatures, rng_step, bpe_end_id, boundary_offset, eos_id
    )


class _BolmoLocalMLSTMBlock(nn.Module):
    """Packed local mLSTM + SwiGLU block using fused Triton kernels."""

    def __init__(self, config: BolmoConfig) -> None:
        super().__init__()
        qwen_norm = config.norm_type == "qwen_rms"
        d_model = config.hidden_size
        self.num_heads = config.num_local_heads
        self.qk_dim = d_model // 2
        self.v_dim = d_model
        self.dh_qk = self.qk_dim // self.num_heads
        self.dh_v = self.v_dim // self.num_heads
        self.d_ff = config.local_intermediate_size
        self.norm_eps = config.rms_norm_eps

        self.pre_xlstm_layernorm = _ExactRMSNorm(
            d_model, config.rms_norm_eps, qwen_norm
        )
        self.pre_feedforward_layernorm = _ExactRMSNorm(
            d_model, config.rms_norm_eps, qwen_norm
        )

        proj_dim = 2 * self.qk_dim + 2 * self.v_dim + 2 * self.num_heads
        self.packed_proj = nn.Linear(d_model, proj_dim, bias=True)
        self.multihead_norm_weight = nn.Parameter(torch.ones(self.v_dim))
        self.out_proj = nn.Linear(self.v_dim, d_model, bias=False)

        self.gate_up_proj = nn.Linear(d_model, 2 * self.d_ff, bias=False)
        self.act_fn = SiluAndMul()
        self.down_proj = nn.Linear(self.d_ff, d_model, bias=False)

    def step(
        self,
        x: torch.Tensor,
        slot_ids: torch.Tensor,
        c_pool: torch.Tensor,
        n_pool: torch.Tensor,
        m_pool: torch.Tensor,
    ) -> torch.Tensor:
        valid = (slot_ids >= 0).unsqueeze(-1)
        proj = self.packed_proj(self.pre_xlstm_layernorm(x))
        hm = fused_mlstm_step_norm_gate(
            slot_ids=slot_ids,
            proj=proj,
            mat_c_pool=c_pool,
            vec_n_pool=n_pool,
            sca_m_pool=m_pool,
            norm_weight=self.multihead_norm_weight,
            num_heads=self.num_heads,
            dh_qk=self.dh_qk,
            dh_v=self.dh_v,
            norm_eps=self.norm_eps,
        )
        h = x + self.out_proj(hm)
        ff = self.down_proj(
            self.act_fn(self.gate_up_proj(self.pre_feedforward_layernorm(h)))
        )
        return torch.where(valid, h + ff, 0.0)

    def scan_sequence(
        self,
        x_seq: torch.Tensor,
        slot_id: int,
        c_pool: torch.Tensor,
        n_pool: torch.Tensor,
        m_pool: torch.Tensor,
        reset_first: bool,
    ) -> torch.Tensor:
        proj_seq = self.packed_proj(self.pre_xlstm_layernorm(x_seq))
        hm_seq = mlstm_sequence_scan(
            proj_seq=proj_seq,
            slot_id=slot_id,
            mat_c_pool=c_pool,
            vec_n_pool=n_pool,
            sca_m_pool=m_pool,
            norm_weight=self.multihead_norm_weight,
            num_heads=self.num_heads,
            dh_qk=self.dh_qk,
            dh_v=self.dh_v,
            reset_first_step=reset_first,
            norm_eps=self.norm_eps,
        )
        h = x_seq + self.out_proj(hm_seq)
        ff = self.down_proj(
            self.act_fn(self.gate_up_proj(self.pre_feedforward_layernorm(h)))
        )
        return h + ff

    def scan_varlen(
        self,
        x_cat: torch.Tensor,
        cu_seqlens: torch.Tensor,
        slot_ids: torch.Tensor,
        reset_flags: torch.Tensor,
        c_pool: torch.Tensor,
        n_pool: torch.Tensor,
        m_pool: torch.Tensor,
    ) -> torch.Tensor:
        proj_cat = self.packed_proj(self.pre_xlstm_layernorm(x_cat))
        hm_cat = mlstm_varlen_sequence_scan(
            proj_cat=proj_cat,
            cu_seqlens=cu_seqlens,
            slot_ids=slot_ids,
            reset_flags=reset_flags,
            mat_c_pool=c_pool,
            vec_n_pool=n_pool,
            sca_m_pool=m_pool,
            norm_weight=self.multihead_norm_weight,
            num_heads=self.num_heads,
            dh_qk=self.dh_qk,
            dh_v=self.dh_v,
            norm_eps=self.norm_eps,
        )
        h = x_cat + self.out_proj(hm_cat)
        ff = self.down_proj(
            self.act_fn(self.gate_up_proj(self.pre_feedforward_layernorm(h)))
        )
        return h + ff


class _BolmoGlobalLayer(nn.Module):
    """Tensor-parallel global Transformer layer for Bolmo architectures."""

    def __init__(
        self,
        config: BolmoConfig,
        layer_idx: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        chunk_clock_kv: bool,
        prefix: str,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.pre_norm = config.block_type != "reordered_norm"
        qwen_norm = config.norm_type == "qwen_rms"

        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = float(self.head_dim**-0.5)

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn.o_proj",
        )

        self.use_qk_norm = config.use_qk_norm
        self.use_head_qk_norm = config.use_head_qk_norm
        if self.use_qk_norm:
            if self.use_head_qk_norm:
                qn_dim, kn_dim = self.head_dim, self.head_dim
            else:
                qn_dim = self.q_size
                kn_dim = self.kv_size
            self.q_norm: _ExactRMSNorm | None = _ExactRMSNorm(
                qn_dim, config.rms_norm_eps, qwen_norm
            )
            self.k_norm: _ExactRMSNorm | None = _ExactRMSNorm(
                kn_dim, config.rms_norm_eps, qwen_norm
            )
        else:
            self.q_norm = None
            self.k_norm = None

        layer_type = (
            config.layer_types[layer_idx]
            if layer_idx < len(config.layer_types)
            else "full_attention"
        )
        sw = config.sliding_window if layer_type == "sliding_attention" else None
        self.sliding_window_tuple: tuple[int, int] | None = (
            (int(sw) - 1, 0) if sw is not None else None
        )

        self.attn = ChunkClockAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sw,
            chunk_clock_kv=chunk_clock_kv,
            prefix=f"{prefix}.self_attn.attn",
        )

        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp.gate_up_proj",
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp.down_proj",
        )

        if self.pre_norm:
            self.input_layernorm = _ExactRMSNorm(
                config.hidden_size, config.rms_norm_eps, qwen_norm
            )
            self.post_attention_layernorm = _ExactRMSNorm(
                config.hidden_size, config.rms_norm_eps, qwen_norm
            )
        else:
            self.post_attention_layernorm = _ExactRMSNorm(
                config.hidden_size, config.rms_norm_eps, qwen_norm
            )
            self.post_feedforward_layernorm = _ExactRMSNorm(
                config.hidden_size, config.rms_norm_eps, qwen_norm
            )

    def project_qkv_and_rope(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok = x.shape[0]
        attn_in = self.input_layernorm(x) if self.pre_norm else x
        qkv, _ = self.qkv_proj(attn_in)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.q_norm is not None and not self.use_head_qk_norm:
            q = self.q_norm(q)
            assert self.k_norm is not None
            k = self.k_norm(k)
        q = q.view(n_tok, self.num_heads, self.head_dim)
        k = k.view(n_tok, self.num_kv_heads, self.head_dim)
        v = v.view(n_tok, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None and self.use_head_qk_norm:
            q = self.q_norm(q)
            assert self.k_norm is not None
            k = self.k_norm(k)

        q, k = fused_qk_neox_rope(q, k, cos, sin, ro_half=self.head_dim // 2)
        return q, k, v.contiguous()

    def finish_layer(self, x: torch.Tensor, attn_ctx: torch.Tensor) -> torch.Tensor:
        n_tok = x.shape[0]
        attn_out, _ = self.o_proj(attn_ctx.reshape(n_tok, self.q_size))
        if self.pre_norm:
            h = x + attn_out
            gu, _ = self.gate_up_proj(self.post_attention_layernorm(h))
            mlp_out, _ = self.down_proj(self.act_fn(gu))
            return h + mlp_out
        h = x + self.post_attention_layernorm(attn_out)
        gu, _ = self.gate_up_proj(h)
        mlp_out, _ = self.down_proj(self.act_fn(gu))
        return h + self.post_feedforward_layernorm(mlp_out)


class BolmoForCausalLM(nn.Module):
    """Native vLLM dual-clock model for Bolmo-1B, Bolmo-7B, and Bwen-8B."""

    is_two_stage: bool = False

    @classmethod
    def get_model_state_cls(cls) -> type[DynamicChunkModelState]:
        return DynamicChunkModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        config: BolmoConfig = (
            vllm_config.model_config.hf_config  # type: ignore[assignment]
        )
        self.config = config
        self.dc_config = DynamicChunkConfig.from_vllm_config(vllm_config)
        self.dtype = vllm_config.model_config.dtype

        self.d_model = config.hidden_size
        self.num_global_layers = config.num_hidden_layers
        self.expected_boundary_prob = 0.21

        tok_cfg = config.tokenizer_config
        sp_tokens = list(
            tok_cfg.get(
                "special_tokens", ["<pad>", "<bos>", "<eos>", "<bpe_token_end>"]
            )
        )
        sp_first = bool(tok_cfg.get("special_tokens_first", True))
        offset = len(sp_tokens) if sp_first else 0
        self.pad_byte_id = int(tok_cfg.get("pad_token_id", config.pad_token_id))
        self.bos_byte_id = int(tok_cfg.get("bos_token_id", config.bos_token_id))
        self.eos_byte_id = int(tok_cfg.get("eos_token_id", config.eos_token_id))
        self.bpe_end_id = int(tok_cfg.get("bpe_token_end_id", 3))
        self.boundary_offset = offset + 256

        qwen_norm = config.norm_type == "qwen_rms"

        # Local Byte Encoder (always standard FP32-mul RMSNorm on post_last_block_norm
        # per Bolmo spec)
        self.byte_embedding = nn.Embedding(config.vocab_size, self.d_model)
        self.subword_embedding = (
            nn.Embedding(config.subword_vocab_size, self.d_model)
            if config.add_expanded_embeddings
            else None
        )
        self.enc_layers = nn.ModuleList(
            [
                _BolmoLocalMLSTMBlock(config)
                for _ in range(config.num_local_encoder_layers)
            ]
        )
        self.enc_post_norm = _ExactRMSNorm(
            self.d_model, config.local_rms_norm_eps, qwen_rounding=False
        )
        self.enc_out_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        self.bpred_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.bpred_k = nn.Linear(self.d_model, self.d_model, bias=False)

        # Global Chunk Transformer Backbone (TP-sharded)
        self.global_layers = self._build_global_layers(vllm_config, prefix)

        # Local Byte Decoder (initial_norm always standard FP32-mul RMSNorm per Bolmo
        # spec)
        self.dec_initial_norm = _ExactRMSNorm(
            self.d_model, config.local_rms_norm_eps, qwen_rounding=False
        )
        self.dec_in_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        self.dec_layers = nn.ModuleList(
            [
                _BolmoLocalMLSTMBlock(config)
                for _ in range(config.num_local_decoder_layers)
            ]
        )
        self.final_norm = _ExactRMSNorm(self.d_model, config.rms_norm_eps, qwen_norm)
        self.lm_head = nn.Linear(self.d_model, config.vocab_size, bias=False)

        # Precompute Global RoPE cos/sin table in FP32
        max_pos = max(
            config.max_position_embeddings,
            vllm_config.model_config.max_model_len,
            16384,
        )
        inv_freq = 1.0 / (
            config.rope_theta
            ** (
                torch.arange(0, config.head_dim, 2, dtype=torch.float32)
                / config.head_dim
            )
        )
        positions = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_table", emb.cos(), persistent=False)
        self.register_buffer("sin_table", emb.sin(), persistent=False)

        self.gpu_trie: GPUReverseTrie | None = None
        self.max_slots: int = 0
        self.sink_slot: int = 0

    def _build_global_layers(
        self, vllm_config: VllmConfig, prefix: str
    ) -> nn.ModuleList:
        return nn.ModuleList(
            [
                _BolmoGlobalLayer(
                    config=self.config,
                    layer_idx=i,
                    cache_config=vllm_config.cache_config,
                    quant_config=vllm_config.quant_config,
                    chunk_clock_kv=self.dc_config.chunk_clock_kv,
                    prefix=f"{prefix}.model.layers.{i}"
                    if prefix
                    else f"model.layers.{i}",
                )
                for i in range(self.config.num_hidden_layers)
            ]
        )

    def _resolve_subword_dir(self) -> str:
        orig_id = str(self.config.tokenizer_config.get("original_identifier", ""))
        if os.path.isdir(orig_id):
            return orig_id
        model_path = str(self.vllm_config.model_config.model)
        parent = os.path.dirname(os.path.abspath(model_path))
        candidate = os.path.join(parent, orig_id.replace("/", "__"))
        if os.path.isdir(candidate):
            return candidate
        return orig_id

    def allocate_slot_pools(self, max_slots: int, device: torch.device) -> None:
        self.max_slots = int(max_slots)
        self.sink_slot = self.max_slots
        n_pool = self.max_slots + 1

        nh = self.config.num_local_heads
        dh_qk = (self.d_model // 2) // nh
        dh_v = self.d_model // nh
        n_enc = self.config.num_local_encoder_layers
        n_dec = self.config.num_local_decoder_layers

        self.enc_c = torch.zeros(
            (n_enc, n_pool, nh, dh_qk, dh_v), device=device, dtype=torch.float32
        )
        self.enc_n = torch.zeros(
            (n_enc, n_pool, nh, dh_qk), device=device, dtype=torch.float32
        )
        self.enc_m = torch.zeros(
            (n_enc, n_pool, nh, 1), device=device, dtype=torch.float32
        )

        self.dec_c = torch.zeros(
            (n_dec, n_pool, nh, dh_qk, dh_v), device=device, dtype=torch.float32
        )
        self.dec_n = torch.zeros(
            (n_dec, n_pool, nh, dh_qk), device=device, dtype=torch.float32
        )
        self.dec_m = torch.zeros(
            (n_dec, n_pool, nh, 1), device=device, dtype=torch.float32
        )

        self.slot_last_h = torch.zeros(
            (n_pool, self.d_model), device=device, dtype=self.dtype
        )
        self.slot_patch_in = torch.zeros(
            (n_pool, self.d_model), device=device, dtype=self.dtype
        )
        self.slot_last_value = torch.zeros(
            (n_pool, self.d_model), device=device, dtype=self.dtype
        )
        self.slot_cur_byte = torch.zeros((n_pool,), device=device, dtype=torch.long)
        self.slot_pending_bound = torch.zeros(
            (n_pool,), device=device, dtype=torch.bool
        )
        self.rng_step = torch.zeros((1,), device=device, dtype=torch.int64)
        self.pending_seam_byte: dict[int, int] = {}

        if self.subword_embedding is not None and self.gpu_trie is None:
            tok_cfg = self.config.tokenizer_config
            self.gpu_trie = GPUReverseTrie.from_subword_tokenizer(
                subword_identifier=self._resolve_subword_dir(),
                special_tokens=list(
                    tok_cfg.get(
                        "special_tokens", ["<pad>", "<bos>", "<eos>", "<bpe_token_end>"]
                    )
                ),
                bos_token_id=self.bos_byte_id,
                eos_token_id=self.eos_byte_id,
                pad_token_id=self.pad_byte_id,
                bpe_token_end_id=self.bpe_end_id,
                special_tokens_first=bool(tok_cfg.get("special_tokens_first", True)),
                vocab_size=self.config.vocab_size,
                max_slots=n_pool,
                device=device,
            )

    def reset_slot(self, slot_id: int) -> None:
        self.enc_c[:, slot_id].zero_()
        self.enc_n[:, slot_id].zero_()
        self.enc_m[:, slot_id].zero_()
        self.dec_c[:, slot_id].zero_()
        self.dec_n[:, slot_id].zero_()
        self.dec_m[:, slot_id].zero_()
        self.slot_last_h[slot_id].zero_()
        self.slot_patch_in[slot_id].zero_()
        self.slot_last_value[slot_id].zero_()
        self.slot_cur_byte[slot_id].zero_()
        self.slot_pending_bound[slot_id].fill_(False)
        self.pending_seam_byte.pop(slot_id, None)
        if self.gpu_trie is not None:
            self.gpu_trie.reset_slot(slot_id)

    def prepare_decode_slots(self, slot_ids: Sequence[int], extra_steps: int) -> None:
        del slot_ids, extra_steps

    def _embed_bytes(
        self, byte_ids: torch.Tensor, exp_ids: torch.Tensor | None
    ) -> torch.Tensor:
        emb = self.byte_embedding(byte_ids)
        if self.subword_embedding is not None and exp_ids is not None:
            emb = emb + self.subword_embedding(exp_ids)
        return emb

    def _predict_prefill_boundaries(
        self, h_with_lookahead: torch.Tensor, is_first_slice: bool
    ) -> torch.Tensor:
        """Evaluate 1-byte lookahead cosine boundary mask over `[pre_len + 1, D]`."""
        q = F.normalize(self.bpred_q(h_with_lookahead[:-1]), dim=-1)
        k = F.normalize(self.bpred_k(h_with_lookahead[1:]), dim=-1)
        cos_sim = (q * k).sum(dim=-1)
        logprobs = torch.log1p(-cos_sim.float().clamp(max=1.0 - 1e-3)) - math.log(2.0)
        if is_first_slice and logprobs.numel() > 0:
            logprobs[0] = 0.0
        return logprobs > math.log(0.5)

    def prefill_batch(
        self,
        slot_ids: Sequence[int],
        byte_slices: Sequence[torch.Tensor],
        is_first_slices: Sequence[bool],
        is_last_slices: Sequence[bool],
        temperatures: Sequence[float],
        chunk_lens_pool: torch.Tensor,
        prefill_attn: GlobalPrefillRunner,
    ) -> tuple[list[int], list[int]]:
        device = chunk_lens_pool.device
        per_req: list[dict[str, Any]] = []
        patch_embs: list[torch.Tensor] = []
        pos_list: list[torch.Tensor] = []
        tok_sid_list: list[torch.Tensor] = []
        seqused_k_list: list[int] = []
        active_sids: list[int] = []
        cu_list: list[int] = [0]
        max_patches = 0
        max_seqlen_k = 0

        valid_items: list[dict[str, Any]] = []
        enc_x_list: list[torch.Tensor] = []
        la_x_list: list[torch.Tensor] = []
        enc_cu = [0]
        enc_sids: list[int] = []
        enc_resets: list[int] = []

        for sid_raw, raw_slice, is_first, is_last, temp in zip(
            slot_ids, byte_slices, is_first_slices, is_last_slices, temperatures
        ):
            sid = int(sid_raw)
            clean_slice = raw_slice.to(device=device, dtype=torch.long)
            clean_slice = torch.where(
                clean_slice >= self.boundary_offset,
                clean_slice - self.boundary_offset,
                clean_slice,
            )
            if is_first:
                self.reset_slot(sid)
                chunk_lens_pool[sid] = 0
                seq = clean_slice
            elif sid in self.pending_seam_byte:
                seam = torch.tensor(
                    [self.pending_seam_byte.pop(sid)], device=device, dtype=torch.long
                )
                seq = torch.cat([seam, clean_slice], dim=0)
            else:
                seq = clean_slice

            total_l = int(seq.numel())
            if total_l < 2:
                if not is_last and total_l == 1:
                    self.pending_seam_byte[sid] = int(seq[0].item())
                    per_req.append(
                        {"sid": sid, "skip": True, "is_last": False, "n_p": 0}
                    )
                    continue
                seq = seq.repeat(2)
                total_l = 2

            pre_len = total_l - 1
            if not is_last:
                self.pending_seam_byte[sid] = int(seq[-1].item())

            if self.gpu_trie is not None:
                if is_first:
                    exp_all = self.gpu_trie.expand_prefill(seq.unsqueeze(0)).squeeze(0)
                    self.gpu_trie.prime_slot_from_prompt(sid, seq[:pre_len])
                else:
                    exp_list = []
                    slot_1 = torch.tensor([sid], device=device, dtype=torch.int32)
                    for pos_i in range(pre_len):
                        exp_list.append(
                            self.gpu_trie.step_expand(slot_1, seq[pos_i : pos_i + 1])
                        )
                    ring_bak = self.gpu_trie.byte_ring[sid].clone()
                    len_bak = self.gpu_trie.ring_len[sid].clone()
                    exp_la = self.gpu_trie.step_expand(
                        slot_1, seq[pre_len : pre_len + 1]
                    )
                    self.gpu_trie.byte_ring[sid].copy_(ring_bak)
                    self.gpu_trie.ring_len[sid].copy_(len_bak)
                    exp_all = torch.cat(exp_list + [exp_la], dim=0)
            else:
                exp_all = None

            emb_all = self._embed_bytes(seq, exp_all)
            enc_x_list.append(emb_all[:pre_len])
            la_x_list.append(emb_all[pre_len : pre_len + 1])
            enc_cu.append(enc_cu[-1] + pre_len)
            enc_sids.append(sid)
            enc_resets.append(1 if is_first else 0)
            item_rec = {
                "sid": sid,
                "skip": False,
                "seq": seq,
                "pre_len": pre_len,
                "is_first": is_first,
                "is_last": is_last,
                "temp": float(temp),
                "v_idx": len(valid_items),
            }
            valid_items.append(item_rec)
            per_req.append(item_rec)

        if valid_items:
            enc_cu_t = torch.tensor(enc_cu, device=device, dtype=torch.int32)
            enc_sids_t = torch.tensor(enc_sids, device=device, dtype=torch.int32)
            enc_resets_t = torch.tensor(enc_resets, device=device, dtype=torch.int32)
            h_cat = torch.cat(enc_x_list, dim=0)
            for idx, blk in enumerate(self.enc_layers):
                h_cat = blk.scan_varlen(
                    h_cat,
                    enc_cu_t,
                    enc_sids_t,
                    enc_resets_t,
                    self.enc_c[idx],
                    self.enc_n[idx],
                    self.enc_m[idx],
                )
            h_cat_norm = self.enc_post_norm(h_cat)

            sids_l = enc_sids_t.long()
            c_bak = self.enc_c[:, sids_l].clone()
            n_bak = self.enc_n[:, sids_l].clone()
            m_bak = self.enc_m[:, sids_l].clone()
            h_la_all = torch.cat(la_x_list, dim=0)
            for idx, blk in enumerate(self.enc_layers):
                h_la_all = blk.step(
                    h_la_all,
                    enc_sids_t,
                    self.enc_c[idx],
                    self.enc_n[idx],
                    self.enc_m[idx],
                )
            self.enc_c[:, sids_l] = c_bak
            self.enc_n[:, sids_l] = n_bak
            self.enc_m[:, sids_l] = m_bak
            h_la_norm_all = self.enc_post_norm(h_la_all)

            for v_i, item_rec in enumerate(valid_items):
                sid = item_rec["sid"]
                a_b, b_b = enc_cu[v_i], enc_cu[v_i + 1]
                h_enc_norm = h_cat_norm[a_b:b_b]
                h_la_norm = h_la_norm_all[v_i : v_i + 1]
                self.slot_last_h[sid].copy_(h_enc_norm[-1])
                b_mask = self._predict_prefill_boundaries(
                    torch.cat([h_enc_norm, h_la_norm], dim=0),
                    is_first_slice=item_rec["is_first"],
                )
                patch_idx = torch.nonzero(b_mask, as_tuple=False).squeeze(-1)
                n_p = int(patch_idx.numel())
                start_chunk = int(chunk_lens_pool[sid].item())
                if n_p > 0:
                    end_chunk = start_chunk + n_p
                    patch_embs.append(self.enc_out_proj(h_enc_norm[patch_idx]))
                    pos_list.append(
                        torch.arange(
                            start_chunk, end_chunk, device=device, dtype=torch.long
                        )
                    )
                    tok_sid_list.append(
                        torch.full((n_p,), sid, device=device, dtype=torch.long)
                    )
                    seqused_k_list.append(end_chunk)
                    active_sids.append(sid)
                    cu_list.append(cu_list[-1] + n_p)
                    if n_p > max_patches:
                        max_patches = n_p
                    if end_chunk > max_seqlen_k:
                        max_seqlen_k = end_chunk
                chunk_lens_pool[sid] = start_chunk + n_p
                item_rec["h_enc_norm"] = h_enc_norm
                item_rec["b_mask"] = b_mask
                item_rec["n_p"] = n_p

        total_patches = cu_list[-1]
        if total_patches > 0:
            x_g_main: torch.Tensor | None = torch.cat(patch_embs, dim=0)
            pos_ids = torch.cat(pos_list, dim=0)
            tok_sids = torch.cat(tok_sid_list, dim=0)
            cu_seqlens = torch.tensor(cu_list, device=device, dtype=torch.int32)
            seqused_k = torch.tensor(seqused_k_list, device=device, dtype=torch.int32)
            active_sids_t: torch.Tensor | None = torch.tensor(
                active_sids, device=device, dtype=torch.long
            )
        else:
            x_g_main = None
            pos_ids = tok_sids = cu_seqlens = seqused_k = active_sids_t = None

        h_patch_all = self._run_global_stack_prefill(
            x_g=x_g_main,
            pos_ids=pos_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen_q=max_patches,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            active_sids=active_sids_t,
            token_sids=tok_sids,
            prefill_attn=prefill_attn,
        )

        dec_x_list: list[torch.Tensor] = []
        ne_cursor = 0
        for item in valid_items:
            sid = item["sid"]
            n_p = item["n_p"]
            h_enc_norm = item["h_enc_norm"]
            b_mask = item["b_mask"]
            pre_len = item["pre_len"]
            if n_p > 0 and h_patch_all is not None:
                a, b = cu_list[ne_cursor], cu_list[ne_cursor + 1]
                ne_cursor += 1
                h_p = h_patch_all[a:b]
                table = torch.cat([self.slot_last_value[sid : sid + 1], h_p], dim=0)
                csum = torch.cumsum(b_mask.long(), dim=0)
                depool = table[csum]
                self.slot_last_value[sid].copy_(h_p[-1])
            else:
                depool = self.slot_last_value[sid].unsqueeze(0).expand(pre_len, -1)
            dec_x_list.append(self.dec_in_proj(h_enc_norm) + depool)

        if valid_items:
            h_dec_cat = torch.cat(dec_x_list, dim=0)
            for idx, blk in enumerate(self.dec_layers):
                h_dec_cat = blk.scan_varlen(
                    h_dec_cat,
                    enc_cu_t,
                    enc_sids_t,
                    enc_resets_t,
                    self.dec_c[idx],
                    self.dec_n[idx],
                    self.dec_m[idx],
                )

        new_chunks_out: list[int] = []
        first_tokens_out: list[int] = []
        final_sids: list[tuple[int, int, float]] = []
        for req_idx, item in enumerate(per_req):
            if item["skip"]:
                new_chunks_out.append(0)
                first_tokens_out.append(-1)
                continue
            sid = item["sid"]
            n_p = item["n_p"]
            new_chunks_out.append(n_p)
            first_tokens_out.append(-1)
            if not item["is_last"]:
                continue
            end_pos = enc_cu[item["v_idx"] + 1]
            last_logits = self.lm_head(
                self.final_norm(h_dec_cat[end_pos - 1 : end_pos])
            )[0]
            forced_id = int(item["seq"][-1].item())
            is_bound = bool(
                (
                    last_logits[forced_id + self.boundary_offset]
                    > last_logits[forced_id]
                ).item()
            )
            self.slot_cur_byte[sid] = forced_id
            self.slot_pending_bound[sid] = is_bound
            final_sids.append((req_idx, sid, item["temp"]))

        hit_sids: list[int] = []
        hit_req_indices: list[int] = []
        hit_pos: list[int] = []
        hit_seqk: list[int] = []
        if final_sids:
            f_slots_t = torch.tensor(
                [s for _, s, _ in final_sids], device=device, dtype=torch.int32
            )
            hits_t = self.local_pre_step(f_slots_t)
            hits_cpu = hits_t.cpu().tolist()
            for (req_idx, sid, _), did_hit in zip(final_sids, hits_cpu):
                if did_hit:
                    c_idx = int(chunk_lens_pool[sid].item())
                    chunk_lens_pool[sid] = c_idx + 1
                    hit_sids.append(sid)
                    hit_req_indices.append(req_idx)
                    hit_pos.append(c_idx)
                    hit_seqk.append(c_idx + 1)

        if hit_sids:
            n_h = len(hit_sids)
            hit_sids_t: torch.Tensor | None = torch.tensor(
                hit_sids, device=device, dtype=torch.long
            )
            xg_hit: torch.Tensor | None = self.slot_patch_in[hit_sids_t]
            pos_hit: torch.Tensor | None = torch.tensor(
                hit_pos, device=device, dtype=torch.long
            )
            cu_hit: torch.Tensor | None = torch.arange(
                n_h + 1, device=device, dtype=torch.int32
            )
            seqk_hit: torch.Tensor | None = torch.tensor(
                hit_seqk, device=device, dtype=torch.int32
            )
            max_sk_hit = max(hit_seqk)
        else:
            xg_hit = pos_hit = cu_hit = seqk_hit = hit_sids_t = None
            max_sk_hit = 0

        h_hit_out = self._run_global_stack_prefill(
            x_g=xg_hit,
            pos_ids=pos_hit,
            cu_seqlens=cu_hit,
            max_seqlen_q=1,
            seqused_k=seqk_hit,
            max_seqlen_k=max_sk_hit,
            active_sids=hit_sids_t,
            token_sids=hit_sids_t,
            prefill_attn=prefill_attn,
        )
        if hit_sids and h_hit_out is not None:
            for row_i, (req_idx, sid) in enumerate(zip(hit_req_indices, hit_sids)):
                self.slot_last_value[sid].copy_(h_hit_out[row_i])
                new_chunks_out[req_idx] += 1

        if final_sids:
            f_slots_t = torch.tensor(
                [s for _, s, _ in final_sids], device=device, dtype=torch.int32
            )
            f_temps_t = torch.tensor(
                [t for _, _, t in final_sids], device=device, dtype=torch.float32
            )
            toks_f, _ = self.local_post_step(f_slots_t, f_temps_t)
            for (req_idx, _, _), tok_val in zip(final_sids, toks_f.cpu().tolist()):
                first_tokens_out[req_idx] = int(tok_val)

        return new_chunks_out, first_tokens_out

    def _run_global_stack_prefill(
        self,
        x_g: torch.Tensor | None,
        pos_ids: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
        max_seqlen_q: int,
        seqused_k: torch.Tensor | None,
        max_seqlen_k: int,
        active_sids: torch.Tensor | None,
        token_sids: torch.Tensor | None,
        prefill_attn: GlobalPrefillRunner,
    ) -> torch.Tensor | None:
        device = self.lm_head.weight.device
        dp_size = int(
            getattr(self.vllm_config.parallel_config, "data_parallel_size", 1)
        )
        dp_rank = int(
            getattr(self.vllm_config.parallel_config, "data_parallel_rank", 0)
        )
        sync_moe = bool(hasattr(self, "moe_layers") and dp_size > 1)
        local_n = 0 if x_g is None else int(x_g.shape[0])

        if not sync_moe:
            if local_n == 0:
                return None
            assert x_g is not None and pos_ids is not None and cu_seqlens is not None
            assert (
                seqused_k is not None
                and active_sids is not None
                and token_sids is not None
            )
            cos = self.cos_table[pos_ids]
            sin = self.sin_table[pos_ids]
            cur = x_g
            for l_idx, layer in enumerate(self.global_layers):
                q, k, v = layer.project_qkv_and_rope(cur, cos, sin)
                attn_ctx = prefill_attn(
                    l_idx,
                    q,
                    k,
                    v,
                    cu_seqlens,
                    max_seqlen_q,
                    seqused_k,
                    max_seqlen_k,
                    active_sids,
                    token_sids,
                    pos_ids,
                    layer.sliding_window_tuple,
                )
                cur = layer.finish_layer(cur, attn_ctx)
            out = self.dec_initial_norm(cur)
            if get_tensor_model_parallel_world_size() > 1:
                tp_grp = get_tp_group()
                out_src = out if tp_grp.rank_in_group == 0 else torch.zeros_like(out)
                out = tp_grp.all_reduce(out_src)
            return out

        counts = torch.zeros((dp_size,), dtype=torch.int32)
        counts[dp_rank] = local_n
        get_dp_group().cpu_all_reduce_(counts)
        if int(counts.sum().item()) == 0:
            return None

        dp_toks = torch.clamp(counts, min=1)
        if local_n > 0:
            assert x_g is not None and pos_ids is not None
            cur = x_g
            cos = self.cos_table[pos_ids]
            sin = self.sin_table[pos_ids]
            pad_mask = None
        else:
            cur = torch.zeros((1, self.d_model), device=device, dtype=self.dtype)
            z_pos = torch.zeros((1,), device=device, dtype=torch.long)
            cos = self.cos_table[z_pos]
            sin = self.sin_table[z_pos]
            pad_mask = torch.ones((1,), device=device, dtype=torch.bool)

        with set_forward_context(
            None,
            self.vllm_config,
            num_tokens=int(cur.shape[0]),
            num_tokens_across_dp=dp_toks,
            is_padding=pad_mask,
        ):
            for l_idx, layer in enumerate(self.global_layers):
                q, k, v = layer.project_qkv_and_rope(cur, cos, sin)
                if local_n > 0:
                    assert cu_seqlens is not None and seqused_k is not None
                    assert (
                        active_sids is not None
                        and token_sids is not None
                        and pos_ids is not None
                    )
                    attn_ctx = prefill_attn(
                        l_idx,
                        q,
                        k,
                        v,
                        cu_seqlens,
                        max_seqlen_q,
                        seqused_k,
                        max_seqlen_k,
                        active_sids,
                        token_sids,
                        pos_ids,
                        layer.sliding_window_tuple,
                    )
                else:
                    attn_ctx = torch.zeros_like(q)
                cur = layer.finish_layer(cur, attn_ctx)
        return self.dec_initial_norm(cur) if local_n > 0 else None

    def local_pre_step(self, slot_ids: torch.Tensor) -> torch.Tensor:
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), self.sink_slot)
        cur_bytes = torch.where(
            valid, self.slot_cur_byte[write_slots], torch.zeros_like(write_slots)
        )
        exp_ids = (
            self.gpu_trie.step_expand(slot_ids, cur_bytes)
            if self.gpu_trie is not None
            else None
        )
        h = self._embed_bytes(cur_bytes, exp_ids)
        for idx, blk in enumerate(self.enc_layers):
            h = blk.step(h, slot_ids, self.enc_c[idx], self.enc_n[idx], self.enc_m[idx])
        h_norm = self.enc_post_norm(h)
        b_mask = valid & self.slot_pending_bound[write_slots]
        patch_proj = self.enc_out_proj(h_norm)

        self.slot_last_h[write_slots] = h_norm
        b_slots = torch.where(b_mask, slot_ids.long(), self.sink_slot)
        self.slot_patch_in[b_slots] = patch_proj
        return b_mask

    def stage1_pre_step(self, slot_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(slot_ids, dtype=torch.bool)

    def global_step(
        self,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
        decode_attn: GlobalDecodeRunner,
    ) -> None:
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), self.sink_slot)
        x_g = torch.where(
            valid.unsqueeze(-1),
            self.slot_patch_in[write_slots],
            torch.zeros(
                (slot_ids.shape[0], self.d_model),
                device=slot_ids.device,
                dtype=self.dtype,
            ),
        )
        pos_clamped = positions.clamp(min=0, max=self.cos_table.shape[0] - 1).long()
        cos = self.cos_table[pos_clamped]
        sin = self.sin_table[pos_clamped]

        for l_idx, layer in enumerate(self.global_layers):
            q, k, v = layer.project_qkv_and_rope(x_g, cos, sin)
            attn_ctx = decode_attn(l_idx, q, k, v)
            x_g = layer.finish_layer(x_g, attn_ctx)

        val = self.dec_initial_norm(x_g)
        if get_tensor_model_parallel_world_size() > 1:
            tp_grp = get_tp_group()
            val_src = val if tp_grp.rank_in_group == 0 else torch.zeros_like(val)
            val = tp_grp.all_reduce(val_src)
        self.slot_last_value[write_slots] = val

    def stage1_post_step(self, slot_ids: torch.Tensor) -> None:
        del slot_ids

    def local_post_step(
        self,
        slot_ids: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = slot_ids >= 0
        write_slots = torch.where(valid, slot_ids.long(), self.sink_slot)
        h_in = (
            self.dec_in_proj(self.slot_last_h[write_slots])
            + self.slot_last_value[write_slots]
        )
        h_in = torch.where(valid.unsqueeze(-1), h_in, 0.0)
        h = h_in
        for idx, blk in enumerate(self.dec_layers):
            h = blk.step(h, slot_ids, self.dec_c[idx], self.dec_n[idx], self.dec_m[idx])
        logits = self.lm_head(self.final_norm(h))
        clean_byte, is_bound, is_eos = _sample_byte_and_boundary(
            logits,
            temperatures,
            self.rng_step,
            self.bpe_end_id,
            self.boundary_offset,
            self.eos_byte_id,
        )
        self.slot_cur_byte[write_slots] = torch.where(
            valid, clean_byte.long(), self.slot_cur_byte[write_slots]
        )
        self.slot_pending_bound[write_slots] = valid & is_bound
        return clean_byte, valid & is_eos

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.byte_embedding(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions, intermediate_tensors
        if inputs_embeds is not None:
            return inputs_embeds
        n = 1 if input_ids is None else max(1, int(input_ids.shape[0]))
        return torch.zeros(
            (n, self.d_model), device=self.lm_head.weight.device, dtype=self.dtype
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] == self.d_model:
            return self.lm_head(hidden_states)
        return torch.zeros(
            (hidden_states.shape[0], self.config.vocab_size),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load HuggingFace `BolmoForCausalLM` safetensors weights into packed & TP
        parameters.
        """
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()

        qk_dim = self.d_model // 2
        v_dim = self.d_model
        nh = self.config.num_local_heads
        local_proj_offsets: dict[str, tuple[int, int]] = {
            "q": (0, qk_dim),
            "k": (qk_dim, qk_dim),
            "v": (2 * qk_dim, v_dim),
            "ogate_preact": (2 * qk_dim + v_dim, v_dim),
            "igate_preact": (2 * qk_dim + 2 * v_dim, nh),
            "fgate_preact": (2 * qk_dim + 2 * v_dim + nh, nh),
        }

        # Zero packed_proj biases first because q/k/v/ogate have no bias in HF
        # checkpoints
        for tower in (self.enc_layers, self.dec_layers):
            for blk in tower:
                blk.packed_proj.bias.data.zero_()

        direct_map = {
            "model.local_encoder.byte_embedding.weight": "byte_embedding.weight",
            "model.local_encoder.subword_embedding.weight": "subword_embedding.weight",
            "model.local_encoder.post_last_block_norm.weight": "enc_post_norm.weight",
            "model.local_encoder.out_projection.weight": "enc_out_proj.weight",
            "model.local_encoder.out_projection.bias": "enc_out_proj.bias",
            "model.local_encoder.boundary_predictor_module.q_proj_layer.weight": (
                "bpred_q.weight"
            ),
            "model.local_encoder.boundary_predictor_module.k_proj_layer.weight": (
                "bpred_k.weight"
            ),
            "model.local_decoder.initial_norm.weight": "dec_initial_norm.weight",
            "model.local_decoder.in_projection.weight": "dec_in_proj.weight",
            "model.local_decoder.in_projection.bias": "dec_in_proj.bias",
            "model.norm.weight": "final_norm.weight",
            "lm_head.weight": "lm_head.weight",
        }

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()

        for name, w in weights:
            if name in direct_map:
                dst = direct_map[name]
                if dst in params_dict:
                    default_weight_loader(params_dict[dst], w)
                    loaded.add(dst)
                continue

            if name.startswith("model.local_encoder.layers.") or name.startswith(
                "model.local_decoder.layers."
            ):
                is_enc = name.startswith("model.local_encoder.")
                prefix_str = "enc_layers" if is_enc else "dec_layers"
                parts = name.split(".")
                l_idx = int(parts[3])
                sub = ".".join(parts[4:])

                if sub.startswith("xlstm."):
                    x_part = parts[5]
                    kind = parts[6]
                    if x_part in local_proj_offsets:
                        off, width = local_proj_offsets[x_part]
                        p_name = f"{prefix_str}.{l_idx}.packed_proj.{kind}"
                        params_dict[p_name].data[off : off + width].copy_(w)
                        loaded.add(p_name)
                    elif x_part == "multihead_norm" and kind == "weight":
                        p_name = f"{prefix_str}.{l_idx}.multihead_norm_weight"
                        default_weight_loader(params_dict[p_name], w)
                        loaded.add(p_name)
                    elif x_part == "out_proj":
                        p_name = f"{prefix_str}.{l_idx}.out_proj.{kind}"
                        default_weight_loader(params_dict[p_name], w)
                        loaded.add(p_name)
                elif sub == "mlp.gate_proj.weight":
                    p_name = f"{prefix_str}.{l_idx}.gate_up_proj.weight"
                    d_ff = self.config.local_intermediate_size
                    params_dict[p_name].data[:d_ff].copy_(w)
                    loaded.add(p_name)
                elif sub == "mlp.up_proj.weight":
                    p_name = f"{prefix_str}.{l_idx}.gate_up_proj.weight"
                    d_ff = self.config.local_intermediate_size
                    params_dict[p_name].data[d_ff:].copy_(w)
                    loaded.add(p_name)
                elif sub == "mlp.down_proj.weight":
                    p_name = f"{prefix_str}.{l_idx}.down_proj.weight"
                    default_weight_loader(params_dict[p_name], w)
                    loaded.add(p_name)
                elif sub in (
                    "pre_xlstm_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                ):
                    p_name = f"{prefix_str}.{l_idx}.{sub}"
                    default_weight_loader(params_dict[p_name], w)
                    loaded.add(p_name)
                continue

            if name.startswith("model.layers."):
                parts = name.split(".")
                l_idx = int(parts[2])
                rest = ".".join(parts[3:])
                g_prefix = f"global_layers.{l_idx}"

                if rest in (
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.q_proj.bias",
                    "self_attn.k_proj.bias",
                    "self_attn.v_proj.bias",
                ):
                    shard_id = rest.split(".")[1][0]  # 'q', 'k', or 'v'
                    kind = rest.split(".")[2]
                    param = params_dict[f"{g_prefix}.qkv_proj.{kind}"]
                    param.weight_loader(param, w, shard_id)
                    loaded.add(f"{g_prefix}.qkv_proj.{kind}")
                elif rest in ("self_attn.o_proj.weight", "self_attn.o_proj.bias"):
                    kind = rest.split(".")[2]
                    param = params_dict[f"{g_prefix}.o_proj.{kind}"]
                    param.weight_loader(param, w)
                    loaded.add(f"{g_prefix}.o_proj.{kind}")
                elif rest in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                    qk_name = rest.split(".")[1]
                    p_name = f"{g_prefix}.{qk_name}.weight"
                    if is_pp_missing_parameter(p_name, self):
                        continue
                    param = params_dict[p_name]
                    if self.config.use_head_qk_norm or tp_size == 1:
                        default_weight_loader(param, w)
                    else:
                        chunk = w.shape[0] // tp_size
                        param.data.copy_(w[tp_rank * chunk : (tp_rank + 1) * chunk])
                    loaded.add(p_name)
                elif rest == "mlp.gate_proj.weight":
                    param = params_dict[f"{g_prefix}.gate_up_proj.weight"]
                    param.weight_loader(param, w, 0)
                    loaded.add(f"{g_prefix}.gate_up_proj.weight")
                elif rest == "mlp.up_proj.weight":
                    param = params_dict[f"{g_prefix}.gate_up_proj.weight"]
                    param.weight_loader(param, w, 1)
                    loaded.add(f"{g_prefix}.gate_up_proj.weight")
                elif rest == "mlp.down_proj.weight":
                    param = params_dict[f"{g_prefix}.down_proj.weight"]
                    param.weight_loader(param, w)
                    loaded.add(f"{g_prefix}.down_proj.weight")
                elif rest in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "post_feedforward_layernorm.weight",
                ):
                    p_name = f"{g_prefix}.{rest}"
                    if p_name in params_dict:
                        default_weight_loader(params_dict[p_name], w)
                        loaded.add(p_name)

        return loaded
