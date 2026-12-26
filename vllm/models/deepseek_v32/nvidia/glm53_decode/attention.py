# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rotary sparse MLA for GLM-5.3's small FULL decode graphs."""

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_transfer_kv_layer,
)
from vllm.model_executor.layers.sparse_attn_indexer import sparse_attn_indexer
from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q
from vllm.models.glm5next.nvidia.specialized_decode.dsa_attention import head_gemv
from vllm.models.glm5next.nvidia.specialized_decode.gemm import Projection
from vllm.models.glm5next.nvidia.specialized_decode.shared_expert import (
    uses_ue8m0_activation,
)
from vllm.platforms import current_platform

from .fp8 import DecodeWeights, Fp8DecodeProjection, block_fp8_params
from .gemv import absorb_query

PROJECTION_TOKENS = range(1, 9)


class Glm53DsaDecode:
    def __init__(self, attention):
        self.attn = attention
        self.w_uv = attention.W_UV.contiguous()
        copies = [(attention.W_UV, self.w_uv)]
        self.projections = {}
        modules = [attention.fused_qkv_a_proj, attention.q_b_proj, attention.o_proj]
        if attention.indexer is not None:
            modules.append(attention.indexer.wq_b)
            wk = attention.indexer.wk_weights_proj
            if wk.weight.dtype == torch.bfloat16 and wk.weight.is_contiguous():
                self.projections[wk] = Projection(wk.weight)
        for module in modules:
            params = block_fp8_params(module)
            if params is not None:
                stage = Fp8DecodeProjection(*params, uses_ue8m0_activation(module))
                stage.prepare(PROJECTION_TOKENS)
                self.projections[module] = stage
                copies.extend(((params[0], stage.weight), (params[1], stage.scale)))
        self.decode_weights = DecodeWeights(*copies)

    def _project(self, module, x):
        stage = self.projections.get(module)
        if stage is not None and x.is_contiguous() and stage.supports(x.shape[0]):
            return stage(x)
        return module(x)[0]

    def __call__(self, positions, x):
        attn = self.attn
        metadata, _, _, _ = get_attention_context(attn.layer_name)
        if metadata is None or attn._use_sparse_mha(metadata):
            return attn(positions=positions, hidden_states=x)

        indexer = None if attn.skip_topk else attn.indexer
        qkv = self._project(attn.fused_qkv_a_proj, x)
        q_c, kv_c, k_pe = qkv.split(
            [attn.q_lora_rank, attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1
        )
        output = x.new_empty((x.shape[0], attn.num_local_heads * attn.v_head_dim))
        slots = get_forward_context().slot_mapping
        assert isinstance(slots, dict)
        mla_slot = slots.get(attn.layer_name)
        mla_rope = attn.rotary_emb.cos_sin_cache
        attn.impl.prepare_for_batch(metadata)

        if indexer is None:
            index_k = index_weights = index_rope = index_slot = index_cache = None
            norm_w = norm_bias = None
            norm_eps = 1e-6
            shuffled = False
        else:
            kw = self._project(indexer.wk_weights_proj, x)
            index_k = kw[:, : indexer.head_dim]
            index_weights = kw[:, indexer.head_dim :]
            index_rope = attn.indexer_rope_emb.cos_sin_cache
            norm_w = indexer.k_norm.weight
            norm_bias = indexer.k_norm.bias
            norm_eps = indexer.k_norm.eps
            index_slot = slots.get(indexer.k_cache.prefix)
            index_cache = indexer.k_cache.kv_cache
            shuffled = indexer.k_cache.uses_shuffled_layout

        kv_c_out, k_pe_out = torch.empty_like(kv_c), torch.empty_like(k_pe)
        hisparse = attn.hisparse_cache is not None
        q_c = fused_norm_rope(
            positions,
            q_c,
            attn.q_a_layernorm.weight,
            attn.q_a_layernorm.variance_epsilon,
            kv_c,
            attn.kv_a_layernorm.weight,
            attn.kv_a_layernorm.variance_epsilon,
            k_pe,
            mla_rope,
            index_k,
            norm_w,
            norm_bias,
            norm_eps,
            index_rope,
            attn.topk_indices_buffer,
            slot_mapping=mla_slot,
            indexer_slot_mapping=index_slot,
            indexer_k_cache=index_cache,
            indexer_cache_shuffled=shuffled,
            mla_kv_cache=None if hisparse else attn.kv_cache,
            mla_kv_cache_dtype=attn.kv_cache_dtype,
            mla_k_scale=attn._k_scale,
            has_indexer=indexer is not None,
            index_rope_interleave=attn._index_rope_interleave,
            kv_c_out=kv_c_out,
            k_pe_out=k_pe_out,
            skip_scale=attn._k_scale_float == 1.0,
        )
        if hisparse and mla_slot is not None:
            attn.update_kv_cache(
                kv_c_out,
                k_pe_out,
                attn.kv_cache,
                mla_slot,
                metadata,
                attn.kv_cache_dtype,
                attn._k_scale,
            )
        q = self._project(attn.q_b_proj, q_c).view(
            -1, attn.num_local_heads, attn.qk_head_dim
        )
        q_nope, q_pe = q.split([attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
        weight = attn.W_UK_T
        if q.shape[0] in (1, 2, 3, 4, 6) and weight.stride(-1) == 1:
            ql_nope = absorb_query(q_nope, weight)
        else:
            ql_nope = torch.bmm(q_nope.transpose(0, 1), weight).transpose(0, 1)

        if indexer is None:
            index_q = None
            softmax_scale = head_scale = 0.0
        else:
            index_q = self._project(indexer.wq_b, q_c).view(
                -1, indexer.n_head, indexer.head_dim
            )
            softmax_scale = indexer.softmax_scale
            head_scale = indexer.n_head**-0.5
        index_q, index_weights, mqa_q = fused_q(
            positions,
            q_pe,
            mla_rope,
            index_q,
            index_rope,
            ql_nope,
            attn._q_scale,
            index_weights,
            softmax_scale,
            head_scale,
            has_indexer=indexer is not None,
            index_rope_interleave=attn._index_rope_interleave,
            quantize_mqa=attn._fp8_query,
        )
        self._attend(
            indexer,
            q_c,
            index_q,
            index_weights,
            ql_nope,
            mqa_q,
            output,
            attn.layer_name,
        )
        return self._project(attn.o_proj, output)

    @eager_break_during_capture
    @maybe_transfer_kv_layer
    def _attend(
        self, indexer, q_c, index_q, index_weights, ql_nope, mqa_q, output, layer_name
    ):
        attn = self.attn
        if indexer is not None:
            sparse_attn_indexer(
                q_c,
                indexer.k_cache.prefix,
                indexer.k_cache.kv_cache,
                index_q,
                None,
                None,
                index_weights,
                indexer.quant_block_size,
                indexer.scale_fmt,
                indexer.topk_tokens,
                indexer.head_dim,
                indexer.max_model_len,
                indexer.max_total_seq_len,
                attn.topk_indices_buffer,
                skip_k_cache_insert=True,
                use_pcp=False,
                pcp_shard_decode_requests=attn.pcp_shard_decode_requests,
                dense_mha_metadata_layer_name=attn._dense_mha_metadata_layer_name,
                cp_kv_cache_interleave_size=(
                    attn._vllm_config.parallel_config.cp_kv_cache_interleave_size
                ),
                skip_topk_buffer_clear=True,
                topk_backend=indexer.indexer_op.topk_backend,
                logits_dtype=indexer.indexer_op.logits_dtype,
            )
        attn.impl.record_logical_topk_ready()
        metadata, _, kv_cache, _ = get_attention_context(layer_name)
        attn.impl.prepare_for_batch(metadata)
        tokens = metadata.num_actual_tokens
        if tokens == 0:
            output.zero_()
            return
        if attn._fp8_kv_needs_view:
            kv_cache = kv_cache.view(current_platform.fp8_dtype())
        query = mqa_q[:tokens]
        if not attn._fp8_query:
            query = (ql_nope[:tokens], query)
        value, _ = attn.impl.forward_mqa(query, kv_cache, metadata, attn)
        value = value.view(tokens, attn.num_local_heads, attn.kv_lora_rank)
        out = output[:tokens].view(tokens, attn.num_local_heads, attn.v_head_dim)
        use_gemv = tokens in (1, 2, 3, 4) or (tokens == 6 and self.w_uv.shape[0] == 8)
        if use_gemv and value.is_contiguous():
            head_gemv(value, self.w_uv, out)
        else:
            torch.bmm(value.transpose(0, 1), attn.W_UV, out=out.transpose(0, 1))
