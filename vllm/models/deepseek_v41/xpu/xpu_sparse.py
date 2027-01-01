# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU DeepSeek-V4.1 sparse MLA attention.

Follows the SM120 (FlashInfer) execution path of
`nvidia/flashinfer_sparse.py`: `fp8_ds_mla` KV record (V4.1 528 B with
deepklox, else V4 584 B). Decode runs the FP8 sparse decode kernel over the
sliding-window cache plus the kv source's compressed cache; prefill gathers
both to BF16 and runs the sparse prefill kernel, as
`nvidia/flashmla.py` does.
"""

from typing import TYPE_CHECKING, cast

import torch

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.common.ops.xpu.ag_gemm import get_ag_gemm
from vllm.models.common.ops.xpu.gemm_rs import get_gemm_rs
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.models.deepseek_v4.xpu.ops.sequence_parallel import (
    get_full_num_tokens,
    is_hc_sequence_parallel_enabled,
    is_hc_sp_active,
    sp_gather,
)
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Attention,
    DeepseekV4Indexer,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v41.common.ops import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
    dequantize_and_gather_k_cache,
    quantize_and_insert_k_cache,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4FlashMLAMetadataBuilder,
    DeepseekV4SparseMLABackend,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.worker.workspace import current_workspace_manager

from . import shardq

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)


def _xpu_ops():
    from vllm._xpu_ops import xpu_ops

    return xpu_ops


def _use_sp_shardq(vllm_config: VllmConfig, prefix: str) -> bool:
    num_layers = vllm_config.model_config.hf_config.num_hidden_layers
    return extract_layer_index(prefix) < num_layers and shardq.is_enabled(vllm_config)


def _load_replicated_attention_sink(
    param: torch.Tensor, loaded_weight: torch.Tensor
) -> None:
    """Load all heads of a global sink; padded heads are set to -inf."""
    heads = loaded_weight.numel()
    default_weight_loader(param[:heads], loaded_weight)
    param.data[heads:].fill_(-float("inf"))


class DeepseekV41XPUIndexer(DeepseekV4Indexer):
    """XPU indexer subclass with own-row slicing for SP ShardQ."""

    def forward_q(
        self,
        qr,
        qr_scale,
        indexer_weights,
        positions,
        rotary_emb,
        hidden_states=None,
    ):
        qr = shardq.slice_indexer_qr(self, qr)
        positions, indexer_weights = shardq.slice_indexer_q_inputs(
            self, positions, indexer_weights
        )
        return super().forward_q(
            qr, qr_scale, indexer_weights, positions, rotary_emb, hidden_states
        )


class DeepseekV41XPUSparseBackend(DeepseekV4SparseMLABackend):
    @staticmethod
    def get_name() -> str:
        return "XPU_MLA_SPARSE_DSV41"

    @staticmethod
    def get_builder_cls() -> type[DeepseekV4FlashMLAMetadataBuilder]:
        # Its build() reads only device request boundaries, so adaptive
        # verification's varlen decode replays are safe (as on CUDA FlashMLA).
        return DeepseekV4FlashMLAMetadataBuilder


def _rope_gptj_(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    """In-place GPT-J (interleaved) RoPE on the trailing rope dims of `x`."""
    rope = x[..., -2 * cos.shape[-1] :]
    xf = rope.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    rope[..., 0::2] = out1.to(x.dtype)
    rope[..., 1::2] = out2.to(x.dtype)


class DeepseekV41XPUAttention(DeepseekV4Attention):
    """XPU sparse MLA attention layer for DeepSeek V4.1."""

    backend_cls = DeepseekV41XPUSparseBackend
    use_fp8_ds_mla_layout = True

    def _indexer_cls(
        self, k_cache: DeepseekV4IndexerCache | None
    ) -> type[DeepseekV4Indexer]:
        return DeepseekV41XPUIndexer

    def __init__(self, vllm_config: VllmConfig, prefix: str, *args, **kwargs) -> None:
        super().__init__(vllm_config, prefix, *args, **kwargs)
        use_sp_shardq = _use_sp_shardq(vllm_config, prefix)
        self.use_shardq = use_sp_shardq
        self.use_sp_shardq = use_sp_shardq
        self.tp_weights: shardq.TPWeightViews | None = None
        self._shardq_shard = None
        self._shardq_decode = None
        if self.use_sp_shardq:
            self._init_replicated_sp_shardq_weights(vllm_config, prefix)
            if self.indexer is not None:
                self.indexer.k_cache.use_shardq = True
                self.indexer.k_cache.use_q_proj_pcp = True
                self.indexer._shardq_shard = None
        self.hc_ag_gemm = None
        self.hc_gemm_rs = None
        is_draft_layer = (
            extract_layer_index(prefix)
            >= vllm_config.model_config.hf_config.num_hidden_layers
        )
        if not is_draft_layer and is_hc_sequence_parallel_enabled(vllm_config, shardq):
            # AG-GEMM only where nothing else reads the gathered hidden_states:
            # layers with a compressor or indexer gather once and share it.
            if self.compressor is None and self.indexer is None:
                self.hc_ag_gemm = get_ag_gemm(self.fused_wqa_wkv)
            self.hc_gemm_rs = get_gemm_rs(self.wo_b)

    def _init_replicated_sp_shardq_weights(
        self, vllm_config: VllmConfig, prefix: str
    ) -> None:
        quant_config = vllm_config.quant_config
        sink = torch.nn.Parameter(
            torch.full(
                (self.get_padded_num_q_heads(self.n_heads),),
                -float("inf"),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        sink.weight_loader = _load_replicated_attention_sink  # type: ignore[attr-defined]
        self.attn_sink = sink
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wq_b",
            disable_tp=True,
        )
        self.wo_a = DeepseekV4GroupedWoA(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            n_groups=self.n_groups,
            bias=False,
            quant_config=self._wo_a_quant_config(quant_config),
            return_bias=False,
            prefix=f"{prefix}.wo_a",
            disable_tp=True,
        )
        self.wo_a.is_bmm = True
        self.wo_a.bmm_batch_size = self.n_groups
        self.wo_b = RowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_b",
            disable_tp=True,
        )

    def uses_fused_sp_shardq(self) -> bool:
        return self.use_sp_shardq and shardq.has_prefills(self)

    def forward_sp_shardq(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return shardq.forward_sp_shardq(self, positions, hidden_states)

    def build_sp_shardq_weight_views(self) -> None:
        shardq.build_weight_views(self)

    def _wq_b_proj(self, qr, qr_scale=None):
        if self._shardq_shard is not None:
            return shardq.wq_b_proj(self, qr, qr_scale)
        if self.tp_weights is not None:
            return self.tp_weights.wq_b(qr)
        return super()._wq_b_proj(qr, qr_scale)

    def _wo_b_proj(self, z):
        if self.tp_weights is not None:
            return self.tp_weights.wo_b(z)
        return super()._wo_b_proj(z)

    @property
    def _local_attn_sink(self) -> torch.Tensor:
        if self.tp_weights is not None:
            return self.tp_weights.attn_sink
        return self.attn_sink

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        if not isinstance(attn_metadata, dict):
            return q
        if self._shardq_shard is not None:
            return shardq.qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata)
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_kv_cache = self.swa_cache_layer.kv_cache
        swa_kv_cache_2d = swa_kv_cache.view(swa_kv_cache.shape[0], -1)
        xpu_ops = _xpu_ops()
        if xpu_ops.has_qnorm_rope_kv_quant_insert():
            assert positions.dtype == torch.int64
            # qr is normed before wq_b, hence apply_q_norm=False. The kernel
            # returns the rotated query rather than rotating in place;
            # padded_heads == n_local_heads on XPU, so no head pad happens.
            return xpu_ops.qnorm_rope_kv_quant_insert(
                q,
                kv,
                swa_kv_cache_2d,
                swa_metadata.slot_mapping,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.padded_heads,
                self.eps,
                swa_metadata.block_size,
                apply_q_norm=False,
                kv_mxfp8=self.kv_mxfp8,
            )

        # TODO(xpu-kernel): the V4-only _xpu_C.deepseek_qnorm_rope_kv_insert
        # always RMS-norms Q and cannot emit the V4.1 MXFP8 record, so older
        # deepklox builds fall back to torch RoPE + the Triton insert.
        logger.warning_once(
            "DeepSeek V4.1 XPU: Q RoPE + KV insert uses a torch RoPE and the "
            "Triton quantize_and_insert_k_cache (deepklox build predates "
            "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert)."
        )
        cos, sin = (
            self.rotary_emb.cos_sin_cache.index_select(0, positions)
            .float()
            .chunk(2, dim=-1)
        )
        _rope_gptj_(q, cos.unsqueeze(1), sin.unsqueeze(1))
        kv = kv.clone()
        _rope_gptj_(kv, cos, sin)
        quantize_and_insert_k_cache(
            kv,
            swa_kv_cache_2d,
            swa_metadata.slot_mapping,
            block_size=swa_metadata.block_size,
            bytes_per_token=self.swa_bytes_per_token,
        )
        return q

    def _kv_rope_insert(
        self, kv: torch.Tensor, slot_mapping: torch.Tensor, positions: torch.Tensor
    ) -> None:
        """KV-only insert for decoder replay's `forward_kv`: the same kernel
        as `_fused_qnorm_rope_kv_insert`, with a one-head dummy query."""
        swa_kv_cache = self.swa_cache_layer.kv_cache
        swa_kv_cache_2d = swa_kv_cache.view(swa_kv_cache.shape[0], -1)
        block_size = self.swa_cache_layer.block_size
        xpu_ops = _xpu_ops()
        if xpu_ops.has_qnorm_rope_kv_quant_insert():
            assert positions.dtype == torch.int64
            xpu_ops.qnorm_rope_kv_quant_insert(
                kv.new_empty(kv.shape[0], 1, kv.shape[-1]),
                kv,
                swa_kv_cache_2d,
                slot_mapping,
                positions,
                self.rotary_emb.cos_sin_cache,
                1,
                self.eps,
                block_size,
                apply_q_norm=False,
                kv_mxfp8=self.kv_mxfp8,
                apply_q_rope=False,
            )
            return
        cos, sin = (
            self.rotary_emb.cos_sin_cache.index_select(0, positions)
            .float()
            .chunk(2, dim=-1)
        )
        kv = kv.clone()
        _rope_gptj_(kv, cos, sin)
        quantize_and_insert_k_cache(
            kv,
            swa_kv_cache_2d,
            slot_mapping,
            block_size=block_size,
            bytes_per_token=self.swa_bytes_per_token,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not is_hc_sp_active():
            return super().forward(positions, hidden_states, llama_4_scaling)

        full_num_tokens = get_full_num_tokens()
        if self.hc_ag_gemm is None:
            hidden_states = sp_gather(hidden_states, True, full_num_tokens)
            return super().forward(positions, hidden_states, llama_4_scaling)

        attn_out = self._alloc_attn_out(full_num_tokens, hidden_states)
        qr_kv = self.hc_ag_gemm(hidden_states, full_num_tokens)
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
        self._prepare_and_attn(
            hidden_states, qr, kv, qr_scale, None, None, positions, attn_out
        )
        return self._o_proj(attn_out, positions)

    def _wo_b_proj(self, z: torch.Tensor) -> torch.Tensor:
        if self.hc_gemm_rs is not None and is_hc_sp_active():
            return self.hc_gemm_rs(z)
        return super()._wo_b_proj(z)

    def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        o = attn_out[:, : self.n_local_heads, :]
        if self.tp_weights is not None:
            wo_a_weight = self.tp_weights.wo_a_weight
            wo_a_scale = self.tp_weights.wo_a_scale
        else:
            wo_a_weight, wo_a_scale = self.wo_a.bmm_weight, self.wo_a.bmm_scale
        o_fp8, o_scale = _xpu_ops().deepseek_inv_rope_fp8_quant(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            use_mxfp8=wo_a_scale.dtype == torch.float8_e8m0fnu,
        )
        # Group-major [G, T, K] fp8 against the [G, K, N] MXFP8 wo_a view.
        z = torch.ops.vllm.xpu_fp8_bmm(
            o_fp8, wo_a_weight, torch.bfloat16, o_scale, wo_a_scale, None
        )
        return self._wo_b_proj(z.transpose(0, 1).flatten(1))

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            # Reserve the prefill gather workspace before it is locked.
            swa_only = self.compress_ratio == 0
            N = 0 if swa_only else cdiv(self.max_model_len, self.compress_ratio)
            M = N + self.window_size + self.max_num_batched_tokens
            top_k = 0
            if not swa_only:
                assert self.topk_indices_buffer is not None
                top_k = self.topk_indices_buffer.shape[-1]
            current_workspace_manager().get_simultaneous(
                ((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16),
                *self._combined_index_workspace(top_k),
            )
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        if self._shardq_shard is not None:
            shardq.forward_mqa(self, q, output, attn_metadata)
            return
        # Compressed-cache metadata lives on the kv-source layer's prefix.
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio == 0
        kv_cache = None if swa_only else self._compressed_kv_cache()
        num_decode_tokens = swa_metadata.num_decode_tokens
        if swa_metadata.num_prefills > 0:
            self._forward_prefill(
                q[num_decode_tokens:],
                kv_cache,
                output[num_decode_tokens:],
                flashmla_metadata,
                swa_metadata,
                swa_only,
            )
        if swa_metadata.num_decodes > 0:
            self._forward_decode(
                q[:num_decode_tokens],
                kv_cache,
                output[:num_decode_tokens],
                flashmla_metadata,
                swa_metadata,
                swa_only,
            )

    def _compressed_topk(
        self,
        token_slice: slice,
        block_table: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Global compressed-cache indices from the indexer's local top-k."""
        assert attn_metadata is not None
        assert self.topk_indices_buffer is not None
        assert swa_metadata.token_to_req_indices is not None
        assert swa_metadata.is_valid_token is not None
        indices, lens = compute_global_topk_indices_and_lens(
            self.topk_indices_buffer[token_slice],
            swa_metadata.token_to_req_indices[token_slice],
            block_table,
            attn_metadata.block_size // self.compress_ratio,
            swa_metadata.is_valid_token[token_slice],
        )
        return indices.view(indices.shape[0], 1, -1), lens

    def _sparse_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        output: torch.Tensor,
        swa_indices: torch.Tensor,
        swa_lens: torch.Tensor,
        topk_indices: torch.Tensor | None,
        topk_lens: torch.Tensor | None,
    ) -> None:
        _xpu_ops().sparse_mla_decode(
            q=q,
            kv_cache=self.swa_cache_layer.kv_cache,
            extra_kv_cache=kv_cache,
            swa_only=kv_cache is None,
            indices=swa_indices,
            topk_length=swa_lens,
            extra_indices=topk_indices,
            extra_topk_length=topk_lens,
            head_dim=self.head_dim,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            attn_sink=self._local_attn_sink,
            softmax_scale=self.scale,
            output=output,
        )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        output: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        swa_only: bool,
    ) -> None:
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens
        topk_indices = topk_lens = None
        if not swa_only:
            assert attn_metadata is not None
            topk_indices, topk_lens = self._compressed_topk(
                slice(0, num_decode_tokens),
                attn_metadata.block_table[:num_decodes],
                attn_metadata,
                swa_metadata,
            )
        assert swa_metadata.decode_swa_indices is not None
        assert swa_metadata.decode_swa_lens is not None
        swa_indices = swa_metadata.decode_swa_indices
        self._sparse_decode(
            q,
            kv_cache,
            output,
            swa_indices.view(swa_indices.shape[0], 1, -1),
            swa_metadata.decode_swa_lens,
            topk_indices,
            topk_lens,
        )

    def _combined_index_workspace(
        self, top_k: int
    ) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        combined_topk = round_up(top_k + self.window_size, 128)
        return (
            ((self.max_num_batched_tokens, combined_topk), torch.int32),
            ((self.max_num_batched_tokens,), torch.int32),
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        output: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        swa_only: bool,
    ) -> None:
        """Dequantize-gather each chunk's compressed + SWA KV to BF16 and run
        the sparse prefill kernel over the combined indices."""
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        query_start_loc = swa_metadata.query_start_loc
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        assert seq_lens is not None and gather_lens is not None
        assert query_start_loc is not None and query_start_loc_cpu is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        # Local indices from the index source; SWA-only layers pass top_k=0.
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[
            num_decode_tokens : num_decode_tokens + num_prefill_tokens
        ]
        top_k = 0 if swa_only else topk_indices.shape[-1]
        chunk_plan = swa_metadata.get_prefill_chunk_plan(
            compress_ratio=self.compress_ratio,
            prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
            has_compressed=not swa_only,
        )
        swa_k_cache = self.swa_cache_layer.kv_cache
        workspace_manager = current_workspace_manager()
        for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
            chunk_size = chunk_end - chunk_start
            req_slice = slice(num_decodes + chunk_start, num_decodes + chunk_end)
            kv, combined_indices_out, combined_lens_out = (
                workspace_manager.get_simultaneous(
                    ((chunk_size, chunk_M, q.shape[-1]), torch.bfloat16),
                    *self._combined_index_workspace(top_k),
                )
            )
            if not swa_only:
                assert attn_metadata is not None and kv_cache is not None
                dequantize_and_gather_k_cache(
                    kv,
                    kv_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=attn_metadata.block_table[req_slice],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                )
            dequantize_and_gather_k_cache(
                kv,
                swa_k_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_metadata.block_table[req_slice],
                block_size=swa_metadata.block_size,
                offset=chunk_N,
            )

            qs = int(query_start_loc_cpu[req_slice.start] - prefill_token_base)
            qe = int(query_start_loc_cpu[req_slice.stop] - prefill_token_base)
            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[qs:qe],
                query_start_loc[req_slice.start : req_slice.stop + 1],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                chunk_M,
                chunk_N,
                out=(combined_indices_out[: qe - qs], combined_lens_out[: qe - qs]),
            )
            _xpu_ops().sparse_mla_prefill(
                q=q[qs:qe],
                kv=kv.view(-1, 1, q.shape[-1]),
                indices=combined_indices.unsqueeze(1),
                sm_scale=self.scale,
                d_v=q.shape[-1],
                topk_length=combined_lens,
                output=output[qs:qe],
                attn_sink=self._local_attn_sink,
            )
