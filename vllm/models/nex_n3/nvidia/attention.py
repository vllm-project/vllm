# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nex-N3 BF16 sparse attention module and RoPE."""

import math
from collections.abc import Callable
from typing import Any, ClassVar, cast

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.common import (
    yarn_find_correction_range,
    yarn_linear_ramp_mask,
)
from vllm.model_executor.model_loader.weight_utils import (
    load_attention_sink,
    make_attention_sink,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.common.ops.fused_qk_rmsnorm import (
    _FUSED_Q_KV_RMSNORM_KERNEL,
    fused_q_kv_rmsnorm,
)
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.models.deepseek_v4.common.ops.cache_utils import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
)
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    DeepseekSparseSWAFlashInferBackend,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.multi_stream_utils import (
    execute_in_parallel,
    maybe_execute_in_parallel,
)
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadata,
    DeepseekV4SWACache,
)
from vllm.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd,
    is_flashmla_sparse_supported,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    KVCacheLayerConfig,
    MLAAttentionSpec,
    get_kv_quant_mode,
)
from vllm.v1.worker.workspace import current_workspace_manager

from .compressor import NexN3Compressor
from .indexer import NexN3Indexer
from .sparse_mla import (
    NexN3BF16FlashMLAMetadata,
    NexN3BF16SparseMLABackend,
    gather_decode_bf16,
    gather_prefill_bf16,
    native_bf16_mla_sparse_interface,
    pack_decode_indices,
)


def _nex_n3_rope_parameters(config, compress_ratio: int) -> dict:
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    if "main" in rope_parameters or "compress" in rope_parameters:
        branch = "compress" if compress_ratio > 1 else "main"
        fallback = "main" if "main" in rope_parameters else "compress"
        rope_parameters = rope_parameters.get(branch, rope_parameters[fallback])
    source: dict[str, Any] = {
        "max_seq_len": getattr(config, "max_position_embeddings", None),
        "original_seq_len": rope_parameters.get("original_max_position_embeddings"),
        "rope_factor": rope_parameters.get("factor"),
        "rope_theta": getattr(config, "rope_theta", None),
        "compress_rope_theta": getattr(config, "compress_rope_theta", None),
        "beta_fast": rope_parameters.get("beta_fast"),
        "beta_slow": rope_parameters.get("beta_slow"),
    }
    required = ["rope_theta"]
    if compress_ratio > 1:
        required += [
            "max_seq_len",
            "original_seq_len",
            "rope_factor",
            "compress_rope_theta",
            "beta_fast",
            "beta_slow",
        ]
    validated: dict[str, int | float] = {}
    for key in required:
        value = source.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            or (
                key in ("max_seq_len", "original_seq_len")
                and not isinstance(value, int)
            )
        ):
            raise ValueError(
                f"Incomplete Nex-N3 RoPE config: {key}. "
                "Recover the effective checkpoint RoPE config (including "
                "max_position_embeddings); do not substitute runtime lengths."
            )
        validated[key] = value
    parameters: dict[str, Any] = {
        "rope_type": "default",
        "rope_theta": validated["rope_theta"],
    }
    if compress_ratio > 1:
        parameters["rope_theta"] = validated["compress_rope_theta"]
        if (
            validated["max_seq_len"] > validated["original_seq_len"]
            and validated["rope_factor"] != 1.0
        ):
            parameters.update(
                rope_type="yarn",
                factor=validated["rope_factor"],
                original_max_position_embeddings=validated["original_seq_len"],
                beta_fast=validated["beta_fast"],
                beta_slow=validated["beta_slow"],
            )
    # get_rope caches modules globally. Never modify an official-model entry.
    parameters["nex_n3_native_rope"] = True
    return parameters


def _nex_n3_yarn_cache(parameters: dict, length: int, device) -> torch.Tensor:
    """Match native FP32 operation order, retaining CUDA's FP32 storage ABI."""
    dim = parameters["rope_dim"]
    base = parameters["rope_theta"]
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    )
    low, high = yarn_find_correction_range(
        parameters["beta_fast"],
        parameters["beta_slow"],
        dim,
        base,
        parameters["original_max_position_embeddings"],
    )
    with torch.device(device):
        smooth = 1 - yarn_linear_ramp_mask(low, high, dim // 2, torch.float32)
    inv_freq = inv_freq / parameters["factor"] * (1 - smooth) + inv_freq * smooth
    positions = torch.arange(length, dtype=torch.float32, device=device)
    freqs = positions[:, None] * inv_freq
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def build_nex_n3_rope(
    config,
    *,
    head_dim: int,
    rope_head_dim: int,
    max_position_embeddings: int,
    compress_ratio: int,
) -> RotaryEmbedding:
    rope_parameters = _nex_n3_rope_parameters(config, compress_ratio)
    if rope_parameters["rope_type"] == "yarn":
        rope_parameters["rope_type"] = "deepseek_yarn"
    rope_parameters["mscale"] = 0
    rope_parameters["mscale_all_dim"] = 0
    rope_parameters["is_deepseek_v4"] = True
    rope_parameters["rope_dim"] = rope_head_dim
    rotary_emb = get_rope(
        head_dim,
        max_position=max_position_embeddings,
        rope_parameters=rope_parameters,
        is_neox_style=False,
        dtype=torch.float32,
    )
    if rope_parameters["rope_type"] == "deepseek_yarn" and not getattr(
        rotary_emb, "_nex_n3_native_cache", False
    ):
        rotary_emb.cos_sin_cache = _nex_n3_yarn_cache(
            rope_parameters,
            max_position_embeddings,
            rotary_emb.cos_sin_cache.device,
        )
        rotary_emb._nex_n3_native_cache = True
    if not hasattr(rotary_emb, "nex_n3_cos_sin_cache_bf16"):
        rotary_emb.register_buffer(
            "nex_n3_cos_sin_cache_bf16",
            rotary_emb.cos_sin_cache.bfloat16(),
            persistent=False,
        )
    return rotary_emb


class NexN3Attention(nn.Module, AttentionLayerBase):
    """Standalone BF16 sparse compressed attention layer for Nex-N3."""

    PREFILL_CHUNK_SIZE: ClassVar[int] = 4

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        assert cache_config is not None, "Nex-N3 attention requires cache_config"
        tp_size = get_tensor_model_parallel_world_size()
        layer_id = extract_layer_index(prefix)

        self.prefix = prefix
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        assert self.n_heads % tp_size == 0
        self.n_local_heads = self.n_heads // tp_size
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.n_groups = config.o_groups
        self.n_local_groups = self.n_groups // tp_size
        self.window_size = config.sliding_window
        self.compress_ratio = (
            max(1, config.compress_rates.get(config.layer_types[layer_id], 0))
            if layer_id < config.num_hidden_layers
            else 1
        )
        self.eps = config.rms_norm_eps
        self.scale = self.head_dim**-0.5

        self.attn_sink = make_attention_sink(self.n_local_heads, torch.float32)

        def load_sink(param, weight):
            load_attention_sink(param, weight.bfloat16())

        self.attn_sink.weight_loader = load_sink

        self.fused_wqa_wkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.q_lora_rank, self.head_dim],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.fused_wqa_wkv",
            disable_tp=True,
        )
        self.q_norm = RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=None,
            return_bias=False,
            prefix=f"{prefix}.wq_b",
        )
        self.kv_norm = RMSNorm(self.head_dim, self.eps)
        self.wo_a = DeepseekV4GroupedWoA(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            n_groups=self.n_groups,
            bias=False,
            quant_config=None,
            return_bias=False,
            prefix=f"{prefix}.wo_a",
        )
        self.wo_a.is_bmm = True
        self.wo_a.bmm_batch_size = self.n_local_groups
        self.wo_b = RowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=None,
            return_bias=False,
            prefix=f"{prefix}.wo_b",
        )

        self.rotary_emb = build_nex_n3_rope(
            config,
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            max_position_embeddings=config.max_position_embeddings,
            compress_ratio=self.compress_ratio,
        )
        self.topk_indices_buffer = topk_indices_buffer

        self.indexer = None
        if self.compress_ratio == 4:
            self.indexer = NexN3Indexer(
                vllm_config,
                config=config,
                hidden_size=self.hidden_size,
                q_lora_rank=self.q_lora_rank,
                cache_config=cache_config,
                topk_indices_buffer=topk_indices_buffer,
                compress_ratio=self.compress_ratio,
                prefix=f"{prefix}.indexer",
            )

        self.aux_stream_list = aux_stream_list
        self.ln_events = [torch.cuda.Event() for _ in range(4)]

        self.max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        decode_cg_sizes = (
            vllm_config.compilation_config.decode_cudagraph_capture_request_sizes or []
        )
        self.max_decode_tokens = min(
            max(
                vllm_config.scheduler_config.max_num_seqs,
                max(decode_cg_sizes, default=0),
            ),
            self.max_num_batched_tokens,
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.kv_cache_dtype = cache_config.cache_dtype

        self.swa_cache_layer = DeepseekV4SWACache(
            head_dim=self.head_dim,
            window_size=self.window_size,
            dtype=torch.bfloat16,
            prefix=f"{prefix}.swa_cache",
            cache_config=cache_config,
            backend_cls=DeepseekSparseSWAFlashInferBackend,
        )

        compilation_config = vllm_config.compilation_config
        if prefix and prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        if prefix:
            compilation_config.static_forward_context[prefix] = self
        self.kv_cache = torch.tensor([])

        self.compressor = None
        if self.compress_ratio > 1:
            self.compressor = NexN3Compressor(
                vllm_config=vllm_config,
                compress_ratio=self.compress_ratio,
                hidden_size=self.hidden_size,
                head_dim=self.head_dim,
                rotate=True,
                prefix=f"{prefix}.compressor",
                k_cache_prefix=self.prefix,
            )

        self.use_flashmla = (
            self.n_local_heads in (64, 128)
            and self.head_dim == 512
            and is_flashmla_sparse_supported()[0]
        )
        if vllm_config.kernel_config.enable_jit_warmup:
            self._register_warmup_kernels()

    def _register_warmup_kernels(self) -> None:
        from vllm.models.deepseek_v4.common.ops.cache_utils import (
            _COMBINE_TOPK_SWA_INDICES_KERNEL,
            _COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS_KERNEL,
        )
        from vllm.v1.attention.backends.mla.sparse_swa import (
            _COMPUTE_PREFILL_METADATA_KERNEL,
            _COMPUTE_SWA_INDICES_AND_LENS_KERNEL,
        )

        _COMPUTE_PREFILL_METADATA_KERNEL.register_warmup()
        _COMPUTE_SWA_INDICES_AND_LENS_KERNEL.register_warmup(
            window_size=self.window_size,
            block_size=self.swa_cache_layer.block_size,
            max_image_tokens=0,
        )
        _FUSED_Q_KV_RMSNORM_KERNEL.register_warmup()
        _COMBINE_TOPK_SWA_INDICES_KERNEL.register_warmup()
        if self.compress_ratio > 1:
            from vllm.v1.attention.backends.mla.compressor_utils import (
                _COMPRESSED_SLOT_MAPPING_KERNEL,
            )

            _COMPRESSED_SLOT_MAPPING_KERNEL.register_warmup()
        if current_platform.is_cuda():
            if self.compress_ratio == 4:
                _COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS_KERNEL.register_warmup()
            elif self.compress_ratio == 128:
                from vllm.models.deepseek_v4.sparse_mla import (
                    _BUILD_C128A_TOPK_METADATA_KERNEL,
                )

                _BUILD_C128A_TOPK_METADATA_KERNEL.register_warmup()

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = kv_cache.squeeze(1)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return NexN3BF16SparseMLABackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        if self.compress_ratio <= 1:
            return None
        spec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=torch.bfloat16,
            tokens_per_state=self.compress_ratio,
            cache_dtype_str=self.kv_cache_dtype,
            alignment=512,
            model_version="deepseek_v4",
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
        )
        return FullAttentionManager.layer_config(spec)

    def _run_parallel_input_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        aux_streams = self.aux_stream_list
        if aux_streams is not None:
            assert len(aux_streams) >= 3
            aux_streams = aux_streams[:3]

        aux_fns: list[Callable[[], Any] | None] = [None, None, None]
        if self.compressor is not None:
            compressor = self.compressor
            aux_fns[0] = lambda: compressor.fused_wkv_wgate(hidden_states)
        if self.indexer is not None:
            indexer = self.indexer
            aux_fns[1] = lambda: indexer.weights_proj(hidden_states)[0]
            aux_fns[2] = lambda: indexer.compressor.fused_wkv_wgate(hidden_states)

        qr_kv, (kv_score, indexer_weights, indexer_kv_score) = execute_in_parallel(
            lambda: self.fused_wqa_wkv(hidden_states)[0],
            aux_fns,
            self.ln_events[0],
            self.ln_events[1:4],
            aux_streams,
            enable=hidden_states.shape[0]
            <= envs.VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD,
        )
        return qr_kv, kv_score, indexer_kv_score, indexer_weights

    def _fused_qnorm_rope_kv_insert(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: (
            dict[str, AttentionMetadata] | list[dict[str, AttentionMetadata]] | None
        ),
    ) -> torch.Tensor:
        if not isinstance(attn_metadata, dict):
            return q
        swa_metadata = cast(
            DeepseekSparseSWAMetadata | None,
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None
        assert positions.dtype == torch.int64
        swa_kv_cache = self.swa_cache_layer.kv_cache
        block_size = swa_metadata.block_size
        assert swa_kv_cache.dtype == torch.bfloat16
        assert swa_kv_cache.shape[1:] == (block_size, self.head_dim)
        q = q.contiguous()
        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
            q,
            kv.contiguous(),
            swa_kv_cache,
            swa_metadata.slot_mapping,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.eps,
            block_size,
        )
        return q

    @eager_break_during_capture
    def _run_mqa(
        self,
        q: torch.Tensor,
        out: torch.Tensor,
        indexer_q: torch.Tensor | None = None,
        indexer_weights: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> None:
        if self.indexer is not None:
            assert indexer_q is not None
            assert indexer_weights is not None
            assert positions is not None
            self.indexer.select_topk(indexer_q, indexer_weights, positions)
        self.forward_mqa(q, out)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        attn_out = torch.empty(
            (hidden_states.shape[0], self.n_local_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        qr_kv, kv_score, indexer_kv_score, indexer_weights = (
            self._run_parallel_input_projections(hidden_states)
        )
        qr, kv = qr_kv.split([self.q_lora_rank, self.head_dim], dim=-1)
        qr, kv = fused_q_kv_rmsnorm(
            qr,
            kv,
            self.q_norm.weight.data,
            self.kv_norm.weight.data,
            self.eps,
        )

        attn_metadata = get_forward_context().attn_metadata
        indexer = self.indexer
        compressor = self.compressor
        aux_streams = self.aux_stream_list

        def project_query_and_cache_kv() -> torch.Tensor:
            q = self.wq_b(qr).view(-1, self.n_local_heads, self.head_dim)
            return self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)

        indexer_q = None
        if indexer is not None:
            assert compressor is not None
            assert kv_score is not None
            assert indexer_kv_score is not None
            assert indexer_weights is not None
            q, (indexer_q, _) = execute_in_parallel(
                project_query_and_cache_kv,
                [
                    lambda: indexer.prepare_q_and_cache(
                        qr,
                        indexer_kv_score,
                        positions,
                        self.rotary_emb,
                    ),
                    lambda: compressor(kv_score, positions, self.rotary_emb),
                ],
                self.ln_events[0],
                [self.ln_events[1], self.ln_events[2]],
                [aux_streams[0], aux_streams[1]] if aux_streams is not None else None,
                enable=aux_streams is not None,
            )
        elif compressor is not None:
            assert kv_score is not None
            aux_stream = aux_streams[0] if aux_streams is not None else None
            q, _ = maybe_execute_in_parallel(
                project_query_and_cache_kv,
                lambda: compressor(kv_score, positions, self.rotary_emb),
                self.ln_events[0],
                self.ln_events[1],
                aux_stream,
            )
        else:
            q = project_query_and_cache_kv()

        self._run_mqa(q, attn_out, indexer_q, indexer_weights, positions)
        return self._o_proj(attn_out, positions)

    def _o_proj(self, o, positions):
        cache = self.rotary_emb.nex_n3_cos_sin_cache_bf16
        if o.numel():
            ops.rotary_embedding(
                positions.long().contiguous(),
                o,
                None,
                self.head_dim,
                cache,
                False,
                rope_dim_offset=self.head_dim - cache.shape[-1],
                inverse=True,
            )
        x = o.reshape(o.shape[0], self.n_local_groups, self.wo_a.input_size)
        w = self.wo_a.weight.reshape(self.n_local_groups, self.o_lora_rank, x.shape[-1])
        if x.shape[0] >= 16:
            projected = torch.empty(
                (x.shape[0], self.n_local_groups, self.o_lora_rank),
                device=x.device,
                dtype=x.dtype,
            )
            torch.bmm(
                x.transpose(0, 1),
                w.transpose(1, 2),
                out=projected.transpose(0, 1),
            )
            projected = projected.flatten(1)
        else:
            projected = torch.einsum("tgd,grd->tgr", x, w).flatten(1)
        return self.wo_b(projected)

    def forward_mqa(self, q, output):
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            n = 0
            top_k = 0
            if self.compress_ratio > 1:
                n = cdiv(self.max_model_len, self.compress_ratio)
                if self.compress_ratio == 4:
                    assert self.topk_indices_buffer is not None
                    top_k = self.topk_indices_buffer.shape[-1]
                else:
                    top_k = round_up(n, 128)
            workspace_manager = current_workspace_manager()
            workspace_manager.get_simultaneous(
                (
                    (
                        self.PREFILL_CHUNK_SIZE,
                        n + self.window_size + self.max_num_batched_tokens,
                        self.head_dim,
                    ),
                    torch.bfloat16,
                ),
                (
                    (
                        self.max_num_batched_tokens,
                        round_up(top_k + self.window_size, 128),
                    ),
                    torch.int32,
                ),
                ((self.max_num_batched_tokens,), torch.int32),
            )
            workspace_manager.get_simultaneous(
                (
                    (
                        self.max_decode_tokens,
                        top_k + self.window_size,
                        self.head_dim,
                    ),
                    torch.bfloat16,
                ),
            )
            output.zero_()
            return
        swa_metadata = cast(
            DeepseekSparseSWAMetadata, metadata[self.swa_cache_layer.prefix]
        )
        compressed_metadata = cast(
            NexN3BF16FlashMLAMetadata | None, metadata.get(self.prefix)
        )
        swa_only = self.compress_ratio <= 1
        cache = None if swa_only else self.kv_cache
        d = swa_metadata.num_decode_tokens
        p = swa_metadata.num_prefill_tokens
        if p:
            self._forward_prefill(
                q[d : d + p],
                cache,
                self.swa_cache_layer.kv_cache,
                output[d : d + p],
                compressed_metadata,
                swa_metadata,
                swa_only,
            )
        if d:
            self._forward_decode(
                q[:d],
                cache,
                self.swa_cache_layer.kv_cache,
                swa_metadata,
                compressed_metadata,
                swa_only,
                output[:d],
            )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        swa_metadata: DeepseekSparseSWAMetadata,
        attn_metadata: NexN3BF16FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        num_tokens = q.shape[0]
        if num_tokens == 0:
            return

        assert swa_metadata.decode_swa_indices is not None
        assert swa_metadata.decode_swa_lens is not None
        swa_indices = swa_metadata.decode_swa_indices[:num_tokens].reshape(
            num_tokens, -1
        )
        swa_lens = swa_metadata.decode_swa_lens[:num_tokens]
        max_swa = swa_indices.shape[1]

        topk_indices_2d = None
        topk_lens = None
        max_topk = 0
        if not swa_only:
            assert kv_cache is not None and attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                assert swa_metadata.token_to_req_indices is not None
                block_size = attn_metadata.block_size // self.compress_ratio
                is_valid = swa_metadata.is_valid_token[:num_tokens]
                topk_indices_2d, topk_lens = compute_global_topk_indices_and_lens(
                    self.topk_indices_buffer[:num_tokens],
                    swa_metadata.token_to_req_indices,
                    attn_metadata.block_table[: swa_metadata.num_decodes],
                    block_size,
                    is_valid,
                )
            else:
                assert attn_metadata.c128a_global_decode_topk_indices is not None
                assert attn_metadata.c128a_decode_topk_lens is not None
                topk_indices_2d = attn_metadata.c128a_global_decode_topk_indices.view(
                    num_tokens, -1
                )
                topk_lens = attn_metadata.c128a_decode_topk_lens[:num_tokens]
            max_topk = topk_indices_2d.shape[1]

        (workspace,) = current_workspace_manager().get_simultaneous(
            ((num_tokens, max_topk + max_swa, self.head_dim), torch.bfloat16),
        )
        gather_decode_bf16(
            kv_cache,
            topk_indices_2d,
            swa_k_cache,
            swa_indices,
            lengths=(topk_lens, swa_lens),
            out=workspace,
        )
        combined_indices = pack_decode_indices(topk_lens, max_topk, swa_lens, max_swa)
        combined_lens = swa_lens if topk_lens is None else topk_lens + swa_lens
        self._sparse_forward(
            q, workspace, combined_indices, combined_lens, output, num_tokens >= 16
        )

    def _sparse_forward(self, q, kv, indices, lengths, output, flashmla_shape):
        kv = kv.reshape(-1, 1, self.head_dim)
        indices = indices.unsqueeze(1)
        if self.use_flashmla and flashmla_shape:
            flash_mla_sparse_fwd(
                q=q,
                kv=kv,
                indices=indices,
                sm_scale=self.scale,
                attn_sink=self.attn_sink,
                topk_length=lengths,
                out=output,
            )
            return
        native_bf16_mla_sparse_interface(
            q=q,
            kv=kv,
            indices=indices,
            sm_scale=self.scale,
            attn_sink=self.attn_sink,
            indices_lens=lengths,
            out=output,
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: NexN3BF16FlashMLAMetadata | None,
        swa_metadata: DeepseekSparseSWAMetadata,
        swa_only: bool,
    ) -> None:
        num_prefills = swa_metadata.num_prefills
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        if num_prefills == 0 or num_prefill_tokens == 0:
            return

        assert swa_metadata.prefill_seq_lens is not None
        assert swa_metadata.prefill_gather_lens is not None
        assert swa_metadata.prefill_query_lens_cpu is not None
        assert swa_metadata.query_start_loc is not None
        assert swa_metadata.query_start_loc_cpu is not None
        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        query_lens = swa_metadata.prefill_query_lens_cpu
        query_start_loc = swa_metadata.query_start_loc
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens
        prefill_token_base = query_start_loc_cpu[num_decodes]

        if not swa_only:
            assert attn_metadata is not None
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                topk_indices = self.topk_indices_buffer[
                    num_decode_tokens : num_decode_tokens + num_prefill_tokens
                ]
            else:
                assert attn_metadata.c128a_prefill_topk_indices is not None
                topk_indices = attn_metadata.c128a_prefill_topk_indices
            top_k = topk_indices.shape[-1]
        else:
            topk_indices = torch.empty(
                (num_prefill_tokens, 1),
                dtype=torch.int32,
                device=q.device,
            )
            top_k = 0

        chunk_plan = swa_metadata.get_prefill_chunk_plan(
            compress_ratio=self.compress_ratio,
            prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
        )
        combined_topk = round_up(top_k + self.window_size, 128)
        workspace_manager = current_workspace_manager()
        for chunk_start, chunk_end, chunk_n, chunk_m in chunk_plan:
            chunk_size = chunk_end - chunk_start
            kv, indices_out, lens_out = workspace_manager.get_simultaneous(
                ((chunk_size, chunk_m, self.head_dim), torch.bfloat16),
                ((self.max_num_batched_tokens, combined_topk), torch.int32),
                ((self.max_num_batched_tokens,), torch.int32),
            )

            if not swa_only:
                assert compressed_k_cache is not None and attn_metadata is not None
                gather_prefill_bf16(
                    kv[:, :chunk_n],
                    compressed_k_cache,
                    seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    None,
                    attn_metadata.block_table[
                        num_decodes + chunk_start : num_decodes + chunk_end
                    ],
                    attn_metadata.block_size // self.compress_ratio,
                )

            gather_prefill_bf16(
                kv[:, chunk_n:],
                swa_k_cache,
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                swa_metadata.block_table[
                    num_decodes + chunk_start : num_decodes + chunk_end
                ],
                swa_metadata.block_size,
            )

            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )
            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[query_start:query_end],
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                chunk_m,
                chunk_n,
                out=(
                    indices_out[: query_end - query_start],
                    lens_out[: query_end - query_start],
                ),
            )
            self._sparse_forward(
                q[query_start:query_end],
                kv,
                combined_indices,
                combined_lens,
                output[query_start:query_end],
                self.use_flashmla
                and int(query_lens[chunk_start:chunk_end].max()) >= 256,
            )
