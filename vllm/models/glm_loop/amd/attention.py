# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 sparse MLA attention and later-cycle dual-bank attention on ROCm."""

from collections.abc import Callable
from copy import copy
from typing import Any, ClassVar, cast

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
)
from vllm.model_executor.layers.rotary_embedding.mrope import (
    build_glm_mrope_axis_map,
)
from vllm.models.deepseek_v32.amd.rocm import DeepseekV32MLAAttention
from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q
from vllm.models.glm_loop.common.kv_config import GlmLoopKVCacheOptions
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseImpl,
    ROCMAiterMLASparseMetadata,
    ROCMSparseMLABank,
)
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

_SHARED_PROJECTIONS = (
    "fused_qkv_a_proj",
    "q_a_layernorm",
    "q_b_proj",
    "kv_a_layernorm",
    "kv_b_proj",
    "o_proj",
)


class GlmLoopROCmStepCache:
    """Step-scoped cache shared across all GLM-5.4 attention slots.

    Keyed on the active forward context so per-step MRoPE cos/sin gathers and
    later-cycle causal window indices are computed once per forward pass.
    """

    def __init__(self) -> None:
        self._context: object | None = None
        self._values: dict[str, Any] = {}

    def get(self, key: Any, compute: Callable[[], Any]) -> Any:
        values = self._current()
        if key not in values:
            values[key] = compute()
        return values[key]

    def put(self, key: Any, value: Any) -> None:
        self._current()[key] = value

    def peek(self, key: Any) -> Any:
        """The step's value of `key`, or None."""
        return self._current().get(key)

    def _current(self) -> dict[Any, Any]:
        context = get_forward_context()
        if self._context is not context:
            self._context = context
            self._values = {}
        return self._values


class GlmLoopROCmAttention(DeepseekV32MLAAttention):
    supports_shardq: ClassVar[bool] = False
    loop_mrope_axes: torch.Tensor

    def __init__(self, *, vllm_config, config, prefix, topk_indices_buffer=None):
        if len(config.indexer_types) != config.num_hidden_layers:
            config = copy(config)
            config.indexer_types = [
                "full" if kind == "F" else "shared"
                for kind in config.index_topk_pattern
            ]
        super().__init__(
            vllm_config=vllm_config,
            config=config,
            prefix=prefix,
            topk_indices_buffer=topk_indices_buffer,
        )
        # Always run absorbed sparse MQA so cycle-0 anchors write Top-K even
        # on short prefill batches.
        self._dense_mha_metadata_layer_name = ""
        self._vllm_config = vllm_config
        self.loop_step_cache: GlmLoopROCmStepCache | None = None

        sections = config.rope_parameters.get("mrope_section")
        if sections is not None:
            if config.position_embedding_type == "mrope-interleave":
                axes = build_glm_mrope_axis_map(sections)
            else:
                axes = [
                    axis for axis, count in enumerate(sections) for _ in range(count)
                ]
            self.register_buffer(
                "loop_mrope_axes",
                torch.tensor(axes * 2, device=self.rotary_emb.cos_sin_cache.device),
                persistent=False,
            )

    def _get_rope_inputs(
        self, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if positions.ndim == 1:
            return (
                positions,
                self.rotary_emb.cos_sin_cache,
                self.indexer_rope_emb.cos_sin_cache,
            )
        if self.loop_step_cache is None:
            return self._mrope_inputs(positions)
        return self.loop_step_cache.get("mrope", lambda: self._mrope_inputs(positions))

    def _mrope_inputs(
        self, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Gather temporal/height/width cos/sin rows into one [T, rope_dim]
        # cache so the fused DSA Triton kernels index row 0..T-1 directly.
        cache = self.rotary_emb.cos_sin_cache[positions]
        axes = self.loop_mrope_axes[None, None, :].expand(1, positions.shape[-1], -1)
        cache = cache.gather(0, axes).squeeze(0)
        rows = torch.arange(positions.shape[-1], device=positions.device)
        return rows, cache, cache

    @staticmethod
    def _sequence_positions(metadata: SparseMLACommonMetadata) -> torch.Tensor:
        assert metadata.req_id_per_token is not None
        assert metadata.query_start_loc is not None
        assert metadata.seq_lens is not None
        rows = metadata.req_id_per_token[: metadata.num_actual_tokens].long()
        ends = metadata.query_start_loc[rows + 1]
        offsets = torch.arange(rows.numel(), device=rows.device)
        return metadata.seq_lens[rows] - ends + offsets

    def _build_q_for_attn(
        self,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor,
        num_actual: int,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self._fp8_kv and self.kv_cache_dtype != "fp8_ds_mla":
            # fp8_e4m3 KV: mqa_q is the full [ql_nope; q_pe] packed as fp8.
            return mqa_q[:num_actual]
        return (ql_nope[:num_actual], mqa_q[:num_actual])

    def _attend_mqa(
        self,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        output: torch.Tensor,
    ) -> None:
        num_actual = attn_metadata.num_actual_tokens
        kv_cache = self.kv_cache
        if self._fp8_kv_needs_view:
            kv_cache = kv_cache.view(current_platform.fp8_dtype())

        q_for_attn = self._build_q_for_attn(ql_nope, mqa_q, num_actual)
        attn_out, _ = self.impl.forward_mqa(  # type: ignore[attr-defined]
            q_for_attn, kv_cache, attn_metadata, self
        )
        self._compute_uv_out(attn_out, output, num_actual)

    @eager_break_during_capture
    def _fused_attention(
        self,
        positions: torch.Tensor,
        q_c: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        index_k: torch.Tensor | None,
        index_weights: torch.Tensor | None,
        output: torch.Tensor,
    ) -> None:
        rope_positions, rope_cache, indexer_rope_cache = self._get_rope_inputs(
            positions
        )

        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.layer_name)
        elif isinstance(attn_metadata_raw, list):
            attn_metadata = attn_metadata_raw[0].get(self.layer_name)
        else:
            attn_metadata = attn_metadata_raw

        attn_metadata = cast(ROCMAiterMLASparseMetadata | None, attn_metadata)

        slot_mapping = forward_context.slot_mapping
        assert isinstance(slot_mapping, dict)
        mla_slot = slot_mapping.get(self.layer_name)

        if self.indexer is not None and not self.skip_topk:
            has_indexer = True
            indexer_k_norm_w = self.indexer.k_norm.weight
            indexer_k_norm_bias = self.indexer.k_norm.bias
            indexer_k_norm_eps = self.indexer.k_norm.eps
            indexer_k_rope_cos_sin_cache = indexer_rope_cache
            indexer_k_cache = self.indexer.k_cache.kv_cache
            indexer_cache_shuffled = self.indexer.k_cache.uses_shuffled_layout
            indexer_softmax_scale = self.indexer.softmax_scale
            indexer_n_head_scale = self.indexer.n_head**-0.5
        else:
            has_indexer = False
            indexer_k_norm_w = None
            indexer_k_norm_bias = None
            indexer_k_norm_eps = 1e-6
            indexer_k_rope_cos_sin_cache = None
            indexer_k_cache = None
            indexer_cache_shuffled = False
            indexer_softmax_scale = 0.0
            indexer_n_head_scale = 0.0

        if attn_metadata is None:
            mla_kv_cache = None
            mla_k_scale = None
            indexer_k_cache = None
            mla_slot = None
        else:
            mla_kv_cache = self.kv_cache
            mla_k_scale = self._k_scale

        q_c = fused_norm_rope(
            rope_positions,
            q_c,
            self.q_a_layernorm.weight,
            self.q_a_layernorm.variance_epsilon,
            kv_c,
            self.kv_a_layernorm.weight,
            self.kv_a_layernorm.variance_epsilon,
            k_pe,
            rope_cache,
            index_k,
            indexer_k_norm_w,
            indexer_k_norm_bias,
            indexer_k_norm_eps,
            indexer_k_rope_cos_sin_cache,
            self.topk_indices_buffer,
            slot_mapping=mla_slot,
            indexer_k_cache=indexer_k_cache,
            indexer_cache_shuffled=indexer_cache_shuffled,
            mla_kv_cache=mla_kv_cache,
            mla_kv_cache_dtype=self.kv_cache_dtype,
            mla_k_scale=mla_k_scale,
            skip_scale=self._k_scale_float == 1.0,
            has_indexer=has_indexer,
            index_rope_interleave=self._index_rope_interleave,
        )

        ql_nope, q_pe = self._compute_ql_nope(q_c)

        if self.indexer is not None and not self.skip_topk:
            index_q = self.indexer.wq_b(q_c)[0]
            index_q = index_q.view(-1, self.indexer.n_head, self.indexer.head_dim)
        else:
            index_q = None

        index_q_fp8, index_weights_out, mqa_q = fused_q(
            rope_positions,
            q_pe,
            rope_cache,
            index_q,
            indexer_rope_cache if index_q is not None else None,
            ql_nope,
            self._q_scale,
            index_weights,
            indexer_softmax_scale,
            indexer_n_head_scale,
            has_indexer=index_q is not None,
            index_rope_interleave=self._index_rope_interleave,
            quantize_mqa=self._fp8_kv and self.kv_cache_dtype != "fp8_ds_mla",
        )

        if index_q is not None:
            self._run_indexer(q_c, index_q_fp8, None, index_weights_out)

        if attn_metadata is None or attn_metadata.num_actual_tokens == 0:
            output.zero_()
            return

        self._attend_mqa(ql_nope, mqa_q, attn_metadata, output)


class GlmLoopROCmLaterCycleAttention(GlmLoopROCmAttention):
    """Later-cycle attention: merges cycle-0 Top-K prefix bank with this slot's
    causal sliding-window bank in latent space before multiplying by `W_UV`."""

    loop_source_layer_name: str
    loop_window_offsets: torch.Tensor
    loop_prefix_bank: ROCMSparseMLABank
    loop_window_bank: ROCMSparseMLABank

    def share_glm_loop_source(
        self, source: DeepseekV32MLAAttention, window: int
    ) -> None:
        self._loop_source_attn = source
        for name in _SHARED_PROJECTIONS:
            setattr(self, name, getattr(source, name))
        cast(SparseMLACommonImpl[Any], self.impl).kv_b_proj = source.kv_b_proj
        self.bind_glm_loop_source(source.layer_name, window)

    def process_weights_after_loading(self) -> None:
        source = getattr(self, "_loop_source_attn", None)
        if source is None:
            super().process_weights_after_loading()
            return
        if not (hasattr(source, "W_UK_T") or hasattr(source, "W_K")):
            source.process_weights_after_loading()
        self.impl.process_weights_after_loading(self.act_dtype)
        for attr in (
            "W_UK_T",
            "W_UV",
            "W_UK_T_scale",
            "W_UV_scale",
            "W_K",
            "W_K_scale",
            "W_V",
            "W_V_scale",
            # Share the KV/query quantization scales with the source layer.
            # The alias slot has no checkpoint weights of its own, and the
            # dual-bank kernel keeps one-loop fast path only when both banks
            # share the same KV scale pointer (and storage).
            "_k_scale",
            "_v_scale",
            "_q_scale",
            "_prob_scale",
            "_k_scale_float",
            "_v_scale_float",
            "_q_scale_float",
            "_prob_scale_float",
            "_k_scale_cpu",
            "_v_scale_cpu",
        ):
            if hasattr(source, attr):
                setattr(self, attr, getattr(source, attr))

    def bind_glm_loop_source(self, source_layer_name: str, window: int) -> None:
        topk_indices_buffer = self.topk_indices_buffer
        assert topk_indices_buffer is not None

        self.loop_source_layer_name = source_layer_name
        if GlmLoopKVCacheOptions.from_vllm_config(self._vllm_config).swa:
            self.sliding_window = window
        # Descending offsets [0, -1, ..., -(window-1)] put valid keys first and
        # -1 masks at the tail when pos < window - 1.
        self.register_buffer(
            "loop_window_offsets",
            torch.arange(
                0,
                -window,
                -1,
                dtype=torch.int32,
                device=topk_indices_buffer.device,
            ),
            persistent=False,
        )
        impl = cast(ROCMAiterMLASparseImpl, self.impl)
        self.loop_prefix_bank = impl.prepare_sparse_bank(topk_indices_buffer.shape[-1])
        self.loop_window_bank = impl.prepare_sparse_bank(window)
        from vllm.platforms.rocm import on_gfx950

        self._use_fused_dual_fp8 = (
            on_gfx950()
            and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            and self.num_local_heads in (8, 16, 32, 64, 128)
        )

    def _step_cached_csr(
        self,
        cache_key: tuple[Any, ...],
        impl: ROCMAiterMLASparseImpl,
        bank: ROCMSparseMLABank,
        kv_cache: torch.Tensor,
        logical_topk: torch.Tensor,
        metadata: ROCMAiterMLASparseMetadata,
        *,
        unstrided: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def compute() -> tuple[torch.Tensor, torch.Tensor]:
            return impl.build_sparse_bank_csr(
                bank, kv_cache, logical_topk, metadata, unstrided=unstrided
            )

        if self.loop_step_cache is None:
            return compute()
        return self.loop_step_cache.get(cache_key, compute)

    def _attend_mqa(
        self,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        output: torch.Tensor,
    ) -> None:
        num_actual = attn_metadata.num_actual_tokens
        impl = cast(ROCMAiterMLASparseImpl, self.impl)
        assert self.topk_indices_buffer is not None

        source_metadata, source_layer, source_kv_cache, _ = get_attention_context(
            self.loop_source_layer_name
        )
        source_metadata = cast(ROCMAiterMLASparseMetadata, source_metadata)

        q_for_attn = self._build_q_for_attn(ql_nope, mqa_q, num_actual)
        q = impl.prepare_mqa_query(q_for_attn, self)

        prefix_topk = self.topk_indices_buffer[:num_actual]
        window_topk = self._step_window_indices(attn_metadata)

        # A specialized index launch publishes the source's top-k as an unstrided CSR
        # and leaves the logical buffer alone.
        published = (
            None
            if self.loop_step_cache is None
            else self.loop_step_cache.peek(
                ("published_csr", id(self.topk_indices_buffer))
            )
        )

        if (
            self._use_fused_dual_fp8
            and self.kv_cache.ndim in (3, 4)
            and source_kv_cache.ndim in (3, 4)
        ):
            win_csr = self._step_cached_csr(
                (
                    "csr_win",
                    True,
                    id(attn_metadata.block_table),
                    attn_metadata.block_size,
                    self.kv_cache.stride(0),
                    num_actual,
                ),
                impl,
                self.loop_window_bank,
                self.kv_cache,
                window_topk,
                attn_metadata,
                unstrided=True,
            )
            pre_csr = published or self._step_cached_csr(
                (
                    "csr_pre",
                    True,
                    id(self.topk_indices_buffer),
                    id(source_metadata.block_table),
                    source_metadata.block_size,
                    source_kv_cache.stride(0),
                    num_actual,
                ),
                impl,
                self.loop_prefix_bank,
                source_kv_cache,
                prefix_topk,
                source_metadata,
                unstrided=True,
            )
            merged = impl.forward_dual_sparse_banks(
                q,
                self.kv_cache,
                win_csr,
                source_kv_cache,
                pre_csr,
                attn_metadata,
                self,
                prefix_layer=source_layer,
            )
            self._compute_uv_out(merged, output, num_actual)
            return

        if published is not None:
            raise RuntimeError("the published top-k needs the fused dual-bank kernel")
        pre_csr = self._step_cached_csr(
            (
                "csr_pre",
                False,
                id(self.topk_indices_buffer),
                id(source_metadata.block_table),
                source_metadata.block_size,
                source_kv_cache.stride(0),
                num_actual,
            ),
            impl,
            self.loop_prefix_bank,
            source_kv_cache,
            prefix_topk,
            source_metadata,
            unstrided=False,
        )
        win_csr = self._step_cached_csr(
            (
                "csr_win",
                False,
                id(attn_metadata.block_table),
                attn_metadata.block_size,
                self.kv_cache.stride(0),
                num_actual,
            ),
            impl,
            self.loop_window_bank,
            self.kv_cache,
            window_topk,
            attn_metadata,
            unstrided=False,
        )

        prefix_out, prefix_lse = impl.forward_sparse_bank(
            self.loop_prefix_bank,
            q,
            source_kv_cache,
            prefix_topk,
            source_metadata,
            self,
            kv_layer=source_layer,
            precomputed_csr=pre_csr,
        )
        window_out, window_lse = impl.forward_sparse_bank(
            self.loop_window_bank,
            q,
            self.kv_cache,
            window_topk,
            attn_metadata,
            self,
            precomputed_csr=win_csr,
        )

        merged = torch.empty_like(prefix_out)
        merge_attn_states(
            merged,
            prefix_out,
            prefix_lse.transpose(0, 1).contiguous(),
            window_out,
            window_lse.transpose(0, 1).contiguous(),
        )
        self._compute_uv_out(merged, output, num_actual)

    def _step_window_indices(self, metadata: SparseMLACommonMetadata) -> torch.Tensor:
        def compute() -> torch.Tensor:
            return self._window_indices(self._sequence_positions(metadata))

        if self.loop_step_cache is None:
            return compute()
        return self.loop_step_cache.get("window", compute)

    def _window_indices(self, positions: torch.Tensor) -> torch.Tensor:
        window = positions.to(torch.int32).unsqueeze(1) + self.loop_window_offsets
        return torch.where(window >= 0, window, -1)
