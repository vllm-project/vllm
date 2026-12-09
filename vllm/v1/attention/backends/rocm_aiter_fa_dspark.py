# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft attention beside an UltraQuant target.

UltraQuant pages are LBNHC. Shipping `ROCM_AITER_FA` is LBHNC/LHBNC, so the
two backends have no layout in common and the draft cannot be allocated next
to the target. This backend accepts LBNHC and reads a StreamingLLM span: the
first draft KV page as a sink plus the last `dspark_draft_window` tokens.
Target verification stays on UltraQuant and still sees the full context.

Selected by default when the target KV dtype is `ultraquant_4bit`, AITER MHA
is enabled, and the speculative config does not name a draft attention
backend. The window is `SpeculativeConfig.dspark_draft_window` (0 reads the
full context).
"""

from dataclasses import replace

import torch

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata, MultipleOf
from vllm.v1.attention.backends.rocm_aiter_fa import (
    AiterFlashAttentionBackend,
    AiterFlashAttentionImpl,
    AiterFlashAttentionMetadata,
    AiterFlashAttentionMetadataBuilder,
)
from vllm.v1.attention.ops.dspark_draft_window import (
    build_draft_window_sink_tables,
    draft_window_table_width,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVQuantMode,
    is_quantized_kv_cache,
)

logger = init_logger(__name__)


class AiterFlashAttentionDSparkImpl(AiterFlashAttentionImpl):
    def __init__(self, *args, kv_sink_len: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The model hands the draft window over as the layer's sliding window,
        # with the sink length, so the cache manager and this impl read one
        # number. The metadata builder packs the sink and the window into the
        # block table, so the kernel must not apply the window again.
        self.kv_sink_len = kv_sink_len
        self.draft_window = 0
        if kv_sink_len > 0:
            assert self.sliding_window[0] != -1, "a sink needs a window"
            self.draft_window = self.sliding_window[0] + 1
            self.sliding_window = (-1, -1)

    def _fp8_noncausal_decode(
        self,
        attn_metadata: AiterFlashAttentionMetadata,
    ) -> bool:
        """The parent FA path rejects a bf16 query against an fp8 cache.

        `unified_attention` takes that pair. It is the FP8 draft path, with or
        without the window. An unquantized cache stays on the parent, which is
        the UltraQuant draft.
        """
        return (
            is_quantized_kv_cache(self.kv_cache_dtype)
            and attn_metadata.causal is False
            and attn_metadata.num_decodes > 0
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_extends == 0
            and attn_metadata.decode_metadata is not None
            and self.sliding_window[0] == -1
            and self.sinks is None
            and self.alibi_slopes is None
            and not self.logits_soft_cap
            and self.kv_sharing_target_layer_name is None
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata: AiterFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is not None and self._fp8_noncausal_decode(attn_metadata):
            key_cache, value_cache = self._split_kv_cache(kv_cache)
            key_cache = key_cache.view(current_platform.fp8_dtype())
            value_cache = value_cache.view(current_platform.fp8_dtype())
            num_decodes = attn_metadata.num_decodes
            num_decode_tokens = attn_metadata.num_decode_tokens
            decode_md = attn_metadata.decode_metadata
            assert decode_md is not None
            descale_shape = (num_decodes, key_cache.shape[2])
            unified_attention(
                q=query[:num_decode_tokens],
                k=key_cache,
                v=value_cache,
                out=output[:num_decode_tokens],
                cu_seqlens_q=attn_metadata.query_start_loc[: num_decodes + 1],
                max_seqlen_q=decode_md.max_query_len,
                seqused_k=attn_metadata.seq_lens[:num_decodes],
                max_seqlen_k=attn_metadata.max_seq_len,
                softmax_scale=self.scale,
                causal=False,
                window_size=(-1, -1),
                block_table=attn_metadata.block_table[:num_decodes],
                softcap=0,
                q_descale=None,
                k_descale=layer._k_scale.expand(descale_shape),
                v_descale=layer._v_scale.expand(descale_shape),
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            )
            return output
        return super().forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )


class AiterFlashAttentionDSparkMetadataBuilder(AiterFlashAttentionMetadataBuilder):
    """Points every row at the sink pages plus the recent window, once per step."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        windows = {
            (layer.impl.draft_window, layer.impl.kv_sink_len)
            for name, layer in get_layers_from_vllm_config(
                vllm_config, Attention
            ).items()
            if name in layer_names
            and isinstance(layer.impl, AiterFlashAttentionDSparkImpl)
        }
        assert len(windows) <= 1, f"one draft window per KV cache group: {windows}"
        self.draft_window, self.draft_sink = windows.pop() if windows else (0, 0)
        # Persistent so full CUDA graphs keep reading the same storage.
        self._window_block_table: torch.Tensor | None = None
        self._window_seq_lens: torch.Tensor | None = None
        if self.draft_window:
            max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            width = draft_window_table_width(
                self.block_size, self.draft_window, self.draft_sink
            )
            self._window_block_table = torch.zeros(
                (max_num_reqs, width), dtype=torch.int32, device=device
            )
            self._window_seq_lens = torch.zeros(
                max_num_reqs, dtype=torch.int32, device=device
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AiterFlashAttentionMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if self._window_block_table is None:
            return metadata
        assert self._window_seq_lens is not None
        # The cache manager frees the draft pages between the sink and the
        # window, so no row may read the full table. A draft step is N (or
        # 1 + N for a speculators-format checkpoint) query tokens per request,
        # at most `max_decode_query_len`, so every row is a decode.
        assert metadata.num_prefills == 0 and metadata.num_extends == 0, (
            "windowed DSpark draft got prefill/extend rows: "
            f"prefills={metadata.num_prefills}, extends={metadata.num_extends}"
        )
        num_reqs = metadata.seq_lens.shape[0]
        block_table, seq_lens = build_draft_window_sink_tables(
            metadata.block_table[:num_reqs],
            metadata.seq_lens,
            block_size=self.block_size,
            window=self.draft_window,
            sink=self.draft_sink,
        )
        window_block_table = self._window_block_table[:num_reqs]
        window_seq_lens = self._window_seq_lens[:num_reqs]
        window_block_table.copy_(block_table)
        window_seq_lens.copy_(seq_lens)
        logger.info_once(
            "DSpark draft attention reads the first KV page (%d tokens) plus "
            "the last %d tokens. Target verification is unchanged.",
            self.block_size,
            self.draft_window,
        )
        return replace(
            metadata, block_table=window_block_table, seq_lens=window_seq_lens
        )


class AiterFlashAttentionDSparkBackend(AiterFlashAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "ROCM_AITER_FA_DSPARK"

    @staticmethod
    def get_impl_cls() -> type[AiterFlashAttentionDSparkImpl]:
        return AiterFlashAttentionDSparkImpl

    @staticmethod
    def get_builder_cls() -> type[AiterFlashAttentionDSparkMetadataBuilder]:
        return AiterFlashAttentionDSparkMetadataBuilder

    @classmethod
    def supports_kv_sink_window(cls) -> bool:
        return True

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # LBNHC first so the draft allocates next to an UltraQuant target.
        return (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC, KVCacheLayout.LHBNC)

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        del default_block_size
        return 64

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # The draft's sliding-window block is fitted to the hybrid page, so it
        # depends on the model and the TP size; any multiple of 16 is read whole.
        del kv_cache_spec
        return [MultipleOf(16)]
