# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft attention beside an UltraQuant target.

UltraQuant pages are LBNHC. Shipping `ROCM_AITER_FA` is LBHNC/LHBNC, so the
two backends have no layout in common and the draft cannot be allocated next
to the target. This backend accepts LBNHC and reads a StreamingLLM span: a
sink of one whole KV page plus the last `dspark_draft_window` tokens (2048
by default). That is the DSpark draft path. Target verification stays on UltraQuant and
still sees the full context.

Selected by default when the target KV dtype is `ultraquant_4bit` and the
speculative config does not name a draft attention backend. The window is
`SpeculativeConfig.dspark_draft_window` (0 reads the full context).
"""

from dataclasses import replace

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.rocm_aiter_fa import (
    AiterFlashAttentionBackend,
    AiterFlashAttentionImpl,
    AiterFlashAttentionMetadata,
)
from vllm.v1.attention.ops.dspark_draft_window import (
    build_draft_window_sink_tables,
    dense_draft_block,
)
from vllm.v1.attention.ops.noncausal_decode import noncausal_decode_attention
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    is_quantized_kv_cache,
)

logger = init_logger(__name__)


def _window_decode_metadata(
    attn_metadata: AiterFlashAttentionMetadata,
    num_decodes: int,
    page_win: torch.Tensor,
    seq_win: torch.Tensor,
) -> AiterFlashAttentionMetadata:
    """Point decode rows at the packed window. Prefill rows stay full-context."""
    if num_decodes == attn_metadata.block_table.shape[0]:
        return replace(attn_metadata, block_table=page_win, seq_lens=seq_win)

    rest = attn_metadata.block_table[num_decodes:]
    win_w = page_win.shape[1]
    rest_w = rest.shape[1] if rest.numel() else 0
    out_w = max(win_w, rest_w)
    new_bt = torch.zeros(
        (attn_metadata.block_table.shape[0], out_w),
        device=page_win.device,
        dtype=page_win.dtype,
    )
    new_bt[:num_decodes, :win_w] = page_win
    if rest_w > 0:
        new_bt[num_decodes:, :rest_w] = rest

    src_seq = attn_metadata.seq_lens
    assert src_seq.device == page_win.device, (
        f"seq_lens is on {src_seq.device}, block_table on {page_win.device}"
    )
    new_seq = src_seq.clone()
    new_seq[:num_decodes] = seq_win
    return replace(attn_metadata, block_table=new_bt, seq_lens=new_seq)


class AiterFlashAttentionDSparkImpl(AiterFlashAttentionImpl):
    def __init__(self, *args, kv_sink_len: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The model hands the draft window over as the layer's sliding window,
        # with the sink length, so the cache manager and this impl read one
        # number. A layer with a sink is windowed by the gather below, and the
        # kernel must not apply the same window to the packed table again. A
        # layer with no sink keeps the kernel's own sliding window.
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

        The split-KV kernel takes that pair. It is the FP8 draft path. An
        unquantized cache stays on the parent, which is the UltraQuant draft.
        """
        decode = getattr(attn_metadata, "decode_metadata", None)
        return (
            is_quantized_kv_cache(self.kv_cache_dtype)
            and attn_metadata.causal is False
            and attn_metadata.num_decodes > 0
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_extends == 0
            and decode is not None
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
        num_decodes = int(getattr(attn_metadata, "num_decodes", 0) or 0)
        if attn_metadata is not None and self.draft_window:
            # The window gather rewrites decode rows only, and the cache manager
            # frees the middle of this draft's pages. A prefill or extend row
            # would read freed blocks, so it must never reach this layer, even
            # in a batch that has no decode rows. It cannot: the builder treats
            # a row as a decode when its query is at most
            # ``max_decode_query_len`` (1 + num_speculative_tokens), and a draft
            # step is N (or 1 + N for a speculators-format checkpoint) query
            # tokens per request, whatever the context length.
            assert attn_metadata.num_prefills == 0 and attn_metadata.num_extends == 0, (
                "windowed DSpark draft got prefill/extend rows: "
                f"prefills={attn_metadata.num_prefills}, "
                f"extends={attn_metadata.num_extends}"
            )
        if attn_metadata is not None and self.draft_window and num_decodes > 0:
            # kv_cache: [num_blocks, 2, block_size, ...]
            block_size = int(kv_cache.shape[2])
            page_win, seq_win = build_draft_window_sink_tables(
                attn_metadata.block_table[:num_decodes],
                attn_metadata.seq_lens[:num_decodes],
                block_size=block_size,
                window=self.draft_window,
                sink=self.kv_sink_len,
            )
            logger.info_once(
                "DSpark draft attention is AITER FA with an UltraQuant "
                "layout: the first KV page (%d tokens) plus the last %d "
                "tokens. Target verification is unchanged.",
                block_size,
                self.draft_window,
            )
            attn_metadata = _window_decode_metadata(
                attn_metadata, num_decodes, page_win, seq_win
            )
            if self._fp8_noncausal_decode(attn_metadata):
                key_cache, value_cache = self._split_kv_cache(kv_cache)
                key_cache = key_cache.view(current_platform.fp8_dtype())
                value_cache = value_cache.view(current_platform.fp8_dtype())
                num_decode_tokens = attn_metadata.num_decode_tokens
                decode_md = attn_metadata.decode_metadata
                # _fp8_noncausal_decode returns False unless this is set.
                assert decode_md is not None
                noncausal_decode_attention(
                    q=query[:num_decode_tokens],
                    k=key_cache,
                    v=value_cache,
                    out=output[:num_decode_tokens],
                    cu_seqlens_q=attn_metadata.query_start_loc[: num_decodes + 1],
                    max_seqlen_q=decode_md.max_query_len,
                    seqused_k=attn_metadata.seq_lens[:num_decodes],
                    block_table=attn_metadata.block_table[:num_decodes],
                    softmax_scale=self.scale,
                    k_descale=layer._k_scale,
                    v_descale=layer._v_scale,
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


class AiterFlashAttentionDSparkBackend(AiterFlashAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "ROCM_AITER_FA_DSPARK"

    @staticmethod
    def get_impl_cls() -> type[AiterFlashAttentionDSparkImpl]:
        return AiterFlashAttentionDSparkImpl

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
        # Any multiple of 16 is a block this backend reads whole. The draft
        # block is derived from the target page in ``customize_spec``, and it
        # depends on the model and the TP size, so no fixed size is listed.
        del kv_cache_spec
        return [MultipleOf(16)]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # The hybrid planner raises every attention block to the manager
        # block. A bf16 draft page at that size is several times an
        # UltraQuant page, and every target page is then padded up to it. Use
        # the largest block that divides the manager block and fits the
        # target page.
        spec = super().customize_spec(spec)
        config = get_current_vllm_config_or_none()
        target_page = (
            config.cache_config.mamba_page_size_padded if config is not None else None
        )
        # block_size 1 is the planner's per-token page probe, not a layer's block.
        if not target_page or spec.block_size == 1:
            return spec
        block = dense_draft_block(
            spec.block_size, spec.page_size_bytes // spec.block_size, target_page
        )
        if block is None:
            logger.warning_once(
                "No DSpark draft block fits the %d-byte target page. The draft "
                "keeps the manager block %d, so the target pages are padded.",
                target_page,
                spec.block_size,
            )
            return spec
        if block == spec.block_size:
            return spec
        logger.info_once(
            "DSpark draft block %d (manager block %d, target page %d bytes).",
            block,
            spec.block_size,
            target_page,
        )
        return replace(spec, block_size=block)
