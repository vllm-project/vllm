# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer attention for the drafter's sliding-window layers, with decode
steps on Ergo's split-KV kernel (`swa_attention.ergo_split_swa`)."""

from dataclasses import dataclass

import torch

from vllm import envs
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferImpl,
    FlashInferMetadata,
    FlashInferMetadataBuilder,
    FlashInferTrtllmAPIDecode,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

from .. import global_attention as ga
from .. import per_layer_kv_transfer
from .. import swa_attention as swa

logger = init_logger(__name__)


def query_tokens(vllm_config: VllmConfig) -> int:
    """Tokens per request in a draft step."""
    spec = vllm_config.speculative_config
    assert spec is not None and isinstance(
        spec.speculator_config, DFlashSpeculatorConfig
    )
    return spec.speculator_config.num_query_tokens


@dataclass
class SplitSwaMetadata(FlashInferMetadata):
    plan: torch.Tensor | None = None
    """How the step's keys are split over CTAs; None for a single request."""


class SplitSwaMetadataBuilder(FlashInferMetadataBuilder):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.window = self.window_left + 1
        self.q_len = query_tokens(vllm_config)
        self.num_ctas = ga.default_num_ctas(device.index)
        # Fixed address: CUDA graphs read the plan of every replay's step.
        rows = ga.plan_rows(self.num_ctas, vllm_config.scheduler_config.max_num_seqs)
        self.plan = torch.empty((rows, ga.PLAN_COLS), dtype=torch.int32, device=device)
        # The page size is only final here, not at model init.
        if ga.supported_page_slots(self.page_size):
            swa.SPLIT_SWA_JIT.register_warmup(self.q_len, self.window, self.page_size)

    def _build_plan(self, decode: FlashInferTrtllmAPIDecode) -> torch.Tensor:
        return ga.ergo_global_attn_plan(
            decode.seq_lens,
            decode.block_tables,
            self.num_ctas,
            out=self.plan,
            window=self.window,
            q_tokens=self.q_len,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SplitSwaMetadata:
        md = super().build(common_prefix_len, common_attn_metadata, fast_build)
        plan = None
        if (
            isinstance(md.decode, FlashInferTrtllmAPIDecode)
            and md.num_decodes > 1
            and md.decode.q_len_per_req == self.q_len
        ):
            # Attention reads the plan before its PDL wait. That is safe because
            # the first kernel launched after the plan's is not a PDL launch.
            plan = self._build_plan(md.decode)
        return SplitSwaMetadata(**vars(md), plan=plan)

    def update_draft_decode_metadata(  # ty: ignore[lost-keyword-for-regular-parameter]
        self, metadata: FlashInferMetadata
    ) -> None:
        # Draft steps advance seq_lens in place.
        if isinstance(metadata, SplitSwaMetadata) and metadata.plan is not None:
            assert isinstance(metadata.decode, FlashInferTrtllmAPIDecode)
            self._build_plan(metadata.decode)


class SplitSwaImpl(FlashInferImpl):
    q_len: int
    window: int

    def _supports(self, query, kv_cache, md, output) -> bool:
        decode = getattr(md, "decode", None)
        return (
            isinstance(decode, FlashInferTrtllmAPIDecode)
            and md.num_prefills == 0
            and md.causal is True
            and decode.q_len_per_req == self.q_len
            and decode.q_cu_seq_lens is None
            and decode.mask is None
            and md.num_decodes * self.q_len == md.num_decode_tokens
            and (md.num_decodes == 1 or md.plan is not None)
            and query.dtype == output.dtype == torch.bfloat16
            and query.stride()[1:] == (swa.HEAD_DIM, 1)
            and query.stride(0) % 16 == 0
            and query.data_ptr() % 32 == 0
            and output.is_contiguous()
            and output.data_ptr() % 32 == 0
            and self.sinks is None
            and not self.logits_soft_cap
            and swa.unsupported_split_cache(kv_cache, self.window) is None
        )

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        *args,
        **kwargs,
    ):
        if output_scale is not None or not self._supports(
            query, kv_cache, attn_metadata, output
        ):
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                *args,
                **kwargs,
            )
        n, decode = attn_metadata.num_decode_tokens, attn_metadata.decode
        swa.ergo_split_swa(
            query[:n].flatten(1),
            kv_cache,
            decode.block_tables,
            decode.seq_lens,
            output[:n].flatten(1),
            self.scale,
            self.window,
            plan=attn_metadata.plan,
        )
        return output


class SplitSwaBackend(FlashInferBackend):
    @staticmethod
    def get_builder_cls() -> type[SplitSwaMetadataBuilder]:
        return SplitSwaMetadataBuilder


def install(backbone, vllm_config: VllmConfig) -> int:
    """Move the layers the kernel supports to `SplitSwaBackend`; returns how many."""
    # The layers share one plan, so they must share one window.
    windows = {layer.self_attn.sliding_window for layer in backbone.layers}
    if (
        not current_platform.is_device_capability_family(100)
        or envs.VLLM_BATCH_INVARIANT
        or not vllm_config.kernel_config.enable_jit_warmup
        or vllm_config.parallel_config.use_ubatching
        or vllm_config.parallel_config.decode_context_parallel_size > 1
        or per_layer_kv_transfer(vllm_config)
        or vllm_config.compilation_config.cudagraph_mode.mixed_mode()
        == CUDAGraphMode.FULL
        or len(windows) != 1
    ):
        return 0
    q_len, count = query_tokens(vllm_config), 0
    for layer in backbone.layers:
        attention, attn = layer.self_attn, layer.self_attn.attn
        window = attention.sliding_window
        if (
            attn.attn_backend is not FlashInferBackend
            or not attention.causal
            or attn.kv_cache_torch_dtype != torch.bfloat16
            or not window
            or attention.head_dim != swa.HEAD_DIM
            or attention.num_kv_heads != 1
            or ga.unsupported_query(q_len, attention.num_heads) is not None
        ):
            continue
        attn.attn_backend = SplitSwaBackend
        attn.impl.__class__ = SplitSwaImpl
        attn.impl.q_len, attn.impl.window = q_len, window
        count += 1
    return count
