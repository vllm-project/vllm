# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode split shared by the MiniMax M3 indexer and sparse backends.

Under adaptive verification, each decode request verifies 1 to 1 + K tokens, so
backends that support ragged decode pass `query_start_loc` and a
token-to-request map to their kernels instead of one uniform per-request query
length.
"""

from typing import Final

import torch

from vllm.config import VllmConfig
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
    decode_threshold,
    max_decode_query_len,
)
from vllm.v1.kv_cache_interface import AttentionSpec


class VarlenDecodeBackend(AttentionBackend):
    """Base of the MiniMax M3 indexer and sparse backends: one decode split for
    both, with ragged decode for subclasses that opt in via
    `supports_varlen_decode`."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        threshold = decode_threshold(
            vllm_config, kv_cache_spec, supports_spec_as_decode=True
        )
        assert threshold is not None
        self.decode_threshold: Final = threshold
        self.varlen_decode: Final = self._use_varlen_decode(vllm_config)
        self.token_to_req_buffer: Final = (
            torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                dtype=torch.int32,
                device=device,
            )
            if self.varlen_decode
            else None
        )

    @classmethod
    def supports_varlen_decode(cls) -> bool:
        return False

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        # Only backends with ragged decode kernels read per-request query
        # lengths from the device; the others assume uniform rows.
        return (
            super().supports_device_cpu_query_lens_mismatch()
            and cls.supports_varlen_decode()
        )

    @classmethod
    def _use_varlen_decode(cls, vllm_config: VllmConfig) -> bool:
        spec_config = vllm_config.speculative_config
        return (
            cls.supports_varlen_decode()
            and spec_config is not None
            and spec_config.enable_adaptive_verification
        )

    def get_cudagraph_support(self) -> AttentionCGSupport:
        # Full cudagraphs for uniform decode batches, incl. spec-decode verify
        # batches with >1 query token/request.
        return AttentionCGSupport.UNIFORM_BATCH

    def get_varlen_cudagraph_max_query_len(self) -> int | None:
        # Varlen decode replays decode-only batches of 1 to 1 + K tokens per
        # request; mixed prefill+decode batches never replay FULL graphs.
        return max_decode_query_len(self.vllm_config) if self.varlen_decode else None

    def _decode_query_layout(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        num_decodes: int,
        num_decode_tokens: int,
    ) -> tuple[int, torch.Tensor | None, torch.Tensor | None]:
        """Return `(decode_query_len, query_start_loc, token_to_req_indices)`.

        A ragged batch returns query length 0 plus the device layout; a uniform
        batch returns its query length and no layout tensors.
        """
        if self.varlen_decode:
            assert self.token_to_req_buffer is not None
            token_to_req = common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            )
            return (
                0,
                common_attn_metadata.query_start_loc[: num_decodes + 1],
                token_to_req[:num_decode_tokens],
            )
        qsl_cpu = common_attn_metadata.query_start_loc_cpu
        query_lens_cpu = qsl_cpu[1 : num_decodes + 1] - qsl_cpu[:num_decodes]
        decode_query_len = int(query_lens_cpu[0].item())
        assert decode_query_len > 0
        assert torch.all((query_lens_cpu == decode_query_len) | (query_lens_cpu == 0))
        assert num_decode_tokens == num_decodes * decode_query_len
        return decode_query_len, None, None
