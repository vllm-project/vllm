# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any, Final

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.abstract import (
    get_kv_cache_checkpoint_alignment,
    get_mamba_num_speculative_blocks,
)
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
    decode_threshold,
)
from vllm.v1.attention.backends.utils import (
    PAD_SLOT_ID,
    mamba_get_block_table_tensor,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import MambaSpec


class LinearAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "LINEAR_ATTN"

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.num_speculative_blocks: Final = get_mamba_num_speculative_blocks(
            vllm_config
        )

    def get_cudagraph_support(self) -> AttentionCGSupport:
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        m = common_attn_metadata
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(m, decode_threshold=1)
        )
        self.num_prefills = num_prefills
        self.num_prefill_tokens = num_prefill_tokens
        self.num_decodes = num_decodes
        self.num_decode_tokens = num_decode_tokens
        self.query_start_loc = m.query_start_loc
        self.seq_lens = m.seq_lens
        self.state_indices_tensor = mamba_get_block_table_tensor(
            m.block_table_tensor,
            m.seq_lens,
            self.kv_cache_spec,
            self.vllm_config.cache_config.enable_prefix_caching,
            self.num_speculative_blocks,
        )[:, 0]


class BailingLinearAttentionBackend(LinearAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "BAILING_LINEAR_ATTN"

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        num_spec_tokens = vllm_config.num_speculative_tokens
        self.num_spec_tokens: Final = num_spec_tokens
        self.use_spec_decode: Final = num_spec_tokens > 0
        self.decode_threshold: Final = decode_threshold(
            vllm_config, kv_cache_spec, 1, self.use_spec_decode
        )
        max_bs = vllm_config.scheduler_config.max_num_seqs
        max_capture_size = vllm_config.compilation_config.max_cudagraph_capture_size
        if max_capture_size is not None:
            max_bs = min(max_bs, max_capture_size)
        self.decode_cudagraph_max_bs: Final = max_bs

        def buffer(*shape: int) -> torch.Tensor:
            return torch.empty(shape, dtype=torch.int32, device=device)

        self._decode_state_indices_tensor_buf: Final = buffer(
            max_bs, 1 + num_spec_tokens
        )
        self._decode_legacy_state_indices_tensor_buf: Final = buffer(max_bs)
        self._decode_query_start_loc_buf: Final = buffer(max_bs + 1)
        self._decode_num_accepted_tokens_buf: Final = buffer(max_bs)
        self.checkpoint_builder: Final = MambaPrefillCheckpointBuilder(
            vllm_config,
            kv_cache_spec,
            get_kv_cache_checkpoint_alignment(vllm_config),
        )

    def get_cudagraph_support(self) -> AttentionCGSupport:
        return AttentionCGSupport.UNIFORM_BATCH

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        if for_cudagraph_capture:
            num_accepted_tokens = None
            if self.use_spec_decode:
                assert common_attn_metadata.max_query_len <= 1 + self.num_spec_tokens, (
                    "Bailing linear attention only supports speculative decoding "
                    "with query length <= 1 + number of speculative tokens."
                )
                num_accepted_tokens = torch.diff(common_attn_metadata.query_start_loc)

        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        num_reqs = common_attn_metadata.num_reqs
        use_spec_decode = self.use_spec_decode and num_accepted_tokens is not None

        state_indices_tensor = mamba_get_block_table_tensor(
            common_attn_metadata.block_table_tensor,
            common_attn_metadata.seq_lens,
            self.kv_cache_spec,
            self.vllm_config.cache_config.enable_prefix_caching,
            self.num_speculative_blocks,
        )
        if state_indices_tensor.dim() == 1:
            state_indices_tensor = state_indices_tensor.unsqueeze(-1)

        threshold = self.decode_threshold if use_spec_decode else 1
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=threshold,
            )
        )
        state_indices_tensor_d, state_indices_tensor_p = torch.split(
            state_indices_tensor,
            [num_decodes, num_prefills],
            dim=0,
        )
        state_indices_tensor_p = state_indices_tensor_p[:, 0]
        checkpoint = None
        if num_prefills > 0:
            checkpoint = self.checkpoint_builder.build(
                common_attn_metadata, list(range(num_decodes, num_reqs))
            )

        query_start_loc_d = None
        if use_spec_decode:
            assert num_accepted_tokens is not None
            state_indices_tensor_d = state_indices_tensor_d[
                :, : 1 + self.num_spec_tokens
            ]
            query_start_loc_d = query_start_loc[: num_decodes + 1]
            num_accepted_tokens = num_accepted_tokens[:num_decodes]
        else:
            state_indices_tensor_d = state_indices_tensor_d[:, 0]

        legacy_state_indices_tensor = state_indices_tensor[:, 0]
        cudagraph_mode = self.vllm_config.compilation_config.cudagraph_mode
        use_full_cudagraph = (
            cudagraph_mode is not None and cudagraph_mode.has_full_cudagraphs()
        )
        if (
            num_prefills == 0
            and num_decodes <= self.decode_cudagraph_max_bs
            and use_full_cudagraph
        ):
            padded_bs = num_reqs
            is_padded_decode = seq_lens[:num_decodes] == 0
            if state_indices_tensor_d.dim() > 1:
                state_indices_tensor_d = torch.where(
                    is_padded_decode.unsqueeze(1),
                    torch.full_like(state_indices_tensor_d, PAD_SLOT_ID),
                    state_indices_tensor_d,
                )
                self._decode_state_indices_tensor_buf[:num_decodes].copy_(
                    state_indices_tensor_d,
                    non_blocking=True,
                )
                state_indices_tensor_d = self._decode_state_indices_tensor_buf[
                    :padded_bs
                ]
                state_indices_tensor_d[num_decodes:] = PAD_SLOT_ID

            self._decode_legacy_state_indices_tensor_buf[:num_decodes].copy_(
                torch.where(
                    is_padded_decode,
                    torch.full_like(
                        legacy_state_indices_tensor[:num_decodes],
                        PAD_SLOT_ID,
                    ),
                    legacy_state_indices_tensor[:num_decodes],
                ),
                non_blocking=True,
            )
            legacy_state_indices_tensor = self._decode_legacy_state_indices_tensor_buf[
                :padded_bs
            ]
            legacy_state_indices_tensor[num_decodes:] = PAD_SLOT_ID
            if state_indices_tensor_d.dim() == 1:
                state_indices_tensor_d = legacy_state_indices_tensor

            if use_spec_decode and num_accepted_tokens is not None:
                assert query_start_loc_d is not None
                self._decode_query_start_loc_buf[: num_decodes + 1].copy_(
                    query_start_loc_d,
                    non_blocking=True,
                )
                decode_num_query_tokens = query_start_loc_d[-1]
                query_start_loc_d = self._decode_query_start_loc_buf[: padded_bs + 1]
                query_start_loc_d[num_decodes + 1 :] = decode_num_query_tokens

                self._decode_num_accepted_tokens_buf[:num_decodes].copy_(
                    num_accepted_tokens,
                    non_blocking=True,
                )
                num_accepted_tokens = self._decode_num_accepted_tokens_buf[:padded_bs]
                num_accepted_tokens[num_decodes:] = 1

        self.num_prefills = num_prefills
        self.num_prefill_tokens = num_prefill_tokens
        self.num_decodes = num_decodes
        self.num_decode_tokens = num_decode_tokens
        self.query_start_loc = query_start_loc
        self.seq_lens = seq_lens
        self.state_indices_tensor = legacy_state_indices_tensor
        self.state_indices_tensor_d = state_indices_tensor_d
        self.state_indices_tensor_p = state_indices_tensor_p
        self.num_accepted_tokens = num_accepted_tokens
        self.query_start_loc_d = query_start_loc_d
        self.checkpoint = checkpoint
