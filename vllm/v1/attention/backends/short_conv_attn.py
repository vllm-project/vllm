# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any, ClassVar, Final

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointBuilder,
    MambaPrefillCheckpointMetadata,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata
from vllm.v1.attention.backends.mamba_attn import MambaCommonBackend
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    mamba_get_block_table_tensor,
)
from vllm.v1.kv_cache_interface import MambaSpec


class ShortConvAttentionBackend(MambaCommonBackend):
    _STEP_FIELDS: ClassVar[tuple[str, ...]] = MambaCommonBackend._STEP_FIELDS + (
        "checkpoint",
    )

    @staticmethod
    def get_name() -> str:
        return "SHORT_CONV_ATTN"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # causal_conv1d computes each token from its own window only.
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
        self.checkpoint_builder: Final = MambaPrefillCheckpointBuilder(
            vllm_config, kv_cache_spec, self.checkpoint_alignment
        )

    def _checkpoint_rows(self) -> list[int]:
        return list(range(self.num_reqs - self.num_prefills, self.num_reqs))

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        aligned_state_indices: torch.Tensor | None = None,
        num_accepted_tokens_buffer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        super().prepare(
            common_attn_metadata,
            for_cudagraph_capture,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            aligned_state_indices=aligned_state_indices,
            num_accepted_tokens_buffer=num_accepted_tokens_buffer,
        )
        self.checkpoint: MambaPrefillCheckpointMetadata | None = (
            self.checkpoint_builder.build(common_attn_metadata, self._checkpoint_rows())
            if self.num_prefills > 0
            else None
        )

    def prepare_from(
        self,
        source: AttentionBackend,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        super().prepare_from(source, block_table, slot_mapping, **kwargs)
        # Checkpoint destinations are block-table entries of this group.
        if self.checkpoint is not None:
            self.checkpoint = self.checkpoint.regather_state_indices(block_table)


class PleShortConvAttentionBackend(ShortConvAttentionBackend):
    """Short conv with speculative-decode (MTP) rows split from the regular
    decode/prefill rows, as the GDN backend does."""

    needs_causal_conv1d_metadata: ClassVar[bool] = False
    _STEP_FIELDS: ClassVar[tuple[str, ...]] = ShortConvAttentionBackend._STEP_FIELDS + (
        "num_spec_decodes",
        "num_spec_decode_tokens",
        "num_actual_tokens",
        "max_prefill_query_len",
        "query_start_loc",
        "state_indices_tensor",
        "has_initial_states_d",
        "non_spec_query_start_loc",
        "spec_query_start_loc",
        "spec_state_indices_tensor",
        "spec_sequence_masks",
        "spec_token_indx",
        "non_spec_token_indx",
        "num_decode_draft_tokens_cpu",
    )

    @staticmethod
    def get_name() -> str:
        return "PLE_SHORT_CONV_ATTN"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # The dilated PLE conv path has not been validated.
        return False

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        compilation_config = vllm_config.compilation_config
        self.use_full_cuda_graph: Final = (
            compilation_config.cudagraph_mode.has_full_cudagraphs()
        )
        max_tokens = vllm_config.scheduler_config.max_num_seqs * (
            self.num_spec_tokens + 1
        )
        max_capture_size = compilation_config.max_cudagraph_capture_size
        self.decode_cudagraph_max_tokens: Final = (
            max_tokens
            if max_capture_size is None
            else min(max_tokens, max_capture_size)
        )
        # The query length of spec-decode rows, the `max_query_len` of the
        # varlen spec causal_conv1d_update.
        self.spec_query_len: Final = self.num_spec_tokens + 1

        max_bs = self.decode_cudagraph_max_bs

        def buffer(*shape: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=device)

        self._spec_state_indices_tensor_buf: Final = buffer(max_bs)
        self._spec_sequence_masks_buf: Final = buffer(max_bs, dtype=torch.bool)
        self._spec_query_start_loc_buf: Final = buffer(max_bs + 1)
        self._spec_num_accepted_tokens_buf: Final = buffer(max_bs)
        self._has_initial_states_d_buf: Final = buffer(max_bs, dtype=torch.bool)

    @property
    def supports_prepare_from(self) -> bool:
        return False

    def _checkpoint_rows(self) -> list[int]:
        # The PLE conv exports over all non-spec rows (decodes, then prefills).
        return list(range(self.num_reqs))

    def _capture_spec_inputs(
        self, m: CommonAttentionMetadata
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The speculative inputs of a capture batch, which full CUDA graphs
        only take as decode-only batches."""
        assert (
            m.num_reqs <= self.decode_cudagraph_max_bs
            and m.num_actual_tokens <= self.decode_cudagraph_max_tokens
        ), (
            "ShortConv only supports decode-only full CUDAGraph capture. "
            f"Make sure batch size ({m.num_reqs}) <= "
            f"cudagraph capture size ({self.decode_cudagraph_max_bs}) and "
            f"number of tokens ({m.num_actual_tokens}) <= "
            f"token capture size ({self.decode_cudagraph_max_tokens})."
        )
        if not self.use_spec_decode:
            return None, None
        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = torch.diff(m.query_start_loc_cpu).sub_(1)
        assert num_decode_draft_tokens_cpu.shape == num_accepted_tokens.shape
        return num_accepted_tokens, num_decode_draft_tokens_cpu

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        aligned_state_indices: torch.Tensor | None = None,
        num_accepted_tokens_buffer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        if for_cudagraph_capture:
            num_accepted_tokens, num_decode_draft_tokens_cpu = (
                self._capture_spec_inputs(common_attn_metadata)
            )
        m = common_attn_metadata
        # -1 marks prefill and plain-decode requests, so any value >= 0 is a
        # (multi-query) spec-decode request.
        spec_sequence_masks_cpu: torch.Tensor | None = None
        if self.use_spec_decode and num_decode_draft_tokens_cpu is not None:
            candidate_mask = num_decode_draft_tokens_cpu[: m.num_reqs] >= 0
            if bool(candidate_mask.any().item()):
                spec_sequence_masks_cpu = candidate_mask

        if spec_sequence_masks_cpu is None:
            self._prepare_non_spec(m)
        else:
            assert num_accepted_tokens is not None
            self._prepare_spec(m, spec_sequence_masks_cpu, num_accepted_tokens)
        self.num_decode_draft_tokens_cpu = num_decode_draft_tokens_cpu

    def _prepare_non_spec(self, m: CommonAttentionMetadata) -> None:
        super().prepare(m)

        state_indices_d = self.state_indices_tensor_d
        if state_indices_d.dim() > 1:
            state_indices_d = state_indices_d[:, 0]
        state_indices_p = self.state_indices_tensor_p
        if self.num_prefills == 0:
            # Decode state indices are padded into a persistent tensor for
            # full CUDA graphs. Keep those rows so the PLE decode receives one
            # cache slot per graph-padded token.
            state_indices_tensor = state_indices_d
        elif self.num_decodes == 0:
            state_indices_tensor = state_indices_p[: self.num_prefills]
        else:
            state_indices_tensor = torch.cat(
                (state_indices_d, state_indices_p[: self.num_prefills])
            )

        has_initial_states_d = None
        if self.num_decodes > 0:
            num_computed_tokens = m.compute_num_computed_tokens()
            has_initial_states_d = num_computed_tokens[: self.num_decodes] > 0
            if (
                self.use_full_cuda_graph
                and self.num_prefills == 0
                and self.num_decodes <= self.decode_cudagraph_max_bs
            ):
                # Prepare tensors for CUDA graph replay. Padded rows have no
                # initial state and use NULL_BLOCK_ID in state_indices_d.
                num_decode_rows = state_indices_d.numel()
                self._has_initial_states_d_buf[: self.num_decodes].copy_(
                    has_initial_states_d, non_blocking=True
                )
                self._has_initial_states_d_buf[
                    self.num_decodes : num_decode_rows
                ].fill_(False)
                has_initial_states_d = self._has_initial_states_d_buf[:num_decode_rows]

        max_prefill_query_len = 0
        if self.num_prefills > 0:
            query_lens_cpu = torch.diff(m.query_start_loc_cpu)
            max_prefill_query_len = int(
                query_lens_cpu[self.num_decodes : self.num_decodes + self.num_prefills]
                .max()
                .item()
            )

        self.num_spec_decodes = 0
        self.num_spec_decode_tokens = 0
        self.num_actual_tokens = m.num_actual_tokens
        self.max_prefill_query_len = max_prefill_query_len
        self.query_start_loc = m.query_start_loc
        self.state_indices_tensor = state_indices_tensor
        self.has_initial_states_d = has_initial_states_d
        self.non_spec_query_start_loc = m.query_start_loc
        self.spec_query_start_loc = None
        self.spec_state_indices_tensor = None
        self.spec_sequence_masks = None
        self.spec_token_indx = None
        self.non_spec_token_indx = None

    def _prepare_spec(
        self,
        m: CommonAttentionMetadata,
        spec_sequence_masks_cpu: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
    ) -> None:
        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        query_lens_cpu = torch.diff(query_start_loc_cpu)
        block_table_tensor = mamba_get_block_table_tensor(
            m.block_table_tensor,
            m.seq_lens,
            self.kv_cache_spec,
            self.vllm_config.cache_config.enable_prefix_caching,
            self.num_speculative_blocks,
        )

        if query_start_loc.device.type == "cpu":
            spec_sequence_masks = spec_sequence_masks_cpu
        else:
            spec_sequence_masks = async_tensor_h2d(
                spec_sequence_masks_cpu, device=query_start_loc.device
            )

        has_initial_states_p = None
        has_initial_states_d = None

        # Per-request classification by mask, NOT by position. With
        # spec-decode, the front decode group can contain both spec-decode
        # requests and plain non-spec single-token decodes. Spec requests are
        # therefore not guaranteed to occupy the first num_spec_decodes slots.
        non_spec_mask_cpu = ~spec_sequence_masks_cpu
        decode_mask_cpu = non_spec_mask_cpu & (query_lens_cpu == 1)
        prefill_mask_cpu = non_spec_mask_cpu & (query_lens_cpu > 1)

        num_spec_decodes = int(spec_sequence_masks_cpu.sum().item())
        num_decodes = int(decode_mask_cpu.sum().item())
        num_prefills = int(prefill_mask_cpu.sum().item())
        num_decode_tokens = num_decodes
        num_prefill_tokens = int(query_lens_cpu[prefill_mask_cpu].sum().item())
        num_spec_decode_tokens = int(
            query_lens_cpu[spec_sequence_masks_cpu].sum().item()
        )
        # Max prefill query length, CPU-side (no device-to-host sync) for the
        # PLE dilated short-conv packing buffer.
        max_prefill_query_len = (
            int(query_lens_cpu[prefill_mask_cpu].max().item())
            if num_prefills > 0
            else 0
        )

        non_spec_req_idx: torch.Tensor | None = None

        if num_decodes == 0 and num_prefills == 0:
            # All real requests are speculative; zero-length padding is trailing.
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = block_table_tensor[:num_spec_decodes, 0]
            num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
            non_spec_state_indices_tensor = None
            spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
            non_spec_query_start_loc = None
        else:
            # Mixed batch: build a per-token group key consistent with the
            # request grouping above (spec=0 | decode=1 | prefill=2) and a
            # stable sort, so tokens of each request stay contiguous and in
            # request order. This yields spec tokens first, then the non-spec
            # [decode, prefill] tokens.
            query_lens = torch.diff(query_start_loc)
            spec_req_idx_cpu = spec_sequence_masks_cpu.nonzero(as_tuple=True)[0]
            decode_req_idx_cpu = decode_mask_cpu.nonzero(as_tuple=True)[0]
            prefill_req_idx_cpu = prefill_mask_cpu.nonzero(as_tuple=True)[0]
            non_spec_req_idx_cpu = torch.cat((decode_req_idx_cpu, prefill_req_idx_cpu))
            spec_req_idx = async_tensor_h2d(
                spec_req_idx_cpu, device=query_start_loc.device
            )
            non_spec_req_idx = async_tensor_h2d(
                non_spec_req_idx_cpu, device=query_start_loc.device
            )
            decode_req_idx = async_tensor_h2d(
                decode_req_idx_cpu, device=query_start_loc.device
            )
            req_group = torch.full(
                (m.num_reqs,),
                2,
                dtype=torch.int64,
                device=query_start_loc.device,
            )
            req_group.index_fill_(0, spec_req_idx, 0)
            req_group.index_fill_(0, decode_req_idx, 1)
            token_group = torch.repeat_interleave(
                req_group, query_lens, output_size=int(query_start_loc_cpu[-1])
            )
            token_perm = torch.argsort(token_group, stable=True)
            spec_token_indx = token_perm[:num_spec_decode_tokens]
            non_spec_token_indx = token_perm[num_spec_decode_tokens:]

            spec_state_indices_tensor = block_table_tensor[spec_req_idx, 0]
            num_accepted_tokens = num_accepted_tokens[spec_req_idx]
            non_spec_state_indices_tensor = block_table_tensor[non_spec_req_idx, 0]
            spec_query_start_loc = torch.zeros(
                num_spec_decodes + 1,
                dtype=torch.int32,
                device=query_start_loc.device,
            )
            torch.cumsum(query_lens[spec_req_idx], dim=0, out=spec_query_start_loc[1:])
            non_spec_query_start_loc = torch.zeros(
                num_decodes + num_prefills + 1,
                dtype=torch.int32,
                device=query_start_loc.device,
            )
            torch.cumsum(
                query_lens[non_spec_req_idx],
                dim=0,
                out=non_spec_query_start_loc[1:],
            )

        checkpoint = None
        if num_prefills > 0:
            checkpoint = self.checkpoint_builder.build(m, non_spec_req_idx_cpu.tolist())

        # The conv-state slots of the non-spec decode/prefill split.
        state_indices_tensor = (
            block_table_tensor[:0, 0]
            if non_spec_state_indices_tensor is None
            else non_spec_state_indices_tensor
        )

        # The regular decode/prefill state of the generic short-conv contract.
        query_start_loc_p = None
        query_start_loc_d = None
        state_indices_tensor_p = None
        state_indices_tensor_d = None
        if num_decodes > 0 or num_prefills > 0:
            num_computed_tokens = m.compute_num_computed_tokens()
            assert non_spec_req_idx is not None
            num_computed_tokens = num_computed_tokens[non_spec_req_idx]

            state_indices_tensor_d = state_indices_tensor[:num_decodes]
            state_indices_tensor_p = state_indices_tensor[
                num_decodes : num_decodes + num_prefills
            ]
            if num_decodes > 0:
                has_initial_states_d = num_computed_tokens[:num_decodes] > 0
                assert non_spec_query_start_loc is not None
                query_start_loc_d = non_spec_query_start_loc[: num_decodes + 1]
            if num_prefills > 0:
                has_initial_states_p = (
                    num_computed_tokens[num_decodes : num_decodes + num_prefills] > 0
                )
                assert non_spec_query_start_loc is not None
                query_start_loc_p = (
                    non_spec_query_start_loc[num_decodes:] - num_decode_tokens
                )

        # Prepare persistent tensors for CUDA graph capture and replay.
        # ``m.num_actual_tokens`` is already padded by the model runner.
        # Request-level buffers use ``m.num_reqs`` while token-level buffers
        # use their independently bounded token count.
        batch_size = m.num_reqs
        if (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_decodes == 0
            and num_spec_decodes <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_tokens
        ):
            self._spec_state_indices_tensor_buf[:num_spec_decodes].copy_(
                spec_state_indices_tensor, non_blocking=True
            )
            spec_state_indices_tensor = self._spec_state_indices_tensor_buf[:batch_size]
            spec_state_indices_tensor[num_spec_decodes:].fill_(NULL_BLOCK_ID)

            self._spec_sequence_masks_buf[:batch_size].copy_(
                spec_sequence_masks[:batch_size], non_blocking=True
            )
            spec_sequence_masks = self._spec_sequence_masks_buf[:batch_size]

            self._spec_query_start_loc_buf[: num_spec_decodes + 1].copy_(
                spec_query_start_loc, non_blocking=True
            )
            spec_num_query_tokens = spec_query_start_loc[-1]
            spec_query_start_loc = self._spec_query_start_loc_buf[: batch_size + 1]
            spec_query_start_loc[num_spec_decodes + 1 :].fill_(spec_num_query_tokens)

            self._spec_num_accepted_tokens_buf[:num_spec_decodes].copy_(
                num_accepted_tokens, non_blocking=True
            )
            num_accepted_tokens = self._spec_num_accepted_tokens_buf[:batch_size]
            num_accepted_tokens[num_spec_decodes:].fill_(1)

        self.num_prefills = num_prefills
        self.num_prefill_tokens = num_prefill_tokens
        self.num_decodes = num_decodes
        self.num_decode_tokens = num_decode_tokens
        self.num_reqs = m.num_reqs
        self.has_initial_states_p = has_initial_states_p
        self.query_start_loc_p = query_start_loc_p
        self.state_indices_tensor_p = state_indices_tensor_p
        self.state_indices_tensor_d = state_indices_tensor_d
        self.query_start_loc_d = query_start_loc_d
        self.num_accepted_tokens = num_accepted_tokens
        self.seq_lens = m.seq_lens
        self.nums_dict = None
        self.batch_ptr = None
        self.token_chunk_offset_ptr = None
        self.write_pos_d = None
        self.is_flush_d = None
        self.bc_pre_scratch = None
        self.replayssm_seq_lens_d = None
        self.replayssm_align_block_size = 0
        self.replayssm_scratch = None
        self.replayssm_state_indices_d = None
        self.checkpoint = checkpoint
        self.num_spec_decodes = num_spec_decodes
        self.num_spec_decode_tokens = num_spec_decode_tokens
        self.num_actual_tokens = m.num_actual_tokens
        self.max_prefill_query_len = max_prefill_query_len
        self.query_start_loc = query_start_loc
        self.state_indices_tensor = state_indices_tensor
        self.has_initial_states_d = has_initial_states_d
        self.non_spec_query_start_loc = non_spec_query_start_loc
        self.spec_query_start_loc = spec_query_start_loc
        self.spec_state_indices_tensor = spec_state_indices_tensor
        self.spec_sequence_masks = spec_sequence_masks
        self.spec_token_indx = spec_token_indx
        self.non_spec_token_indx = non_spec_token_indx
