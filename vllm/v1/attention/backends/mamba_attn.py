# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import abc
from typing import Any, ClassVar, Final

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.abstract import (
    get_kv_cache_checkpoint_alignment,
    get_mamba_num_speculative_blocks,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    get_replayssm_align_block_size,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
    decode_threshold,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
    mamba_get_block_table_tensor,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import MambaSpec


class MambaAttentionBackend(AttentionBackend):
    """A recurrent-state (Mamba-family) backend. Its `prepare` also takes the
    model state's per-step recurrent inputs."""

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    @property
    def uses_aligned_state_indices(self) -> bool:
        """Whether `prepare` reads the model state's precomputed
        prefix-caching state indices."""
        return False

    @abc.abstractmethod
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
        """Build the step's state. `num_accepted_tokens` and
        `num_decode_draft_tokens_cpu` describe speculative decode rows;
        `aligned_state_indices` is set when `uses_aligned_state_indices`.
        `num_accepted_tokens_buffer` is the model state's persistent buffer that
        `num_accepted_tokens` is a prefix of, which full CUDA graphs may read in
        place."""
        raise NotImplementedError


class MambaCommonBackend(MambaAttentionBackend):
    """The decode/prefill split, state indices and ReplaySSM decode state that
    the Mamba2 and short-conv backends share."""

    needs_causal_conv1d_metadata: ClassVar[bool] = True

    _STEP_FIELDS: ClassVar[tuple[str, ...]] = (
        "num_prefills",
        "num_prefill_tokens",
        "num_decodes",
        "num_decode_tokens",
        "num_reqs",
        "has_initial_states_p",
        "query_start_loc_p",
        "state_indices_tensor_p",
        "state_indices_tensor_d",
        "query_start_loc_d",
        "num_accepted_tokens",
        "seq_lens",
        "nums_dict",
        "batch_ptr",
        "token_chunk_offset_ptr",
        "write_pos_d",
        "is_flush_d",
        "bc_pre_scratch",
        "replayssm_seq_lens_d",
        "replayssm_align_block_size",
        "replayssm_scratch",
        "replayssm_state_indices_d",
    )
    """The per-step state `prepare` sets; subclasses extend it."""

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
        self.checkpoint_alignment: Final = get_kv_cache_checkpoint_alignment(
            vllm_config
        )
        num_spec_tokens = vllm_config.num_spec_tokens_for_verification
        self.num_spec_tokens: Final = num_spec_tokens
        self.use_spec_decode: Final = num_spec_tokens > 0
        self.decode_threshold: Final = decode_threshold(
            vllm_config, kv_cache_spec, 1, self.use_spec_decode
        )
        cache_config = vllm_config.cache_config
        # Of the layers sharing this group only Mamba2 decodes through
        # ReplaySSM; e.g. Qwen4Exp's PLE short conv sits next to its GDN layers.
        self.use_replayssm: Final = (
            cache_config.use_replayssm
            and kv_cache_spec.mamba_type == MambaAttentionBackendEnum.MAMBA2
        )
        self.replayssm_buffer_len: Final = cache_config.replayssm_buffer_len
        self.use_flashinfer_replayssm: Final = (
            self.use_replayssm and vllm_config.use_flashinfer_replayssm
        )
        self.use_replayssm_trackers: Final = (
            self.use_replayssm and vllm_config.use_replayssm_trackers
        )

        scheduler_config = vllm_config.scheduler_config
        max_capture_size = vllm_config.compilation_config.max_cudagraph_capture_size
        self.decode_cudagraph_max_bs: Final = (
            scheduler_config.max_num_seqs
            if max_capture_size is None
            else min(scheduler_config.max_num_seqs, max_capture_size)
        )
        max_bs = self.decode_cudagraph_max_bs

        # Persistent so full CUDA graphs keep reading the same addresses.
        self._state_indices_tensor_d_buf: Final = torch.empty(
            (max_bs, 1 + num_spec_tokens), dtype=torch.int32, device=device
        )
        self._num_accepted_tokens_buf: Final = (
            torch.empty((max_bs,), dtype=torch.int32, device=device)
            if self.use_spec_decode
            else None
        )
        # Filled on the GPU each step by plan_replayssm_decode.
        uses_ring_plan = self.use_replayssm and not self.use_replayssm_trackers
        plan_bs = max(max_bs, scheduler_config.max_num_seqs)
        self._write_pos_d_buf: Final = (
            torch.zeros((plan_bs,), dtype=torch.int32, device=device)
            if uses_ring_plan
            else None
        )
        self._is_flush_d_buf: Final = (
            torch.zeros((plan_bs,), dtype=torch.int8, device=device)
            if uses_ring_plan
            else None
        )
        # B_cache shape = (ngroups, replayssm_buffer_len, dstate); the page
        # layout is (conv_state, ssm_state, x_cache, B_cache, dt_cache).
        self._bc_pre_scratch_buf: Final = (
            torch.empty(
                (plan_bs, kv_cache_spec.shapes[3][0], self.replayssm_buffer_len),
                dtype=torch.float32,
                device=device,
            )
            if uses_ring_plan
            else None
        )
        self._replayssm_scratch_buf: Final = (
            self._allocate_flashinfer_replayssm_scratch()
            if self.use_replayssm_trackers and self.use_flashinfer_replayssm
            else None
        )
        # Full CUDA graphs retain capture-time tensor addresses, so the
        # contiguous first-column view ReplaySSM reads lives in a persistent
        # buffer refreshed before each replay.
        self._replayssm_state_indices_d_buf: Final = (
            torch.empty((max_bs,), dtype=torch.int32, device=device)
            if self.use_replayssm_trackers
            else None
        )

    def _allocate_flashinfer_replayssm_scratch(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from flashinfer.mamba.checkpointing_ssu import (
            allocate_checkpointing_ssu_scratch,
        )

        spec = self.kv_cache_spec
        assert isinstance(spec, MambaSpec)
        return allocate_checkpointing_ssu_scratch(
            batch_size=self.vllm_config.scheduler_config.max_num_seqs,
            num_heads=spec.shapes[2][0],
            num_predicted_tokens=1 + self.num_spec_tokens,
            max_window=self.replayssm_buffer_len,
            dtype=self.vllm_config.model_config.dtype,
            device=self.device,
        )

    def get_cudagraph_support(self) -> AttentionCGSupport:
        return AttentionCGSupport.UNIFORM_BATCH

    @property
    def supports_prepare_from(self) -> bool:
        return not self.use_spec_decode

    def _capture_num_accepted_tokens(
        self, m: CommonAttentionMetadata
    ) -> torch.Tensor | None:
        """The accepted counts of a capture batch, which full CUDA graphs only
        take as decode-only batches."""
        assert (
            m.max_query_len <= 1 + self.num_spec_tokens
            and m.num_reqs <= self.decode_cudagraph_max_bs
        ), (
            "Mamba only supports decode-only full CUDAGraph capture. "
            "Make sure all cudagraph capture sizes <= max_num_seq."
        )
        assert m.max_query_len == 1 + self.num_spec_tokens  # decode-only
        return torch.diff(m.query_start_loc) if self.use_spec_decode else None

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
            num_accepted_tokens = self._capture_num_accepted_tokens(
                common_attn_metadata
            )
            num_decode_draft_tokens_cpu = None
        m = common_attn_metadata
        num_reqs = m.num_reqs

        # Treat multi-token queries as decode requests when speculative decoding
        # is enabled. Otherwise, use the default decode threshold to prevent
        # misclassification of prefill queries as decode requests.
        threshold = self.decode_threshold if num_accepted_tokens is not None else 1

        # FULL-CG dispatch is shape-based, so one-token prefills with prior
        # Mamba state can replay a decode graph while `is_prefilling` is still
        # true. Treat them as decode/update rows. This is required for NIXL
        # disagg's h(N-1)->N recompute path and for sporadic final single-token
        # prefill chunks that land in a `uniform` FULL-CG batch. Relies on
        # `reorder` putting short extends before pure prefills.
        is_prefilling = m.is_prefilling
        assert is_prefilling is not None
        seq_lens_cpu = m.seq_lens_cpu_upper_bound
        assert seq_lens_cpu is not None
        query_lens_cpu = torch.diff(m.query_start_loc_cpu)

        # First prompt chunks have no prior Mamba state and must stay prefills.
        stateful_prefill_rows = is_prefilling & (seq_lens_cpu > query_lens_cpu)
        prefill_to_decode = stateful_prefill_rows & (query_lens_cpu == 1)

        # The scheduler may pad a one-token remote prompt tail with placeholder
        # drafts to retain the uniform K+1 decode graph. This is a speculative
        # decode transaction even though the real token is still in the prompt:
        # the decode kernels keep h(N) in the running slot and h(N+i) in scratch
        # slots, so normal acceptance rollback remains valid. The prefill kernels
        # only return h(N+K) and cannot roll the placeholders back.
        if num_decode_draft_tokens_cpu is not None:
            prefill_to_decode |= (
                stateful_prefill_rows
                & (num_decode_draft_tokens_cpu >= 0)
                & (query_lens_cpu == num_decode_draft_tokens_cpu + 1)
            )

        if torch.any(prefill_to_decode).item():
            # ReplaySSM appends these rows to the ring left empty by the
            # previous prefill chunk, like any other decode step.
            is_prefilling = is_prefilling.clone()
            is_prefilling[prefill_to_decode] = False
            m = m.replace(is_prefilling=is_prefilling)

        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                m,
                decode_threshold=threshold,
                treat_short_extends_as_decodes=False,
            )
        )

        state_indices_tensor = (
            aligned_state_indices
            if aligned_state_indices is not None
            else mamba_get_block_table_tensor(
                m.block_table_tensor,
                m.seq_lens,
                self.kv_cache_spec,
                self.vllm_config.cache_config.enable_prefix_caching,
                self.num_speculative_blocks,
            )
        )
        if state_indices_tensor.dim() == 1:
            state_indices_tensor = state_indices_tensor.unsqueeze(-1)
        state_indices_tensor_d, state_indices_tensor_p = torch.split(
            state_indices_tensor, [num_decodes, num_prefills], dim=0
        )

        query_start_loc_d = None
        if num_decodes > 0 and self.use_spec_decode:
            query_start_loc_d = m.query_start_loc[: num_decodes + 1]
            # Single-token prefill chunks can be reclassified as decodes before
            # speculative decoding has produced acceptance counts. Treat each
            # token as accepted so recurrent state and ReplaySSM trackers follow
            # the normal speculative-decode path.
            num_accepted_tokens = (
                torch.diff(query_start_loc_d)
                if num_accepted_tokens is None
                else num_accepted_tokens[:num_decodes]
            )

        query_start_loc_p = None
        has_initial_states_p = None
        nums_dict, batch_ptr, token_chunk_offset_ptr = None, None, None
        if num_prefills > 0:
            num_computed_tokens = m.compute_num_computed_tokens()
            query_start_loc_p = (
                m.query_start_loc[-num_prefills - 1 :] - num_decode_tokens
            )
            has_initial_states_p = (
                num_computed_tokens[num_reqs - num_prefills : num_reqs] > 0
            )
            if self.needs_causal_conv1d_metadata:
                nums_dict, batch_ptr, token_chunk_offset_ptr = (
                    compute_causal_conv1d_metadata(
                        m.query_start_loc_cpu[-num_prefills - 1 :] - num_decode_tokens,
                        device=m.query_start_loc.device,
                    )
                )

        write_pos_d = None
        is_flush_d = None
        replayssm_seq_lens_d = None
        replayssm_align_block_size = 0
        if self._write_pos_d_buf is not None and num_decodes > 0:
            assert self._is_flush_d_buf is not None
            write_pos_d = self._write_pos_d_buf[:num_decodes]
            is_flush_d = self._is_flush_d_buf[:num_decodes]
            cache_config = self.vllm_config.cache_config
            if cache_config.enable_prefix_caching:
                # All rows, so a padded full-CUDA-graph batch can reuse it.
                replayssm_seq_lens_d = m.seq_lens[:num_reqs]
                replayssm_align_block_size = get_replayssm_align_block_size(
                    cache_config, self.kv_cache_spec.block_size
                )

        replayssm_scratch = None
        if self.use_flashinfer_replayssm and num_decodes > 0:
            assert self._replayssm_scratch_buf is not None
            replayssm_scratch = tuple(
                t[:num_decodes] for t in self._replayssm_scratch_buf
            )

        self.num_prefills = num_prefills
        self.num_prefill_tokens = num_prefill_tokens
        self.num_decodes = num_decodes
        self.num_decode_tokens = num_decode_tokens
        self.num_reqs = num_reqs
        self.has_initial_states_p = has_initial_states_p
        self.query_start_loc_p = query_start_loc_p
        self.state_indices_tensor_p = state_indices_tensor_p[:, 0]
        self.state_indices_tensor_d = state_indices_tensor_d[
            :, : 1 + self.num_spec_tokens
        ]
        self.query_start_loc_d = query_start_loc_d
        self.num_accepted_tokens = num_accepted_tokens
        self.seq_lens = m.seq_lens
        self.nums_dict = nums_dict
        self.batch_ptr = batch_ptr
        self.token_chunk_offset_ptr = token_chunk_offset_ptr
        self.write_pos_d = write_pos_d
        self.is_flush_d = is_flush_d
        self.bc_pre_scratch = (
            None
            if self._bc_pre_scratch_buf is None or num_decodes == 0
            else self._bc_pre_scratch_buf[:num_decodes]
        )
        self.replayssm_seq_lens_d = replayssm_seq_lens_d
        self.replayssm_align_block_size = replayssm_align_block_size
        self.replayssm_scratch = replayssm_scratch
        self._stage_full_cudagraph(aligned_state_indices, num_accepted_tokens_buffer)

    def prepare_from(
        self,
        source: AttentionBackend,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        aligned_state_indices: torch.Tensor | None = None,
        num_accepted_tokens_buffer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        """Re-gather this group's state indices. The other state is
        batch-level and stays shared with `source`."""
        assert type(source) is type(self)
        for name in self._STEP_FIELDS:
            setattr(self, name, getattr(source, name))
        state_indices_tensor = (
            aligned_state_indices
            if aligned_state_indices is not None
            else mamba_get_block_table_tensor(
                block_table,
                self.seq_lens,
                self.kv_cache_spec,
                self.vllm_config.cache_config.enable_prefix_caching,
                self.num_speculative_blocks,
            )
        )
        if state_indices_tensor.dim() == 1:
            state_indices_tensor = state_indices_tensor.unsqueeze(-1)
        assert self.num_prefills + self.num_decodes == state_indices_tensor.shape[0], (
            "Mismatch in number of requests when updating block table."
            f" Expected {self.num_prefills + self.num_decodes}, "
            f"got {state_indices_tensor.shape[0]}."
        )
        state_indices_tensor_d, state_indices_tensor_p = torch.split(
            state_indices_tensor, [self.num_decodes, self.num_prefills], dim=0
        )
        self.state_indices_tensor_d = state_indices_tensor_d[
            :, : 1 + self.num_spec_tokens
        ]
        self.state_indices_tensor_p = state_indices_tensor_p[:, 0]
        self._stage_full_cudagraph(aligned_state_indices, num_accepted_tokens_buffer)

    def _stage_full_cudagraph(
        self,
        aligned_state_indices: torch.Tensor | None,
        num_accepted_tokens_buffer: torch.Tensor | None,
    ) -> None:
        """Move the decode state into persistent buffers when this step may
        replay a full CUDA graph, which only decode-only batches do.

        A model-state buffer the per-step input is a view of serves as the graph
        input in place when its layout matches: the aligned state indices (not
        under ReplaySSM, which reserves no per-draft state blocks) and
        `num_accepted_tokens_buffer`.
        """
        replayssm_state_indices_d = None
        if (
            self.num_prefills == 0
            and self.num_decodes <= self.decode_cudagraph_max_bs
            and self.vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
        ):
            padded_bs = self.num_reqs
            num_decodes = self.num_decodes
            state_indices_buf = self._state_indices_tensor_d_buf
            if (
                aligned_state_indices is not None
                and aligned_state_indices.shape[1:] == state_indices_buf.shape[1:]
            ):
                state_indices_buf = aligned_state_indices
            if state_indices_buf.data_ptr() != self.state_indices_tensor_d.data_ptr():
                state_indices_buf[:num_decodes].copy_(
                    self.state_indices_tensor_d, non_blocking=True
                )
            self.state_indices_tensor_d = state_indices_buf[:padded_bs]
            self.state_indices_tensor_d[num_decodes:] = NULL_BLOCK_ID

            if self.use_spec_decode and self.num_accepted_tokens is not None:
                assert self.query_start_loc_d is not None
                self.query_start_loc_d = self.query_start_loc_d[: padded_bs + 1]
                accepted_buf = (
                    num_accepted_tokens_buffer
                    if num_accepted_tokens_buffer is not None
                    else self._num_accepted_tokens_buf
                )
                assert accepted_buf is not None
                if accepted_buf.data_ptr() != self.num_accepted_tokens.data_ptr():
                    accepted_buf[:num_decodes].copy_(
                        self.num_accepted_tokens, non_blocking=True
                    )
                self.num_accepted_tokens = accepted_buf[:padded_bs]
                self.num_accepted_tokens[num_decodes:] = 1  # pad with 1st slot index

            if self._write_pos_d_buf is not None:
                assert self._is_flush_d_buf is not None
                # Planned on the GPU inside the graph; padded rows have
                # NULL_BLOCK_ID slots and are planned as no-ops.
                self.write_pos_d = self._write_pos_d_buf[:padded_bs]
                self.is_flush_d = self._is_flush_d_buf[:padded_bs]
                if self._bc_pre_scratch_buf is not None:
                    self.bc_pre_scratch = self._bc_pre_scratch_buf[:padded_bs]
            elif self._replayssm_state_indices_d_buf is not None:
                if self._replayssm_scratch_buf is not None:
                    self.replayssm_scratch = tuple(
                        t[:padded_bs] for t in self._replayssm_scratch_buf
                    )
                self._replayssm_state_indices_d_buf[:padded_bs].copy_(
                    self.state_indices_tensor_d[:, 0], non_blocking=True
                )
                replayssm_state_indices_d = self._replayssm_state_indices_d_buf[
                    :padded_bs
                ]

        if self.use_replayssm_trackers and replayssm_state_indices_d is None:
            replayssm_state_indices_d = self.state_indices_tensor_d[:, 0].contiguous()
        self.replayssm_state_indices_d = replayssm_state_indices_d
