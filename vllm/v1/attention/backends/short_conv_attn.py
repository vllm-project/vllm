# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointBuilder,
    MambaPrefillCheckpointMetadata,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mamba_attn import (
    BaseMambaAttentionMetadata,
    BaseMambaAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    mamba_get_block_table_tensor,
)
from vllm.v1.kv_cache_interface import MambaSpec


class ShortConvAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "SHORT_CONV_ATTN"

    @staticmethod
    def get_builder_cls() -> type["ShortConvAttentionMetadataBuilder"]:
        return ShortConvAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # causal_conv1d computes each token from its own window only.
        return True


@dataclass
class ShortConvAttentionMetadata(BaseMambaAttentionMetadata):
    checkpoint: MambaPrefillCheckpointMetadata | None = None


class ShortConvAttentionMetadataBuilder(
    BaseMambaAttentionMetadataBuilder[ShortConvAttentionMetadata]
):
    metadata_cls = ShortConvAttentionMetadata

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.checkpoint_builder = MambaPrefillCheckpointBuilder(
            vllm_config, self.checkpoint_alignment
        )

    def _checkpoint_rows(self, num_reqs: int, num_prefills: int) -> list[int]:
        return list(range(num_reqs - num_prefills, num_reqs))

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs: Any,
    ) -> ShortConvAttentionMetadata:
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build, **kwargs
        )
        if metadata.num_prefills == 0:
            return metadata
        checkpoint = self.checkpoint_builder.build(
            common_attn_metadata,
            self._checkpoint_rows(common_attn_metadata.num_reqs, metadata.num_prefills),
        )
        return replace(metadata, checkpoint=checkpoint)

    def update_block_table(
        self,
        metadata: ShortConvAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> ShortConvAttentionMetadata:
        assert metadata.checkpoint is None
        return super().update_block_table(metadata, blk_table, slot_mapping)


@dataclass
class PleShortConvAttentionMetadata(ShortConvAttentionMetadata):
    # Number of speculative-decode (multi-query / MTP) requests and the total
    # number of tokens they contribute. These are 0 when spec-decode is off.
    num_spec_decodes: int = 0
    num_spec_decode_tokens: int = 0
    num_actual_tokens: int = 0

    # Max query length among spec-decode requests (== num_speculative_tokens + 1).
    # Used as ``max_query_len`` for the varlen spec causal_conv1d_update.
    spec_query_len: int = 1

    # Max query length among the non-spec *prefill* requests, precomputed
    # CPU-side in the builder. The dilated PLE short-conv uses it to size its
    # packing buffer without a device->host sync (``lengths.max().item()``).
    # 0 when there are no prefill requests.
    max_prefill_query_len: int = 0
    query_start_loc: torch.Tensor | None = None

    # ``state_indices_tensor`` keeps the historical (non-spec) layout used by
    # all existing short-conv consumers: the conv-state slot for each regular
    # decode followed by each prefill request. When spec-decode is active this
    # only covers the non-spec requests.
    state_indices_tensor: torch.Tensor | None = None
    has_initial_states_d: torch.Tensor | None = None

    # ``non_spec_query_start_loc`` is the varlen cumulative token offset over
    # the non-spec requests only (decodes then prefills). It equals
    # ``query_start_loc`` when there are no spec-decode requests.
    non_spec_query_start_loc: torch.Tensor | None = None

    # Speculative-decode (MTP) conv metadata. Only column 0 of the block table
    # is needed for the convolution state, so these tensors are 1-D over the
    # spec-decode requests.
    spec_query_start_loc: torch.Tensor | None = None  # [num_spec_decodes + 1]
    spec_state_indices_tensor: torch.Tensor | None = None  # [num_spec_decodes]
    spec_sequence_masks: torch.Tensor | None = None  # [batch]
    spec_token_indx: torch.Tensor | None = None
    non_spec_token_indx: torch.Tensor | None = None
    num_decode_draft_tokens_cpu: torch.Tensor | None = None

    # Token-keyed FULL graphs replay a mixed batch through one variable-length
    # kernel. The metadata below is staged into persistent buffers so capture
    # and every replay use the same addresses.
    use_mixed_cudagraph: bool = False


class PleShortConvAttentionBackend(ShortConvAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "PLE_SHORT_CONV_ATTN"

    @staticmethod
    def get_builder_cls() -> type["PleShortConvAttentionMetadataBuilder"]:
        return PleShortConvAttentionMetadataBuilder

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # The dilated PLE conv path has not been validated.
        return False


class PleShortConvAttentionMetadataBuilder(ShortConvAttentionMetadataBuilder):
    metadata_cls = PleShortConvAttentionMetadata
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold: int = 1
    supports_update_block_table = False
    needs_causal_conv1d_metadata = False

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: Any,
    ) -> AttentionCGSupport:
        del vllm_config
        dtypes = getattr(kv_cache_spec, "dtypes", ())
        if (
            current_platform.is_cuda()
            and bool(dtypes)
            and all(
                dtype in (torch.float16, torch.bfloat16, torch.float32)
                for dtype in dtypes
            )
        ):
            return AttentionCGSupport.ALWAYS
        return cls._cudagraph_support

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.num_spec = self.num_spec_tokens
        self.use_full_cuda_graph = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )

        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        max_capture_size = self.compilation_config.max_cudagraph_capture_size
        self.decode_cudagraph_max_bs = max_num_seqs
        self.decode_cudagraph_max_tokens = max_num_seqs * (self.num_spec + 1)
        if max_capture_size is not None:
            self.decode_cudagraph_max_bs = min(
                self.decode_cudagraph_max_bs, max_capture_size
            )
            self.decode_cudagraph_max_tokens = min(
                self.decode_cudagraph_max_tokens, max_capture_size
            )

        # Persistent buffers reused during full CUDA graph capture and replay.
        self.spec_state_indices_tensor = torch.empty(
            (self.decode_cudagraph_max_bs,), dtype=torch.int32, device=device
        )
        self.spec_sequence_masks = torch.empty(
            (self.decode_cudagraph_max_bs,), dtype=torch.bool, device=device
        )
        self.spec_query_start_loc = torch.empty(
            (self.decode_cudagraph_max_bs + 1,), dtype=torch.int32, device=device
        )
        self.num_accepted_tokens = torch.empty(
            (self.decode_cudagraph_max_bs,), dtype=torch.int32, device=device
        )
        self.has_initial_states_d = torch.empty(
            (self.decode_cudagraph_max_bs,), dtype=torch.bool, device=device
        )
        self.mixed_state_indices_tensor = torch.empty(
            (self.decode_cudagraph_max_bs,), dtype=torch.int32, device=device
        )
        self.mixed_query_start_loc = torch.empty(
            (self.decode_cudagraph_max_bs + 1,), dtype=torch.int32, device=device
        )
        # Always launch the checkpoint exporter from a mixed graph. Rows
        # without a checkpoint carry offset 0 and the null state slot.
        self.mixed_checkpoint_offsets = torch.empty(
            (self.decode_cudagraph_max_bs,), dtype=torch.int32, device=device
        )
        self.mixed_checkpoint_state_indices = torch.empty(
            (self.decode_cudagraph_max_bs,), dtype=torch.int32, device=device
        )

    def _checkpoint_rows(self, num_reqs: int, num_prefills: int) -> list[int]:
        # The PLE conv exports over all non-spec rows (decodes, then prefills).
        return list(range(num_reqs))

    def _build_mixed_cudagraph_metadata(
        self,
        m: CommonAttentionMetadata,
        spec_sequence_masks_cpu: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor | None,
    ) -> PleShortConvAttentionMetadata:
        """Stage a variable-length mixed batch for a token-keyed FULL graph."""
        num_reqs = m.num_reqs
        assert num_reqs <= self.decode_cudagraph_max_bs
        assert m.query_start_loc.shape == (num_reqs + 1,)
        query_lens_cpu = torch.diff(m.query_start_loc_cpu)[:num_reqs]
        padding_mask = query_lens_cpu == 0

        query_start_loc = self.mixed_query_start_loc[: num_reqs + 1]
        query_start_loc.copy_(m.query_start_loc, non_blocking=True)

        block_table = mamba_get_block_table_tensor(
            m.block_table_tensor,
            m.seq_lens,
            self.kv_cache_spec,
            self.vllm_config.cache_config.enable_prefix_caching,
            self.num_speculative_blocks,
        )
        state_indices = self.mixed_state_indices_tensor[:num_reqs]
        state_indices.copy_(block_table[:num_reqs, 0], non_blocking=True)
        state_indices.masked_fill_(padding_mask.to(state_indices.device), NULL_BLOCK_ID)

        has_initial_states = self.has_initial_states_d[:num_reqs]
        has_initial_states.copy_(
            m.compute_num_computed_tokens()[:num_reqs] > 0, non_blocking=True
        )
        has_initial_states.logical_and_(~padding_mask.to(has_initial_states.device))

        spec_sequence_masks = self.spec_sequence_masks[:num_reqs]
        if spec_sequence_masks_cpu is None:
            spec_sequence_masks.fill_(False)
        else:
            spec_sequence_masks.copy_(
                spec_sequence_masks_cpu[:num_reqs], non_blocking=True
            )
        spec_sequence_masks.logical_and_(~padding_mask.to(spec_sequence_masks.device))

        staged_accepted = self.num_accepted_tokens[:num_reqs]
        if num_accepted_tokens is None:
            staged_accepted.fill_(1)
        else:
            staged_accepted.copy_(num_accepted_tokens[:num_reqs], non_blocking=True)

        checkpoint_offsets = self.mixed_checkpoint_offsets[:num_reqs]
        checkpoint_state_indices = self.mixed_checkpoint_state_indices[:num_reqs]
        checkpoint_offsets.zero_()
        checkpoint_state_indices.fill_(NULL_BLOCK_ID)
        offsets = [0] * num_reqs
        if m.mamba_prefill_checkpoints:
            for row, (offset, state_index) in m.mamba_prefill_checkpoints.items():
                if row < num_reqs and query_lens_cpu[row] > 0:
                    offsets[row] = offset
                    checkpoint_offsets[row] = offset
                    checkpoint_state_indices[row] = state_index
        query_lens = query_lens_cpu.tolist()
        checkpoint = MambaPrefillCheckpointMetadata(
            checkpoint_offsets,
            checkpoint_state_indices,
            offsets=offsets,
            query_lens=query_lens,
        )

        if spec_sequence_masks_cpu is None:
            spec_mask = torch.zeros(num_reqs, dtype=torch.bool)
        else:
            spec_mask = spec_sequence_masks_cpu[:num_reqs] & ~padding_mask
        decode_mask = ~spec_mask & (query_lens_cpu == 1)
        prefill_mask = ~spec_mask & (query_lens_cpu > 1)
        num_spec_decodes = int(spec_mask.sum().item())
        num_spec_decode_tokens = int(query_lens_cpu[spec_mask].sum().item())
        num_decodes = int(decode_mask.sum().item())
        num_prefills = int(prefill_mask.sum().item())
        max_prefill_query_len = (
            int(query_lens_cpu[prefill_mask].max().item()) if num_prefills > 0 else 0
        )

        return PleShortConvAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=int(query_lens_cpu[prefill_mask].sum().item()),
            num_decodes=num_decodes,
            num_decode_tokens=num_decodes,
            num_reqs=num_reqs,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            spec_query_len=self.num_spec + 1,
            max_prefill_query_len=max_prefill_query_len,
            query_start_loc=query_start_loc,
            state_indices_tensor=state_indices,
            has_initial_states_p=has_initial_states,
            query_start_loc_p=None,
            state_indices_tensor_p=None,
            state_indices_tensor_d=None,
            query_start_loc_d=None,
            has_initial_states_d=has_initial_states,
            non_spec_query_start_loc=query_start_loc,
            spec_sequence_masks=spec_sequence_masks,
            num_accepted_tokens=staged_accepted,
            num_decode_draft_tokens_cpu=None,
            seq_lens=m.seq_lens,
            checkpoint=checkpoint,
            use_mixed_cudagraph=True,
        )

    def _build_non_spec_metadata(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
        **kwargs: Any,
    ) -> PleShortConvAttentionMetadata:
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            fast_build,
            num_accepted_tokens=None,
            **kwargs,
        )
        assert isinstance(metadata, PleShortConvAttentionMetadata)

        state_indices_d = metadata.state_indices_tensor_d
        if state_indices_d is not None and state_indices_d.dim() > 1:
            state_indices_d = state_indices_d[:, 0]
        state_indices_p = metadata.state_indices_tensor_p
        if metadata.num_prefills == 0:
            assert state_indices_d is not None
            # BaseMambaAttentionMetadataBuilder pads decode state indices into
            # a persistent tensor for full CUDA graphs. Keep those rows so the
            # PLE decode receives one cache slot per graph-padded token.
            state_indices_tensor = state_indices_d
        elif metadata.num_decodes == 0:
            assert state_indices_p is not None
            state_indices_tensor = state_indices_p[: metadata.num_prefills]
        else:
            assert state_indices_d is not None
            assert state_indices_p is not None
            state_indices_tensor = torch.cat(
                (state_indices_d, state_indices_p[: metadata.num_prefills])
            )

        has_initial_states_d = None
        if metadata.num_decodes > 0:
            num_computed_tokens = common_attn_metadata.compute_num_computed_tokens()
            has_initial_states_d = num_computed_tokens[: metadata.num_decodes] > 0
            if (
                self.use_full_cuda_graph
                and metadata.num_prefills == 0
                and metadata.num_decodes <= self.decode_cudagraph_max_bs
            ):
                assert state_indices_d is not None
                # Prepare tensors for CUDA graph replay. Padded rows have no
                # initial state and use NULL_BLOCK_ID in state_indices_d.
                num_decode_rows = state_indices_d.numel()
                self.has_initial_states_d[: metadata.num_decodes].copy_(
                    has_initial_states_d, non_blocking=True
                )
                self.has_initial_states_d[metadata.num_decodes : num_decode_rows].fill_(
                    False
                )
                has_initial_states_d = self.has_initial_states_d[:num_decode_rows]

        max_prefill_query_len = 0
        if metadata.num_prefills > 0:
            query_lens_cpu = torch.diff(common_attn_metadata.query_start_loc_cpu)
            max_prefill_query_len = int(
                query_lens_cpu[
                    metadata.num_decodes : (
                        metadata.num_decodes + metadata.num_prefills
                    )
                ]
                .max()
                .item()
            )

        return replace(
            metadata,
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            spec_query_len=self.num_spec + 1,
            max_prefill_query_len=max_prefill_query_len,
            query_start_loc=common_attn_metadata.query_start_loc,
            state_indices_tensor=state_indices_tensor,
            has_initial_states_d=has_initial_states_d,
            non_spec_query_start_loc=common_attn_metadata.query_start_loc,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        )

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> PleShortConvAttentionMetadata:
        m = common_attn_metadata
        spec_sequence_masks_cpu: torch.Tensor | None = None
        # Detect speculative-decode requests. We use -1 to mark prefill and
        # plain-decode requests, so any value >= 0 is a (multi-query)
        # spec-decode request.
        if self.use_spec_decode and num_decode_draft_tokens_cpu is not None:
            candidate_mask = num_decode_draft_tokens_cpu[: m.num_reqs] >= 0
            if bool(candidate_mask.any().item()):
                spec_sequence_masks_cpu = candidate_mask

        if m.is_mixed_full_cudagraph:
            return self._build_mixed_cudagraph_metadata(
                m, spec_sequence_masks_cpu, num_accepted_tokens
            )

        if spec_sequence_masks_cpu is None:
            return self._build_non_spec_metadata(
                common_prefix_len,
                common_attn_metadata,
                fast_build,
                num_decode_draft_tokens_cpu,
                **kwargs,
            )

        del common_prefix_len, fast_build, kwargs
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

        assert num_accepted_tokens is not None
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

        # Compute the conv-state slots for the non-spec decode/prefill split.
        if non_spec_state_indices_tensor is None:
            state_indices_tensor = block_table_tensor[:0, 0]
        else:
            state_indices_tensor = non_spec_state_indices_tensor

        # Build the regular decode/prefill state metadata inherited from the
        # generic short-conv metadata contract.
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
            and spec_sequence_masks is not None
            and num_spec_decodes <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_tokens
        ):
            assert spec_state_indices_tensor is not None
            self.spec_state_indices_tensor[:num_spec_decodes].copy_(
                spec_state_indices_tensor, non_blocking=True
            )
            spec_state_indices_tensor = self.spec_state_indices_tensor[:batch_size]
            spec_state_indices_tensor[num_spec_decodes:].fill_(NULL_BLOCK_ID)

            self.spec_sequence_masks[:batch_size].copy_(
                spec_sequence_masks[:batch_size], non_blocking=True
            )
            spec_sequence_masks = self.spec_sequence_masks[:batch_size]

            assert spec_query_start_loc is not None
            self.spec_query_start_loc[: num_spec_decodes + 1].copy_(
                spec_query_start_loc, non_blocking=True
            )
            spec_num_query_tokens = spec_query_start_loc[-1]
            spec_query_start_loc = self.spec_query_start_loc[: batch_size + 1]
            spec_query_start_loc[num_spec_decodes + 1 :].fill_(spec_num_query_tokens)

            assert num_accepted_tokens is not None
            self.num_accepted_tokens[:num_spec_decodes].copy_(
                num_accepted_tokens, non_blocking=True
            )
            num_accepted_tokens = self.num_accepted_tokens[:batch_size]
            num_accepted_tokens[num_spec_decodes:].fill_(1)

        return PleShortConvAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_reqs=m.num_reqs,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            spec_query_len=self.num_spec + 1,
            max_prefill_query_len=max_prefill_query_len,
            query_start_loc=query_start_loc,
            state_indices_tensor=state_indices_tensor,
            has_initial_states_p=has_initial_states_p,
            has_initial_states_d=has_initial_states_d,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_query_start_loc=spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            spec_sequence_masks=spec_sequence_masks,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            query_start_loc_p=query_start_loc_p,
            query_start_loc_d=query_start_loc_d,
            state_indices_tensor_p=state_indices_tensor_p,
            state_indices_tensor_d=state_indices_tensor_d,
            seq_lens=m.seq_lens,
            checkpoint=checkpoint,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> PleShortConvAttentionMetadata:
        """Build metadata for full CUDA graph capture.

        Token-keyed mixed graphs capture the variable-length kernel; uniform
        decode graphs retain the specialized path.
        """
        m = common_attn_metadata
        if m.is_mixed_full_cudagraph:
            assert m.num_reqs <= self.decode_cudagraph_max_bs
            return self._build_mixed_cudagraph_metadata(m, None, None)

        assert (
            m.num_reqs <= self.decode_cudagraph_max_bs
            and m.num_actual_tokens <= self.decode_cudagraph_max_tokens
        ), (
            "Uniform ShortConv decode graph exceeds its capture capacity: "
            f"batch size ({m.num_reqs}) <= "
            f"{self.decode_cudagraph_max_bs}, tokens ({m.num_actual_tokens}) "
            f"<= {self.decode_cudagraph_max_tokens}."
        )

        if self.use_spec_decode:
            num_accepted_tokens = torch.diff(m.query_start_loc)

            num_decode_draft_tokens_cpu = torch.diff(m.query_start_loc_cpu).sub_(1)
            assert num_decode_draft_tokens_cpu.shape == num_accepted_tokens.shape
            return self.build(
                0,
                m,
                num_accepted_tokens=num_accepted_tokens,
                num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            )
        return self.build(0, m)
