# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from typing import Any, ClassVar, Final

import torch

from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointBuilder,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    CommonAttentionMetadata,
    max_decode_query_len,
)
from vllm.v1.attention.backends.mamba_attn import MambaCommonBackend
from vllm.v1.kv_cache_interface import MambaSpec


def compute_varlen_chunk_metadata(
    query_start_loc: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build chunk-aligned, variable-length metadata used by Mamba2 SSD kernels.

    Given per-sequence cumulative token starts `query_start_loc` of shape [B+1]
    and a physical `chunk_size`, returns three tensors on the same device:
      - cu_chunk_seqlens:  (nchunks+1,) int32   exclusive prefix-sum of
        logical-chunk lengths (each logical chunk never crosses a sequence or
        physical-chunk boundary).
      - last_chunk_indices: (B,)       int32   index of the last logical chunk
        for each sequence (=-1 for empty sequences).
      - seq_idx_chunks:     (nchunks,) int32   sequence index for each logical
        chunk in order.

    This is intentionally lightweight and CPU-side; it mirrors the metadata
    produced by the V1 Mamba2 meta-data builder and is exported so tests
    (and other callers) can avoid duplicating the logic.
    """
    assert query_start_loc.ndim == 1, "query_start_loc must be 1-D [B+1]"
    assert int(query_start_loc[0].item()) == 0, "query_start_loc[0] must be 0"
    device = query_start_loc.device

    qsl64 = query_start_loc.to(torch.int64)
    starts = qsl64[:-1].tolist()
    ends = qsl64[1:].tolist()
    total = int(qsl64[-1].item())

    chunk_lens: list[int] = []
    seq_idx_chunks: list[int] = []
    last_chunk_indices: list[int] = [-1] * len(starts)

    for b, (s, e) in enumerate(zip(starts, ends)):
        if e <= s:
            # empty sequence
            continue
        pos = s
        while pos < e:
            # split at both sequence boundaries and physical chunk boundaries
            room = chunk_size - (pos % chunk_size)
            take = min(room, e - pos)
            chunk_lens.append(int(take))
            seq_idx_chunks.append(b)
            last_chunk_indices[b] = len(chunk_lens) - 1
            pos += take

    # Exclusive prefix sum over logical-chunk lengths
    if chunk_lens:
        cu_chunk_seqlens_list = [0] + list(itertools.accumulate(chunk_lens))
        # Final boundary must equal total tokens (check on host to avoid a sync)
        assert cu_chunk_seqlens_list[-1] == total
    else:
        cu_chunk_seqlens_list = [0]
    cu_chunk_seqlens = async_tensor_h2d(
        cu_chunk_seqlens_list, dtype=torch.int32, device=device
    )

    # last_chunk_indices is empty when there are no sequences (len(starts) == 0).
    last_chunk_indices_t = async_tensor_h2d(
        last_chunk_indices, dtype=torch.int32, device=device
    )
    seq_idx_chunks_t = async_tensor_h2d(
        seq_idx_chunks, dtype=torch.int32, device=device
    )
    return cu_chunk_seqlens, last_chunk_indices_t, seq_idx_chunks_t


class Mamba2AttentionBackend(MambaCommonBackend):
    _STEP_FIELDS: ClassVar[tuple[str, ...]] = MambaCommonBackend._STEP_FIELDS + (
        "prep_initial_states",
        "seq_idx_p",
        "cu_chunk_seqlen_p",
        "last_chunk_indices_p",
        "checkpoint_chunk_idx",
        "checkpoint_meta",
    )

    @staticmethod
    def get_name() -> str:
        return "MAMBA2_ATTN"

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        # Decode kernels take device offsets; ReplaySSM plans off CPU counts.
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return True
        return not vllm_config.cache_config.use_replayssm

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        block_table_width: int | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        chunk_size = vllm_config.model_config.get_mamba_chunk_size()
        assert chunk_size is not None, (
            "chunk_size needs to be set in the model config for Mamba2 models"
        )
        self.chunk_size: Final[int] = chunk_size
        self.checkpoint_builder: Final = MambaPrefillCheckpointBuilder(
            vllm_config, kv_cache_spec, self.checkpoint_alignment
        )
        self._reads_model_state_buffers: Final = torch.device(device).type == "cuda"

    def get_varlen_cudagraph_max_query_len(self) -> int | None:
        return max_decode_query_len(self.vllm_config)

    @property
    def uses_aligned_state_indices(self) -> bool:
        return self._reads_model_state_buffers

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
        seq_idx_p = None
        cu_chunk_seqlen_p = None
        last_chunk_indices_p = None
        checkpoint_chunk_idx = None
        checkpoint_meta = None
        prep_initial_states = False
        if self.num_prefills > 0:
            # Same condition as `has_initial_states_p`, but derived from CPU
            # data so it needs no D2H. `seq_lens_cpu_upper_bound` is precise
            # for prefill rows, which is all this slice covers.
            num_computed_tokens_p_cpu, query_start_loc_p_cpu = (
                self._prefill_cpu_metadata(common_attn_metadata)
            )
            prep_initial_states = bool((num_computed_tokens_p_cpu > 0).any())

            first = self.num_reqs - self.num_prefills
            checkpoint_meta = self.checkpoint_builder.build(
                common_attn_metadata, list(range(first, self.num_reqs))
            )
            # The host offsets place a chunk boundary on the checkpoint.
            cu_chunk_seqlen, seq_idx, last_chunk_indices, checkpoint_idxs = (
                self._compute_chunk_metadata(
                    self.chunk_size,
                    self.num_prefills,
                    num_computed_tokens_p_cpu,
                    query_start_loc_p_cpu,
                    None if checkpoint_meta is None else checkpoint_meta.offsets,
                )
            )
            # Build on pinned CPU and upload non-blocking to avoid the
            # synchronous H2D copy that `torch.as_tensor(list, device=cuda)`
            # would force.
            device = common_attn_metadata.query_start_loc.device
            cu_chunk_seqlen_p = async_tensor_h2d(
                cu_chunk_seqlen, dtype=torch.int32, device=device
            )
            seq_idx_p = async_tensor_h2d(seq_idx, dtype=torch.int32, device=device)
            last_chunk_indices_p = async_tensor_h2d(
                last_chunk_indices, dtype=torch.int32, device=device
            )
            # One entry per prefill row: the logical chunk that ends on the
            # row's checkpoint, and 0 for rows that decline.
            if any(idx >= 0 for idx in checkpoint_idxs):
                checkpoint_chunk_idx = async_tensor_h2d(
                    [max(idx, 0) for idx in checkpoint_idxs],
                    dtype=torch.int64,
                    device=device,
                )

        self.prep_initial_states = prep_initial_states
        self.seq_idx_p = seq_idx_p
        self.cu_chunk_seqlen_p = cu_chunk_seqlen_p
        self.last_chunk_indices_p = last_chunk_indices_p
        self.checkpoint_chunk_idx = checkpoint_chunk_idx
        self.checkpoint_meta = checkpoint_meta

    def prepare_from(
        self,
        source: AttentionBackend,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        super().prepare_from(source, block_table, slot_mapping, **kwargs)
        # Checkpoint destinations are block-table entries, so each group
        # re-gathers its own rather than writing into the source group's.
        if self.checkpoint_meta is not None:
            self.checkpoint_meta = self.checkpoint_meta.regather_state_indices(
                block_table
            )

    def _prefill_cpu_metadata(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill context lengths and query offsets, from CPU data only.

        `seq_lens_cpu_upper_bound` is precise for prefill rows in all modes
        (including async spec decode), so this avoids the D2H sync that
        `compute_num_computed_tokens().cpu()` would force.

        Returns (num_computed_tokens_p_cpu, query_start_loc_p_cpu).
        """
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        assert seq_lens_cpu is not None
        num_prefills = self.num_prefills
        query_start_loc_p_cpu = (
            common_attn_metadata.query_start_loc_cpu[-num_prefills - 1 :]
            - self.num_decode_tokens
        )
        prefill_query_lens_cpu = query_start_loc_p_cpu[1:] - query_start_loc_p_cpu[:-1]
        num_computed_tokens_p_cpu = (
            seq_lens_cpu[self.num_reqs - num_prefills : self.num_reqs]
            - prefill_query_lens_cpu
        )
        return num_computed_tokens_p_cpu, query_start_loc_p_cpu

    @staticmethod
    def _compute_chunk_metadata(
        chunk_size: int,
        num_prefills: int,
        num_computed_tokens_p_cpu: torch.Tensor,
        query_start_loc_p_cpu: torch.Tensor,
        checkpoint_offsets_p: list[int] | None = None,
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """Compute chunk-specific metadata for Mamba models.

        The code below carefully constructs the chunks such that:
        1. Chunks contain tokens from a *single* sequence only.
        2. Chunk boundaries fall on multiples of chunk_size in each
           sequence's absolute token positions, so the chunking does not
           depend on how chunked prefill split the sequence.
        Constraint (1) dramatically simplifies the mamba kernels.

        `checkpoint_offsets_p[i]` forces an extra chunk end that many tokens
        into row i's query (0 = none), because the SSD scan only materializes
        states at chunk ends. Returns its chunk index per row, or -1.
        """
        # TODO (tdoublep): This code could probably be optimized.
        cu_chunk_seqlen = []
        seq_idx = []
        last_chunk_indices = []
        checkpoint_chunk_indices = []
        seqlen_pos = 0

        # A checkpoint splits its request into two segments so that a chunk
        # ends exactly on it; each segment then chunks by the rules below.
        segments = []
        for req_idx in range(num_prefills):
            computed = num_computed_tokens_p_cpu[req_idx].item()
            tokens = (
                query_start_loc_p_cpu[req_idx + 1].item()
                - query_start_loc_p_cpu[req_idx].item()
            )
            ckpt = checkpoint_offsets_p[req_idx] if checkpoint_offsets_p else 0
            if ckpt:
                segments.append((req_idx, computed, ckpt, True))
            segments.append((req_idx, computed + ckpt, tokens - ckpt, False))
        checkpoint_chunk_indices = [-1] * num_prefills

        for req_idx, this_num_computed, this_new_tokens, is_ckpt_end in segments:
            # if computed tokens are not chunk-aligned, use the first
            # chunk to finish it off
            if this_num_computed % chunk_size != 0:
                seq_idx.append(req_idx)
                cu_chunk_seqlen.append(seqlen_pos)
                # how many tokens to finish the chunk?
                chunk_len = (
                    cdiv(this_num_computed, chunk_size) * chunk_size - this_num_computed
                )
                # we can only use at most this_new_tokens
                chunk_len = min(chunk_len, this_new_tokens)
                seqlen_pos += chunk_len
                this_new_tokens -= chunk_len

            n_chunks = cdiv(this_new_tokens, chunk_size)
            for _ in range(n_chunks):
                seq_idx.append(req_idx)
                cu_chunk_seqlen.append(seqlen_pos)
                chunk_len = min(chunk_size, this_new_tokens)
                seqlen_pos += chunk_len
                this_new_tokens -= chunk_len

            assert this_new_tokens == 0
            if is_ckpt_end:
                checkpoint_chunk_indices[req_idx] = len(cu_chunk_seqlen) - 1
            else:
                last_chunk_indices.append(len(cu_chunk_seqlen) - 1)

        cu_chunk_seqlen.append(seqlen_pos)

        return cu_chunk_seqlen, seq_idx, last_chunk_indices, checkpoint_chunk_indices
