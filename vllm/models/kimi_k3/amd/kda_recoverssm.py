# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt K3's shared RecoverSSM lifecycle to the ROCm prefill metadata."""

from dataclasses import replace

import torch

from vllm.models.kimi_k3.nvidia.kda_metadata import (
    KimiK3KDAMetadata,
    KimiK3KDAMetadataBuilder,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.v1.attention.backend import CommonAttentionMetadata

from .kda_metadata import (
    PREFILL_CONV_BLOCK_M,
    _to_device,
    build_conv1d_chunk_schedule,
    prepare_chunk_metadata_device,
)


class KimiK3ROCmRecoverSSMMetadataBuilder(KimiK3KDAMetadataBuilder):
    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> KimiK3KDAMetadata:
        m = common_attn_metadata
        metadata = super().build(
            common_prefix_len,
            m,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            fast_build,
        )
        query_lens_cpu = m.query_start_loc_cpu.diff()
        spec_mask_cpu = None
        spec_mask = None
        non_spec_rows = torch.arange(m.num_reqs)
        if metadata.num_spec_decodes:
            assert num_decode_draft_tokens_cpu is not None
            assert m.is_prefilling is not None
            spec_mask_cpu = (num_decode_draft_tokens_cpu >= 0) | (
                (~m.is_prefilling) & (query_lens_cpu > 0)
            )
            spec_mask_cpu &= query_lens_cpu <= self.num_spec + 1
            assert int(spec_mask_cpu.sum()) == metadata.num_spec_decodes
            spec_mask = _to_device(spec_mask_cpu, m.query_start_loc.device)
            non_spec_rows = (
                ((~spec_mask_cpu) & (query_lens_cpu > 0)).nonzero().flatten()
            )

        values = dict(
            spec_sequence_masks=spec_mask,
            spec_sequence_masks_cpu=spec_mask_cpu,
        )
        if metadata.num_prefills:
            qsl = metadata.non_spec_query_start_loc
            states = metadata.non_spec_state_indices_tensor
            initial = metadata.has_initial_state
            assert qsl is not None and states is not None and initial is not None
            lengths = query_lens_cpu[non_spec_rows]
            qsl_cpu = torch.zeros(lengths.numel() + 1, dtype=torch.int32)
            torch.cumsum(lengths, dim=0, out=qsl_cpu[1:])
            assert metadata.nums_dict is not None
            metadata.nums_dict[PREFILL_CONV_BLOCK_M] = build_conv1d_chunk_schedule(
                qsl_cpu, PREFILL_CONV_BLOCK_M, m.query_start_loc.device
            )
            num_decodes = metadata.num_decodes if spec_mask_cpu is None else 0
            offset = metadata.num_decode_tokens if num_decodes else 0
            prefill_qsl = qsl[num_decodes:] - offset
            prefill_qsl_cpu = qsl_cpu[num_decodes:] - offset
            chunks, offsets = prepare_chunk_metadata_device(
                prefill_qsl, prefill_qsl_cpu, FLA_CHUNK_SIZE
            )
            values.update(
                prefill_query_start_loc=prefill_qsl,
                prefill_state_indices=states[num_decodes:],
                prefill_has_initial_state=initial[num_decodes:],
                chunk_indices=chunks,
                chunk_offsets=offsets,
                checkpoint=self.checkpoint_builder.build(
                    m, non_spec_rows[num_decodes:].tolist()
                ),
            )
        return replace(metadata, **values)
