# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's model runner state on ROCm with the TP8 fused decoder layers
(--monokernel): the default state, plus the fused decode tail. One HIP launch
each prepares a decode step's inputs, maps the kernel block tables of all KV
cache groups, and verifies the draft tokens (`ops/fused_decode_tail.py`); any
step outside their checks takes the stock path."""

from typing import Any

import torch

from vllm.models.muse_spark.amd.ops import fused_decode_tail as tail
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.utils import AttentionGroup


class MuseSparkFusedTailModelState(DefaultModelState):
    reuse_draft_tokens = True

    def prepare_fused_step(self, runner, scheduler_output, batch_req_state, batch_desc):
        return tail.try_fused_prepare_target_decode(
            runner, scheduler_output, batch_req_state, batch_desc
        )

    def fused_sample(self, runner, sample_hidden_states, input_batch, grammar_output):
        return tail.try_fused_verify(
            runner, sample_hidden_states, input_batch, grammar_output
        )

    def build_attn_metadata(self, **kwargs: Any) -> dict[str, Any]:
        premapped = []
        if not kwargs.get("for_cudagraph_capture", False):
            premapped = tail.fused_premap_kernel_block_tables(
                kwargs["attn_groups"],
                kwargs["block_tables"],
                kwargs.get("ubatch_idx", 0),
                len(kwargs["kv_cache_config"].kv_cache_groups),
            )
        metadata = super().build_attn_metadata(**kwargs)
        for group in premapped:
            group.premapped_kernel_block_table = None
        return metadata

    def map_kernel_block_tables(
        self, attn_groups: list[list[AttentionGroup]], block_tables: list[torch.Tensor]
    ) -> None:
        if not tail.fused_map_kernel_block_tables(attn_groups, block_tables):
            super().map_kernel_block_tables(attn_groups, block_tables)
