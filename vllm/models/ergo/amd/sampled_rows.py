# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The last layer of a token-sharded step, on the rows the runner reads.

Nothing reads the last layer's output but the sampler, so of a prompt chunk's rows
the layer owes only K and V (`ErgoAttention.store_kv`). The sampled rows run the
rest of it as a decode step: they are gathered, and attend with metadata and a
forward context of their own, in which every request queries its last `query_len`
rows. The attention kernels of a verify step take no mixed query lengths; the rows
before a request's sampled ones are padding, whose output nothing reads.
"""

from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import torch

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import ForwardContext, create_forward_context
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch


class SampledRows(NamedTuple):
    # The batch rows whose final hidden states the runner reads.
    rows: torch.Tensor
    # The batch rows the attention queries, `query_len` a request, and where
    # `rows` sit among them.
    query_rows: torch.Tensor
    query_index: torch.Tensor
    forward_context: ForwardContext


class SampledRowsBuilder:
    """Prepares the `SampledRows` of a step for the attention layer `layer_name`."""

    def __init__(
        self, vllm_config: VllmConfig, layer_name: str, device: torch.device
    ) -> None:
        self.vllm_config, self.layer_name = vllm_config, layer_name
        self.query_len = 1 + vllm_config.num_speculative_tokens
        num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.query_start_loc_np = np.arange(num_reqs + 1, dtype=np.int32)
        self.query_start_loc_np *= self.query_len
        self.query_start_loc = torch.from_numpy(self.query_start_loc_np).to(device)
        self.from_end = torch.arange(self.query_len, 0, -1, device=device)

    def build(
        self,
        prepare_attn: Callable[..., dict[str, Any]],
        batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[Any]],
        kv_cache_config: Any,
    ) -> SampledRows | None:
        """`prepare_attn`: the model state's attention metadata build. None where a
        request is shorter than the query length."""
        n, ql = batch.num_reqs, self.query_len
        num_logits = np.diff(batch.cu_num_logits_np[: n + 1])
        if num_logits.max() > ql or batch.seq_lens_cpu_upper_bound[:n].min() < ql:
            return None
        starts, ends = batch.query_start_loc[:n], batch.query_start_loc[1 : n + 1]
        query_rows = torch.maximum(ends[:, None] - self.from_end, starts[:, None])
        # A request's sampled rows are its last ones.
        last = self.query_start_loc_np[1 : n + 1] - batch.cu_num_logits_np[1 : n + 1]
        query_index = np.arange(num_logits.sum()) + np.repeat(last, num_logits)
        metadata = prepare_attn(
            replace(
                batch,
                num_tokens=n * ql,
                num_tokens_after_padding=n * ql,
                query_start_loc=self.query_start_loc[: n + 1],
                query_start_loc_np=self.query_start_loc_np[: n + 1],
                max_query_len=ql,
                fast_prefill=None,
            ),
            CUDAGraphMode.NONE,
            block_tables,
            slot_mappings,
            [[g for g in gs if self.layer_name in g.layer_names] for gs in attn_groups],
            kv_cache_config,
        )
        return SampledRows(
            batch.logits_indices,
            query_rows.flatten(),
            async_tensor_h2d(query_index, query_rows.device),
            create_forward_context(metadata, self.vllm_config),
        )
