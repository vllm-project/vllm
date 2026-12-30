# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fallback sparse MLA index group is sized for the decode rows."""

import torch

from tests.config_utils import create_test_vllm_config
from vllm.config import SchedulerConfig, set_current_vllm_config
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    _default_index_group_builder,
)


def test_fallback_index_group_sizes_topk_for_decode_rows():
    # A layer slot of 16384 rows and top-k 2048 in int32 is 128 MiB when the
    # physical buffer is sized for the whole batch.
    scheduler_config = SchedulerConfig(
        max_model_len=4096,
        is_encoder_decoder=False,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
    )
    vllm_config = create_test_vllm_config(scheduler_config=scheduler_config)
    logical_topk_indices = torch.zeros((16384, 2048), dtype=torch.int32)

    with set_current_vllm_config(vllm_config):
        builder = _default_index_group_builder(logical_topk_indices)

    group, layer_index = builder.register_layer(is_index_producing_layer=True)
    assert layer_index == 0
    assert group.physical_topk_indices.shape == (64 + 1, 2048)
    assert group.valid_topk_counts.shape == (64 + 1,)
