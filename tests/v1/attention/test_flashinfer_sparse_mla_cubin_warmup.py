# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100: the trtllm-gen sparse MLA cubin warmup of FLASHINFER_MLA_SPARSE
(`kernel_config.flashinfer_sparse_mla_cubin_warmup`, run by the backend's
`AttentionBackend.warmup()`).

A DCP ShardQ step keeps the DCP path for its leading decode rows and for the
steps the planner leaves on it: trtllm-gen launches (with LSE) of any row count.
FlashInfer picks each launch's kernel by row count and loads its cubin on first
use; the warmup launches every row count once at start-up.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer

if not (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and has_flashinfer()
):
    pytest.skip("needs SM100/SM103 and FlashInfer", allow_module_level=True)

from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fims  # noqa: E402

TOPK = 2048
# K3.1 DCP8: 12 heads per rank, 96 gathered, padded to 128.
DCP, HEADS_PER_RANK = 8, 12


def _shape(lse: bool = True) -> fims.TrtllmGenCubinShape:
    return fims.TrtllmGenCubinShape(
        num_heads=fims.trtllm_gen_query_heads(DCP * HEADS_PER_RANK),
        dtype=torch.float8_e4m3fn,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        topk_capacity=TOPK,
        topk_lens=False,
        lse=lse,
    )


@pytest.fixture
def registry():
    with (
        patch.dict(fims._trtllm_gen_cubin_warmups, clear=True),
        patch.dict(fims._trtllm_gen_cubins_warmed, clear=True),
    ):
        yield


def test_warmup_launches_every_row_count_once(registry):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    rows = 300
    fims._get_workspace_buffer(
        device,
        fims.compute_trtllm_sparse_mla_workspace_bytes(
            fims._DEFAULT_WORKSPACE_BUFFER_SIZE, DCP, HEADS_PER_RANK, rows
        ),
    )
    fims._reserve_kv_counters(device, rows, _shape().num_heads)
    fims.register_trtllm_gen_cubin_warmup(_shape(), rows)
    fims.register_trtllm_gen_cubin_warmup(_shape(lse=False), 63)
    fims.FlashInferMLASparseTRTLLMBackend.warmup(SimpleNamespace(device=device))
    assert fims._trtllm_gen_cubins_warmed == {_shape(): rows, _shape(lse=False): 63}
    # Every row count is loaded once: a second pass launches nothing.
    assert fims.warm_trtllm_gen_cubins(device) == 0
    # A larger registration warms only the new row counts.
    fims.register_trtllm_gen_cubin_warmup(_shape(lse=False), 70)
    assert fims.warm_trtllm_gen_cubins(device) == 7


def test_lse_warmup_stops_at_the_slab(registry):
    """LSE launches never exceed the workspace's softmax-stats slab
    (`_forward_mqa_kernel` launches in chunks that fit it)."""
    device = torch.device("cuda", torch.accelerator.current_device_index())
    workspace = fims._get_workspace_buffer(device)
    capacity = fims.trtllm_gen_lse_rows_capacity(
        workspace.numel(), _shape().num_heads
    )
    fims.register_trtllm_gen_cubin_warmup(_shape(), capacity + 50)
    fims.warm_trtllm_gen_cubins(device)
    assert fims._trtllm_gen_cubins_warmed.get(_shape(), 0) == capacity
