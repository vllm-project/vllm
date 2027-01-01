# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 candidate indexing on SM90 without loading model weights."""

import os

import pytest
import torch

from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90),
    reason="Requires an SM90 GPU",
)


@pytest.mark.parametrize(
    "options,expected",
    [
        pytest.param({}, True, id="default"),
        pytest.param(
            {"attention_config": {"indexer_sparse_logits": False}},
            False,
            id="disabled",
        ),
        pytest.param(
            {"attention_config": {"indexer_sparse_logits": True}},
            True,
            id="enabled",
        ),
        pytest.param(
            {"hf_overrides": {"candidate_topk_blocks": 3}},
            True,
            id="candidate-geometry",
        ),
        pytest.param(
            {"hf_overrides": {"index_n_heads": 16}},
            True,
            id="head-geometry",
        ),
        pytest.param(
            {"attention_config": {"indexer_kv_dtype": "mxfp4"}},
            True,
            id="cache-validation",
        ),
        pytest.param(
            {
                "tensor_parallel_size": 2,
                "decode_context_parallel_size": 2,
                "nnodes": 2,
            },
            False,
            id="decode-cp",
        ),
        pytest.param(
            {"prefill_context_parallel_size": 2, "nnodes": 2},
            False,
            id="prefill-cp",
        ),
    ],
)
def test_candidate_indexer_default_respects_support_and_override(options, expected):
    """Enable by platform and overrides; leave kernel constraints to the backend."""
    config = EngineArgs(
        model=os.getenv("MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash"),
        tokenizer_mode="deepseek_v41",
        language_model_only=True,
        max_model_len=4096,
        **options,
    ).create_engine_config()
    assert config.attention_config.indexer_sparse_logits is expected


def test_candidate_indexer_microbatching_respects_model_runner_validation():
    """Text-only mode retains the multimodal architecture's microbatching limit."""
    args = EngineArgs(
        model=os.getenv("MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash"),
        tokenizer_mode="deepseek_v41",
        language_model_only=True,
        max_model_len=4096,
        ubatch_size=2,
        hf_overrides={"engram_layer_ids": []},
        all2all_backend="deepep_high_throughput",
    )
    with pytest.raises(ValueError, match="dual batch overlap with multimodal models"):
        args.create_engine_config()


def test_decode_candidate_blocks_replay(workspace_init):
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        select_candidate_blocks,
    )

    # Distinct FP32 scores in a single FP16 bin, with the newest block last.
    k, block = 2048, 8
    scores = 1.0 + torch.arange(4096, device="cuda").flip(0) * 2**-23
    scores[:16] = -torch.inf
    scores[16] = torch.nan
    logits = scores.repeat_interleave(block).expand(8, -1).contiguous()
    ends = torch.tensor(
        [0, 137, k * block, logits.shape[1] - 1], device="cuda", dtype=torch.int32
    )
    out = torch.empty((8, k), device="cuda", dtype=torch.int32)

    def select():
        select_candidate_blocks(logits, None, ends, k, block, out, row_repeat=2)

    select()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select()
    for _ in range(2):
        ends.copy_(ends.flip(0))
        out.fill_(123456)
        graph.replay()
        counts = ((ends.long() + block - 1) // block).repeat_interleave(2)
        ids = torch.arange(scores.numel(), device="cuda")
        valid = ids < counts[:, None]
        ranked = torch.where(valid, scores, -torch.inf)
        ranked.masked_fill_(ids == counts[:, None] - 1, torch.inf)
        top = ranked.topk(k)
        expected = torch.where(top.values != -torch.inf, top.indices.int(), -1)
        torch.testing.assert_close(out.sort().values, expected.sort().values)


@pytest.mark.parametrize("ratio", [1, 2])
def test_decode_topk_reuse_and_refresh(ratio):
    from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    page = 64 // ratio
    table = torch.tensor([[3, 1], [2, 4]], device="cuda", dtype=torch.int32)
    req_ids = torch.tensor([0, 0, 1], device="cuda", dtype=torch.int32)
    slots = torch.tensor([1, 2, -1], device="cuda")
    swa = DeepseekSparseSWAMetadata(
        block_table=table,
        slot_mapping=slots,
        block_size=64,
        num_decodes=2,
        num_decode_tokens=3,
        token_to_req_indices=req_ids,
        is_valid_token=slots >= 0,
    )
    metadata = DeepseekV4FlashMLAMetadata(
        num_reqs=2,
        max_query_len=2,
        max_seq_len=128,
        num_actual_tokens=3,
        query_start_loc=torch.tensor([0, 2, 3], device="cuda", dtype=torch.int32),
        slot_mapping=slots,
        block_table=table,
        req_id_per_token=req_ids,
        block_size=64,
        topk_tokens=2,
    )
    local = torch.tensor(
        [[0, -1], [page, 2], [3, -1]], device="cuda", dtype=torch.int32
    )
    first = metadata.get_decode_topk(local, swa, ratio, refresh=True)
    assert metadata.get_decode_topk(local, swa, ratio, refresh=False) is first
    assert first[0].tolist() == [
        [3 * page, -1],
        [page, 3 * page + 2],
        [2 * page + 3, -1],
    ]
    assert first[1].tolist() == [1, 2, 0]
    local.fill_(1)
    second = metadata.get_decode_topk(local, swa, ratio, refresh=True)
    assert metadata.get_decode_topk(local, swa, ratio, refresh=False) is second
    assert second[0][0].tolist() == [3 * page + 1, 3 * page + 1]
    assert second[1].tolist() == [2, 2, 0]
