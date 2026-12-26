# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2's `packed_candidates` against `LogitsProcessor.get_top_k_tokens` and
`CandidateSelector`: the same candidates and scores, on every rank."""

import pytest
import torch

from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_tp_group, initialize_model_parallel
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3_dflash2 import CandidateSelector
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash2.packed_candidates import packed_candidates

from ..utils import multi_gpu_marks
from .eplb_utils import distributed_run, set_env_vars_and_device

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm path")

HIDDEN, STEPS, NUM_REQS = 256, 7, 9
ROWS = NUM_REQS * STEPS
# The LM head has rows past the draft's vocabulary, as with a larger target.
HEAD_VOCAB, VOCAB = 202048, 200058


def _run(env: dict[str, str], world: int, head_dtype: torch.dtype, top_k: int) -> None:
    set_env_vars_and_device(env)
    config = VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE))
    with set_current_vllm_config(config), torch.device("cuda"), torch.inference_mode():
        initialize_model_parallel(tensor_model_parallel_size=world)
        _check(world, head_dtype, top_k)


def _check(world: int, head_dtype: torch.dtype, top_k: int) -> None:
    generator = torch.Generator("cuda").manual_seed(0)
    lm_head = ParallelLMHead(HEAD_VOCAB, HIDDEN, params_dtype=torch.bfloat16)
    selector = CandidateSelector(HIDDEN, VOCAB, 256, top_k, torch.bfloat16, prefix="")
    processor = LogitsProcessor(VOCAB, scale=0.5, soft_cap=20.0)
    processor.head_dtype = head_dtype
    for weight in selector.parameters():
        weight.data.normal_(0, 0.4, generator=generator)

    # Coarse values, so that many are equal at the edge of the top-k. Every other row
    # has its largest value at an end of a shard, then equal ones in the same columns
    # of all ranks, some of which do not fit. One-hot hidden states select columns of
    # the weights: exact logits.
    per_rank = lm_head.num_embeddings_per_partition
    logits = torch.randn(ROWS, HEAD_VOCAB, generator=generator).mul(8).round().div(8)
    last_columns = VOCAB - (world - 1) * per_rank
    for row in range(0, ROWS, 2):
        columns = torch.randperm(last_columns - 2, generator=generator)
        columns = columns[: top_k // world + 1] + 1
        logits[row].view(world, per_rank)[:, columns] = 8
        start = row // 2 % world * per_rank
        end = min(start + per_rank, VOCAB) - 1
        logits[row, end if row // 2 // world % 2 else start] = 9
    logits[:, VOCAB:] = 10
    logits[::3] -= 32
    shard = lm_head.shard_indices
    first, last = shard.org_vocab_start_index, shard.org_vocab_end_index
    lm_head.weight.data.zero_()
    lm_head.weight.data[: last - first, :ROWS] = logits[:, first:last].T
    hidden = torch.eye(ROWS, HIDDEN, dtype=torch.bfloat16)
    shape = (NUM_REQS, STEPS, top_k)
    anchors = torch.randint(0, VOCAB, (NUM_REQS,), generator=generator).int()

    # Of equal values the lowest shard column, then the lowest rank.
    order = torch.arange(VOCAB) % per_rank * world + torch.arange(VOCAB) // per_rank
    order = order.argsort()
    want_ids = order[logits[:, order].sort(dim=-1, descending=True, stable=True)[1]]
    want_ids = want_ids[:, :top_k].view(shape)
    _, values = processor.get_top_k_tokens(lm_head, hidden, top_k)
    want_scores = selector(
        want_ids, values.view(shape), hidden.view(NUM_REQS, STEPS, HIDDEN), anchors
    )

    def candidates(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        by_request = states.view(NUM_REQS, STEPS, HIDDEN)
        return packed_candidates(
            lm_head, processor, selector, states, by_request, anchors
        )

    ids, scores = candidates(hidden)
    assert torch.equal(ids, want_ids)
    torch.testing.assert_close(scores, want_scores, rtol=0, atol=1e-4)

    # Ranks whose hidden states differ still get the same candidates and scores.
    # Gathered first, so that a failure is one on every rank.
    results = candidates(hidden * (1 + get_tp_group().rank_in_group / 64))
    for ranks in [tensor_model_parallel_all_gather(x[None], dim=0) for x in results]:
        assert torch.equal(ranks, ranks[:1].expand_as(ranks))


@pytest.mark.parametrize(
    "world, head_dtype, top_k",
    [
        (1, torch.bfloat16, 16),
        *(
            pytest.param(world, dtype, top_k, marks=multi_gpu_marks(num_gpus=world))
            for world, dtype, top_k in (
                (2, torch.bfloat16, 8),
                (4, torch.bfloat16, 16),
                (4, torch.float32, 16),
                (8, torch.bfloat16, 16),
            )
        ),
    ],
)
def test_packed_candidates_match_the_generic_path(
    world: int, head_dtype: torch.dtype, top_k: int
) -> None:
    distributed_run(_run, world, head_dtype, top_k)
