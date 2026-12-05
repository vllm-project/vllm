# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`-tp.embed_tokens` and `-tp.lm_head` shard the vocabulary across the PCP and
DP ranks too, which hold other tokens."""

import pytest
import torch
import torch.multiprocessing as mp

from tests.utils import multi_gpu_test
from vllm.config import (
    ParallelConfig,
    ParallelGroup,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

VOCAB, HIDDEN = 131, 32


def _worker(rank, dp, pcp, tp, embed_tp, lm_head_tp, port):
    torch.accelerator.set_device_index(rank)
    device = torch.device(current_platform.device_type, rank)
    dp_rank = rank // (pcp * tp)
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            data_parallel_size=dp,
            data_parallel_rank=dp_rank,
            distributed_executor_backend="mp",
            tensor_parallel_group_sizes={
                ParallelGroup.EMBED_TOKENS: embed_tp,
                ParallelGroup.LM_HEAD: lm_head_tp,
            },
        )
    )
    # Without a current config, so that the DP ranks are not taken for
    # separate engines.
    init_distributed_environment(
        world_size=dp * pcp * tp,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=rank,
        backend=current_platform.dist_backend,
    )
    with set_current_vllm_config(config):
        initialize_model_parallel(
            tensor_model_parallel_size=tp, prefill_context_model_parallel_size=pcp
        )
        with torch.device(device):
            embed = VocabParallelEmbedding(VOCAB, HIDDEN, prefix="model.embed_tokens")
            head = ParallelLMHead(VOCAB, HIDDEN, prefix="lm_head")
        assert (embed.tp_size, head.tp_size) == (embed_tp, lm_head_tp)
        weight = torch.randn(VOCAB, HIDDEN, generator=torch.Generator().manual_seed(0))
        weight = weight.to(device)
        embed.weight_loader(embed.weight, weight)
        head.weight_loader(head.weight, weight)

        # The TP ranks of each PCP and DP rank hold the same tokens, the others
        # other tokens, and the DP ranks different numbers of them.
        num_tokens_across_dp = torch.arange(dp, dtype=torch.int32) * 2 + 3
        num_tokens = int(num_tokens_across_dp[dp_rank])
        ids = torch.randint(
            VOCAB, (num_tokens,), generator=torch.Generator().manual_seed(rank // tp)
        ).to(device)
        with set_forward_context(
            None,
            config,
            num_tokens=num_tokens,
            num_tokens_across_dp=num_tokens_across_dp if dp > 1 else None,
        ):
            torch.testing.assert_close(embed(ids), weight[ids], atol=0, rtol=0)

        # Sampling sees every token of its DP rank.
        hidden = torch.randn(
            5, HIDDEN, generator=torch.Generator().manual_seed(dp_rank)
        ).to(device)
        logits = LogitsProcessor(VOCAB)(head, hidden)
        torch.testing.assert_close(logits, hidden @ weight.T)
    cleanup_dist_env_and_memory()


@multi_gpu_test(num_gpus=4)
@pytest.mark.parametrize(
    ("dp", "pcp", "tp", "embed_tp", "lm_head_tp"),
    [(1, 2, 2, 4, 4), (2, 2, 1, 4, 2), (2, 1, 2, 4, 2)],
)
def test_vocab_spans_pcp_and_dp_ranks(dp, pcp, tp, embed_tp, lm_head_tp):
    mp.spawn(
        _worker,
        args=(dp, pcp, tp, embed_tp, lm_head_tp, get_open_port()),
        nprocs=dp * pcp * tp,
    )
