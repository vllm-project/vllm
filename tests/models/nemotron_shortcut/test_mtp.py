# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron draft embeddings and greedy token selection."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models import supports_multimodal_embeddings
from vllm.models.nemotron_shortcut.nvidia.draft import (
    _reduce_candidates,
    _tile_candidates,
)
from vllm.models.nemotron_shortcut.nvidia.mtp import NemotronShortcutMTP


def test_mtp_merges_multimodal_embeddings():
    assert supports_multimodal_embeddings(NemotronShortcutMTP)
    table = torch.arange(8, dtype=torch.float32).repeat(3, 1).T  # row i holds i
    drafter = SimpleNamespace(get_input_embeddings=lambda input_ids: table[input_ids])
    input_ids = torch.tensor([1, 5, 6, 2])

    text_only = NemotronShortcutMTP.embed_input_ids(drafter, input_ids)
    assert torch.equal(text_only, table[input_ids])

    mm_embeds = [torch.full((2, 3), -1.0)]
    is_multimodal = torch.tensor([False, True, True, False])
    merged = NemotronShortcutMTP.embed_input_ids(
        drafter, input_ids, mm_embeds, is_multimodal=is_multimodal
    )
    assert torch.equal(merged[[0, 3]], table[[1, 2]])
    assert torch.equal(merged[[1, 2]], mm_embeds[0])

    with pytest.raises(ValueError, match="is_multimodal"):
        NemotronShortcutMTP.embed_input_ids(drafter, input_ids, mm_embeds)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sharded_draft_tokens():
    """Match the first maximum across workers, partial tiles and special values."""
    width = 4096 + 32
    logits = torch.randn(8, 4 * width, device="cuda", dtype=torch.bfloat16)
    logits[0].fill_(-torch.inf)
    logits[1, [4095, 4096]] = torch.inf
    logits[2, [width - 1, width]] = torch.nan
    logits[3].fill_(-0.0)
    logits[3, -1] = 0.0
    logits[4, -1] = torch.inf
    candidates = torch.stack(
        [_tile_candidates(x.contiguous()) for x in logits.chunk(4, dim=1)]
    )
    tokens = torch.cat([_reduce_candidates(candidates, width, r) for r in range(4)])
    assert torch.equal(tokens, logits.argmax(dim=1))


def _check_draft_dispatch(env, world_size):
    from tests.distributed.eplb_utils import set_env_vars_and_device
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import get_dp_group, initialize_model_parallel
    from vllm.model_executor.kernels.linear.fp8.cutlass import CutlassFp8LinearKernel
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.nemotron_shortcut.nvidia.draft import sharded_top_tokens

    set_env_vars_and_device(env)
    config = VllmConfig()
    config.parallel_config.data_parallel_size = world_size
    config.parallel_config.data_parallel_rank = int(env["RANK"])
    config.parallel_config.enable_expert_parallel = True
    with set_current_vllm_config(config), torch.inference_mode():
        initialize_model_parallel(1, 1)
        group = get_dp_group()
        torch.set_default_device("cuda")
        torch.set_default_dtype(torch.bfloat16)
        vocab, hidden = 262144, 4608
        head = ParallelLMHead(
            vocab,
            hidden,
            prefix="lm_head",
            quant_config=ModelOptFp8Config("FP8", True, None, []),
        )
        head.weight.copy_(torch.randn(vocab, hidden))
        head.input_scale.fill_(0.01)
        head.weight_scale.fill_(0.01)
        head.quant_method.process_weights_after_loading(head)
        limit = 256 if torch.cuda.get_device_capability() == (10, 7) else 176
        if isinstance(head.quant_method.kernel, CutlassFp8LinearKernel):
            limit = 192
        torch.manual_seed(100 + group.rank_in_group)
        x = torch.randn(limit + 1, hidden)
        expected = LogitsProcessor(vocab).get_top_tokens(head, x[:limit])
        sharded_top_tokens(x[:limit], head, vocab, group)  # Warm up.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tokens = sharded_top_tokens(x[:limit], head, vocab, group)
            above = sharded_top_tokens(x, head, vocab, group)
            mixed = sharded_top_tokens(
                x if group.rank_in_group == 0 else x[:limit], head, vocab, group
            )
        graph.replay()
        assert tokens is not None and torch.equal(tokens, expected)
        assert above is None and mixed is None


@pytest.mark.skipif(torch.accelerator.device_count() < 4, reason="requires four GPUs")
def test_captured_draft_dispatch():
    """Split at the row limit and fall back together if any worker exceeds it."""
    from tests.distributed.eplb_utils import distributed_run

    if torch.version.hip or torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("requires NVIDIA FP8 kernels")
    distributed_run(_check_draft_dispatch, 4)
