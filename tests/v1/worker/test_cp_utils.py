# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.attention.ops.dcp import (
    should_skip_dcp_context_attention,
    should_split_fa2_dcp_context_attention,
    split_dcp_context_queries,
)


def test_cp_checks_allow_a_replicated_draft_backend_without_dcp(monkeypatch):
    from vllm.v1.worker.gpu import cp_utils

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=4,
            cp_kv_cache_interleave_size=16,
        ),
        speculative_config=object(),
    )
    target = SimpleNamespace(
        impl=SimpleNamespace(
            dcp_world_size=4,
            supports_mtp_with_cp_non_trivial_interleave_size=True,
            need_to_return_lse_for_decode=True,
        )
    )
    draft = SimpleNamespace(
        impl=SimpleNamespace(
            dcp_world_size=1,
            supports_mtp_with_cp_non_trivial_interleave_size=False,
            need_to_return_lse_for_decode=False,
        )
    )
    layers = {"target": target, "draft": draft}
    monkeypatch.setattr(cp_utils, "get_layers_from_vllm_config", lambda *args: layers)
    cp_utils.check_attention_cp_compatibility(config, target_layer_names={"target"})
    with pytest.raises(AssertionError, match="MTP with cp_kv_cache_interleave_size"):
        cp_utils.check_attention_cp_compatibility(config)


@pytest.mark.parametrize(
    ("cudagraph_mode", "dcp_size", "is_sparse", "supported", "should_raise"),
    [
        (CUDAGraphMode.PIECEWISE, 1, True, None, True),
        (CUDAGraphMode.FULL_DECODE_ONLY, 1, True, False, True),
        (CUDAGraphMode.FULL_AND_PIECEWISE, 1, True, True, False),
        (CUDAGraphMode.NONE, 1, True, False, False),
        (CUDAGraphMode.FULL_DECODE_ONLY, 2, True, False, False),
        (CUDAGraphMode.FULL_DECODE_ONLY, 1, False, False, False),
    ],
)
def test_sparse_mla_pcp_cudagraph_check(
    monkeypatch, cudagraph_mode, dcp_size, is_sparse, supported, should_raise
):
    from vllm.v1.worker.gpu import cp_utils

    backend = SimpleNamespace(
        supports_pcp=lambda: True,
        is_mla=lambda: True,
        is_sparse=lambda: is_sparse,
        get_name=lambda: "FAKE_MLA",
    )
    layer = SimpleNamespace(get_attn_backend=lambda: backend)
    if supported is not None:
        layer.supports_sparse_pcp_cudagraph = supported
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=1,
        ),
        speculative_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
    )
    monkeypatch.setattr(
        cp_utils, "get_layers_from_vllm_config", lambda *args: {"attn": layer}
    )
    if should_raise:
        with pytest.raises(NotImplementedError, match="cudagraph_mode=NONE"):
            cp_utils.check_attention_cp_compatibility(config)
    else:
        cp_utils.check_attention_cp_compatibility(config)


def test_sparse_pcp_cudagraph_layer_opt_in():
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention

    assert not MLAAttention.supports_sparse_pcp_cudagraph
    assert DeepseekV32Attention.supports_sparse_pcp_cudagraph


def test_skip_gate_only_for_zero_context():
    assert should_skip_dcp_context_attention(torch.zeros(3, dtype=torch.int32))
    assert not should_skip_dcp_context_attention(
        torch.tensor([0, 5, 0], dtype=torch.int32)
    )


@pytest.mark.parametrize(
    "dcp_world_size,interleave_size,context_len",
    [(2, 16, 10), (4, 16, 10), (8, 16, 10), (4, 1, 2)],
)
def test_skip_gate_rank_invariant_with_divergent_local_context(
    dcp_world_size: int, interleave_size: int, context_len: int
):
    """Contexts shorter than a full interleave round land entirely on a
    subset of DCP ranks, so the per-rank local context lengths diverge:
    some ranks hold zero local context while others hold all of it. Ranks
    with zero local context must still take the collective (non-skip) path,
    otherwise the query all-gather in _forward_with_dcp deadlocks across
    ranks. The skip gate must therefore depend only on the rank-invariant
    global context lengths, never on get_dcp_local_seq_lens output.
    """
    context_kv_lens = torch.tensor([context_len], dtype=torch.int32)
    local_maxes = [
        int(
            get_dcp_local_seq_lens(
                context_kv_lens, dcp_world_size, rank, interleave_size
            ).max()
        )
        for rank in range(dcp_world_size)
    ]
    # Precondition: the local view diverges across ranks.
    assert 0 in local_maxes
    assert max(local_maxes) > 0
    # The batch still has context globally, so no rank may skip.
    assert not should_skip_dcp_context_attention(context_kv_lens)


def _dcp_split(seq_lens, query_lens, max_query_len=None):
    query_start_loc = torch.tensor(
        [0] + list(itertools.accumulate(query_lens)), dtype=torch.int32
    )
    return split_dcp_context_queries(
        query_start_loc,
        torch.tensor(seq_lens, dtype=torch.int32),
        max_query_len if max_query_len is not None else max(query_lens),
        sum(query_lens),
    )


def test_split_dcp_context_queries_counts_a_stale_max_query_len_batch():
    """A stale max_query_len must not misreport an all-decode batch as extends."""
    num_decodes, num_extends, num_decode_tokens, num_extend_tokens = _dcp_split(
        [50, 60, 70], [1, 1, 1], max_query_len=4
    )
    assert (num_decodes, num_extends) == (3, 0)
    assert (num_decode_tokens, num_extend_tokens) == (3, 0)
    # The gate must not arm: there are no prefills to carve away.
    assert not should_split_fa2_dcp_context_attention(
        fa_version=2,
        max_query_len=4,
        num_reqs=3,
        num_decode_reqs=num_decodes,
        num_context_prefill_reqs=num_extends,
    )
