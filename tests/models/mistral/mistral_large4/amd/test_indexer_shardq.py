# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When the Mistral (ML4) prefill indexer takes the ShardQ split on its own."""

from types import SimpleNamespace

import pytest

from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    ParallelGroup,
    VllmConfig,
)
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm-only model code", allow_module_level=True)

from vllm.models.mistral.amd.attention import _indexer_only_shardq  # noqa: E402
from vllm.v1.attention.ops import rocm_aiter_mla_sparse  # noqa: E402

_DECLINED = SimpleNamespace(use_shardq=False)


def _config(tp=4, dcp=1, pcp=1, pcp_attention=None, **kwargs):
    sizes = {} if pcp_attention is None else {ParallelGroup.ATTENTION: pcp_attention}
    parallel_config = ParallelConfig(
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        prefill_context_parallel_size=pcp,
        prefill_context_parallel_group_sizes=sizes,
    )
    config = VllmConfig(parallel_config=parallel_config, **kwargs)
    # VllmConfig applies these itself once it has a model.
    config.attention_config.set_shardq_defaults(config)
    return config


def _indexer_only(monkeypatch, config, attn=_DECLINED):
    """The gate, over the attention PCP group `config` gives the workers."""
    attention_pcp = config.parallel_config.for_group(ParallelGroup.ATTENTION)
    group = SimpleNamespace(world_size=attention_pcp.prefill_context_parallel_size)
    monkeypatch.setattr(rocm_aiter_mla_sparse, "get_pcp_group", lambda _: group)
    return _indexer_only_shardq(config, attn)


def test_indexer_splits_only_when_attention_declines_shardq(monkeypatch):
    assert _indexer_only(monkeypatch, _config())
    assert not _indexer_only(monkeypatch, _config(), SimpleNamespace(use_shardq=True))


@pytest.mark.parametrize(
    "overrides",
    [
        dict(pcp_attention=1),
        dict(tp=1),
        dict(dcp=4),
        dict(pcp=4),
        dict(compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL)),
    ],
    ids=["attention-pcp-off", "tp1", "dcp", "pcp", "full-graph"],
)
def test_indexer_stays_replicated(monkeypatch, overrides):
    assert not _indexer_only(monkeypatch, _config(**overrides))


def test_indexer_stays_replicated_without_pynccl(monkeypatch):
    monkeypatch.setenv("VLLM_DISABLE_PYNCCL", "1")
    assert not _indexer_only(monkeypatch, _config())
