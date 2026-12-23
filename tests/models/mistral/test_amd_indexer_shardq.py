# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When the Mistral (ML4) prefill indexer takes the ShardQ split on its own."""

from types import SimpleNamespace

import pytest

from vllm.config import (
    AttentionConfig,
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    VllmConfig,
)
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm-only model code", allow_module_level=True)

from vllm.models.mistral.amd.attention import _indexer_only_shardq  # noqa: E402

_DECLINED = SimpleNamespace(use_shardq=False)


def _config(tp=4, dcp=1, pcp=1, **kwargs):
    parallel_config = ParallelConfig(
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        prefill_context_parallel_size=pcp,
    )
    return VllmConfig(parallel_config=parallel_config, **kwargs)


def test_indexer_splits_only_when_attention_declines_shardq():
    assert _indexer_only_shardq(_config(), _DECLINED)
    assert not _indexer_only_shardq(_config(), SimpleNamespace(use_shardq=True))


@pytest.mark.parametrize(
    "overrides",
    [
        dict(attention_config=AttentionConfig(sparse_mla_shard_q=False)),
        dict(tp=1),
        dict(dcp=4),
        dict(pcp=4),
        dict(compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL)),
    ],
    ids=["shard-q-off", "tp1", "dcp", "pcp", "full-graph"],
)
def test_indexer_stays_replicated(overrides):
    assert not _indexer_only_shardq(_config(**overrides), _DECLINED)


def test_indexer_stays_replicated_without_pynccl(monkeypatch):
    monkeypatch.setenv("VLLM_DISABLE_PYNCCL", "1")
    assert not _indexer_only_shardq(_config(), _DECLINED)
