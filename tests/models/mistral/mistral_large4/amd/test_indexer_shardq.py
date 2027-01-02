# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When a ROCm prefill indexer may take the ShardQ split on its own."""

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

from vllm.models.mistral.amd.attention import (  # noqa: E402
    indexer_only_shardq_enabled,
)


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


def test_indexer_splits_by_default():
    assert indexer_only_shardq_enabled(_config())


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
def test_indexer_stays_replicated(overrides):
    assert not indexer_only_shardq_enabled(_config(**overrides))


def test_indexer_stays_replicated_without_pynccl(monkeypatch):
    monkeypatch.setenv("VLLM_DISABLE_PYNCCL", "1")
    assert not indexer_only_shardq_enabled(_config())
