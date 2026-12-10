# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IndexerStage.merge_source without the #63 merge (dcp_local_topk 0): steps
DcpExchange's top-k admits still go to `merge_rows` ("exchange"), so PreparedDsa
keeps the DSA sparse core's rows source (MergeRows). Host-side only (CPU
tensors), but the stage's module imports CuTe DSL."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass")

from vllm.model_executor.layers.sparse_attn_indexer import (  # noqa: E402
    DCP_DECODE_TOPK_HOOKS,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (  # noqa: E402
    indexer_stage as stage_module,
)

PREFIX = "model.layers.0.self_attn.indexer.k_cache"


def _indexer(local_topk=0, interleave=1024, world=4):
    return SimpleNamespace(
        k_cache=SimpleNamespace(prefix=PREFIX),
        max_model_len=1 << 18,
        max_total_seq_len=1 << 20,
        topk_tokens=2048,
        use_fp4_cache=False,
        dcp_local_topk=local_topk,
        topk_indices_buffer=torch.empty(1, dtype=torch.int32),
        dcp_world_size=world,
        dcp_rank=0,
        cp_kv_cache_interleave_size=interleave,
    )


@pytest.fixture
def hook():
    admitted = set()
    DCP_DECODE_TOPK_HOOKS[PREFIX] = (lambda rows: rows in admitted, None)
    yield admitted
    DCP_DECODE_TOPK_HOOKS.pop(PREFIX, None)


def _step(monkeypatch, rows):
    decode = SimpleNamespace(
        global_seq_lens=torch.ones(rows, dtype=torch.int32),
        requires_padding=False,
        decode_lens=torch.ones(rows, dtype=torch.int32),
    )
    md = SimpleNamespace(decode=decode, num_decode_tokens=rows, num_prefills=0)
    context = SimpleNamespace(attn_metadata={PREFIX: md})
    import vllm.forward_context as fc

    monkeypatch.setattr(fc, "get_forward_context", lambda: context)


def test_exchange_without_merge(monkeypatch, hook):
    stage = stage_module.IndexerStage(_indexer(), rows=8, impl=object())
    assert stage.local_topk == 0 and stage.exchange and stage.serves_rows
    assert tuple(stage.dcp_rows.shape) == (8, 2048)
    hook.add(4)
    _step(monkeypatch, 4)
    assert stage.merge_source(8) == ("exchange", 4)
    _step(monkeypatch, 6)  # not admitted, and no #63 merge
    assert stage.merge_source(8) == (None, 0)


def test_no_hook_no_rows(monkeypatch):
    stage = stage_module.IndexerStage(_indexer(), rows=8, impl=object())
    assert not stage.exchange and not stage.serves_rows
    _step(monkeypatch, 4)
    assert stage.merge_source(8) == (None, 0)


def test_no_impl_no_exchange(hook):
    stage = stage_module.IndexerStage(_indexer(), rows=8, impl=None)
    assert not stage.serves_rows


@pytest.mark.parametrize(
    ("interleave", "world", "expected"),
    [(1, 4, 65536), (64, 4, 65536), (896, 4, 66304), (4096, 16, 16384)],
)
def test_max_local_len(interleave, world, expected):
    stage = stage_module.IndexerStage(_indexer(interleave=interleave, world=world))
    assert stage.max_local_len() == expected
