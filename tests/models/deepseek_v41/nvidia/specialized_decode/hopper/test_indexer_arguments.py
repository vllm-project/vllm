# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM90 indexer layer and op take the stock ones' whole argument lists:
the layer passes its op what vLLM's layer passes vLLM's, and the op hands the
stock op every argument, also those its own paths do not read. Its two-level
paths compute FP32 logits, so another logits dtype goes to the stock op. Host
only."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers import sparse_attn_indexer as stock
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import indexer
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

LAYER = "model.layers.24.attn.indexer.k_cache"


def _parameters(op) -> list[tuple[str, object]]:
    return [
        (name, parameter.default)
        for name, parameter in inspect.signature(op).parameters.items()
    ]


def test_op_takes_the_stock_ops_arguments() -> None:
    assert _parameters(indexer.dsv41_hopper_sparse_attn_indexer) == _parameters(
        stock.sparse_attn_indexer
    )
    assert _parameters(indexer._dsv41_hopper_sparse_attn_indexer_fake) == _parameters(
        stock.sparse_attn_indexer
    )


def test_layer_passes_what_the_stock_layer_passes(monkeypatch) -> None:
    calls = {}

    def record(name: str):
        def op(*args, **kwargs):
            calls[name] = (args, kwargs)

        return op

    monkeypatch.setattr(torch.ops.vllm, "sparse_attn_indexer", record("stock"))
    monkeypatch.setattr(
        torch.ops.vllm, "dsv41_hopper_sparse_attn_indexer", record("sm90")
    )
    # An indexer layer's fields, each with a value of its own.
    layer = SimpleNamespace(
        k_cache=SimpleNamespace(prefix=LAYER, kv_cache="kv_cache"),
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=512,
        head_dim=64,
        max_model_len=1 << 20,
        max_total_seq_len=1 << 21,
        topk_indices_buffer="topk_indices_buffer",
        skip_k_cache_insert=True,
        use_pcp=False,
        pcp_shard_decode_requests=True,
        dense_mha_metadata_layer_name="model.layers.24.attn",
        use_fp4_cache=False,
        dcp_rank=3,
        dcp_world_size=4,
        _parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=16),
        skip_topk_buffer_clear=True,
        candidate_blocks="candidate_blocks",
        candidate_block_size=8,
        candidate_write=True,
        topk_backend="radix",
        logits_dtype=torch.bfloat16,
        dcp_direct_topk_max_rows=4096,
    )
    inputs = ("hidden_states", ("q_values", "q_scale"), "k", "weights")
    stock.SparseAttnIndexer.forward_cuda(layer, *inputs)
    indexer.HopperSparseAttnIndexer.forward_cuda(layer, *inputs)
    assert calls["sm90"] == calls["stock"]


@pytest.fixture
def stock_call(monkeypatch):
    """Run the SM90 op on a step of the given metadata; the stock op and the
    two-level paths record their calls instead of running."""
    calls: dict[str, object] = {}
    signature = inspect.signature(stock.sparse_attn_indexer)

    def stock_op(*args, **kwargs):
        calls["stock"] = dict(signature.bind(*args, **kwargs).arguments)

    def two_level(*args) -> bool:
        calls["two_level"] = args
        return True

    monkeypatch.setattr(indexer, "sparse_attn_indexer", stock_op)
    monkeypatch.setattr(indexer, "_compact_consumer", two_level)
    monkeypatch.setattr(indexer, "mqa_logits_use_mx_scales", lambda: False)
    monkeypatch.setattr(indexer, "reserve_exchange_memory", lambda buffer, device: None)

    def run(attn_metadata, **arguments):
        monkeypatch.setattr(
            indexer,
            "get_forward_context",
            lambda: SimpleNamespace(attn_metadata=attn_metadata),
        )
        indexer.dsv41_hopper_sparse_attn_indexer(**arguments)
        return calls

    return run


def _arguments(**changes) -> dict[str, object]:
    """A consumer's call on the op (layer 24): each argument with a value of
    its own where the op's paths allow one."""
    arguments: dict[str, object] = dict(
        hidden_states=torch.zeros(2, 4),
        k_cache_prefix=LAYER,
        kv_cache=torch.zeros(1),
        q_quant=torch.zeros(1),
        q_scale=None,
        k=None,
        weights=torch.zeros(1),
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=512,
        head_dim=64,
        max_model_len=1 << 20,
        total_seq_lens=1 << 21,
        topk_indices_buffer=torch.zeros(1),
        skip_k_cache_insert=True,
        use_pcp=False,
        pcp_shard_decode_requests=True,
        dense_mha_metadata_layer_name="model.layers.24.attn",
        use_fp4_cache=False,
        dcp_rank=0,
        dcp_world_size=1,
        cp_kv_cache_interleave_size=16,
        skip_topk_buffer_clear=True,
        candidate_blocks=torch.zeros(1),
        candidate_block_size=8,
        candidate_write=False,
        topk_backend="auto",
        logits_dtype=torch.float32,
        dcp_direct_topk_max_rows=4096,
    )
    arguments.update(changes)
    return arguments


def test_op_hands_the_stock_op_every_argument(stock_call) -> None:
    # The memory profile's dummy run has no metadata: the stock op's call.
    arguments = _arguments(logits_dtype=torch.bfloat16)
    calls = stock_call(None, **arguments)
    assert "two_level" not in calls
    assert calls["stock"] == arguments


def test_two_level_paths_take_fp32_logits_only(stock_call) -> None:
    metadata = {LAYER: object.__new__(DeepseekV32IndexerMetadata)}
    calls = stock_call(metadata, **_arguments())
    assert "two_level" in calls and "stock" not in calls

    calls.clear()
    calls = stock_call(metadata, **_arguments(logits_dtype=torch.bfloat16))
    assert "two_level" not in calls
    assert calls["stock"]["logits_dtype"] == torch.bfloat16
