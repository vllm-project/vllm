# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of how the one-round DCP decode top-k merge is selected for the
stock indexer op: the `sparse_indexer_dcp_topk_exchange` field, the Kimi K3
registration into `SparseAttnIndexer`'s DCP top-k exchange slot, the steps the
registered exchange declines (the stock exchange then runs), and the
construction-time gates of the round-1 multicast mailbox. The merge itself
runs on SM100 in `test_dcp_topk_merge.py` and `test_dcp_topk_merge_dist.py`.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import KernelConfig
from vllm.models.kimi_k3.nvidia.ops import dcp_topk_merge as gate
from vllm.v1.specialized_backend.slots import SPARSE_INDEXER_DCP_TOPK_EXCHANGE

TOPK = 2048


@pytest.fixture(autouse=True)
def _empty_slot():
    SPARSE_INDEXER_DCP_TOPK_EXCHANGE.clear()
    yield
    SPARSE_INDEXER_DCP_TOPK_EXCHANGE.clear()


def _config(
    exchange: str = "one_round", logits_dtype: str = "bfloat16", dcp: int = 8
):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(sparse_indexer_dcp_topk_exchange=exchange),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        attention_config=SimpleNamespace(
            resolve_indexer_logits_dtype=lambda default: logits_dtype
        ),
    )


# --- The config field ---------------------------------------------------------


def test_exchange_field_defaults_to_stock():
    assert KernelConfig().sparse_indexer_dcp_topk_exchange == "auto"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("One-Round", "one_round"), ("AUTO", "auto")],
)
def test_exchange_field_normalizes(value, expected):
    cfg = KernelConfig(sparse_indexer_dcp_topk_exchange=value)
    assert cfg.sparse_indexer_dcp_topk_exchange == expected


@pytest.mark.parametrize("value", ["two_round", "generic", "direct"])
def test_exchange_field_rejects_unknown(value):
    with pytest.raises(ValueError):
        KernelConfig(sparse_indexer_dcp_topk_exchange=value)


# --- Registration ---------------------------------------------------------------


def test_register_only_when_selected():
    """`auto` (stock) registers nothing: the stock op runs its own exchange."""
    assert not gate.register_one_round_exchange(_config("auto"), TOPK, 384)
    assert SPARSE_INDEXER_DCP_TOPK_EXCHANGE.get() is None


@pytest.mark.parametrize(
    ("local_topk", "logits_dtype"),
    [(0, "bfloat16"), (384, "float32")],  # merge unavailable / fp32 logits
)
def test_register_falls_back_when_unavailable(local_topk, logits_dtype):
    assert not gate.register_one_round_exchange(
        _config(logits_dtype=logits_dtype), TOPK, local_topk
    )
    assert SPARSE_INDEXER_DCP_TOPK_EXCHANGE.get() is None


def test_register_skips_instances_without_dcp():
    """`one_round` in a render shared by a non-DCP instance installs nothing."""
    assert not gate.register_one_round_exchange(_config(dcp=1), TOPK, 0)
    assert SPARSE_INDEXER_DCP_TOPK_EXCHANGE.get() is None


def test_register_installs_exchange_once_per_owner():
    """Every indexer layer registers; the slot keeps the one implementation."""
    for _ in range(3):
        assert gate.register_one_round_exchange(_config(), TOPK, 384)
    assert SPARSE_INDEXER_DCP_TOPK_EXCHANGE.get() is gate.one_round_dcp_topk_exchange
    assert SPARSE_INDEXER_DCP_TOPK_EXCHANGE.owner == "kimi_k3.dcp_topk_merge"


# --- Steps the exchange declines --------------------------------------------------


def _step(rows: int = 8, dtype=torch.bfloat16, interleave: int = 1, **kw):
    args = dict(
        logits=torch.zeros((rows, 4096), dtype=dtype),
        topk_indices=torch.zeros((rows, TOPK), dtype=torch.int32),
        seq_lens=torch.ones((rows, 1), dtype=torch.int32),
        next_n=1,
        topk_tokens=TOPK,
        max_model_len=1 << 20,
        dcp_rank=0,
        dcp_world_size=8,
        cp_interleave=interleave,
    )
    args.update(kw)
    return args


@pytest.mark.parametrize(
    ("init", "max_rows", "step"),
    [
        ({}, {}, _step()),  # no merge for this top-k
        ({TOPK: 0}, {}, _step()),  # the merge was not set up (fail closed)
        # Any interleave is covered; local positions past LOCAL_INDEX_BITS are
        # not (cdiv(2**21, 8 * 64) * 64 = 2**18 local keys).
        (
            {TOPK: 384},
            {(TOPK, 384): 64},
            _step(interleave=64, max_model_len=1 << 21),
        ),
        ({TOPK: 384}, {(TOPK, 384): 64}, _step(rows=65)),  # past the workspace
        ({TOPK: 384}, {(TOPK, 384): 64}, _step(dtype=torch.float32)),
    ],
)
def test_exchange_declines_uncovered_steps(monkeypatch, init, max_rows, step):
    """These steps return None before any kernel runs, on every DCP rank alike
    (the decision reads only shapes, dtypes and config): the stock top-k and
    merge then run."""
    monkeypatch.setattr(gate, "_MERGE_INIT", dict(init))
    monkeypatch.setattr(gate, "_MERGE_MAX_ROWS", dict(max_rows))
    assert gate.one_round_dcp_topk_exchange(**step) is None


# --- Round-1 mailbox gates ----------------------------------------------------------


class _KVTransfer:
    def __init__(self, producer: bool, consumer: bool, connector: str = "") -> None:
        self.is_kv_producer = producer
        self.is_kv_consumer = consumer
        self.is_kv_transfer_instance = True
        self._connector = connector

    def has_connector(self, name: str) -> bool:
        return name == self._connector


def _parallel(interleave: int = 1, dcp_interleave: int = 1, auto: bool = True):
    return SimpleNamespace(
        cp_kv_cache_interleave_size=interleave,
        dcp_kv_cache_interleave_size=dcp_interleave,
        _allow_auto_resolve_cp_interleave_size=auto,
    )


@pytest.mark.parametrize(
    ("kv_transfer", "prefill_only"),
    [
        (None, False),
        (_KVTransfer(producer=True, consumer=False), True),
        (_KVTransfer(producer=False, consumer=True), False),
        (_KVTransfer(producer=True, consumer=True), False),
    ],
)
def test_prefill_only_instance_has_no_mailbox(kv_transfer, prefill_only):
    cfg = SimpleNamespace(kv_transfer_config=kv_transfer)
    assert gate._prefill_only(cfg) is prefill_only


@pytest.mark.parametrize(
    ("parallel", "kv_transfer", "stays_one"),
    [
        (_parallel(), None, True),
        (_parallel(interleave=64), None, False),
        (_parallel(), _KVTransfer(False, True, "NixlConnector"), True),
        # The engine raises an auto-resolved pull-mode NIXL interleave.
        (_parallel(), _KVTransfer(False, True, "NixlPullConnector"), False),
        (_parallel(auto=False), _KVTransfer(False, True, "NixlPullConnector"), True),
        (_parallel(dcp_interleave=16), _KVTransfer(False, True), False),
    ],
)
def test_interleave_gate(parallel, kv_transfer, stays_one):
    cfg = SimpleNamespace(
        parallel_config=parallel,
        kv_transfer_config=kv_transfer,
        speculative_config=None,
    )
    assert gate._interleave_stays_one(cfg) is stays_one
