# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A stacked parameter that received only some of its shards must be reported.

`track_weights_loading` diffs parameter names, so `qkv_proj.weight` counts as
loaded once any one shard is written. These tests pin the shard-level check
that closes that gap for `QKVParallelLinear` and `MergedColumnParallelLinear`.
"""

import logging

import pytest
import torch
from torch import nn

from vllm.config import LoadConfig
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor import parameter as parameter_module
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.utils.network_utils import get_open_port

HIDDEN = 8
HEAD = 2

pytestmark = [pytest.mark.cpu_test, pytest.mark.usefixtures("dist_init")]


def shard(shape: tuple[int, ...], shard_id) -> torch.Tensor:
    weight = torch.ones(shape)
    weight.shard_id = shard_id
    return weight


def load(layer: nn.Module, *weights: tuple[str, torch.Tensor]) -> set[str]:
    return set(layer.load_weights(weights))


def make_qkv(total_num_heads: int = 2) -> QKVParallelLinear:
    return QKVParallelLinear(HIDDEN, HEAD, total_num_heads, total_num_kv_heads=1)


Q = ("weight", shard((2 * HEAD, HIDDEN), "q"))
K = ("weight", shard((HEAD, HIDDEN), "k"))
V = ("weight", shard((HEAD, HIDDEN), "v"))


def test_qkv_reports_shards_the_checkpoint_never_filled():
    layer = make_qkv()
    load(layer, Q)
    assert layer.pop_missing_shards() == ["weight.k", "weight.v"]

    load(layer, Q, K, V)
    assert layer.pop_missing_shards() == []


def test_qkv_stacked_on_disk_fills_every_shard():
    layer = make_qkv()
    load(layer, ("weight", torch.ones(4 * HEAD, HIDDEN)))
    assert layer.pop_missing_shards() == []


def test_record_is_per_load_so_a_reload_cannot_coast_on_the_first():
    layer = make_qkv()
    load(layer, Q, K, V)
    assert layer.pop_missing_shards() == []

    load(layer, K, V)
    assert layer.pop_missing_shards() == ["weight.q"]


def test_each_parameter_is_checked_on_its_own():
    """A complete weight must not hide a bias that is missing a shard."""
    layer = make_qkv()
    load(layer, Q, K, V, ("bias", shard((2 * HEAD,), "q")))
    assert layer.pop_missing_shards() == ["bias.k", "bias.v"]


def test_shard_with_no_rows_is_never_expected():
    """Cross-attention kv_proj is a QKV layer with zero query heads."""
    layer = make_qkv(total_num_heads=0)
    load(layer, K, V)
    assert layer.pop_missing_shards() == []


def test_unknown_shard_id_is_rejected():
    with pytest.raises(ValueError, match="should be one of"):
        make_qkv().validate_shard_id("x")


def test_merged_column_tuple_shard_is_one_span():
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4, 4], bias=False)
    load(layer, ("weight", shard((8, HIDDEN), (0, 1))))
    assert layer.pop_missing_shards() == ["weight.2"]

    load(
        layer, ("weight", shard((8, HIDDEN), (0, 1))), ("weight", shard((4, HIDDEN), 2))
    )
    assert layer.pop_missing_shards() == []


@pytest.mark.parametrize("loader_name", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("shard_id", [None, (0, 1)])
def test_merged_fused_checkpoint_excludes_output_padding(loader_name, shard_id):
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4], bias=False, padding_size=3)
    expected = torch.arange(8 * HIDDEN, dtype=layer.weight.dtype).reshape(8, HIDDEN)
    with torch.no_grad():
        layer.weight.fill_(float("nan"))

    getattr(layer, loader_name)(layer.weight, expected, shard_id)

    torch.testing.assert_close(layer.weight[:8], expected, rtol=0, atol=0)
    assert not layer.weight[8:].any()
    assert layer.pop_missing_shards() == []


def test_merged_padding_does_not_hide_a_missing_checkpoint_shard():
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4], bias=False, padding_size=3)
    load(layer, ("weight", shard((4, HIDDEN), 0)))
    assert layer.pop_missing_shards() == ["weight.1"]
    with pytest.raises(ValueError, match="should be one of"):
        layer.validate_shard_id(2)


@pytest.mark.parametrize("padding_size", [0, 3])
def test_merged_checkpoint_bias_keeps_output_padding_zero(padding_size):
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4], padding_size=padding_size)
    weight = torch.arange(8 * HIDDEN, dtype=layer.weight.dtype).reshape(8, HIDDEN)
    bias = torch.arange(8, dtype=layer.bias.dtype)
    with torch.no_grad():
        layer.weight.fill_(float("nan"))
        layer.bias.fill_(float("nan"))

    load(layer, ("weight", weight), ("bias", bias))

    torch.testing.assert_close(layer.weight[:8], weight, rtol=0, atol=0)
    torch.testing.assert_close(layer.bias[:8], bias, rtol=0, atol=0)
    assert not layer.weight[8:].any()
    assert not layer.bias[8:].any()
    assert layer.pop_missing_shards() == []


def _assert_size_warning(caplog, expected_rows: int, checkpoint_rows: int) -> None:
    output = caplog.text
    assert ("Column-parallel checkpoint weight" in output) == (
        expected_rows != checkpoint_rows
    )
    if expected_rows != checkpoint_rows:
        assert (
            f"Column-parallel checkpoint weight: expected {expected_rows} rows, "
            f"got {checkpoint_rows}"
        ) in output


@pytest.mark.parametrize("extra_rows", [0, 2])
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("layer_type", ["merged", "qkv"])
@pytest.mark.parametrize("loader_name", ["weight_loader", "weight_loader_v2"])
def test_stacked_checkpoint_size_warning(
    loader_name, layer_type, fused, extra_rows, caplog
):
    if layer_type == "merged":
        layer = MergedColumnParallelLinear(HIDDEN, [4, 4], bias=False)
        shard_id = None if fused else 1
        expected_rows = 8 if fused else 4
    else:
        layer = make_qkv()
        shard_id = None if fused else "k"
        expected_rows = 4 * HEAD if fused else HEAD
    loaded_weight = torch.ones(expected_rows + extra_rows, HIDDEN)

    getattr(layer, loader_name)(layer.weight, loaded_weight, shard_id)

    _assert_size_warning(caplog, expected_rows, expected_rows + extra_rows)


class _RecordingHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _qkv_two_rank_worker(rank, init_method, queue):
    from tests.utils import ensure_current_vllm_config

    with ensure_current_vllm_config():
        init_distributed_environment(
            world_size=2,
            rank=rank,
            distributed_init_method=init_method,
            local_rank=rank,
            backend="gloo",
        )
        initialize_model_parallel(2, 1)
        results = {}
        logger = logging.getLogger(parameter_module.__name__)
        try:
            for loader_name in ("weight_loader", "weight_loader_v2"):
                for extra_rows in (0, 2):
                    handler = _RecordingHandler()
                    logger.addHandler(handler)
                    try:
                        layer = make_qkv()
                        loaded_weight = torch.ones(HEAD + extra_rows, HIDDEN)
                        getattr(layer, loader_name)(layer.weight, loaded_weight, "k")
                    finally:
                        logger.removeHandler(handler)
                    results[(loader_name, extra_rows)] = handler.messages
            queue.put((rank, results))
        finally:
            cleanup_dist_env_and_memory()


def test_qkv_size_warning_accounts_for_kv_replication():
    """Two real TP ranks must not count replicated KV heads as extra shards."""
    context = torch.multiprocessing.get_context("spawn")
    queue = context.SimpleQueue()
    torch.multiprocessing.spawn(
        _qkv_two_rank_worker,
        args=(f"tcp://127.0.0.1:{get_open_port()}", queue),
        nprocs=2,
        join=True,
    )
    results_by_rank = dict(queue.get() for _ in range(2))
    assert set(results_by_rank) == {0, 1}
    for results in results_by_rank.values():
        for (loader_name, extra_rows), messages in results.items():
            output = "\n".join(messages)
            assert ("Column-parallel checkpoint weight" in output) == bool(
                extra_rows
            ), (loader_name, extra_rows, output)
            if extra_rows:
                assert (
                    "Column-parallel checkpoint weight: expected 2 rows, got 4"
                ) in output


def test_minimax_m3_qkv_with_indexer_loads_all_shards():
    layer = MinimaxM3QKVParallelLinearWithIndexer(
        HIDDEN,
        HEAD,
        total_num_heads=2,
        total_num_kv_heads=1,
        total_num_index_heads=1,
        index_head_size=HEAD,
    )
    index_q = ("weight", shard((HEAD, HIDDEN), "index_q"))
    index_k = ("weight", shard((HEAD, HIDDEN), "index_k"))
    load(layer, Q, K, V, index_q, index_k)
    assert layer.pop_missing_shards() == []


def test_loader_lists_missing_shards_as_weights_not_loaded():
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.qkv_proj = make_qkv()
    loaded = {f"layer.qkv_proj.{name}" for name in load(model.layer.qkv_proj, Q)}

    loader = DefaultModelLoader(LoadConfig())
    with pytest.raises(ValueError, match="not initialized from checkpoint") as exc:
        loader.track_weights_loading(model, loaded)
    assert "'layer.qkv_proj.weight.k'" in str(exc.value)
    assert "'layer.qkv_proj.weight.v'" in str(exc.value)
