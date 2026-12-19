# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A stacked parameter that received only some of its shards must be reported.

`track_weights_loading` diffs parameter names, so `qkv_proj.weight` counts as
loaded once any one shard is written. These tests pin the shard-level check
that closes that gap for `QKVParallelLinear` and `MergedColumnParallelLinear`.
"""

import pytest
import torch
from torch import nn

from vllm.config import LoadConfig
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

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


def test_unquantized_linear_missing_weight_is_reported():
    from vllm.model_executor.layers.linear import RowParallelLinear

    model = nn.Module()
    model.layer = nn.Module()
    model.layer.o_proj = RowParallelLinear(HIDDEN, HIDDEN, bias=False)

    loader = DefaultModelLoader(LoadConfig())
    with pytest.raises(ValueError, match="not initialized from checkpoint") as exc:
        loader.track_weights_loading(model, set(), quantized=False)
    assert "'layer.o_proj.weight'" in str(exc.value)


def test_as_seq_cls_model_tracks_score_bias_when_loaded():
    from types import SimpleNamespace

    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.models.adapters import as_seq_cls_model

    class _DummyTextConfig:
        def get_text_config(self):
            return self

    class _DummyModel(nn.Module):
        def __init__(self, *, vllm_config, prefix: str = ""):
            super().__init__()
            self.config = _DummyTextConfig()
            self.pooler = nn.Identity()
            self.score = ReplicatedLinear(HIDDEN, 2, bias=False)
            self.load_weights_return: set[str] | None = set()

        def load_weights(self, weights):
            seen = {name for name, _ in weights}
            assert "score.bias" not in seen
            if self.load_weights_return is None:
                return None
            return set(self.load_weights_return) | seen

    seq_cls_cls = as_seq_cls_model(_DummyModel)
    vllm_config = SimpleNamespace(load_config=LoadConfig())
    model = seq_cls_cls(vllm_config=vllm_config)

    model.load_weights_return = set()
    loaded = model.load_weights(
        [("score.weight", torch.ones(2, HIDDEN)), ("score.bias", torch.ones(2))]
    )
    assert loaded == {"score.weight", "score.bias"}
    assert model.score.bias is not None
    assert model.score.skip_bias_add is False

    DefaultModelLoader(LoadConfig()).track_weights_loading(
        model, loaded, quantized=False
    )

    loaded_no_bias = model.load_weights([("score.weight", torch.ones(2, HIDDEN))])
    assert loaded_no_bias == {"score.weight"}

    model.load_weights_return = None
    assert (
        model.load_weights(
            [("score.weight", torch.ones(2, HIDDEN)), ("score.bias", torch.ones(2))]
        )
        is None
    )
