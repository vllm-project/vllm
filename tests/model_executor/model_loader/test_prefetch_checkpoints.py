# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for checkpoint prefetch grouping, PP shard filtering, and RAM guard."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
)

FILES = [f"model-{i:05d}-of-00011.safetensors" for i in range(11)]


class _InlineThread:
    def __init__(self, target, daemon):
        self.target = target

    def start(self):
        self.target()


def _prefetched_files(monkeypatch, files):
    prefetched = []
    monkeypatch.setattr(
        weight_utils, "threading", SimpleNamespace(Thread=_InlineThread)
    )
    monkeypatch.setattr(
        weight_utils, "_prefetch_checkpoint", lambda p, _: prefetched.append(p)
    )
    weight_utils._prefetch_all_checkpoints(files, num_prefetch_threads=1)
    return prefetched


@pytest.mark.parametrize("num_nodes,ranks_per_node", [(1, 1), (1, 4), (2, 4), (4, 2)])
def test_each_node_prefetches_all_files(monkeypatch, num_nodes, ranks_per_node):
    world_size = num_nodes * ranks_per_node
    rank_to_node = tuple(r // ranks_per_node for r in range(world_size))
    monkeypatch.setattr(
        weight_utils, "model_parallel_is_initialized", lambda: world_size > 1
    )
    monkeypatch.setattr(weight_utils, "get_rank_to_node", lambda: rank_to_node)
    monkeypatch.setattr(
        weight_utils, "get_full_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    for node in range(num_nodes):
        node_files = []
        for local_rank in range(ranks_per_node):
            rank = node * ranks_per_node + local_rank
            world = SimpleNamespace(rank=rank)
            monkeypatch.setattr(weight_utils, "get_world_group", lambda w=world: w)
            node_files += _prefetched_files(monkeypatch, FILES)
        # The page cache is per node: each node must read the whole checkpoint.
        assert sorted(node_files) == FILES, f"node {node}"


@pytest.mark.parametrize(
    ("rank_to_node", "dp", "pp", "pcp", "tp"),
    [
        ((0, 0, 0, 0, 1, 1, 1, 1), 1, 2, 1, 4),  # 2 nodes, PP2 x TP4
        ((0, 0, 1, 1, 2, 2, 3, 3), 1, 2, 1, 4),  # 4 nodes, PP2 x TP4 (2 nodes/stage)
        ((0,) * 8, 1, 2, 1, 4),  # 1 node, PP2 x TP4
        ((0,) * 16, 2, 2, 2, 2),  # 1 node, DP2 x PP2 x PCP2 x TP2
        ((0, 0, 0, 1), 1, 1, 1, 4),  # Uneven nodes (3 + 1)
    ],
)
def test_each_prefetch_group_covers_all_files(
    monkeypatch, rank_to_node, dp, pp, pcp, tp
):
    monkeypatch.setattr(weight_utils, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(weight_utils, "get_rank_to_node", lambda: rank_to_node)
    monkeypatch.setattr(weight_utils, "in_single_pp_stage", lambda: False)

    all_ranks = torch.arange(dp * pp * pcp * tp).reshape(dp, pp, pcp, tp)
    prefetched_by_group: dict[tuple[int, int], list[str]] = {}
    for pp_ranks in all_ranks.transpose(1, 3).reshape(-1, pp).tolist():
        pp_group = SimpleNamespace(world_size=len(pp_ranks), ranks=pp_ranks)
        monkeypatch.setattr(weight_utils, "get_full_pp_group", lambda g=pp_group: g)
        for stage, rank in enumerate(pp_ranks):
            world = SimpleNamespace(rank=rank)
            monkeypatch.setattr(weight_utils, "get_world_group", lambda w=world: w)
            prefetched_by_group.setdefault((rank_to_node[rank], stage), []).extend(
                _prefetched_files(monkeypatch, FILES)
            )

    for (node, stage), group_files in prefetched_by_group.items():
        assert sorted(group_files) == FILES, f"node={node}, stage={stage}"


def test_pp_prefetch_filter_only_drops_unused_shards(tmp_path):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    # `model.layers.1` is missing, but `model.layers.10` is valid and must not match it
    model.model.layers = torch.nn.ModuleList(
        [
            torch.nn.Linear(2, 2),
            *(PPMissingLayer() for _ in range(9)),
            torch.nn.Linear(2, 2),
        ]
    )
    model.visual = StageMissingLayer("vision_tower")
    model.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"language_model.": "model.", "ignored.": None}
    )

    weight_map = {
        "model.layers.0.weight": "shard-0.safetensors",
        "model.layers.1.weight": "shard-1.safetensors",
        "model.layers.1.bias": "shard-2.safetensors",
        "model.layers.10.weight": "shard-2.safetensors",
        "visual.blocks.0.weight": "shard-3.safetensors",
        "model.layers.2.weight": "tensors/shard-4.safetensors",
        "language_model.layers.1.weight": "shard-5.safetensors",
        "ignored.weight": "shard-6.safetensors",
    }
    (tmp_path / SAFE_WEIGHTS_INDEX_NAME).write_text(
        json.dumps({"weight_map": weight_map})
    )
    shard_names = sorted(set(weight_map.values())) + ["extra.safetensors"]
    files = [str(tmp_path / name) for name in shard_names]

    kept = weight_utils.filter_pp_prefetch_safetensors_files(
        files, str(tmp_path), SAFE_WEIGHTS_INDEX_NAME, model
    )
    assert kept == [
        str(tmp_path / "shard-0.safetensors"),
        str(tmp_path / "shard-2.safetensors"),
        str(tmp_path / "extra.safetensors"),
    ]


@pytest.mark.parametrize(
    ("rank_to_node", "expect_prefetch"),
    [
        ((0, 1), True),  # 1 PP stage on node: checks stage size
        ((0, 0), False),  # 2 PP stages on node: falls back to full size
    ],
)
def test_default_loader_pp_auto_prefetch(
    tmp_path, monkeypatch, rank_to_node, expect_prefetch
):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2), PPMissingLayer()])

    weight_map = {
        "model.layers.0.weight": "shard-0.safetensors",
        "model.layers.1.weight": "shard-1.safetensors",
    }
    for weight_name, filename in weight_map.items():
        save_file({weight_name: torch.zeros(1)}, tmp_path / filename)
    (tmp_path / SAFE_WEIGHTS_INDEX_NAME).write_text(
        json.dumps({"weight_map": weight_map})
    )

    shard0 = str(tmp_path / "shard-0.safetensors")
    # 1 shard fits in 90% of `avail_bytes` while 2 shards do not
    avail_bytes = int(os.path.getsize(shard0) * 1.5)
    prefetched: list[str] = []
    monkeypatch.setattr(
        weight_utils, "threading", SimpleNamespace(Thread=_InlineThread)
    )
    monkeypatch.setattr(
        weight_utils, "_prefetch_checkpoint", lambda p, _: prefetched.append(p)
    )
    monkeypatch.setattr(weight_utils, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(weight_utils, "get_rank_to_node", lambda: rank_to_node)
    monkeypatch.setattr(
        weight_utils, "get_world_group", lambda: SimpleNamespace(rank=0)
    )
    monkeypatch.setattr(
        weight_utils,
        "get_full_pp_group",
        lambda: SimpleNamespace(world_size=2, ranks=[0, 1]),
    )
    monkeypatch.setattr(weight_utils, "in_single_pp_stage", lambda: False)
    monkeypatch.setattr(weight_utils, "_get_fs_type", lambda _: "nfs4")
    monkeypatch.setattr(weight_utils, "get_available_memory", lambda: avail_bytes)

    loader = DefaultModelLoader(LoadConfig())
    model_config = SimpleNamespace(model=str(tmp_path), revision=None)
    loaded = [name for name, _ in loader.get_all_weights(model_config, model)]

    assert prefetched == ([shard0] if expect_prefetch else [])
    assert loaded == ["model.layers.0.weight", "model.layers.1.weight"]
