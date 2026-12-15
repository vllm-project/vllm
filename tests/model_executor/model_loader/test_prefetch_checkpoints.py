# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for splitting checkpoint prefetch among the ranks of each node."""

import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm.model_executor.model_loader import weight_utils

SIZES = [0, 1, 7, 1000, 12345, 3 * 1024 * 1024 + 3]


class _InlineThread:
    def __init__(self, target, daemon):
        self.target = target

    def start(self):
        self.target()


@pytest.fixture
def files(tmp_path):
    paths = []
    for i, size in enumerate(SIZES):
        path = tmp_path / f"model-{i:05d}-of-{len(SIZES):05d}.safetensors"
        path.write_bytes(bytes(size))
        paths.append(str(path))
    return paths


def _prefetched_ranges(monkeypatch, files, num_prefetch_threads=3, **kwargs):
    ranges = []
    lock = threading.Lock()

    def record(path, block_size, start, end):
        with lock:
            ranges.append((path, start, end))

    monkeypatch.setattr(
        weight_utils, "threading", SimpleNamespace(Thread=_InlineThread)
    )
    monkeypatch.setattr(weight_utils, "_prefetch_checkpoint", record)
    weight_utils._prefetch_all_checkpoints(
        files, num_prefetch_threads=num_prefetch_threads, **kwargs
    )
    return ranges


def _set_rank(monkeypatch, num_nodes, ranks_per_node, node, local_rank):
    world_size = num_nodes * ranks_per_node
    world = SimpleNamespace(
        world_size=world_size,
        rank=node * ranks_per_node + local_rank,
        local_rank=local_rank,
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: world_size > 1)
    monkeypatch.setattr(
        weight_utils, "get_node_count", lambda: num_nodes, raising=False
    )
    monkeypatch.setattr(weight_utils, "get_world_group", lambda: world)


def _assert_covers_once(ranges, files):
    for path, size in zip(files, SIZES):
        pos = 0
        for start, end in sorted((s, e) for p, s, e in ranges if p == path):
            assert start == pos and end > start, (path, ranges)
            pos = end
        assert pos == size, path


@pytest.mark.parametrize("num_nodes,ranks_per_node", [(1, 1), (1, 4), (2, 4), (4, 2)])
@pytest.mark.parametrize("num_prefetch_threads", [1, 3, 8])
def test_each_node_prefetches_every_byte_once(
    monkeypatch, files, num_nodes, ranks_per_node, num_prefetch_threads
):
    for node in range(num_nodes):
        node_ranges = []
        for local_rank in range(ranks_per_node):
            _set_rank(monkeypatch, num_nodes, ranks_per_node, node, local_rank)
            node_ranges += _prefetched_ranges(monkeypatch, files, num_prefetch_threads)
        # The page cache is per node: each node must read the whole checkpoint.
        _assert_covers_once(node_ranges, files)


def test_rank_prefetches_files_in_loading_order(monkeypatch, files):
    _set_rank(monkeypatch, 1, 4, 0, 2)
    order = [files.index(p) for p, _, _ in _prefetched_ranges(monkeypatch, files)]
    assert order == sorted(order)


def test_unsplit_prefetch_reads_whole_files(monkeypatch, files):
    _set_rank(monkeypatch, 1, 4, 0, 1)
    ranges = _prefetched_ranges(monkeypatch, files, split_across_local_ranks=False)
    _assert_covers_once(ranges, files)


def test_prefetch_checkpoint_reads_range(files):
    path = files[-1]
    weight_utils._prefetch_checkpoint(path, 1 << 20)
    weight_utils._prefetch_checkpoint(path, 4096, 10, 5000)
    weight_utils._prefetch_checkpoint(path, 4096, 5000, 5000)
    weight_utils._prefetch_checkpoint(files[0], 4096)


@pytest.mark.parametrize(
    "fs_type,local_world_size,avail_bytes,expected",
    [
        ("nfs", 1, 1 << 40, True),
        ("xfs", 1, 1 << 40, False),
        ("xfs", 8, 1 << 40, True),
        ("xfs", 8, 1, False),
        ("nfs", 8, 1, False),
    ],
)
def test_auto_prefetch(
    monkeypatch, tmp_path, fs_type, local_world_size, avail_bytes, expected
):
    path = str(tmp_path / "model.safetensors")
    save_file({"w": torch.zeros(4)}, path)
    prefetched = []
    monkeypatch.setattr(weight_utils, "_get_fs_type", lambda _: fs_type)
    monkeypatch.setattr(weight_utils, "get_available_memory", lambda: avail_bytes)
    monkeypatch.setattr(
        weight_utils,
        "_local_rank_and_world_size",
        lambda: (0, local_world_size),
    )
    monkeypatch.setattr(
        weight_utils,
        "_prefetch_all_checkpoints",
        lambda files, **kwargs: prefetched.append(files),
    )
    names = [
        name
        for name, _ in weight_utils.safetensors_weights_iterator(
            [path], use_tqdm_on_load=False
        )
    ]
    assert names == ["w"]
    assert bool(prefetched) == expected
