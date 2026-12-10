# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    get_world_group,
    init_distributed_environment,
)
from vllm.model_executor.warmup import triton_autotune
from vllm.model_executor.warmup.triton_autotune import (
    TunableConfigTable,
    TuningItem,
    run_config_tuning,
)

SINGLE_RANK = SimpleNamespace(rank_in_group=0, world_size=1, cpu_group=None)


class FakeTable(TunableConfigTable):
    name = "fake"

    def __init__(self, buckets, failing=(), unlistable=False):
        self.buckets = buckets
        self.failing = set(failing)
        self.unlistable = unlistable
        self.tuned = []
        self.committed = None

    def pending_items(self, worker):
        if self.unlistable:
            raise RuntimeError("cannot inspect the model")
        return [TuningItem(self.name, ("headdim", 64), b) for b in self.buckets]

    def tune(self, item):
        self.tuned.append(item.bucket)
        if item.bucket in self.failing:
            return None
        return {"BLOCK_SIZE_M": item.bucket}

    def commit(self, results):
        self.committed = {item.bucket: cfg for item, cfg in results.items()}


class OtherTable(FakeTable):
    name = "other"


class FileTable(FakeTable):
    name = "file"

    def commit(self, results):
        path = os.path.join(triton_autotune.get_autotune_cache_dir(self.name), "t.json")
        payload = {str(item.bucket): cfg for item, cfg in results.items()}
        triton_autotune.atomic_write_json(path, payload)
        super().commit(results)


def test_single_rank_tunes_every_pending_item():
    table = FakeTable([1, 8, 16])
    run_config_tuning([table], None, SINGLE_RANK)
    assert sorted(table.tuned) == [1, 8, 16]
    assert table.committed == {b: {"BLOCK_SIZE_M": b} for b in (1, 8, 16)}


def test_nothing_pending_means_no_work():
    table = FakeTable([])
    assert run_config_tuning([table], None, SINGLE_RANK) == {}
    assert table.tuned == []
    assert table.committed is None


def test_failed_items_are_not_committed():
    table = FakeTable([1, 8], failing={8})
    run_config_tuning([table], None, SINGLE_RANK)
    assert table.committed == {1: {"BLOCK_SIZE_M": 1}}


def test_a_table_that_cannot_list_items_is_skipped():
    good, bad = FakeTable([1, 8]), OtherTable([16], unlistable=True)
    results = run_config_tuning([bad, good], None, SINGLE_RANK)
    assert good.committed == {b: {"BLOCK_SIZE_M": b} for b in (1, 8)}
    assert bad.tuned == []
    assert {item.table for item in results} == {"fake"}


def test_unwritable_cache_dir_does_not_fail_startup(tmp_path, monkeypatch):
    # A path below a regular file cannot be created, even as root.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    monkeypatch.setenv("VLLM_TRITON_AUTOTUNE_CACHE_DIR", str(blocker / "cache"))
    good, unwritable = FakeTable([1]), FileTable([16])
    results = run_config_tuning([unwritable, good], None, SINGLE_RANK)
    assert unwritable.tuned == [16]
    assert unwritable.committed is None
    assert good.committed == {1: {"BLOCK_SIZE_M": 1}}
    assert {item.table for item in results} == {"fake"}


def test_flag_off_skips_tuning(monkeypatch):
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(enable_triton_autotune=False)
        )
    )
    monkeypatch.setattr(
        triton_autotune, "_tables", lambda: pytest.fail("tables were built")
    )
    triton_autotune.triton_autotune(worker)
    assert not triton_autotune.tuned_configs_enabled()


def test_saved_configs_get_the_umask_mode(tmp_path):
    path = tmp_path / "cache" / "table.json"
    triton_autotune.atomic_write_json(str(path), {"1": {"BLOCK_SIZE_M": 16}})
    umask = os.umask(0)
    os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o666 & ~umask
    assert triton_autotune.read_config_json(str(path)) == {"1": {"BLOCK_SIZE_M": 16}}


@pytest.mark.parametrize("content", ["{not json", "[1, 2]"])
def test_malformed_config_files_are_skipped(tmp_path, content):
    path = tmp_path / "table.json"
    path.write_text(content)
    assert triton_autotune.read_config_json(str(path)) is None


def test_unreadable_config_files_are_skipped(tmp_path):
    assert triton_autotune.read_config_json(str(tmp_path / "missing.json")) is None
    # Opening a directory fails even as root, unlike a file without read access.
    assert triton_autotune.read_config_json(str(tmp_path)) is None


def _two_rank_worker(rank, init_method, queue, scenario):
    try:
        init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            backend="gloo",
            distributed_init_method=init_method,
        )
        if scenario == "split":
            # Rank 1 needs an extra bucket, like a pipeline stage with other layers.
            table = FakeTable([1, 8, 16] + ([32] if rank == 1 else []))
        else:
            # Rank 1 cannot list its items but still reaches every collective.
            table = FakeTable([1, 8], unlistable=rank == 1)
        run_config_tuning([table], None, get_world_group())
        queue.put((rank, table.tuned, table.committed))
    finally:
        destroy_distributed_environment()


def _run_two_ranks(tmp_path, monkeypatch, scenario):
    monkeypatch.setenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0")
    queue = torch.multiprocessing.get_context("spawn").SimpleQueue()
    torch.multiprocessing.spawn(
        _two_rank_worker,
        args=(f"file://{tmp_path / 'store'}", queue, scenario),
        nprocs=2,
        join=True,
    )
    return {
        rank: (tuned, committed)
        for rank, tuned, committed in (queue.get() for _ in range(2))
    }


def test_two_ranks_split_the_work_and_share_results(tmp_path, monkeypatch):
    by_rank = _run_two_ranks(tmp_path, monkeypatch, "split")
    assert sorted(by_rank[0][0] + by_rank[1][0]) == [1, 8, 16, 32]
    expected = {b: {"BLOCK_SIZE_M": b} for b in (1, 8, 16, 32)}
    assert by_rank[0][1] == by_rank[1][1] == expected


def test_a_rank_that_cannot_list_items_still_gets_the_results(tmp_path, monkeypatch):
    by_rank = _run_two_ranks(tmp_path, monkeypatch, "unlistable")
    assert sorted(by_rank[0][0] + by_rank[1][0]) == [1, 8]
    expected = {b: {"BLOCK_SIZE_M": b} for b in (1, 8)}
    assert by_rank[0][1] == by_rank[1][1] == expected
