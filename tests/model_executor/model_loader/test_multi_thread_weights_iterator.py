# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for bounded in-flight multi-threaded weight iterators."""

import threading

import pytest
import torch
from safetensors.torch import save_file

from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.weight_utils import (
    multi_thread_pt_weights_iterator,
    multi_thread_safetensors_weights_iterator,
)


@pytest.mark.parametrize("shuffle", [False, True])
def test_multi_thread_safetensors_iterator_loads_all_tensors(
    tmp_path, monkeypatch, shuffle
):
    if shuffle:
        monkeypatch.setattr(
            weight_utils, "_shuffle_files", lambda fs: list(reversed(fs))
        )
    expected: dict[str, torch.Tensor] = {}
    files: list[str] = []
    for idx in range(6):
        shard = {
            f"layer.{idx}.w0": torch.full((4,), float(idx)),
            f"layer.{idx}.w1": torch.full((4,), float(idx) + 0.5),
        }
        expected.update(shard)
        path = str(tmp_path / f"model-{idx:05d}-of-00006.safetensors")
        save_file(shard, path)
        files.append(path)

    loaded = dict(
        multi_thread_safetensors_weights_iterator(
            files,
            use_tqdm_on_load=False,
            max_workers=2,
            shuffle_safetensors_files=shuffle,
        )
    )
    assert set(loaded) == set(expected)
    for name, tensor in expected.items():
        assert torch.equal(loaded[name], tensor)


def test_multi_thread_safetensors_iterator_empty():
    assert (
        list(multi_thread_safetensors_weights_iterator([], False, max_workers=2)) == []
    )


def test_multi_thread_safetensors_bounds_in_flight_shards(monkeypatch):
    """At most `max_workers` shards may be submitted and unconsumed at once."""
    max_workers = 2
    num_shards = 8
    files = [f"shard-{i}.safetensors" for i in range(num_shards)]

    lock = threading.Lock()
    submitted = 0
    consumed = 0
    peak_unconsumed = 0

    def fake_load_file(st_file: str, device: str = "cpu") -> dict[str, torch.Tensor]:
        nonlocal submitted, peak_unconsumed
        with lock:
            submitted += 1
            peak_unconsumed = max(peak_unconsumed, submitted - consumed)
        return {f"{st_file}.weight": torch.tensor([1.0])}

    monkeypatch.setattr(weight_utils, "load_file", fake_load_file)

    iterator = multi_thread_safetensors_weights_iterator(
        files, use_tqdm_on_load=False, max_workers=max_workers
    )
    yielded: list[str] = []
    for name, _ in iterator:
        yielded.append(name)
        with lock:
            # Before advancing to the next shard, total loaded-but-unconsumed
            # shards must never exceed max_workers.
            assert submitted - consumed <= max_workers
            consumed += 1

    assert len(yielded) == num_shards
    assert peak_unconsumed <= max_workers


def test_multi_thread_safetensors_early_close_avoids_loading_all_shards(monkeypatch):
    max_workers = 2
    files = [f"shard-{i}.safetensors" for i in range(10)]
    lock = threading.Lock()
    loaded_files: list[str] = []

    def fake_load_file(st_file: str, device: str = "cpu") -> dict[str, torch.Tensor]:
        with lock:
            loaded_files.append(st_file)
        return {f"{st_file}.w": torch.tensor([1.0])}

    monkeypatch.setattr(weight_utils, "load_file", fake_load_file)

    iterator = multi_thread_safetensors_weights_iterator(
        files, use_tqdm_on_load=False, max_workers=max_workers
    )
    first_name, _ = next(iterator)
    iterator.close()

    assert first_name.endswith(".w")
    assert len(loaded_files) <= max_workers


def test_multi_thread_pt_bounds_in_flight_shards(monkeypatch):
    max_workers = 2
    num_shards = 6
    files = [f"shard-{i}.bin" for i in range(num_shards)]

    lock = threading.Lock()
    submitted = 0
    consumed = 0
    peak_unconsumed = 0

    def fake_torch_load(bin_file: str, **kwargs) -> dict[str, torch.Tensor]:
        nonlocal submitted, peak_unconsumed
        with lock:
            submitted += 1
            peak_unconsumed = max(peak_unconsumed, submitted - consumed)
        return {f"{bin_file}.weight": torch.tensor([2.0])}

    monkeypatch.setattr(torch, "load", fake_torch_load)

    yielded: list[str] = []
    for name, _ in multi_thread_pt_weights_iterator(
        files, use_tqdm_on_load=False, max_workers=max_workers
    ):
        yielded.append(name)
        with lock:
            assert submitted - consumed <= max_workers
            consumed += 1

    assert len(yielded) == num_shards
    assert peak_unconsumed <= max_workers


def test_multi_thread_safetensors_accepts_none_max_workers(monkeypatch):
    files = [f"shard-{i}.safetensors" for i in range(4)]
    monkeypatch.setattr(
        weight_utils,
        "load_file",
        lambda st_file, **kwargs: {f"{st_file}.w": torch.tensor([1.0])},
    )
    yielded = [
        name
        for name, _ in multi_thread_safetensors_weights_iterator(
            files, use_tqdm_on_load=False, max_workers=None  # type: ignore[arg-type]
        )
    ]
    assert sorted(yielded) == sorted(f"{f}.w" for f in files)
