# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_utils import (
    filter_duplicate_safetensors_files,
    filter_safetensors_files_by_weight_name,
    get_safetensors_index_weights_by_file,
    multi_thread_safetensors_weights_iterator,
    safetensors_weights_iterator,
)
from vllm.preload.fingerprint import hash_checkpoint


def test_filter_duplicate_safetensors_files_missing_weight():
    with tempfile.TemporaryDirectory() as tmpdir:
        existing_file = os.path.join(tmpdir, "model-00001-of-00002.safetensors")
        with open(existing_file, "wb") as f:
            f.write(b"")

        existing_file2 = os.path.join(tmpdir, "model-00002-of-00002.safetensors")
        with open(existing_file2, "wb") as f:
            f.write(b"")

        index_file = os.path.join(tmpdir, "model.safetensors.index.json")
        index_content = {
            "weight_map": {
                "layer.0.weight": "model-00001-of-00002.safetensors",
                "layer.1.weight": "model-00002-of-00002.safetensors",
                "layer.2.weight": "model-00003-of-00002.safetensors",
            }
        }
        with open(index_file, "w") as f:
            json.dump(index_content, f)

        hf_weights_files = [
            os.path.join(tmpdir, "model-00001-of-00002.safetensors"),
            os.path.join(tmpdir, "model-00002-of-00002.safetensors"),
        ]

        with pytest.raises(FileNotFoundError) as exc_info:
            filter_duplicate_safetensors_files(
                hf_weights_files=hf_weights_files,
                hf_folder=tmpdir,
                index_file="model.safetensors.index.json",
            )

        assert "model-00003-of-00002.safetensors" in str(exc_info.value)


@pytest.mark.parametrize("absolute", [False, True])
def test_filter_duplicate_safetensors_files_outside_folder(tmp_path, absolute):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").touch()
    other = tmp_path / "other.safetensors"
    other.touch()
    weight_map = {"a": "model.safetensors"}
    weight_map["b"] = str(other) if absolute else "../other.safetensors"
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    with pytest.raises(ValueError, match="other.safetensors"):
        filter_duplicate_safetensors_files(
            [str(model / "model.safetensors")],
            str(model),
            "model.safetensors.index.json",
        )


def test_filter_duplicate_safetensors_files_all_exist():
    with tempfile.TemporaryDirectory() as tmpdir:
        existing_files = []
        for i in range(1, 3):
            file_path = os.path.join(tmpdir, f"model-0000{i}-of-00002.safetensors")
            with open(file_path, "wb") as f:
                f.write(b"")
            existing_files.append(file_path)

        index_file = os.path.join(tmpdir, "model.safetensors.index.json")
        index_content = {
            "weight_map": {
                "layer.0.weight": "model-00001-of-00002.safetensors",
                "layer.1.weight": "model-00002-of-00002.safetensors",
            }
        }
        with open(index_file, "w") as f:
            json.dump(index_content, f)

        filter_duplicate_safetensors_files(
            hf_weights_files=existing_files,
            hf_folder=tmpdir,
            index_file="model.safetensors.index.json",
        )


def _write_index(tmp_path, weight_map: dict[str, str]) -> None:
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )


def _write_reused_shard_checkpoint(tmp_path) -> None:
    """A checkpoint whose second shard is reused from another model.

    The index assigns `main.weight` to the first shard and `ple.weight` to
    the second, but the second shard also stores a stale `main.weight` and an
    entirely unindexed tensor.
    """
    main_shard = tmp_path / "model-00001-of-00002.safetensors"
    reused_shard = tmp_path / "model-00002-of-00002.safetensors"
    save_file({"main.weight": torch.tensor([1.0])}, main_shard)
    save_file(
        {
            "ple.weight": torch.tensor([2.0]),
            "main.weight": torch.tensor([99.0]),
            "unindexed.weight": torch.tensor([3.0]),
        },
        reused_shard,
    )
    _write_index(
        tmp_path,
        {"main.weight": main_shard.name, "ple.weight": reused_shard.name},
    )


def _write_ordinary_checkpoint(tmp_path) -> None:
    """A normal sharded checkpoint: each shard stores exactly its index entry."""
    first_shard = tmp_path / "model-00001-of-00002.safetensors"
    second_shard = tmp_path / "model-00002-of-00002.safetensors"
    save_file({"main.weight": torch.tensor([1.0])}, first_shard)
    save_file({"ple.weight": torch.tensor([2.0])}, second_shard)
    _write_index(
        tmp_path,
        {"main.weight": first_shard.name, "ple.weight": second_shard.name},
    )


def _indexed_weights_by_file(tmp_path, **load_config_kwargs):
    loader = DefaultModelLoader(LoadConfig(**load_config_kwargs))
    hf_folder, files, use_safetensors, index_file = loader._prepare_weights(
        str(tmp_path),
        None,
        None,
        fall_back_to_pt=False,
        allow_patterns_overrides=None,
    )
    assert use_safetensors
    return get_safetensors_index_weights_by_file(hf_folder, index_file, files)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("load_format", ["auto", "safetensors"])
@pytest.mark.parametrize("load_strategy", [None, "lazy", "eager"])
def test_default_loader_only_yields_tensors_assigned_by_index(
    tmp_path, load_format: str, load_strategy: str | None
) -> None:
    _write_reused_shard_checkpoint(tmp_path)

    loader = DefaultModelLoader(
        LoadConfig(
            load_format=load_format,
            safetensors_load_strategy=load_strategy,
            use_tqdm_on_load=False,
        )
    )
    source = DefaultModelLoader.Source(
        model_or_path=str(tmp_path),
        revision=None,
        fall_back_to_pt=False,
    )

    weights = list(loader._get_weights_iterator(source))

    assert [name for name, _ in weights] == ["main.weight", "ple.weight"]
    torch.testing.assert_close(weights[0][1], torch.tensor([1.0]))
    torch.testing.assert_close(weights[1][1], torch.tensor([2.0]))


@pytest.mark.skip_global_cleanup
def test_multithread_loader_only_yields_tensors_assigned_by_index(tmp_path) -> None:
    _write_reused_shard_checkpoint(tmp_path)

    loader = DefaultModelLoader(
        LoadConfig(
            load_format="safetensors",
            use_tqdm_on_load=False,
            model_loader_extra_config={"enable_multithread_load": True},
        )
    )
    source = DefaultModelLoader.Source(
        model_or_path=str(tmp_path),
        revision=None,
        fall_back_to_pt=False,
    )

    weights = sorted(loader._get_weights_iterator(source), key=lambda kv: kv[0])

    assert [name for name, _ in weights] == ["main.weight", "ple.weight"]
    torch.testing.assert_close(weights[0][1], torch.tensor([1.0]))
    torch.testing.assert_close(weights[1][1], torch.tensor([2.0]))


@pytest.mark.skip_global_cleanup
def test_prepare_weights_skips_filtering_for_ordinary_checkpoint(tmp_path) -> None:
    # Every shard stores exactly what the index assigns to it, so no allowlist
    # is produced and the accelerated backends stay available.
    _write_ordinary_checkpoint(tmp_path)

    indexed_weights_by_file = _indexed_weights_by_file(
        tmp_path, load_format="safetensors"
    )

    assert indexed_weights_by_file is None


@pytest.mark.skip_global_cleanup
def test_prepare_weights_engages_filtering_for_reused_shard(tmp_path) -> None:
    # The reused shard stores tensors the index did not assign to it, so the
    # per-file allowlist is produced.
    _write_reused_shard_checkpoint(tmp_path)

    indexed_weights_by_file = _indexed_weights_by_file(
        tmp_path, load_format="safetensors"
    )

    assert indexed_weights_by_file == {
        os.path.normpath(str(tmp_path / "model-00001-of-00002.safetensors")): {
            "main.weight"
        },
        os.path.normpath(str(tmp_path / "model-00002-of-00002.safetensors")): {
            "ple.weight"
        },
    }


@pytest.mark.skip_global_cleanup
def test_prepare_weights_skips_filtering_without_index(tmp_path) -> None:
    save_file({"main.weight": torch.tensor([1.0])}, tmp_path / "model.safetensors")

    indexed_weights_by_file = _indexed_weights_by_file(
        tmp_path, load_format="safetensors"
    )

    assert indexed_weights_by_file is None


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("extra_name", ["aaa.safetensors", "zzz.safetensors"])
@pytest.mark.parametrize("extra_position", ["first", "last"])
def test_unindexed_file_does_not_change_index_filtering(
    tmp_path, extra_name: str, extra_position: str
) -> None:
    # A file the index does not list (picked up by explicit patterns) is
    # loaded as is, and the indexed shards are filtered wherever it sorts.
    _write_reused_shard_checkpoint(tmp_path)
    extra_file = tmp_path / extra_name
    save_file({"extra.weight": torch.tensor([4.0])}, extra_file)

    shards = [
        str(tmp_path / "model-00001-of-00002.safetensors"),
        str(tmp_path / "model-00002-of-00002.safetensors"),
    ]
    files = (
        [str(extra_file), *shards]
        if extra_position == "first"
        else [*shards, str(extra_file)]
    )
    indexed_weights_by_file = get_safetensors_index_weights_by_file(
        str(tmp_path), "model.safetensors.index.json", files
    )
    assert indexed_weights_by_file is not None

    expected = {"extra.weight": 4.0, "main.weight": 1.0, "ple.weight": 2.0}
    for weights in (
        list(
            safetensors_weights_iterator(
                files, False, indexed_weights_by_file=indexed_weights_by_file
            )
        ),
        list(
            multi_thread_safetensors_weights_iterator(
                files, False, indexed_weights_by_file=indexed_weights_by_file
            )
        ),
    ):
        assert sorted(name for name, _ in weights) == sorted(expected)
        assert {name: tensor.item() for name, tensor in weights} == expected


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("extra_name", ["aaa.safetensors", "zzz.safetensors"])
def test_default_loader_honors_index_with_explicit_patterns(
    tmp_path, extra_name: str
) -> None:
    _write_reused_shard_checkpoint(tmp_path)
    save_file({"extra.weight": torch.tensor([4.0])}, tmp_path / extra_name)

    loader = DefaultModelLoader(
        LoadConfig(load_format="safetensors", use_tqdm_on_load=False)
    )
    source = DefaultModelLoader.Source(
        model_or_path=str(tmp_path),
        revision=None,
        fall_back_to_pt=False,
        allow_patterns_overrides=["*.safetensors"],
    )

    weights = list(loader._get_weights_iterator(source))

    assert sorted(name for name, _ in weights) == [
        "extra.weight",
        "main.weight",
        "ple.weight",
    ]
    assert {name: tensor.item() for name, tensor in weights} == {
        "extra.weight": 4.0,
        "main.weight": 1.0,
        "ple.weight": 2.0,
    }


if __name__ == "__main__":
    test_filter_duplicate_safetensors_files_missing_weight()
    test_filter_duplicate_safetensors_files_all_exist()


def _skip_non_mtp(name: str) -> bool:
    return not name.startswith("mtp.")


@pytest.fixture
def mtp_checkpoint(tmp_path):
    """Three shards: target only, target + MTP, MTP only."""
    shards = {
        "model-00001-of-00003.safetensors": ["model.layers.0.weight"],
        "model-00002-of-00003.safetensors": ["model.layers.1.weight", "mtp.a.weight"],
        "model-00003-of-00003.safetensors": ["mtp.b.weight"],
    }
    for filename, names in shards.items():
        save_file({name: torch.zeros(1) for name in names}, tmp_path / filename)
    return tmp_path


def test_filter_by_weight_name_drops_shards_without_wanted_weights(mtp_checkpoint):
    files = sorted(str(f) for f in mtp_checkpoint.glob("*.safetensors"))

    assert filter_safetensors_files_by_weight_name(files, _skip_non_mtp) == files[1:]
    # A rule that rejects everything must not leave the loader without files.
    assert filter_safetensors_files_by_weight_name(files, lambda _: True) == files


def test_loader_does_not_read_shards_the_model_skips(mtp_checkpoint, monkeypatch):
    """Whole-file loaders such as InstantTensor only see the kept shards."""
    opened: list[list[str]] = []

    def fake_iterator(hf_weights_files, *args, **kwargs):
        opened.append(sorted(os.path.basename(f) for f in hf_weights_files))
        return iter(())

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.default_loader."
        "instanttensor_weights_iterator",
        fake_iterator,
    )

    class Drafter(torch.nn.Module):
        def is_unused_checkpoint_weight(self, name: str) -> bool:
            return _skip_non_mtp(name)

    loader = DefaultModelLoader(LoadConfig(load_format="instanttensor"))
    model_config = SimpleNamespace(model=str(mtp_checkpoint), revision=None)
    list(loader.get_all_weights(model_config, Drafter()))
    list(loader.get_all_weights(model_config, torch.nn.Module()))

    assert opened == [
        ["model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"],
        sorted(f.name for f in mtp_checkpoint.glob("*.safetensors")),
    ]


def test_secondary_source_with_explicit_patterns_skips_backbone_index(tmp_path):
    """A source with explicit allow patterns (e.g. a standalone head file in
    the repo root) must not be validated against the backbone's index."""
    save_file(
        {"backbone.weight": torch.zeros(1)},
        tmp_path / "model-00001-of-00001.safetensors",
    )
    save_file({"head.weight": torch.zeros(1)}, tmp_path / "joint_head.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {"backbone.weight": "model-00001-of-00001.safetensors"}}
        )
    )

    loader = DefaultModelLoader(LoadConfig())
    secondary = DefaultModelLoader.Source(
        model_or_path=str(tmp_path),
        revision=None,
        prefix="pooler.head.",
        allow_patterns_overrides=["joint_head.safetensors"],
    )
    assert [n for n, _ in loader._get_weights_iterator(secondary)] == [
        "pooler.head.head.weight"
    ]
    # The primary source still filters files the backbone index doesn't list.
    primary = DefaultModelLoader.Source(model_or_path=str(tmp_path), revision=None)
    assert [n for n, _ in loader._get_weights_iterator(primary)] == ["backbone.weight"]


@pytest.mark.parametrize(
    ("shard_names", "is_local"),
    [
        (
            [
                "tensors/model-00001-of-00002.safetensors",
                "tensors/model-00002-of-00002.safetensors",
            ],
            False,
        ),
        (
            [
                "model-00001-of-00003.safetensors",
                "model-00002-of-00003.safetensors",
                "tensors/model-00003-of-00003.safetensors",
            ],
            False,
        ),
        (["pytorch_model.bin"], False),
        (["tensors/model-00001-of-00001.safetensors"], True),
    ],
)
def test_finds_shards_listed_by_the_index(tmp_path, monkeypatch, shard_names, is_local):
    """Shards under tensors/, alone or next to root shards, are found through
    the index, also by the IPC weight cache key. A Hub snapshot without the
    index fetches it once, and never for a .bin-only snapshot; a local
    directory already has it."""
    shards = [tmp_path / name for name in shard_names]
    for i, shard in enumerate(shards):
        shard.parent.mkdir(exist_ok=True)
        save_file({f"w{i}": torch.zeros(1)}, shard)
    fetched = []

    def fetch_index(model, index_file, **kwargs):
        fetched.append(index_file)
        weight_map = {f"w{i}": name for i, name in enumerate(shard_names)}
        (tmp_path / index_file).write_text(json.dumps({"weight_map": weight_map}))

    loader_module = "vllm.model_executor.model_loader.default_loader"
    monkeypatch.setattr(
        f"{loader_module}.download_weights_from_hf", lambda *a, **k: str(tmp_path)
    )
    monkeypatch.setattr(
        f"{loader_module}.download_safetensors_index_file_from_hf", fetch_index
    )
    model = "org/model"
    if is_local:
        fetch_index(model, "model.safetensors.index.json")
        fetched.clear()
        model = str(tmp_path)

    _, files, use_safetensors, _ = DefaultModelLoader(
        LoadConfig(load_format="hf")
    )._prepare_weights(
        model, None, None, fall_back_to_pt=False, allow_patterns_overrides=None
    )

    assert sorted(files) == sorted(map(str, shards))
    assert use_safetensors == shard_names[0].endswith(".safetensors")
    assert len(fetched) == (use_safetensors and not is_local)
    assert (hash_checkpoint(str(tmp_path)) is not None) == use_safetensors
