# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Locating the patched FlashInfer SM107 MegaMoE kernel sources (CPU only).

A fake `flashinfer` package tree stands in for the patched wheel: the record
the build script writes, and the two kernel generations with the relative
imports the real trees use.
"""

import importlib.util
import json
import sys
import textwrap
from pathlib import Path

import pytest

from vllm.model_executor.layers.fused_moe import (
    flashinfer_moe_ep_sm107_patches as patches_mod,
)
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107_patches import (
    MEGAMOE_SOURCE_DIR,
    PATCH_MARKER,
    Sm107MegaMoePatchError,
    import_sm107_megamoe_module,
    installed_sm107_megamoe_patches,
    load_sm107_megamoe_sources,
    parse_patch_record,
    require_sm107_megamoe_patches,
)

pytestmark = pytest.mark.cpu_test

ROOT = Path(__file__).resolve().parents[3]
BUILD_SCRIPT = ROOT / "tools/flashinfer/build_kimi_k3_megamoe_flashinfer.py"
PATCH_DIR = ROOT / "tools/flashinfer/patches/kimi_k3_megamoe_sm107"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))


def _record(**overrides) -> dict:
    record = {
        "schema": 1,
        "flashinfer_base": "0" * 40,
        "inference_source": "1" * 40,
        "series": ["0001-inference-s3.patch", "0002-genphase-s3.patch"],
        "series_sha256": "ab" * 32,
        "features": {"inference": ["S3", "E4a"], "genphase": ["S3", "S-SH"]},
        "generation_dirs": {"inference": "src_a368", "genphase": "src"},
    }
    record.update(overrides)
    return record


def _clear_caches() -> None:
    installed_sm107_megamoe_patches.cache_clear()
    load_sm107_megamoe_sources.cache_clear()
    for name in list(sys.modules):
        if name.startswith("vllm_flashinfer_sm107_megamoe_"):
            del sys.modules[name]


@pytest.fixture
def fake_flashinfer(tmp_path, monkeypatch):
    """A `flashinfer` package dir with both kernel generations, no record."""
    package = tmp_path / "flashinfer"
    source_dir = package.joinpath(*MEGAMOE_SOURCE_DIR)
    inference = source_dir / "src_a368"
    _write(inference / "sources/__init__.py", "from .api import KERNEL\n")
    _write(inference / "sources/api.py", "KERNEL = 'inference'\n")
    genphase = source_dir / "src"
    # A root __init__ that must never run: the trees import relative to their
    # own subpackages only.
    _write(genphase / "__init__.py", "raise ImportError('root __init__ ran')\n")
    _write(genphase / "common/__init__.py", "")
    _write(genphase / "common/helpers.py", "SCALE = 4\n")
    _write(genphase / "sources/__init__.py", "")
    _write(genphase / "sources/kernel_src/__init__.py", "")
    _write(
        genphase / "sources/kernel_src/kernel.py",
        """
        from ...common.helpers import SCALE

        KERNEL = 'genphase'
        BETA = SCALE
        """,
    )
    monkeypatch.setattr(patches_mod, "_flashinfer_package_dir", lambda: package)
    _clear_caches()
    yield source_dir
    _clear_caches()


def test_no_flashinfer_means_no_patches(monkeypatch):
    monkeypatch.setattr(patches_mod, "_flashinfer_package_dir", lambda: None)
    _clear_caches()
    try:
        assert installed_sm107_megamoe_patches() is None
        with pytest.raises(Sm107MegaMoePatchError, match="build_kimi_k3_megamoe"):
            require_sm107_megamoe_patches("genphase")
    finally:
        _clear_caches()


def test_stock_flashinfer_has_no_record(fake_flashinfer):
    assert installed_sm107_megamoe_patches() is None
    with pytest.raises(Sm107MegaMoePatchError, match=PATCH_MARKER):
        require_sm107_megamoe_patches("inference", ["S3"])
    with pytest.raises(Sm107MegaMoePatchError):
        load_sm107_megamoe_sources("genphase")


def test_record_names_missing_features(fake_flashinfer):
    (fake_flashinfer / PATCH_MARKER).write_text(json.dumps(_record()))
    patches = require_sm107_megamoe_patches("genphase", ["S3", "S-SH"])
    assert patches.features["inference"] == frozenset({"S3", "E4a"})
    assert patches.generation_dir("inference") == fake_flashinfer / "src_a368"
    with pytest.raises(Sm107MegaMoePatchError, match="W2S"):
        require_sm107_megamoe_patches("genphase", ["S3", "W2S"])


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema": 2},
        {"generation_dirs": {"inference": "src_a368"}},
        {"features": {"other": ["S3"]}},
    ],
)
def test_malformed_record_is_refused(tmp_path, overrides):
    with pytest.raises(Sm107MegaMoePatchError):
        parse_patch_record(_record(**overrides), tmp_path)


def test_both_generations_load_side_by_side(fake_flashinfer):
    (fake_flashinfer / PATCH_MARKER).write_text(json.dumps(_record()))
    inference = import_sm107_megamoe_module("inference", "sources")
    genphase = import_sm107_megamoe_module("genphase", "sources.kernel_src.kernel")
    assert inference.KERNEL == "inference"
    assert genphase.KERNEL == "genphase" and genphase.BETA == 4
    assert inference.__name__ != genphase.__name__
    assert load_sm107_megamoe_sources("genphase") is load_sm107_megamoe_sources(
        "genphase"
    )


def test_missing_generation_tree_is_refused(fake_flashinfer):
    record = _record(generation_dirs={"inference": "absent", "genphase": "src"})
    (fake_flashinfer / PATCH_MARKER).write_text(json.dumps(record))
    with pytest.raises(Sm107MegaMoePatchError, match="no kernel sources"):
        load_sm107_megamoe_sources("inference")


def test_build_script_record_is_readable(tmp_path):
    spec = importlib.util.spec_from_file_location("_fi_build", BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    pins = json.loads((PATCH_DIR / "pins.json").read_text())
    record = build.marker_record(PATCH_DIR, pins)
    assert record["schema"] == patches_mod.PATCH_MARKER_SCHEMA
    patches = parse_patch_record(json.loads(json.dumps(record)), tmp_path)
    assert patches.series == tuple(build.read_series(PATCH_DIR))
    assert patches.flashinfer_base == pins["flashinfer_base"]["commit"]
    assert patches.generation_dirs == build.GENERATION_DIRS
    # The device patches, per kernel generation.
    assert {"CC1", "S3", "E2a", "E4a", "S6"} <= patches.features["inference"]
    assert {"CC1", "S3", "E2a", "W2", "W2S", "S-SH", "S-CL"} <= patches.features[
        "genphase"
    ]
