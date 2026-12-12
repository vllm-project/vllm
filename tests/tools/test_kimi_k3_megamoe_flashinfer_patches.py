# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Consistency of the Kimi K3 SM107 MegaMoE FlashInfer patch series.

Applying the series needs the pinned FlashInfer sources (network); that runs
on the cluster with `build_kimi_k3_megamoe_flashinfer.py --prepare-only`.
These checks need only the repository.
"""

import importlib.util
import json
from pathlib import Path

import pytest
import regex as re

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/flashinfer/build_kimi_k3_megamoe_flashinfer.py"
PATCH_DIR = ROOT / "tools/flashinfer/patches/kimi_k3_megamoe_sm107"


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location("_fi_build", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest():
    return json.loads((PATCH_DIR / "manifest.json").read_text())


def test_series_lists_every_patch(build):
    series = build.read_series(PATCH_DIR)
    assert series == sorted(series)
    assert set(series) == {p.name for p in PATCH_DIR.glob("*.patch")}


def test_pins_are_exact_commits():
    pins = json.loads((PATCH_DIR / "pins.json").read_text())
    for key in ("flashinfer_base", "inference_source"):
        assert re.fullmatch(r"[0-9a-f]{40}", pins[key]["commit"]), key
        assert pins[key]["repository"].startswith("https://github.com/")


def test_patches_stay_inside_their_generation(build, manifest):
    for name in build.read_series(PATCH_DIR):
        text = (PATCH_DIR / name).read_text()
        feature, generation = build.parse_patch_header(text)
        root = manifest["generations"][generation]["path"] + "/"
        paths = re.findall(r"^diff --git a/(\S+) b/(\S+)$", text, flags=re.M)
        assert paths, name
        for old, new in paths:
            assert old == new and new.startswith(root), (name, new)


def test_manifest_covers_every_patched_file(build, manifest):
    patched = {g: set() for g in manifest["generations"]}
    for name in build.read_series(PATCH_DIR):
        text = (PATCH_DIR / name).read_text()
        _, generation = build.parse_patch_header(text)
        root = manifest["generations"][generation]["path"] + "/"
        for path in re.findall(r"^\+\+\+ b/(\S+)$", text, flags=re.M):
            patched[generation].add(path.removeprefix(root))
    for generation, entry in manifest["generations"].items():
        assert patched[generation] == set(entry["patched_sha256"]), generation
        for sha in [*entry["base_sha256"].values(), *entry["patched_sha256"].values()]:
            assert re.fullmatch(r"[0-9a-f]{64}", sha)


def test_series_adds_no_env_reads_or_local_paths(build):
    for name in build.read_series(PATCH_DIR):
        added = [
            line
            for line in (PATCH_DIR / name).read_text().splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        for line in added:
            assert "os.environ" not in line and "getenv" not in line, (name, line)
            assert "/lustre/" not in line and "/raid/" not in line, (name, line)


def test_marker_record_features(build):
    pins = json.loads((PATCH_DIR / "pins.json").read_text())
    record = build.marker_record(PATCH_DIR, pins)
    assert record["generation_dirs"] == {"inference": "src_a368", "genphase": "src"}
    assert sum(len(v) for v in record["features"].values()) == len(record["series"])
    assert record["series_sha256"] == build.series_digest(PATCH_DIR, record["series"])


def test_check_hashes_reports_missing_and_changed(build, tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    other = "0" * 64
    bad = build.check_hashes(tmp_path, {"a.py": other, "b.py": other}, "base")
    assert bad == ["base: a.py differs", "base: missing b.py"]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # FlashInfer main's entry: md + export manifest only
        (
            '"{pkg}" = ["*.md", "export_manifest.json"]',
            '"{pkg}" = ["*.md", "export_manifest.json", "{marker}"]',
        ),
        ('"{pkg}" = []', '"{pkg}" = ["{marker}"]'),
        (
            '"{pkg}" = [\n  "*.md",\n]',
            '"{pkg}" = [\n  "*.md", "{marker}"]',
        ),
        # no entry for the package: one is added under the section header
        ('"other.pkg" = ["*.md"]', '"{pkg}" = ["{marker}"]\n"other.pkg" = ["*.md"]'),
    ],
)
def test_marker_is_packaged(build, tmp_path, before, after):
    pkg = build.MEGAMOE_DIR.replace("/", ".")
    fmt = {"pkg": pkg, "marker": build.MARKER_NAME}
    head = "[tool.setuptools.package-data]\n"
    (tmp_path / "pyproject.toml").write_text(head + before.format(**fmt) + "\n")
    build.ensure_marker_packaged(tmp_path)
    text = (tmp_path / "pyproject.toml").read_text()
    assert text == head + after.format(**fmt) + "\n"
    build.ensure_marker_packaged(tmp_path)  # idempotent
    assert (tmp_path / "pyproject.toml").read_text() == text
