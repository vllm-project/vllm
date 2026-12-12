# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Patched FlashInfer SM107 MegaMoE kernel sources for `flashinfer_moe_ep_cutedsl`.

The Kimi K3 extensions of the FlashInfer MoE-EP CuTe DSL backend need SM107
device changes that FlashInfer has not released yet. vLLM does not vendor the
kernels: `tools/flashinfer/build_kimi_k3_megamoe_flashinfer.py` builds a
FlashInfer wheel from pinned sources plus a patch series, and records what it
applied in `vllm_kimi_k3_patches.json` next to the kernel sources. This module
reads that record and imports the two kernel generations the backend uses:

- `inference`: the SM107 inference kernel (`next_cutedsl_megamoe/src_a368`);
- `genphase`: FlashInfer's refreshed sources (`next_cutedsl_megamoe/src`) with
  the GenPhase decode and prefill dedup kernels.

Both generations name their kernel package `sources` and import within their
tree with relative imports only, so each tree is loaded under its own synthetic
root package and the two coexist in one process. Nothing here imports FlashInfer, and
nothing runs unless a caller asks for the patched kernels.
"""

from __future__ import annotations

import functools
import importlib
import importlib.machinery
import importlib.util
import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Literal, get_args

Sm107MegaMoeGeneration = Literal["inference", "genphase"]

MEGAMOE_SOURCE_DIR = ("moe_ep", "kernel_src", "sm107", "next_cutedsl_megamoe")
PATCH_MARKER = "vllm_kimi_k3_patches.json"
PATCH_MARKER_SCHEMA = 1
BUILD_HINT = (
    "build and install the patched FlashInfer with "
    "`python tools/flashinfer/build_kimi_k3_megamoe_flashinfer.py` and "
    "`pip install --no-deps dist/flashinfer_python-*.whl`"
)
_PACKAGE_PREFIX = "vllm_flashinfer_sm107_megamoe_"


class Sm107MegaMoePatchError(RuntimeError):
    """The installed FlashInfer lacks the SM107 MegaMoE patches a caller needs."""


@dataclass(frozen=True, slots=True)
class Sm107MegaMoePatches:
    """What the build script recorded about the installed patched FlashInfer."""

    source_dir: Path
    """`flashinfer/moe_ep/kernel_src/sm107/next_cutedsl_megamoe`."""
    features: Mapping[str, frozenset[str]]
    """Patched features per generation (`S3`, `E2a`, `S-SH`, ...)."""
    generation_dirs: Mapping[str, str]
    series: tuple[str, ...]
    series_sha256: str
    flashinfer_base: str
    inference_source: str

    def missing(
        self, generation: Sm107MegaMoeGeneration, features: Iterable[str]
    ) -> tuple[str, ...]:
        have = self.features.get(generation, frozenset())
        return tuple(sorted(set(features) - have))

    def generation_dir(self, generation: Sm107MegaMoeGeneration) -> Path:
        return self.source_dir / self.generation_dirs[generation]


def parse_patch_record(record: Mapping, source_dir: Path) -> Sm107MegaMoePatches:
    """Validate a `vllm_kimi_k3_patches.json` record."""
    if record.get("schema") != PATCH_MARKER_SCHEMA:
        raise Sm107MegaMoePatchError(
            f"{source_dir / PATCH_MARKER} has schema {record.get('schema')!r}; "
            f"this vLLM reads schema {PATCH_MARKER_SCHEMA}: {BUILD_HINT}"
        )
    generations = set(get_args(Sm107MegaMoeGeneration))
    dirs = dict(record.get("generation_dirs", {}))
    features = record.get("features", {})
    if set(dirs) != generations or not set(features) <= generations:
        raise Sm107MegaMoePatchError(
            f"{source_dir / PATCH_MARKER} must describe the generations "
            f"{sorted(generations)}: {BUILD_HINT}"
        )
    return Sm107MegaMoePatches(
        source_dir=source_dir,
        features={g: frozenset(features.get(g, ())) for g in sorted(generations)},
        generation_dirs=dirs,
        series=tuple(record.get("series", ())),
        series_sha256=str(record.get("series_sha256", "")),
        flashinfer_base=str(record.get("flashinfer_base", "")),
        inference_source=str(record.get("inference_source", "")),
    )


def _flashinfer_package_dir() -> Path | None:
    """The installed `flashinfer` package directory, without importing it."""
    spec = importlib.util.find_spec("flashinfer")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


@functools.cache
def installed_sm107_megamoe_patches() -> Sm107MegaMoePatches | None:
    """The patch record of the installed FlashInfer; None for a stock one."""
    package_dir = _flashinfer_package_dir()
    if package_dir is None:
        return None
    source_dir = package_dir.joinpath(*MEGAMOE_SOURCE_DIR)
    marker = source_dir / PATCH_MARKER
    if not marker.is_file():
        return None
    return parse_patch_record(json.loads(marker.read_text()), source_dir)


def require_sm107_megamoe_patches(
    generation: Sm107MegaMoeGeneration, features: Iterable[str] = ()
) -> Sm107MegaMoePatches:
    """The installed patch record, or an error naming what is missing."""
    patches = installed_sm107_megamoe_patches()
    if patches is None:
        raise Sm107MegaMoePatchError(
            "the installed FlashInfer has no Kimi K3 SM107 MegaMoE patches "
            f"(no {PATCH_MARKER}): {BUILD_HINT}"
        )
    missing = patches.missing(generation, features)
    if missing:
        raise Sm107MegaMoePatchError(
            f"the installed FlashInfer lacks the {generation} MegaMoE patches "
            f"{list(missing)} (series {patches.series_sha256[:12]}): {BUILD_HINT}"
        )
    return patches


def _load_package(name: str, directory: Path) -> ModuleType:
    """A package rooted at `directory` without running a root `__init__.py`
    (the kernel trees import only relative to their own subpackages)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = [str(directory)]
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    return module


@functools.cache
def load_sm107_megamoe_sources(
    generation: Sm107MegaMoeGeneration,
) -> ModuleType:
    """The root package of one patched kernel generation.

    Its `sources` subpackage holds the kernels (and, for `genphase`, `common`
    the shared helpers); import them with `import_sm107_megamoe_module`.
    """
    patches = require_sm107_megamoe_patches(generation)
    directory = patches.generation_dir(generation)
    if not (directory / "sources").is_dir():
        raise Sm107MegaMoePatchError(
            f"{directory} has no kernel sources: {BUILD_HINT}"
        )
    return _load_package(_PACKAGE_PREFIX + generation, directory)


def import_sm107_megamoe_module(
    generation: Sm107MegaMoeGeneration, module: str
) -> ModuleType:
    """Import `module` (e.g. `sources.api`) from one patched kernel generation."""
    root = load_sm107_megamoe_sources(generation)
    return importlib.import_module(f"{root.__name__}.{module}")
