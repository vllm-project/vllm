# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`kv_connector_lock.py verify-release` only runs on aarch64 and PyTorch
nightly CUDA 13 images, which PR CI does not build, so check it here against a
fake installed environment."""

import importlib.metadata
import importlib.util
import sys
import types
from pathlib import Path

import pytest
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]

spec = importlib.util.spec_from_file_location(
    "kv_connector_lock", ROOT / "tools/kv_connector_lock.py"
)
assert spec is not None and spec.loader is not None
lock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lock)

# Same shape as requirements/kv_connectors.txt, which test images do not ship.
RELEASE_REQUIREMENTS = """\
lmcache == 1.0
# Comments and blank lines are skipped.

cupy-cuda13x != 14.1.0
nixl == 2.0
mooncake-transfer-engine == 3.0
"""


@pytest.fixture
def release(tmp_path) -> Path:
    path = tmp_path / "kv_connectors.txt"
    path.write_text(RELEASE_REQUIREMENTS)
    return path


def release_image(release: Path) -> dict[str, str]:
    """Installed versions on a CUDA 13 release image: every release requirement
    as its CUDA 13 variant, plus nixl-cu13 and no nixl-cu12."""
    versions = {}
    for req in lock.read_requirements(release):
        pins = [s.version for s in req.specifier if s.operator == "=="]
        version = pins[0] if pins else "1000"
        name = canonicalize_name(req.name)
        versions[lock.CUDA13_VARIANTS.get(name, name)] = version
    versions["nixl-cu13"] = versions["nixl"]
    return versions


def nixl_requires(versions: dict[str, str]) -> dict[str, list[str]]:
    # The nixl meta-package requires both CUDA variants unconditionally.
    nixl = versions["nixl"]
    return {
        "nixl": [
            f"nixl-cu12=={nixl}",
            f"nixl-cu13=={nixl}",
            f'nixl-cu12=={nixl}; extra == "cu12"',
        ]
    }


def use_environment(monkeypatch, versions, requires):
    def version(name):
        try:
            return versions[name]
        except KeyError:
            raise importlib.metadata.PackageNotFoundError(name) from None

    fake = types.SimpleNamespace(
        PackageNotFoundError=importlib.metadata.PackageNotFoundError,
        version=version,
        requires=requires.get,
    )
    monkeypatch.setattr(lock, "metadata", fake)


def test_verify_release_accepts_cuda13_release_image(monkeypatch, release):
    versions = release_image(release)
    use_environment(monkeypatch, versions, nixl_requires(versions))
    assert lock.verify_release(release) == []


def drop_nixl_cu13(versions, requires):
    del versions["nixl-cu13"]


def cuda12_mooncake(versions, requires):
    versions["mooncake-transfer-engine"] = versions.pop(
        "mooncake-transfer-engine-cuda13"
    )


def unpinned_lmcache(versions, requires):
    versions["lmcache"] = "0.1"


def excluded_cupy(versions, requires):
    versions["cupy-cuda13x"] = "14.1.0"


def unmet_lmcache_dependency(versions, requires):
    versions["example-dep"] = "1.0"
    requires["lmcache"] = ["example-dep>=2"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (drop_nixl_cu13, "nixl-cu13: not installed"),
        (cuda12_mooncake, "mooncake-transfer-engine-cuda13: not installed"),
        (unpinned_lmcache, "lmcache: image has 0.1, kv_connectors.txt requires"),
        (excluded_cupy, "cupy-cuda13x: image has 14.1.0, kv_connectors.txt"),
        (
            unmet_lmcache_dependency,
            "lmcache requires example-dep>=2, but image has 1.0",
        ),
    ],
)
def test_verify_release_reports_broken_image(monkeypatch, release, change, expected):
    versions = release_image(release)
    requires = nixl_requires(versions)
    change(versions, requires)
    use_environment(monkeypatch, versions, requires)
    errors = lock.verify_release(release)
    assert any(error.startswith(expected) for error in errors), errors


@pytest.mark.parametrize("broken", [False, True])
def test_verify_release_cli(monkeypatch, capsys, release, broken):
    versions = release_image(release)
    if broken:
        del versions["nixl-cu13"]
    use_environment(monkeypatch, versions, nixl_requires(versions))
    monkeypatch.setattr(
        sys, "argv", ["kv_connector_lock.py", "verify-release", str(release)]
    )
    assert lock.main() == int(broken)
    assert ("nixl-cu13: not installed" in capsys.readouterr().err) == broken
