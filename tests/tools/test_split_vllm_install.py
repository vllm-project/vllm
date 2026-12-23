# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "ci" / "split_vllm_install.py"


def run_split(out: Path, site: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(out), str(site)],
        capture_output=True,
        text=True,
    )


def make_install(prefix: Path) -> Path:
    """Builds a fake installed vllm under prefix and returns its site-packages."""
    site = prefix / "lib" / "site-packages"
    (site / "vllm" / "sub").mkdir(parents=True)
    (site / "vllm-0.1.dist-info").mkdir()
    (site / "vllm.libs").mkdir()
    (prefix / "bin").mkdir()
    (site / "vllm" / "__init__.py").write_text("a")
    (site / "vllm" / "sub" / "x.py").write_text("b")
    (site / "vllm" / "_C.abi3.so").write_text("native")
    (site / "vllm.libs" / "libdep.so").write_text("bundled")
    (site / "vllm" / "vllm-rs").write_text("rust")
    (site / "vllm" / "_rust_frontend.abi3.so").write_text("rust-ext")
    (site / "vllm" / "link.py").symlink_to("__init__.py")
    (site / "vllm" / "sublink").symlink_to("sub")
    (prefix / "bin" / "vllm").write_text("console script")
    (site / "vllm-0.1.dist-info" / "RECORD").write_text(
        "vllm/__init__.py,sha256=x,1\n../../bin/vllm,sha256=y,2\n"
        "vllm.libs/libdep.so,sha256=z,3\n"
    )
    return site


def tree_path(out: Path, group: str, path: Path) -> Path:
    return out / group / str(path).lstrip("/")


def test_split_moves_each_file_to_its_group(tmp_path):
    site = make_install(tmp_path / "prefix")
    third_party = site / "vllm" / "third_party"
    third_party.mkdir()
    for name in ("kernel.cuh", "cuda.h", "cutlass.hpp", "tile.inl", "wrapper.py"):
        (third_party / name).write_text(name)
    out = tmp_path / "split"

    result = run_split(out, site)

    assert result.returncode == 0, result.stderr
    for name in ("kernel.cuh", "cuda.h", "cutlass.hpp", "tile.inl"):
        assert tree_path(out, "native", third_party / name).read_text() == name
    assert tree_path(out, "python", third_party / "wrapper.py").is_file()
    pkg = site / "vllm"
    assert tree_path(out, "native", pkg / "_C.abi3.so").read_text() == "native"
    # RECORD entries outside vllm/ and the dist-info are split too.
    libdep = site / "vllm.libs" / "libdep.so"
    assert tree_path(out, "native", libdep).read_text() == "bundled"
    assert tree_path(out, "rust", pkg / "vllm-rs").read_text() == "rust"
    rust_ext = pkg / "_rust_frontend.abi3.so"
    assert tree_path(out, "rust", rust_ext).read_text() == "rust-ext"
    assert tree_path(out, "python", pkg / "sub" / "x.py").read_text() == "b"
    record = site / "vllm-0.1.dist-info" / "RECORD"
    assert tree_path(out, "python", record).exists()
    # The console script lives outside site-packages; ../ is resolved.
    console = tmp_path / "prefix" / "bin" / "vllm"
    assert tree_path(out, "python", console).read_text() == "console script"
    # Symlinks stay symlinks, including one to a directory.
    assert os.readlink(tree_path(out, "python", pkg / "link.py")) == "__init__.py"
    assert os.readlink(tree_path(out, "python", pkg / "sublink")) == "sub"
    # Moved, not copied: nothing of the distribution is left behind.
    assert not (pkg / "_C.abi3.so").exists()
    assert not console.exists()


def test_split_fails_without_vllm(tmp_path):
    site = tmp_path / "site-packages"
    site.mkdir()

    result = run_split(tmp_path / "split", site)

    assert result.returncode == 1
    assert "vllm distribution not found" in result.stderr


def test_split_fails_without_dist_info(tmp_path):
    site = tmp_path / "site-packages"
    (site / "vllm").mkdir(parents=True)

    result = run_split(tmp_path / "split", site)

    assert result.returncode == 1
