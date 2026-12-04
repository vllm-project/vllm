# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for tools/ci/unpack_vllm_wheel.py."""

from __future__ import annotations

import csv
import importlib.metadata
import stat
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ci"))
import unpack_vllm_wheel  # noqa: E402


def _make_wheel(
    tmp_path: Path,
    requires_dist: list[str] | None = None,
    include_data_script: bool = False,
) -> Path:
    wheel_path = tmp_path / "vllm-0.1.0-cp38-abi3-linux_x86_64.whl"
    reqs = requires_dist or [
        "torch==2.14.0",
        "numpy>=1.26.0",
        'pytest>=8.0; extra == "dev"',
        'pywin32>=300; sys_platform == "win32"',
    ]
    metadata = "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n" + "".join(
        f"Requires-Dist: {r}\n" for r in reqs
    )
    entry_points = "[console_scripts]\nvllm = vllm.entrypoints.cli.main:main\n"
    with zipfile.ZipFile(wheel_path, "w") as zf:
        zf.writestr("vllm/__init__.py", "__version__ = '0.1.0'\n")
        zf.writestr("vllm/pkg/mod.py", "def hi(): return 42\n")
        zf.writestr("vllm/_C.abi3.so", b"\x7fELFnative")
        zf.writestr("vllm/_rust_ops.abi3.so", b"\x7fELFrust")

        rs_info = zipfile.ZipInfo("vllm/vllm-rs")
        rs_info.external_attr = (0o100755) << 16
        zf.writestr(rs_info, b"\x7fELFvllm-rs-bin")

        zf.writestr("vllm-0.1.0.dist-info/METADATA", metadata)
        zf.writestr("vllm-0.1.0.dist-info/WHEEL", "Wheel-Version: 1.0\n")
        zf.writestr("vllm-0.1.0.dist-info/entry_points.txt", entry_points)
        zf.writestr("vllm-0.1.0.dist-info/RECORD", "")
        if include_data_script:
            sc = zipfile.ZipInfo("vllm-0.1.0.data/scripts/vllm-helper")
            sc.external_attr = (0o100755) << 16
            zf.writestr(sc, "#!python\nprint('ok')\n")
    return wheel_path


def test_unpack_splits_preserves_modes_scripts_and_metadata(tmp_path: Path):
    wheel = _make_wheel(tmp_path, include_data_script=True)
    freeze = tmp_path / "freeze.txt"
    freeze.write_text(
        "torch==2.14.0+cu132\nNumPy==2.2.1\nlocal-pkg @ file:///tmp/x\n",
        encoding="utf-8",
    )
    out = tmp_path / "split"
    site = Path("/usr/local/lib/python3.14/dist-packages")
    bin_dir = Path("/usr/local/bin")

    unpack_vllm_wheel.unpack_wheel(
        wheel_path=wheel,
        out_dir=out,
        site_packages=site,
        bin_dir=bin_dir,
        python_executable="/usr/bin/python3",
        freeze_file=freeze,
        compile_bytecode=True,
    )

    site_rel = str(site).lstrip("/")
    bin_rel = str(bin_dir).lstrip("/")

    # Native, rust, python trees placed cleanly
    native_so = out / "native" / site_rel / "vllm/_C.abi3.so"
    assert native_so.read_bytes() == b"\x7fELFnative"
    assert not (out / "python" / site_rel / "vllm/_C.abi3.so").exists()

    rs_bin = out / "rust" / site_rel / "vllm/vllm-rs"
    assert rs_bin.read_bytes() == b"\x7fELFvllm-rs-bin"
    assert stat.S_IMODE(rs_bin.stat().st_mode) == 0o755
    assert (out / "rust" / site_rel / "vllm/_rust_ops.abi3.so").exists()

    # Python files + compiled bytecode
    assert (out / "python" / site_rel / "vllm/__init__.py").exists()
    pyc_files = list((out / "python" / site_rel / "vllm").rglob("*.pyc"))
    assert len(pyc_files) >= 2

    # Console script & .data/scripts shebang rewritten
    cli = out / "python" / bin_rel / "vllm"
    assert cli.read_text().startswith("#!/usr/bin/python3\n")
    assert "from vllm.entrypoints.cli.main import main" in cli.read_text()
    assert stat.S_IMODE(cli.stat().st_mode) == 0o755

    helper = out / "python" / bin_rel / "vllm-helper"
    assert helper.read_text().startswith("#!/usr/bin/python3\n")
    assert stat.S_IMODE(helper.stat().st_mode) == 0o755

    # RECORD covers native, rust, python, scripts, and .pyc, and importlib reads it
    dist_info = out / "python" / site_rel / "vllm-0.1.0.dist-info"
    rows = list(csv.reader((dist_info / "RECORD").read_text().splitlines()))
    recorded_paths = {r[0] for r in rows}
    assert "vllm/_C.abi3.so" in recorded_paths
    assert "vllm/vllm-rs" in recorded_paths
    assert "vllm/__init__.py" in recorded_paths
    assert "vllm-0.1.0.dist-info/INSTALLER" in recorded_paths
    assert "vllm-0.1.0.dist-info/RECORD" in recorded_paths
    assert any(p.endswith("/bin/vllm") for p in recorded_paths)
    assert any(p.endswith(".pyc") for p in recorded_paths)

    dist = importlib.metadata.PathDistribution(dist_info)
    assert dist.version == "0.1.0"
    installer = dist.read_text("INSTALLER")
    assert installer is not None and installer.strip() == "uv"


def test_verify_wheel_requirements_fails_on_missing_or_mismatch(tmp_path: Path):
    wheel = _make_wheel(
        tmp_path,
        requires_dist=["torch==2.14.0", "missing-pkg>=1.0", "numpy>=3.0"],
    )
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==2.14.0+cu132\nnumpy==2.2.1\n", encoding="utf-8")

    with pytest.raises(RuntimeError) as exc:
        unpack_vllm_wheel.unpack_wheel(
            wheel_path=wheel,
            out_dir=tmp_path / "split",
            site_packages=Path("/usr/local/lib/python3.14/dist-packages"),
            bin_dir=Path("/usr/local/bin"),
            python_executable="/usr/bin/python3",
            freeze_file=freeze,
        )
    msg = str(exc.value)
    assert "missing: missing-pkg>=1.0" in msg
    assert "version mismatch: wheel requires numpy>=3.0" in msg


def test_unsafe_wheel_path_rejected(tmp_path: Path):
    wheel = tmp_path / "bad.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("../escape.py", "x = 1\n")
    with pytest.raises(ValueError, match="Unsafe path"):
        unpack_vllm_wheel.unpack_wheel(
            wheel_path=wheel,
            out_dir=tmp_path / "split",
            site_packages=Path("/usr/local/lib/python3.14/dist-packages"),
            bin_dir=Path("/usr/local/bin"),
            python_executable="/usr/bin/python3",
        )
