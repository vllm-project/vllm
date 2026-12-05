# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for tools/ci/unpack_vllm_wheel.py."""

from __future__ import annotations

import csv
import importlib.metadata
import platform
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
    expected_cli = (
        "#!/usr/bin/python3\n"
        "# -*- coding: utf-8 -*-\n"
        "import re\n"
        "import sys\n"
        "from vllm.entrypoints.cli.main import main\n"
        "if __name__ == '__main__':\n"
        r"    sys.argv[0] = re.sub(r'(-script\.pyw|\.exe)?$', '', sys.argv[0])"
        "\n"
        "    sys.exit(main())\n"
    )
    assert cli.read_text() == expected_cli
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
    assert any(p.endswith("/bin/vllm-helper") for p in recorded_paths)
    assert any(p.endswith(".pyc") for p in recorded_paths)
    for row in rows:
        if row[0].endswith(".pyc") or row[0] == "vllm-0.1.0.dist-info/RECORD":
            # .pyc files and RECORD itself carry no hash or size, per PEP 376.
            assert row[1:] == ["", ""]
            continue
        assert row[1].startswith("sha256=") and "=" not in row[1][7:]
        assert len(row[1]) == len("sha256=") + 43  # sha256 b64digest, unpadded
        assert row[2].isdigit()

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
    for member in ("../escape.py", "/abs/escape.py"):
        wheel = tmp_path / "bad.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(member, "x = 1\n")
        with pytest.raises(ValueError, match="Unsafe path"):
            unpack_vllm_wheel.unpack_wheel(
                wheel_path=wheel,
                out_dir=tmp_path / "split",
                site_packages=Path("/usr/local/lib/python3.14/dist-packages"),
                bin_dir=Path("/usr/local/bin"),
                python_executable="/usr/bin/python3",
            )


def test_pep503_normalization_matches_freeze_names(tmp_path: Path):
    """Freeze and requirement names must compare after PEP 503 normalization:
    `zope.interface` in the freeze satisfies `zope_interface`/`zope-interface`."""
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("zope.interface==7.2\n", encoding="utf-8")
    metadata = (
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n"
        "Requires-Dist: zope_interface>=7.0\n"
    )
    assert unpack_vllm_wheel.verify_wheel_requirements(metadata, freeze, "3.14") == []


def test_freeze_comments_and_blank_lines_do_not_stop_parsing(tmp_path: Path):
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("# comment\n\ntorch==2.14.0\n", encoding="utf-8")
    metadata = (
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n"
        "Requires-Dist: torch==2.14.0\n"
    )
    assert unpack_vllm_wheel.verify_wheel_requirements(metadata, freeze, "3.14") == []


def test_positive_platform_markers_are_enforced(tmp_path: Path):
    """A requirement guarded by a marker that is TRUE for the image must be
    enforced, proving the marker environment carries real values."""
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==2.14.0\n", encoding="utf-8")
    metadata = (
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n"
        'Requires-Dist: missing-a>=1.0; os_name == "posix"\n'
        'Requires-Dist: missing-b>=1.0; sys_platform == "linux"\n'
        'Requires-Dist: missing-c>=1.0; platform_system == "Linux"\n'
        'Requires-Dist: missing-d>=1.0; implementation_name == "cpython"\n'
    )
    errors = unpack_vllm_wheel.verify_wheel_requirements(metadata, freeze, "3.14")
    assert len(errors) == 4


def test_prerelease_installed_version_satisfies_specifier(tmp_path: Path):
    """Nightly builds install dev/prerelease versions; a plain `>=` specifier
    must accept them (the check passes prereleases=True)."""
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==2.15.0.dev20251201\n", encoding="utf-8")
    metadata = (
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\nRequires-Dist: torch>=2.0\n"
    )
    assert unpack_vllm_wheel.verify_wheel_requirements(metadata, freeze, "3.14") == []


def test_bytecode_only_compiled_when_requested(tmp_path: Path):
    """Without --compile-bytecode (the default), no .pyc files are written."""
    wheel = _make_wheel(tmp_path)
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==2.14.0\nnumpy==2.2.1\n", encoding="utf-8")
    out = tmp_path / "split"
    unpack_vllm_wheel.unpack_wheel(
        wheel_path=wheel,
        out_dir=out,
        site_packages=Path("/usr/local/lib/python3.14/dist-packages"),
        bin_dir=Path("/usr/local/bin"),
        python_executable="/usr/bin/python3",
        freeze_file=freeze,
    )
    assert (out / "python").is_dir()
    assert list(out.rglob("*.pyc")) == []


def test_console_script_dotted_attr():
    body = unpack_vllm_wheel._console_script_body(
        "/usr/bin/python3", "pkg.mod:run.now"
    ).decode()
    assert "from pkg.mod import run\n" in body
    assert "sys.exit(run.now())" in body


def test_console_script_invalid_spec_rejected():
    with pytest.raises(ValueError, match="Invalid console_script entry point"):
        unpack_vllm_wheel._console_script_body("/usr/bin/python3", ":main")


def test_wheel_missing_metadata_rejected(tmp_path: Path):
    wheel = tmp_path / "nometa.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("vllm/__init__.py", "x = 1\n")
        zf.writestr("vllm-0.1.0.dist-info/WHEEL", "Wheel-Version: 1.0\n")
    with pytest.raises(ValueError, match="missing .dist-info/METADATA"):
        unpack_vllm_wheel.unpack_wheel(
            wheel_path=wheel,
            out_dir=tmp_path / "split",
            site_packages=Path("/usr/local/lib/python3.14/dist-packages"),
            bin_dir=Path("/usr/local/bin"),
            python_executable="/usr/bin/python3",
        )


def test_purelib_data_section_remapped_to_site_packages(tmp_path: Path):
    # Deliberately adversarial: dist-info, a directory entry, .data/scripts and
    # .data/platlib members all come BEFORE the package files, and
    # site-packages (/opt/venv/…) shares no prefix with the bin dir
    # (/usr/local/bin), so no earlier member may be relied on to have created
    # a directory a later one needs.
    wheel = tmp_path / "purelib.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr(
            "vllm-0.1.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n",
        )
        zf.writestr("vllm-0.1.0.dist-info/WHEEL", "Wheel-Version: 1.0\n")
        zf.writestr("vllm-0.1.0.dist-info/RECORD", "")
        zf.writestr(
            "vllm-0.1.0.dist-info/entry_points.txt",
            "[console_scripts]\npure-helper = vllm.extra.pure:main\n",
        )
        zf.writestr("vllm/extra/", "")  # explicit directory entry, skipped
        # Only the mode bits zipfile writes (0o600 for plain writestr): the
        # unpacker must still make the scripts executable.
        zf.writestr(
            "vllm-0.1.0.data/scripts/modeless-helper", "#!python\nprint('hi')\n"
        )
        zf.writestr("vllm-0.1.0.data/scripts/second-helper", "#!python\nprint('ho')\n")
        zf.writestr("vllm-0.1.0.data/platlib/vllm/extra/plat.py", "z = 3\n")
        zf.writestr("vllm/__init__.py", "x = 1\n")
        zf.writestr("vllm/extra/pure.py", "y = 2\n")
    out = tmp_path / "split"
    unpack_vllm_wheel.unpack_wheel(
        wheel_path=wheel,
        out_dir=out,
        site_packages=Path("/opt/venv/lib/python3.14/dist-packages"),
        bin_dir=Path("/usr/local/bin"),
        python_executable="/usr/bin/python3",
    )
    site_rel = "opt/venv/lib/python3.14/dist-packages"
    assert (out / "python" / site_rel / "vllm/__init__.py").read_text() == "x = 1\n"
    assert (out / "python" / site_rel / "vllm/extra/pure.py").read_text() == "y = 2\n"
    assert (out / "python" / site_rel / "vllm/extra/plat.py").read_text() == "z = 3\n"
    for name in ("modeless-helper", "second-helper", "pure-helper"):
        helper = out / "python" / "usr/local/bin" / name
        assert helper.read_text().startswith("#!/usr/bin/python3\n")
        assert stat.S_IMODE(helper.stat().st_mode) & 0o111


def test_verify_falls_back_to_pip_vendored_packaging(tmp_path: Path, monkeypatch):
    """The toolchain stage runs before third-party `packaging` exists, so the
    check must fall back to pip's vendored copy and still work."""
    # `None` in sys.modules makes `import packaging` raise ImportError.
    monkeypatch.setitem(sys.modules, "packaging", None)
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==2.14.0\n", encoding="utf-8")
    metadata = (
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n"
        "Requires-Dist: torch==2.14.0\n"
        "Requires-Dist: missing-pkg>=1.0\n"
    )
    errors = unpack_vllm_wheel.verify_wheel_requirements(metadata, freeze, "3.14")
    assert errors == ["missing: missing-pkg>=1.0"]


def test_main_cli_runs_unpack(tmp_path: Path):
    """Exercises the argparse plumbing with the flags the Dockerfile passes."""
    wheel = _make_wheel(tmp_path)
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==2.14.0\nnumpy==2.2.1\n", encoding="utf-8")
    out = tmp_path / "split"
    rc = unpack_vllm_wheel.main(
        [
            str(wheel),
            str(out),
            "--site-packages",
            "/usr/local/lib/python3.14/dist-packages",
            "--bin-dir",
            "/usr/local/bin",
            "--python-executable",
            "/usr/bin/python3",
            "--freeze-file",
            str(freeze),
            "--compile-bytecode",
        ]
    )
    assert rc == 0
    assert (out / "python").is_dir()


def test_python_full_version_marker_uses_real_interpreter(tmp_path: Path):
    """A `python_full_version` marker must be judged against the running
    interpreter's real version, not a faked "{python_version}.0"."""
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==2.14.0\n", encoding="utf-8")
    metadata = (
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n"
        "Requires-Dist: torch==2.14.0\n"
        # A skipped marker before a failing requirement: a `break` where the
        # skip uses `continue` must not hide the later error.
        'Requires-Dist: skipped-pkg>=1.0; python_full_version < "2.0"\n'
        "Requires-Dist: missing-pkg>=1.0; python_full_version == "
        f'"{platform.python_version()}"\n'
    )
    errors = unpack_vllm_wheel.verify_wheel_requirements(metadata, freeze, "3.14")
    assert len(errors) == 1
    assert errors[0].startswith("missing: missing-pkg>=1.0")


def test_bad_site_packages_path_raises(tmp_path: Path):
    """A --site-packages path without a pythonX.Y component must fail loudly
    rather than judge requirement markers against the wrong interpreter."""
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==2.14.0\n", encoding="utf-8")
    wheel = _make_wheel(tmp_path)
    with pytest.raises(ValueError, match="No pythonX.Y component"):
        unpack_vllm_wheel.unpack_wheel(
            wheel_path=wheel,
            out_dir=tmp_path / "split",
            site_packages=Path("/usr/lib/dist-packages"),
            bin_dir=Path("/usr/local/bin"),
            python_executable="/usr/bin/python3",
            freeze_file=freeze,
        )


def test_url_installed_requirement_passes_without_version_check(tmp_path: Path):
    """A requirement whose freeze entry is a direct URL (`name @ file://…`)
    is deliberately accepted without a version check: the hybrid-model wheels
    are installed that way, and their content is pinned by the hash-checked
    requirements file that installed them. A later failing requirement must
    still be reported (the skip is a `continue`, not a `break`)."""
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("mamba-ssm @ file:///wheels/mamba_ssm-2.2.4.whl\n")
    metadata = (
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n"
        "Requires-Dist: mamba-ssm>=2.2\n"
        "Requires-Dist: missing-after-url>=2.0\n"
    )
    errors = unpack_vllm_wheel.verify_wheel_requirements(metadata, freeze, "3.14")
    assert len(errors) == 1
    assert errors[0].startswith("missing: missing-after-url>=2.0")


def test_unparsable_installed_version_is_an_error(tmp_path: Path):
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("torch==not-a-version\n", encoding="utf-8")
    metadata = (
        "Metadata-Version: 2.1\nName: vllm\nVersion: 0.1.0\n"
        "Requires-Dist: torch>=2.0\n"
        # A second failure after the unparsable one: the error append uses
        # `continue`, and a `break` there must not hide it.
        "Requires-Dist: missing-after-unparsable>=1.0\n"
    )
    errors = unpack_vllm_wheel.verify_wheel_requirements(metadata, freeze, "3.14")
    assert len(errors) == 2
    assert "unparsable installed version" in errors[0]
    assert errors[1].startswith("missing: missing-after-unparsable>=1.0")
