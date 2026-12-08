# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unpack a vLLM wheel directly into three root-mirrored layer trees:
  <out>/native  compiled C++/CUDA extensions; change only with csrc/
  <out>/rust    Rust frontend (`vllm-rs`, `_rust_*.so`)
  <out>/python  Python sources, bytecode, dist-info, and console scripts

Running this in a slim `toolchain` stage lets the `test` stage assemble the
CI image purely with `COPY --link` on top of `test-deps`, so BuildKit never
downloads or extracts the multi-GB `test-deps` layers on a cache hit.

Usage:
    unpack_vllm_wheel.py <wheel> <out_dir> \\
        --site-packages /usr/local/lib/python3.14/dist-packages \\
        --bin-dir /usr/local/bin \\
        --python-executable /usr/bin/python3 \\
        [--freeze-file /tmp/test-deps-freeze.txt] \\
        [--compile-bytecode]
"""

from __future__ import annotations

import argparse
import base64
import compileall
import configparser
import csv
import email.parser
import hashlib
import io
import os
import platform
import re
import stat
import sys
import zipfile
from pathlib import Path

# PEP 503 name normalization.
_PEP503_RE = re.compile(r"[-_.]+")


def group_of(rel_path: str) -> str:
    """Returns the tree ("native", "rust" or "python") a file belongs to.

    Args:
        rel_path: Path relative to site-packages, e.g. "vllm/_C.abi3.so".

    """
    if rel_path == "vllm/vllm-rs":
        return "rust"
    if rel_path.startswith("vllm/_rust_") and rel_path.endswith(".so"):
        return "rust"
    if rel_path.endswith(".so"):
        return "native"
    return "python"


def normalize_name(name: str) -> str:
    """Normalizes a Python distribution name per PEP 503.

    Args:
        name: Raw package name from METADATA or `pip freeze`.

    Returns:
        Lowercase hyphen-normalized package name.

    """
    return _PEP503_RE.sub("-", name).lower()


def parse_freeze_file(path: Path) -> dict[str, str | None]:
    """Parses a `uv pip freeze` / `pip freeze` file.

    Args:
        path: Path to the freeze output file.

    Returns:
        Mapping from normalized package name to version string, or None for
        direct-URL / editable entries whose exact version is not pinned with
        `==`.

    """
    installed: dict[str, str | None] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        if "==" in line:
            name, ver = line.split("==", 1)
            installed[normalize_name(name.strip())] = ver.strip()
        elif " @ " in line:
            name, _ = line.split(" @ ", 1)
            installed[normalize_name(name.strip())] = None
    return installed


def verify_wheel_requirements(
    metadata_text: str,
    freeze_path: Path,
    python_version: str,
) -> list[str]:
    """Checks each active requirement's base package and version in the freeze.

    Extras are resolved by the earlier test-deps installation, not rechecked here.

    Args:
        metadata_text: Contents of `<dist-info>/METADATA`.
        freeze_path: Path to `uv pip freeze` output from `test-deps`.
        python_version: Target major.minor Python version (e.g. "3.14").

    Returns:
        List of human-readable error strings (empty when all requirements hold).

    """
    try:
        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion, Version
    except ImportError:
        from pip._vendor.packaging.requirements import Requirement
        from pip._vendor.packaging.version import InvalidVersion, Version

    installed = parse_freeze_file(freeze_path)
    msg = email.parser.Parser().parsestr(metadata_text)
    requires_dist = msg.get_all("Requires-Dist") or []

    env = {
        "os_name": "posix",
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": platform.machine(),
        "implementation_name": "cpython",
        "python_version": python_version,
        "extra": "",
    }

    errors: list[str] = []
    for raw_req in requires_dist:
        req = Requirement(raw_req)
        if req.marker is not None and not req.marker.evaluate(env):
            continue
        norm = normalize_name(req.name)
        if norm not in installed:
            errors.append(f"missing: {req}")
            continue
        installed_ver = installed[norm]
        if installed_ver is None or not req.specifier:
            continue
        try:
            parsed_ver = Version(installed_ver)
        except InvalidVersion:
            errors.append(
                f"unparsable installed version for {req.name}: {installed_ver}"
            )
            continue
        if not req.specifier.contains(parsed_ver, prereleases=True):
            errors.append(
                f"version mismatch: wheel requires {req}, "
                f"test-deps has {norm}=={installed_ver}"
            )
    return errors


def _sha256_record_entry(data: bytes) -> tuple[str, int]:
    """Returns PEP 376 `(hash_field, size)` for a file's raw bytes."""
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"sha256={digest.decode('ascii')}", len(data)


def _console_script_body(python_executable: str, spec: str) -> bytes:
    """Builds a PEP 427 console-script wrapper for `module:attr`."""
    module_name, _, attr_path = spec.partition(":")
    module_name = module_name.strip()
    attr_path = attr_path.strip()
    if not module_name or not attr_path:
        raise ValueError(f"Invalid console_script entry point: {spec!r}")
    root_attr = attr_path.split(".", 1)[0]
    script = (
        f"#!{python_executable}\n"
        "# -*- coding: utf-8 -*-\n"
        "import re\n"
        "import sys\n"
        f"from {module_name} import {root_attr}\n"
        "if __name__ == '__main__':\n"
        "    sys.argv[0] = re.sub(r'(-script\\.pyw|\\.exe)?$', '', sys.argv[0])\n"
        f"    sys.exit({attr_path}())\n"
    )
    return script.encode("utf-8")


def _extract_mode(info: zipfile.ZipInfo) -> int | None:
    """Extracts Unix permission bits from a ZipInfo, or None if unset."""
    mode = stat.S_IMODE(info.external_attr >> 16)
    return mode if mode else None


def _python_minor_from_site(site_packages: Path) -> str:
    """Returns `X.Y` from `/usr/local/lib/pythonX.Y/dist-packages`.

    Raises:
        ValueError: If no path component is `pythonX.Y`. Silently using the
            running interpreter's version would judge requirement markers
            against the wrong Python, so a bad path fails the build instead.

    """
    for part in site_packages.parts:
        m = re.fullmatch(r"python(\d+\.\d+)", part)
        if m:
            return m.group(1)
    raise ValueError(f"No pythonX.Y component in site-packages path: {site_packages}")


def unpack_wheel(
    wheel_path: Path,
    out_dir: Path,
    site_packages: Path,
    bin_dir: Path,
    python_executable: str,
    freeze_file: Path | None = None,
    compile_bytecode: bool = False,
) -> None:
    """Unpacks a vLLM wheel into `<out_dir>/{native,rust,python}`.

    Args:
        wheel_path: Path to the `.whl` archive.
        out_dir: Output root receiving `native/`, `rust/`, and `python/`.
        site_packages: Target absolute site-packages path inside the image.
        bin_dir: Target absolute directory for console scripts.
        python_executable: Shebang interpreter path for generated scripts.
        freeze_file: Optional `uv pip freeze` snapshot from `test-deps` to
            verify the wheel's `Requires-Dist` against.
        compile_bytecode: Whether to pre-compile `.pyc` files under
            `<out_dir>/python`.

    """
    site_rel_root = str(site_packages).lstrip("/")
    bin_rel_root = str(bin_dir).lstrip("/")

    for group in ("native", "rust", "python"):
        (out_dir / group).mkdir(parents=True, exist_ok=True)

    record_rows: list[tuple[str, str, str]] = []
    dist_info_dir: str | None = None
    entry_points_text: str | None = None
    metadata_text: str | None = None

    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Unsafe path in wheel: {name!r}")

            parts = name.split("/")
            if len(parts) >= 2 and parts[0].endswith(".dist-info"):
                dist_info_dir = parts[0]
                if parts[1] == "RECORD":
                    # Regenerated at the end with scripts and .pyc entries.
                    continue
                data = zf.read(info)
                if parts[1] == "METADATA":
                    metadata_text = data.decode("utf-8")
                elif parts[1] == "entry_points.txt":
                    entry_points_text = data.decode("utf-8")
                dest = out_dir / "python" / site_rel_root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                h, sz = _sha256_record_entry(data)
                record_rows.append((name, h, str(sz)))
                continue

            if len(parts) >= 3 and parts[0].endswith(".data"):
                section = parts[1]
                subpath = "/".join(parts[2:])
                data = zf.read(info)
                if section == "scripts":
                    if data.startswith(b"#!python"):
                        first_nl = data.find(b"\n")
                        rest = data[first_nl:] if first_nl != -1 else b""
                        data = f"#!{python_executable}".encode() + rest
                    dest = out_dir / "python" / bin_rel_root / subpath
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    mode = _extract_mode(info) or 0o755
                    os.chmod(dest, mode | 0o111)
                    rel_rec = os.path.relpath(bin_dir / subpath, site_packages)
                    h, sz = _sha256_record_entry(data)
                    record_rows.append((rel_rec, h, str(sz)))
                    continue
                if section in ("purelib", "platlib"):
                    name = subpath
                else:
                    raise ValueError(
                        f"Unsupported wheel .data section {section!r} "
                        f"for {info.filename!r}"
                    )
            else:
                data = zf.read(info)

            group = group_of(name)
            dest = out_dir / group / site_rel_root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            mode = _extract_mode(info)
            if mode is not None:
                os.chmod(dest, mode)
            h, sz = _sha256_record_entry(data)
            record_rows.append((name, h, str(sz)))

    if dist_info_dir is None or metadata_text is None:
        raise ValueError(f"Wheel {wheel_path} is missing .dist-info/METADATA")

    if freeze_file is not None:
        py_minor = _python_minor_from_site(site_packages)
        errors = verify_wheel_requirements(metadata_text, freeze_file, py_minor)
        if errors:
            detail = "\n  ".join(errors)
            raise RuntimeError(
                "vLLM wheel requirements are not satisfied by test-deps "
                "(add them to requirements/test/cuda.in and recompile the lock):\n"
                f"  {detail}"
            )

    # Generate console_scripts entry points into <out>/python/<bin_dir>.
    if entry_points_text is not None:
        parser = configparser.ConfigParser()
        parser.read_string(entry_points_text)
        if parser.has_section("console_scripts"):
            for script_name, spec in parser.items("console_scripts"):
                body = _console_script_body(python_executable, spec)
                dest = out_dir / "python" / bin_rel_root / script_name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(body)
                os.chmod(dest, 0o755)
                rel_rec = os.path.relpath(bin_dir / script_name, site_packages)
                h, sz = _sha256_record_entry(body)
                record_rows.append((rel_rec, h, str(sz)))

    # Write INSTALLER marker.
    installer_rel = f"{dist_info_dir}/INSTALLER"
    installer_bytes = b"uv\n"
    installer_dest = out_dir / "python" / site_rel_root / installer_rel
    installer_dest.write_bytes(installer_bytes)
    h, sz = _sha256_record_entry(installer_bytes)
    record_rows.append((installer_rel, h, str(sz)))

    # Pre-compile bytecode under <out>/python/<site_packages> so container
    # startup speed matches UV_COMPILE_BYTECODE=1.
    py_site = out_dir / "python" / site_rel_root
    if compile_bytecode and py_site.is_dir():
        ok = compileall.compile_dir(
            str(py_site),
            ddir=str(site_packages),
            quiet=1,
            force=True,
            workers=0,
        )
        if not ok:
            raise RuntimeError(f"Bytecode compilation failed under {py_site}")
        for pyc_path in sorted(py_site.rglob("*.pyc")):
            rel_pyc = str(pyc_path.relative_to(py_site))
            record_rows.append((rel_pyc, "", ""))

    # Write PEP 376 RECORD so importlib.metadata and `pip uninstall` see all
    # split files (native, rust, python, scripts, and .pyc).
    record_rel = f"{dist_info_dir}/RECORD"
    record_rows.append((record_rel, "", ""))
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerows(record_rows)
    (out_dir / "python" / site_rel_root / record_rel).write_text(
        buf.getvalue(), encoding="utf-8"
    )

    if not any((out_dir / "python").iterdir()):
        raise RuntimeError("unpack_vllm_wheel.py produced an empty python tree")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="Path to vllm-*.whl")
    parser.add_argument("out_dir", type=Path, help="Split output directory")
    parser.add_argument(
        "--site-packages",
        type=Path,
        required=True,
        help="Target absolute site-packages path in the final image",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=Path("/usr/local/bin"),
        help="Target absolute bin directory for console scripts",
    )
    parser.add_argument(
        "--python-executable",
        default="/usr/bin/python3",
        help="Python executable path for script shebangs",
    )
    parser.add_argument(
        "--freeze-file",
        type=Path,
        default=None,
        help="Optional uv pip freeze snapshot from test-deps to check against",
    )
    parser.add_argument(
        "--compile-bytecode",
        action="store_true",
        help="Compile .pyc bytecode for unpacked Python files",
    )
    args = parser.parse_args(argv)
    unpack_wheel(
        wheel_path=args.wheel,
        out_dir=args.out_dir,
        site_packages=args.site_packages,
        bin_dir=args.bin_dir,
        python_executable=args.python_executable,
        freeze_file=args.freeze_file,
        compile_bytecode=args.compile_bytecode,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
