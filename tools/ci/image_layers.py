# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lay out vLLM's compiled, Rust and Python files as separate image layers.

docker/Dockerfile runs each command in its own stage and adds every output
directory to the test and release images with `COPY --link`:

  native  unpacks the compiled files from the csrc-build wheel
  rust    copies the Rust frontend and puts `vllm-rs` on PATH
  python  moves a pip-installed Python-only wheel to the image's paths
  check   fails if an image's packages do not meet vLLM's requirements

`native` and `rust` also write a small file list. `python` merges the lists
into the package's RECORD, so a Python edit reads the lists and never pulls the
compiled files.

Output paths follow the running interpreter's version, which must match the
image's: /usr/local/lib/pythonX.Y/dist-packages and /usr/local/bin.
"""

import argparse
import compileall
import csv
import email.parser
import hashlib
import os
import shutil
import sys
import zipfile
from importlib.metadata import distributions
from pathlib import Path

import pybase64

PYTHON_LIB = f"usr/local/lib/python{sys.version_info.major}.{sys.version_info.minor}"
SITE_PACKAGES = f"{PYTHON_LIB}/dist-packages"

# csrc-build copies these from the source tree to run setup.py. The Python
# layer ships the real ones.
CSRC_BUILD_INPUTS = {"vllm/__init__.py", "vllm/envs.py", "vllm/_version.py"}

# A csrc-build that reuses a published wheel also extracts its Rust files, from
# another commit. The Rust layer ships this commit's.
RUST_FILES = ("vllm/vllm-rs", "vllm/_rust_")


def record_row(path: Path, name: str) -> list[str]:
    """Returns the RECORD row [name, hash, size] for a file.

    Args:
        path: The file to hash.
        name: Its path relative to site-packages.

    """
    data = path.read_bytes()
    digest = pybase64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return [name, f"sha256={digest.decode()}", str(len(data))]


def read_rows(path: Path) -> list[list[str]]:
    with open(path, newline="") as record:
        return [row for row in csv.reader(record) if row]


def write_rows(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as record:
        csv.writer(record, lineterminator="\n").writerows(rows)


def compile_bytecode(out: Path) -> None:
    """Compiles the .py files under `out`, recording their paths in the image."""
    if not compileall.compile_dir(out, quiet=1, stripdir=out, prependdir="/"):
        sys.exit(f"Bytecode compilation failed under {out}")


def lay_out_native(wheel: Path, out: Path, record: Path) -> None:
    """Unpacks the compiled files, and the sources vendored with them.

    Args:
        wheel: The csrc-build wheel.
        out: Output directory, laid out like the image's root.
        record: Where to write the file list.

    """
    site = out / SITE_PACKAGES
    rows = []
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            name = member.filename
            if member.is_dir() or not name.startswith("vllm/"):
                continue
            if name in CSRC_BUILD_INPUTS or name.startswith(RUST_FILES):
                continue
            target = Path(archive.extract(member, site))
            mode = (member.external_attr >> 16) & 0o777
            target.chmod(mode or 0o644)
            rows.append(record_row(target, name))
    if not any(row[0].endswith(".so") for row in rows):
        sys.exit(f"No compiled extensions in {wheel}")
    write_rows(record, rows)
    compile_bytecode(out)


def lay_out_rust(package: Path, out: Path, record: Path) -> None:
    """Copies the Rust artifacts and links `vllm-rs` into /usr/local/bin.

    Args:
        package: The vllm package directory the Rust build wrote to.
        out: Output directory, laid out like the image's root.
        record: Where to write the file list.

    """
    site = out / SITE_PACKAGES
    (site / "vllm").mkdir(parents=True)
    rows = []
    for source in [package / "vllm-rs", *sorted(package.glob("_rust_*.so"))]:
        target = site / "vllm" / source.name
        shutil.copy2(source, target)
        rows.append(record_row(target, f"vllm/{source.name}"))
    (out / "usr/local/bin").mkdir(parents=True)
    (out / "usr/local/bin/vllm-rs").symlink_to(f"/{SITE_PACKAGES}/vllm/vllm-rs")
    write_rows(record, rows)


def lay_out_python(out: Path, other_records: list[Path]) -> None:
    """Moves a `pip install --prefix <out>/usr/local` to the image's paths.

    Args:
        out: Output directory, laid out like the image's root.
        other_records: File lists of the native and Rust layers.

    """
    site = out / SITE_PACKAGES
    # The official Python images use site-packages, Debian's Python
    # dist-packages. Both sit at the same depth, so RECORD's ../ paths hold.
    (out / PYTHON_LIB / "site-packages").rename(site)

    (record,) = site.glob("vllm-*.dist-info/RECORD")
    rows = {row[0]: row for row in read_rows(record)}
    for script in (out / "usr/local/bin").iterdir():
        _, body = script.read_bytes().split(b"\n", 1)
        script.write_bytes(b"#!/usr/bin/python3\n" + body)
        name = os.path.relpath(script, site)
        if name not in rows:
            sys.exit(f"{name} is not listed in {record}")
        rows[name] = record_row(script, name)

    for other_record in other_records:
        for row in read_rows(other_record):
            # The Python layer is added last and would replace the other file.
            if row[0] in rows and rows[row[0]] != row:
                sys.exit(f"{row[0]} differs between {other_record} and vllm/")
            rows[row[0]] = row
    write_rows(record, list(rows.values()))
    compile_bytecode(out)


def unmet_requirements(metadata: Path, packages: Path) -> list[str]:
    """Lists vLLM's requirements, and their extras', that an image lacks.

    Args:
        metadata: vLLM's METADATA file.
        packages: Directory with a copy of the image's `*.dist-info/METADATA`.

    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    installed = {
        canonicalize_name(dist.name): dist for dist in distributions(path=[packages])
    }
    unmet = []
    checked = set()

    def check(text: str, extra: str) -> None:
        requirement = Requirement(text)
        if requirement.marker and not requirement.marker.evaluate({"extra": extra}):
            return
        if text in checked:
            return
        checked.add(text)
        dist = installed.get(canonicalize_name(requirement.name))
        if dist is None:
            unmet.append(f"{requirement}: not installed")
            return
        if not requirement.specifier.contains(dist.version, prereleases=True):
            unmet.append(f"{requirement}: {dist.version} is installed")
        for requested_extra in requirement.extras:
            for dependency in dist.requires or []:
                # Skip what the package needs without the extra.
                if "extra" in dependency.partition(";")[2]:
                    check(dependency, requested_extra)

    message = email.parser.Parser().parsestr(metadata.read_text())
    for text in message.get_all("Requires-Dist") or []:
        check(text, "")
    return unmet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, source in (("native", "wheel"), ("rust", "package")):
        subparser = commands.add_parser(command)
        subparser.add_argument(source, type=Path)
        subparser.add_argument("out", type=Path)
        subparser.add_argument("record", type=Path)
    subparser = commands.add_parser("python")
    subparser.add_argument("out", type=Path)
    subparser.add_argument("other_records", type=Path, nargs="+")
    subparser = commands.add_parser("check")
    subparser.add_argument("metadata", type=Path)
    subparser.add_argument("packages", type=Path)
    args = parser.parse_args()

    if args.command == "native":
        lay_out_native(args.wheel, args.out, args.record)
    elif args.command == "rust":
        lay_out_rust(args.package, args.out, args.record)
    elif args.command == "python":
        lay_out_python(args.out, args.other_records)
    else:
        unmet = unmet_requirements(args.metadata, args.packages)
        if unmet:
            details = "\n  ".join(unmet)
            sys.exit(f"The image does not meet vLLM's requirements:\n  {details}")


if __name__ == "__main__":
    main()
