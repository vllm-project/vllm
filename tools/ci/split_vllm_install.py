# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Move the installed vllm distribution out of site-packages into three trees
that mirror the filesystem root, so the CI test image (docker/Dockerfile, test
stage) can add each one as its own layer:
  <out>/native  compiled C++/CUDA extensions and bundled kernel headers
  <out>/rust    Rust frontend, relinked with every commit's version
  <out>/python  everything else: Python sources, metadata, console scripts
Hosts that already have a commit's image then pull only the trees that differ
in the next one, instead of the whole wheel.

Files are moved, not copied, so the helper stage's layer holds vLLM once.

Usage: split_vllm_install.py <out_dir> [<site_packages>]
"""

import csv
import os
import shutil
import sys
import sysconfig
from pathlib import Path


def group_of(rel_path: str) -> str:
    """Returns the tree ("native", "rust" or "python") a file belongs to.

    Args:
        rel_path: Path relative to site-packages, e.g. "vllm/_C.abi3.so".

    """
    if rel_path == "vllm/vllm-rs":
        return "rust"
    if rel_path.startswith("vllm/_rust_") and rel_path.endswith(".so"):
        return "rust"
    if rel_path.startswith("vllm/third_party/") and rel_path.endswith(
        (".h", ".hpp", ".cuh", ".inl")
    ):
        return "native"
    if rel_path.endswith(".so"):
        return "native"
    return "python"


def installed_paths(site: Path, dist_infos: list[Path]) -> list[str]:
    """Lists the distribution's files, relative to site-packages.

    Args:
        site: The site-packages directory.
        dist_infos: The vllm-*.dist-info directories in it.

    Returns:
        Every file and symlink under vllm/ and the dist-info directories,
        plus everything RECORD lists elsewhere (e.g. "../../../bin/vllm").

    """
    paths = []
    tops = [site / "vllm", *dist_infos]
    for top in tops:
        # os.walk does not descend into symlinked directories; move the link.
        for dirpath, dirnames, filenames in os.walk(top):
            here = Path(dirpath)
            for name in dirnames:
                if (here / name).is_symlink():
                    paths.append(str((here / name).relative_to(site)))
            for name in filenames:
                paths.append(str((here / name).relative_to(site)))
    for dist_info in dist_infos:
        with open(dist_info / "RECORD", newline="") as record:
            for row in csv.reader(record):
                if row and site / Path(row[0]).parts[0] not in tops:
                    paths.append(row[0])
    return paths


def main() -> int:
    out = Path(sys.argv[1])
    if len(sys.argv) > 2:
        site = Path(sys.argv[2])
    else:
        site = Path(sysconfig.get_path("platlib"))
    dist_infos = sorted(site.glob("vllm-*.dist-info"))
    if not (site / "vllm").is_dir() or not dist_infos:
        print(f"vllm distribution not found in {site}", file=sys.stderr)
        return 1

    for rel_path in installed_paths(site, dist_infos):
        # normpath resolves ../ without following symlinks.
        absolute = os.path.normpath(site / rel_path)
        dest = out / group_of(rel_path) / absolute.lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(site / rel_path, dest)

    for name in ("native", "rust", "python"):
        (out / name).mkdir(parents=True, exist_ok=True)
    if not any((out / "python").iterdir()):
        print("split_vllm_install.py produced an empty python tree", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
