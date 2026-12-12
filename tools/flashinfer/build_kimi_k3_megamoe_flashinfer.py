# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a FlashInfer wheel that carries the Kimi K3 SM107 MegaMoE device patches.

The Kimi K3 extensions of `--moe-backend flashinfer_moe_ep_cutedsl` need
FlashInfer MoE-EP SM107 device changes that FlashInfer has not released yet
(S3, S6, E2a, E4a, W2, W2S, S-SH, S-CL, CC1 and the deltas listed in
`patches/kimi_k3_megamoe_sm107/series`). vLLM does not vendor the kernels.
This script reproduces the patched FlashInfer tree from pinned sources:

1. check out FlashInfer at the pinned base commit (`pins.json`);
2. copy the pinned SM107 inference kernel generation next to the base
   sources (`next_cutedsl_megamoe/src_a368/sources`);
3. check every source file the series touches against `manifest.json`;
4. `git apply` the series in order and check the patched files;
5. write `next_cutedsl_megamoe/vllm_kimi_k3_patches.json`, which vLLM reads
   (`flashinfer_moe_ep_sm107_patches.py`) to find the patched kernels;
6. build the wheel (`pip wheel --no-deps`) unless `--prepare-only`.

Install the wheel with `pip install --no-deps <wheel>`. Once FlashInfer ships
the patches, the series shrinks to nothing and the stock pin in
`requirements/cuda.txt` covers the backend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH_DIR = HERE / "patches" / "kimi_k3_megamoe_sm107"
MEGAMOE_DIR = "flashinfer/moe_ep/kernel_src/sm107/next_cutedsl_megamoe"
MARKER_NAME = "vllm_kimi_k3_patches.json"
MARKER_SCHEMA = 1
GENERATION_DIRS = {"inference": "src_a368", "genphase": "src"}


def read_series(patch_dir: Path = PATCH_DIR) -> list[str]:
    """Patch file names in `series` order (comments and blank lines skipped)."""
    lines = (patch_dir / "series").read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def parse_patch_header(text: str) -> tuple[str, str]:
    """(feature, generation) named by a patch's `Feature:` / `Generation:`
    header lines, read before the first `diff --git`."""
    feature = generation = None
    for line in text.split("\ndiff --git ", 1)[0].splitlines():
        if line.startswith("Feature: "):
            feature = line.removeprefix("Feature: ").strip()
        elif line.startswith("Generation: "):
            generation = line.removeprefix("Generation: ").split()[0]
    if not feature or generation not in GENERATION_DIRS:
        raise ValueError("patch header must name a Feature and a known Generation")
    return feature, generation


def series_digest(patch_dir: Path, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode())
        digest.update((patch_dir / name).read_bytes())
    return digest.hexdigest()


def marker_record(patch_dir: Path, pins: dict) -> dict:
    """The record written next to the patched kernel sources."""
    names = read_series(patch_dir)
    features: dict[str, list[str]] = {g: [] for g in GENERATION_DIRS}
    for name in names:
        feature, generation = parse_patch_header((patch_dir / name).read_text())
        features[generation].append(feature)
    return {
        "schema": MARKER_SCHEMA,
        "flashinfer_base": pins["flashinfer_base"]["commit"],
        "inference_source": pins["inference_source"]["commit"],
        "series": names,
        "series_sha256": series_digest(patch_dir, names),
        "features": features,
        "generation_dirs": dict(GENERATION_DIRS),
    }


def check_hashes(root: Path, expected: dict[str, str], what: str) -> list[str]:
    """Paths under `root` whose sha256 differs from `expected` (or are missing)."""
    bad = []
    for rel, want in sorted(expected.items()):
        path = root / rel
        if not path.is_file():
            bad.append(f"{what}: missing {rel}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != want:
            bad.append(f"{what}: {rel} differs")
    return bad


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _checkout(repository: str, commit: str, dest: Path, submodules: bool) -> None:
    if not (dest / ".git").is_dir():
        dest.mkdir(parents=True, exist_ok=True)
        _run(["git", "init", "-q"], cwd=dest)
        _run(["git", "remote", "add", "origin", repository], cwd=dest)
    _run(["git", "fetch", "--depth", "1", "origin", commit], cwd=dest)
    _run(["git", "checkout", "-q", "--force", "--detach", "FETCH_HEAD"], cwd=dest)
    _run(["git", "clean", "-qfdx"], cwd=dest)
    if submodules:
        _run(
            ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
            cwd=dest,
        )


def prepare_tree(workdir: Path, allow_base_drift: bool) -> Path:
    pins = json.loads((PATCH_DIR / "pins.json").read_text())
    manifest = json.loads((PATCH_DIR / "manifest.json").read_text())
    base = workdir / "flashinfer"
    source = workdir / "inference-source"
    base_pin, source_pin = pins["flashinfer_base"], pins["inference_source"]
    _checkout(base_pin["repository"], base_pin["commit"], base, submodules=True)
    _checkout(source_pin["repository"], source_pin["commit"], source, False)

    inference_dest = base / manifest["generations"]["inference"]["path"]
    if inference_dest.exists():
        raise SystemExit(f"{inference_dest} already exists in the FlashInfer base")
    shutil.copytree(source / source_pin["path"], inference_dest)

    problems = []
    for generation, entry in manifest["generations"].items():
        problems += check_hashes(
            base / entry["path"], entry["base_sha256"], f"{generation} base"
        )
    if problems and not allow_base_drift:
        raise SystemExit(
            "the pinned sources are not the ones the series was cut from:\n  "
            + "\n  ".join(problems)
        )
    for line in problems:
        print("warning:", line, file=sys.stderr)

    for name in read_series():
        patch = str(PATCH_DIR / name)
        _run(["git", "apply", "--check", patch], cwd=base)
        _run(["git", "apply", patch], cwd=base)

    problems = []
    for generation, entry in manifest["generations"].items():
        problems += check_hashes(
            base / entry["path"], entry["patched_sha256"], f"{generation} patched"
        )
    if problems and not allow_base_drift:
        raise SystemExit("patched sources differ:\n  " + "\n  ".join(problems))
    for line in problems:
        print("warning:", line, file=sys.stderr)

    marker = base / MEGAMOE_DIR / MARKER_NAME
    record = marker_record(PATCH_DIR, pins)
    record["verified"] = not problems
    marker.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    ensure_marker_packaged(base)
    return base


def ensure_marker_packaged(base: Path) -> None:
    """Add the marker to FlashInfer's setuptools package-data.

    FlashInfer packages with `include-package-data = false`, and its
    `next_cutedsl_megamoe` entry lists only `*.md` / `export_manifest.json`,
    so a marker written into the source tree would not reach the wheel (and
    vLLM would refuse the SM107 MegaMoE kernels at runtime)."""
    import re  # stdlib: this script runs on hosts without vLLM's `regex`

    pyproject = base / "pyproject.toml"
    text = pyproject.read_text()
    package = MEGAMOE_DIR.replace("/", ".")
    entry = re.search(
        rf'^"{re.escape(package)}"\s*=\s*\[(?P<items>[^\]]*)\]', text, flags=re.M
    )
    if entry is not None:
        if f'"{MARKER_NAME}"' in entry.group("items"):
            return
        items = entry.group("items").rstrip().rstrip(",")
        sep = ", " if items.strip() else ""
        text = (
            text[: entry.start("items")]
            + f'{items}{sep}"{MARKER_NAME}"'
            + text[entry.end("items") :]
        )
    else:
        section = re.search(
            r"^\[tool\.setuptools\.package-data\]\s*$", text, flags=re.M
        )
        if section is None:
            raise SystemExit(f"{pyproject} has no [tool.setuptools.package-data]")
        text = (
            text[: section.end()]
            + f'\n"{package}" = ["{MARKER_NAME}"]'
            + text[section.end() :]
        )
    pyproject.write_text(text)


def build_wheel(base: Path, wheel_dir: Path) -> Path:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    before = set(wheel_dir.glob("flashinfer_python-*.whl"))
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(wheel_dir),
            str(base),
        ]
    )
    built = sorted(set(wheel_dir.glob("flashinfer_python-*.whl")) - before)
    if len(built) != 1:
        raise SystemExit(f"expected one new flashinfer_python wheel, got {built}")
    wheel = built[0]
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    needed = [
        f"{MEGAMOE_DIR}/{MARKER_NAME}",
        f"{MEGAMOE_DIR}/src_a368/sources/__init__.py",
        f"{MEGAMOE_DIR}/src/sources/helpers/topk_reduce.py",
    ]
    missing = [n for n in needed if n not in names]
    if missing:
        raise SystemExit(f"{wheel.name} does not package {missing}")
    return wheel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("build/flashinfer-kimi-k3-megamoe"),
        help="checkout directory (reused across runs)",
    )
    parser.add_argument(
        "--wheel-dir", type=Path, default=Path("dist"), help="wheel output dir"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="check out, patch and verify the tree; do not build a wheel",
    )
    parser.add_argument(
        "--allow-base-drift",
        action="store_true",
        help="warn instead of failing when the pinned sources or the patched "
        "files differ from manifest.json (porting the series to a new base)",
    )
    args = parser.parse_args(argv)
    base = prepare_tree(args.workdir.resolve(), args.allow_base_drift)
    print(f"patched FlashInfer tree: {base}")
    if args.prepare_only:
        return 0
    wheel = build_wheel(base, args.wheel_dir.resolve())
    print(f"built {wheel}\ninstall with: pip install --no-deps {wheel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
