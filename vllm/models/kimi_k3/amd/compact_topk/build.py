# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Manually build the optional gfx950 selector against amd-aiter 0.1.29.post1."""

import argparse
import hashlib
import importlib.util
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _source_dir() -> Path:
    spec = importlib.util.find_spec("aiter")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install amd-aiter 0.1.29.post1 with its kernel sources")
    src = Path(spec.origin).parents[1] / "aiter_meta" / "csrc"
    for line in (ROOT / "aiter.sha256").read_text().splitlines():
        digest, name = line.split()
        path = src / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise RuntimeError(f"Expected amd-aiter 0.1.29.post1 source at {path}")
    return src


def _generate(src: Path, tmp: Path) -> None:
    # Preserve AITER's license notices and use its original exact phase C,
    # including the full-row fallback on candidate overflow or undershoot.
    # AITER's LDS scan writers and readers alias across threads (ROCm/aiter
    # issue 10087). Strip the restrict qualifier on those pointers only.
    sampled = tmp / "topk_sampled"
    sampled.mkdir()
    for path in (src / "include/topk_sampled").glob("*.hpp"):
        header = path.read_text().replace("__restrict__ s_scan", "s_scan")
        if path.name == "topk_common.hip.hpp":
            # The TP8 shard owns one full causal row, always starting at 0.
            old = "const int s = starts[row];"
            if header.count(old) != 1:
                raise RuntimeError("Unsupported AITER RowExtents implementation")
            header = header.replace(old, "const int s = 0;")
        if path.name == "topk_generalize.hip.hpp":
            # Keep the normal entry point and also inline the final selector
            # into a single-CTA publisher. Preserve the exact rescan paths.
            sig = "__global__ PHASE_C_OCCUPANCY void\nphase_c_select_contig("
            if header.count(sig) != 1:
                raise RuntimeError("Unsupported AITER phase C signature")
            start = header.rindex("template <", 0, header.index(sig))
            body = header[start:].replace(
                sig, "__device__ __forceinline__ void\nk31_select_lds("
            )
            # A one-row publisher can now run in any physical block. Its
            # dynamic LDS also holds 64-bit records and 128-bit stores.
            if body.count("blockIdx.x") != 1:
                raise RuntimeError("Unsupported AITER phase C row index")
            body = body.replace("blockIdx.x", "0")
            dynamic = "extern __shared__ uint32_t s_dyn[];"
            aligned = "extern __shared__ __align__(16) uint32_t s_dyn[];"
            if body.count(dynamic) != 1:
                raise RuntimeError("Unsupported AITER phase C shared memory")
            header = header.replace(dynamic, aligned)
            body = body.replace(dynamic, aligned)
            header += "\n" + body
        (sampled / path.name).write_text(header)

    # Only the exact final selector and its helpers are needed. The pilot
    # and compaction kernels are implemented directly in compact.hip.
    text = (src / "kernels/topk_per_row_sampled_kernels.cu").read_text()
    kernels, marker, _ = text.partition(
        '#include "topk_sampled/topk_generalize.hip.hpp"'
    )
    if not marker:
        raise RuntimeError("Unsupported AITER sampled selector")
    kernels = kernels.replace("__restrict__ s_scan", "s_scan")
    (tmp / "exact.hpp").write_text(kernels + marker + "\n")


def inline_path() -> Path:
    """A bitcode artifact belongs to the exact sources used to build it."""
    digest = hashlib.sha256()
    for name in ("build.py", "compact.hip", "inline.hip.hpp", "aiter.sha256"):
        digest.update((ROOT / name).read_bytes())
    return ROOT / f"_inline_{digest.hexdigest()[:16]}.bc"


def _build_inline(src: Path, tmp: Path) -> None:
    # Only the inline variant borrows the caller's LDS. Leave the global
    # entry and the normal shared library's AITER code unchanged.
    header = tmp / "topk_sampled/topk_generalize.hip.hpp"
    prefix, sep, body = header.read_text().partition("k31_select_lds(")
    last = "const uint32_t* __restrict__ threshold)"
    dynamic = "extern __shared__ __align__(16) uint32_t s_dyn[];"
    if not sep or body.count(last) != 1 or body.count(dynamic) != 1:
        raise RuntimeError("Unsupported AITER phase C shared memory")
    body = body.replace(last, last[:-1] + ", uint32_t* s_dyn)")
    header.write_text(prefix + sep + body.replace(dynamic, ""))
    output = inline_path()
    bitcode = tmp / output.name
    subprocess.run(
        [
            "hipcc",
            "--offload-device-only",
            "--offload-arch=gfx950",
            "-std=c++20",
            "-O3",
            "-emit-llvm",
            "-fgpu-rdc",
            "-DK31_INLINE_PAIR4",
            f"-I{tmp}",
            f"-I{src / 'include'}",
            str(ROOT / "compact.hip"),
            "-c",
            "-o",
            str(bitcode),
        ],
        check=True,
    )
    bitcode.replace(output)
    print(f"Built {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inline", action="store_true", help="also build K2 bitcode")
    args = parser.parse_args()
    src = _source_dir()
    output = ROOT / "_gfx950.so"
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        tmp = Path(directory)
        _generate(src, tmp)
        lib = tmp / output.name
        subprocess.run(
            [
                "hipcc",
                "--offload-arch=gfx950",
                "-std=c++20",
                "-O3",
                "-fPIC",
                "-shared",
                f"-I{tmp}",
                f"-I{src / 'include'}",
                str(ROOT / "compact.hip"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        if args.inline:
            _build_inline(src, tmp)
        lib.replace(output)
    print(f"Built {output}")


if __name__ == "__main__":
    main()
