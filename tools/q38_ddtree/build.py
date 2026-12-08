"""Build optional SM120 DDTree binaries from the included CUDA and Triton sources."""

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path

LEAF = Path("vllm/v1/worker/gpu/spec_decode/dflash2")
DYN = LEAF.parent / "tree_dyn.py"
SOURCES = Path(__file__).resolve().parent / "src"
SO = {
    "libq38_ddtree_kc6_guarded.so": ("ddtree.cu", "q38_ddtree_build_kc6_guarded", 8),
    "libq38_ddtree_v16_guarded.so": ("guard.cu", "q38_ddtree_v16_guarded", 16),
    "native_libs/libq38_kc4_widths_frozen_score.so": (
        "widths.cu",
        "q38_ddtree_build_width",
        16,
    ),
    "native_libs/libq38_kc4_v32_frozen_score.so": ("v32.cu", "q38_ddtree_build", 32),
}
REPAIRS = {
    "q38_hybrid_repair": "fused_kernel.py",
    "q38_v16_repair": "repair.py",
    "q38_async_v8": "strict_v8.py",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def cuda_text(blob):
    assert blob[:6] == b"\x7fELF\x02\x01"
    (off,) = struct.unpack_from("<Q", blob, 40)
    size, count, stridx = struct.unpack_from("<HHH", blob, 58)
    rows = [
        struct.unpack_from("<IIQQQQIIQQ", blob, off + j * size) for j in range(count)
    ]
    names = blob[rows[stridx][4] : rows[stridx][4] + rows[stridx][5]]
    result = {}
    for r in rows:
        name = names[r[0] :].split(b"\0", 1)[0].decode()
        if name.startswith(".text.") and r[5]:
            # NVCC includes a build-directory ID in anonymous-namespace symbol names.
            # Preserve the template signature and hash the entire executable section.
            name = re.sub(r"(_GLOBAL__N__)[a-f0-9]{8}_", r"\1_", name)
            assert name not in result, name
            result[name] = sha(blob[r[4] : r[4] + r[5]])
    return result


def device_hashes(path, cuobjdump):
    if path.suffix == ".cubin":
        return cuda_text(path.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [cuobjdump, "--extract-elf", "all", path],
            cwd=tmp,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        images = sorted(Path(tmp).glob("*.cubin"))
        assert images, path
        result = {
            f"{i}/{name}": digest
            for i, image in enumerate(images)
            for name, digest in cuda_text(image.read_bytes()).items()
        }
        assert result, path
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "checkout", type=Path, help="tree containing the FINAL tree_dyn.py"
    )
    parser.add_argument(
        "output",
        type=Path,
        help="empty staging root to receive package/vllm/... and a receipt",
    )
    parser.add_argument(
        "--nvcc", default=os.environ.get("NVCC") or shutil.which("nvcc")
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="optional sealed 10-file overlay to independently cross-check",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    assert not out.exists() or not any(out.iterdir()), f"nonempty output {out}"
    assert args.nvcc, "Set NVCC to a CUDA toolkit supporting sm_120a"
    nvcc = Path(args.nvcc).resolve()
    cuobjdump = nvcc.with_name("cuobjdump")
    source = args.checkout.resolve() / DYN
    assert (
        sha(source.read_bytes())
        == "2eb65d3d4ce7dcee0f3ac78951a5ee4e4c37d5d651b31572646d9b667d426d68"
    ), source
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "package" / LEAF
    (destination / "native_libs").mkdir(parents=True)
    for name, (cu, symbol, width) in SO.items():
        dst = destination / name
        subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "-gencode",
                "arch=compute_120a,code=sm_120a",
                "--shared",
                "--cudart=static",
                "-Xcompiler=-fPIC",
                cu,
                "-o",
                dst,
            ],
            cwd=SOURCES,
            check=True,
        )
        entry = getattr(ctypes.CDLL(str(dst)), symbol)
        entry.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * (
            10 if "guarded" in name else 9
        )
        entry.restype = ctypes.c_int
        assert entry(width, *([None] * (len(entry.argtypes) - 1))) == 1
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    shim = types.ModuleType("vllm.triton_utils")
    shim.tl, shim.triton = tl, triton
    sys.modules[shim.__name__] = shim
    module("vllm.v1.worker.gpu.spec_decode.tree_dyn", source)
    for name, file in REPAIRS.items():
        fn = getattr(module(Path(file).stem, SOURCES / file), name)
        typesig = [
            "*i32",
            "*i64",
            "*fp32",
            "*i64",
            "*i64",
            "*fp32",
            "*i32",
            "*i32",
            "*i32",
            "*i32",
            "*i64",
            "*i64",
            "*i32",
            "*i32",
            "*i32",
            "*i32",
        ]
        if name == "q38_async_v8":
            typesig = typesig[1:]
        ir = ASTSource(fn, dict(zip(fn.arg_names, typesig, strict=True)))
        k = triton.compile(
            ir,
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": 4, "num_stages": 3},
        )
        m = k.metadata
        assert m.num_ctas == 1 and m.num_warps == 4
        assert m.shared == (128 if name == "q38_v16_repair" else 64), (name, m.shared)
        assert not (m.global_scratch_size or m.profile_scratch_size or m.launch_pdl)
        (destination / (name + ".cubin")).write_bytes(k.asm["cubin"])
    hashes = {}
    records = {}
    qualified = json.loads(
        Path(__file__).with_name("reference-device-code.json").read_text()
    )
    for name in [*SO, *(n + ".cubin" for n in REPAIRS)]:
        path = destination / name
        actual = device_hashes(path, cuobjdump)
        assert actual and actual == qualified[name], (
            f"SM120 code differs from qualified release: {name}"
        )
        h = sha(path.read_bytes())
        hashes[Path(name).name] = h
        r = dict(sha256=h, size=path.stat().st_size, device_text=actual)
        if args.reference:
            ref = args.reference.resolve() / LEAF / name
            rh = sha(ref.read_bytes())
            r.update(
                sealed_sha256=rh,
                exact_elf=rh == h,
                device_text_matches=actual == device_hashes(ref, cuobjdump),
            )
            assert r["device_text_matches"], (name, r)
        records[name] = r
    (destination / "native_ddtree_build.json").write_text(
        json.dumps(hashes, indent=2) + "\n"
    )
    provenance = dict(
        toolkit=subprocess.check_output([nvcc, "--version"], text=True),
        triton=triton.__version__,
        artifacts=records,
        source_hashes={
            p.name: sha(p.read_bytes())
            for p in sorted(SOURCES.iterdir())
            if p.is_file() and p.suffix in (".cu", ".cuh", ".py")
        },
    )
    (out / "build-receipt.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for name, r in records.items():
        print(
            name,
            r["sha256"],
            "exact historical ELF",
            r.get("exact_elf"),
            "same CUDA text",
            r.get("device_text_matches"),
        )


if __name__ == "__main__":
    main()
