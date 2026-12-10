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
        "checkout", type=Path, help="vLLM checkout containing the DDTree kernels"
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
        help="optional local package/ directory to compare CUDA executable sections",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"output directory must be empty: {out}")
    if not args.nvcc:
        parser.error("Set NVCC to a CUDA toolkit supporting sm_120a")
    nvcc = Path(args.nvcc).resolve()
    cuobjdump = nvcc.with_name("cuobjdump")
    source = args.checkout.resolve() / DYN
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
        if entry(width, *([None] * (len(entry.argtypes) - 1))) != 1:
            raise ValueError(f"{symbol} accepted null inputs")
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
        if (
            m.num_ctas != 1
            or m.num_warps != 4
            or m.shared != (128 if name == "q38_v16_repair" else 64)
            or m.global_scratch_size
            or m.profile_scratch_size
            or m.launch_pdl
        ):
            raise ValueError(f"{name} requires a different launch configuration")
        (destination / (name + ".cubin")).write_bytes(k.asm["cubin"])
    hashes = {}
    records = {}
    for name in [*SO, *(n + ".cubin" for n in REPAIRS)]:
        path = destination / name
        actual = device_hashes(path, cuobjdump)
        if not actual:
            raise ValueError(f"No CUDA executable sections in {path}")
        if path.suffix == ".cubin" and f".text.{path.stem}" not in actual:
            raise ValueError(f"Missing kernel entry point {path.stem} in {path}")
        h = sha(path.read_bytes())
        hashes[Path(name).name] = h
        r = dict(sha256=h, size=path.stat().st_size, device_text=actual)
        if args.reference:
            ref = args.reference.resolve() / LEAF / name
            rh = sha(ref.read_bytes())
            r.update(
                reference_sha256=rh,
                exact_elf=rh == h,
                device_text_matches=actual == device_hashes(ref, cuobjdump),
            )
            if not r["device_text_matches"]:
                raise ValueError(f"CUDA executable sections differ from {ref}")
        records[name] = r
    sources = [
        source,
        *(p for p in sorted(SOURCES.iterdir()) if p.suffix in (".cu", ".cuh", ".py")),
    ]
    provenance = dict(
        toolkit=subprocess.check_output([nvcc, "--version"], text=True),
        triton=triton.__version__,
        artifacts=records,
        source_hashes={p.name: sha(p.read_bytes()) for p in sources},
    )
    (out / "build-receipt.json").write_text(json.dumps(provenance, indent=2) + "\n")
    manifest = destination / "native_ddtree_build.json"
    # Publish the runtime manifest only after all binaries have passed validation.
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(hashes, indent=2) + "\n")
    temporary.replace(manifest)
    print(f"Built and verified {len(records)} DDTree artifacts in {destination}")


if __name__ == "__main__":
    main()
