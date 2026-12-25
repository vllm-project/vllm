# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for `CompileArtifactWarmupCache` root selection and bundling."""

import io
import json
import os
import tarfile
from unittest.mock import patch

import pytest

from vllm.preload.artifact_store import STORE_BACKENDS, artifact_key
from vllm.preload.warmup_cache import compiled as compiled_mod
from vllm.preload.warmup_cache.common import _bundle, _install
from vllm.preload.warmup_cache.compiled import (
    CompileArtifactWarmupCache,
    _cache_roots,
    _toolchain_factors,
)

_ALL_CACHE_ENVS = (
    "FLASHINFER_CUBIN_DIR",
    "FLASHINFER_WORKSPACE_BASE",
    "TRITON_CACHE_DIR",
    "DG_JIT_CACHE_DIR",
    "TILELANG_CACHE_DIR",
)


@pytest.fixture(autouse=True)
def _clear_compile_cache_envs(monkeypatch):
    for var in _ALL_CACHE_ENVS:
        monkeypatch.delenv(var, raising=False)


class _MemoryArtifactStore:
    name = "memory_compile_test"

    def __init__(self) -> None:
        self.artifacts: dict[str, bytes] = {}

    def get(self, key: str) -> bytes | None:
        return self.artifacts.get(key)

    def put(self, key: str, data: bytes) -> bool:
        if key in self.artifacts:
            return False
        self.artifacts[key] = data
        return True


def test_cache_roots_cuda_includes_triton_deepgemm_tilelang(tmp_path, monkeypatch):
    triton_dir = tmp_path / "triton"
    dg_dir = tmp_path / "deepgemm"
    tl_dir = tmp_path / "tilelang"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(triton_dir))
    monkeypatch.setenv("DG_JIT_CACHE_DIR", str(dg_dir))
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(tl_dir))

    with patch.object(compiled_mod.current_platform, "is_cuda", return_value=True):
        roots = _cache_roots()

    assert roots == {
        "triton-cache": triton_dir,
        "deepgemm-cache": dg_dir,
        "tilelang-cache": tl_dir,
    }


def test_cache_roots_rocm_excludes_cuda_only_roots(tmp_path, monkeypatch):
    triton_dir = tmp_path / "triton"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(triton_dir))
    monkeypatch.setenv("DG_JIT_CACHE_DIR", str(tmp_path / "deepgemm"))
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(tmp_path / "tilelang"))

    with patch.object(compiled_mod.current_platform, "is_cuda", return_value=False):
        roots = _cache_roots()

    assert roots == {"triton-cache": triton_dir}


def test_cache_roots_parses_multi_root_pathsep_env(tmp_path, monkeypatch):
    dg_rw, dg_ro = tmp_path / "dg_rw", tmp_path / "dg_ro"
    tl_rw, tl_ro = tmp_path / "tl_rw", tmp_path / "tl_ro"
    monkeypatch.setenv("DG_JIT_CACHE_DIR", f"{dg_rw}{os.pathsep}{dg_ro}")
    monkeypatch.setenv("TILELANG_CACHE_DIR", f"{tl_rw}{os.pathsep}{tl_ro}")

    with patch.object(compiled_mod.current_platform, "is_cuda", return_value=True):
        roots = _cache_roots()

    assert roots == {
        "deepgemm-cache": dg_rw,
        "tilelang-cache": tl_rw,
    }


@pytest.mark.parametrize(
    "bad_value",
    [f"{os.pathsep}/tmp/ro", f"/tmp/rw{os.pathsep}", f"/a{os.pathsep}{os.pathsep}/b"],
)
def test_cache_roots_skips_malformed_empty_pathsep_segment(monkeypatch, bad_value):
    monkeypatch.setenv("DG_JIT_CACHE_DIR", bad_value)
    monkeypatch.setenv("TILELANG_CACHE_DIR", bad_value)

    with patch.object(compiled_mod.current_platform, "is_cuda", return_value=True):
        roots = _cache_roots()

    assert roots == {}


def test_toolchain_factors_per_root_and_platform(tmp_path):
    assert _toolchain_factors({"flashinfer-cubins": tmp_path}) == []

    fake_versions = {
        "triton": "3.4.0",
        "amd_aiter": "0.1.5",
        "deep_gemm": "2.9.4",
        "tilelang": "0.1.16",
    }

    def _fake_version(pkg: str) -> str:
        return fake_versions[pkg]

    with (
        patch.object(compiled_mod, "_package_version", side_effect=_fake_version),
        patch.object(compiled_mod.current_platform, "is_rocm", return_value=True),
    ):
        assert _toolchain_factors({"triton-cache": tmp_path}) == ["3.4.0", "0.1.5"]

    with (
        patch.object(compiled_mod, "_package_version", side_effect=_fake_version),
        patch.object(compiled_mod.current_platform, "is_rocm", return_value=False),
        patch.object(compiled_mod.torch.version, "cuda", "12.9"),
        patch.object(compiled_mod, "VLLM_VERSION", "0.35.0"),
    ):
        assert _toolchain_factors(
            {
                "triton-cache": tmp_path,
                "deepgemm-cache": tmp_path,
                "tilelang-cache": tmp_path,
            }
        ) == [
            "3.4.0",
            "cuda=12.9",
            "vllm=0.35.0",
            "deep_gemm=2.9.4",
            "cuda=12.9",
            "tilelang=0.1.16",
            "cuda=12.9",
        ]


def test_bundle_skips_deepgemm_tmp_and_tilelang_staging_and_relocates_triton(tmp_path):
    src_triton = tmp_path / "src_triton"
    src_dg = tmp_path / "src_dg"
    src_tl = tmp_path / "src_tl"

    # Triton group referencing a CUDA .cubin with an absolute path.
    (src_triton / "abc").mkdir(parents=True)
    cubin = src_triton / "abc" / "k.cubin"
    cubin.write_bytes(b"triton-cubin")
    (src_triton / "abc" / "__grp__k.json").write_text(
        json.dumps({"child_paths": {"k.cubin": str(cubin)}})
    )

    # DeepGEMM committed entry plus nested tmp/<uuid>/ build scratch.
    (src_dg / "cache" / "gemm.deadbeef").mkdir(parents=True)
    (src_dg / "cache" / "gemm.deadbeef" / "kernel.cubin").write_bytes(b"dg-cubin")
    (src_dg / "cache" / "gemm.deadbeef" / ".committed").write_bytes(b"")
    (src_dg / "tmp" / "uuid-1234").mkdir(parents=True)
    (src_dg / "tmp" / "uuid-1234" / "kernel.cu").write_bytes(b"in-progress")

    # TileLang 0.1.16 published kernel + cuda-binaries plus .staging/ and tmp/.
    tl_ns = src_tl / "0.1.16" / "linux-x86_64"
    (tl_ns / "kernels" / "khash").mkdir(parents=True)
    (tl_ns / "kernels" / "khash" / "kernel_lib.so").write_bytes(b"tl-so")
    (tl_ns / "kernels" / "khash" / "manifest.json").write_text("{}")
    (tl_ns / ".staging" / "khash_99_abcd").mkdir(parents=True)
    (tl_ns / ".staging" / "khash_99_abcd" / "kernel_lib.so").write_bytes(b"partial")
    (src_tl / "0.1.16" / ".staging" / "cuda-binaries" / "bin1").mkdir(parents=True)
    (src_tl / "0.1.16" / ".staging" / "cuda-binaries" / "bin1" / "raw").write_bytes(
        b"partial-bin"
    )
    (src_tl / "0.1.12" / "tmp").mkdir(parents=True)
    (src_tl / "0.1.12" / "tmp" / "scratch.cu").write_bytes(b"old-tmp")

    bundle = _bundle(
        {
            "triton-cache": src_triton,
            "deepgemm-cache": src_dg,
            "tilelang-cache": src_tl,
        }
    )
    assert bundle is not None

    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:") as archive:
        names = set(archive.getnames())

    assert names == {
        "triton-cache/abc/k.cubin",
        "triton-cache/abc/__grp__k.json",
        "deepgemm-cache/cache/gemm.deadbeef/kernel.cubin",
        "deepgemm-cache/cache/gemm.deadbeef/.committed",
        "tilelang-cache/0.1.16/linux-x86_64/kernels/khash/kernel_lib.so",
        "tilelang-cache/0.1.16/linux-x86_64/kernels/khash/manifest.json",
    }

    dst_triton = tmp_path / "dst_triton"
    dst_dg = tmp_path / "dst_dg"
    dst_tl = tmp_path / "dst_tl"
    _install(
        bundle,
        {
            "triton-cache": dst_triton,
            "deepgemm-cache": dst_dg,
            "tilelang-cache": dst_tl,
        },
    )

    relocated = json.loads((dst_triton / "abc" / "__grp__k.json").read_text())
    assert relocated["child_paths"] == {"k.cubin": str(dst_triton / "abc" / "k.cubin")}
    assert (dst_dg / "cache" / "gemm.deadbeef" / "kernel.cubin").read_bytes() == (
        b"dg-cubin"
    )
    assert (
        dst_tl / "0.1.16" / "linux-x86_64" / "kernels" / "khash" / "kernel_lib.so"
    ).read_bytes() == b"tl-so"


def test_compile_artifact_cache_cuda_store_round_trip(tmp_path, monkeypatch):
    store = _MemoryArtifactStore()
    monkeypatch.setitem(STORE_BACKENDS, store.name, lambda: store)

    src_dg = tmp_path / "src_dg"
    src_tl = tmp_path / "src_tl"
    (src_dg / "cache" / "k1").mkdir(parents=True)
    (src_dg / "cache" / "k1" / "kernel.cubin").write_bytes(b"dg-bin")
    (src_tl / "0.1.16" / "kernels" / "t1").mkdir(parents=True)
    (src_tl / "0.1.16" / "kernels" / "t1" / "kernel_lib.so").write_bytes(b"tl-bin")

    monkeypatch.setenv("DG_JIT_CACHE_DIR", str(src_dg))
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(src_tl))
    key = artifact_key("compile_cache", "a" * 64, "bundle.tar")

    with patch.object(compiled_mod.current_platform, "is_cuda", return_value=True):
        source = CompileArtifactWarmupCache(store_names=[store.name])
        source.prepare(key)
        assert source.resolve({"version": 1}) is not None

        dst_dg = tmp_path / "dst_dg"
        dst_tl = tmp_path / "dst_tl"
        monkeypatch.setenv("DG_JIT_CACHE_DIR", str(dst_dg))
        monkeypatch.setenv("TILELANG_CACHE_DIR", str(dst_tl))
        target = CompileArtifactWarmupCache(store_names=[store.name])
        assert target.adopt_from_stores(key)

    assert (dst_dg / "cache" / "k1" / "kernel.cubin").read_bytes() == b"dg-bin"
    assert (dst_tl / "0.1.16" / "kernels" / "t1" / "kernel_lib.so").read_bytes() == (
        b"tl-bin"
    )
