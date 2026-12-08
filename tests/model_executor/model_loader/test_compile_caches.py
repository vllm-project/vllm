# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for peer compile-cache packing, security checks, and single-pack seed."""

import ctypes
import io
import os
import tarfile

import pytest

import vllm.preload.peer_weights.compile_caches as cc
from vllm.preload.transport import SeedConfig, SeedTransport

CACHE_VARS = (
    "VLLM_CACHE_ROOT",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "DG_JIT_CACHE_DIR",
    "TILELANG_CACHE_DIR",
    "FLASHINFER_WORKSPACE_BASE",
    "CUDA_CACHE_PATH",
    "CUTE_DSL_CACHE_DIR",
    "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "MINFER_FMHA_CACHE_DIR",
    "MM_SPARSE_ATTN_AOT_CACHE",
    "FLASHINFER_CUBIN_DIR",
)


def _node(monkeypatch: pytest.MonkeyPatch, root) -> None:
    monkeypatch.setenv("HOME", str(root / "home"))
    for var in CACHE_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(root / "vllm"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(root / "triton"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(root / "inductor"))
    monkeypatch.setenv("CUDA_CACHE_PATH", str(root / "nv"))


def _write(path, text: str, mtime: int = 1_700_000_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (mtime, mtime))


class _FakeMooncakeEngine:
    def __init__(self) -> None:
        self.registered: list[tuple[int, int]] = []
        self.unregistered: list[int] = []

    def batch_register_memory(self, ptrs, sizes):
        self.registered.extend(zip(ptrs, sizes))
        return 0

    def batch_unregister_memory(self, ptrs):
        self.unregistered.extend(ptrs)
        return 0

    def batch_transfer_sync_read(self, session, dsts, srcs, sizes):
        assert session == "mock-session"
        for d, s, n in zip(dsts, srcs, sizes):
            ctypes.memmove(d, s, n)
        return 0


def test_caches_pack_and_unpack_round_trip(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _node(monkeypatch, src)
    _write(src / "vllm" / "cute_dsl_aot" / "k1.bin", "aot")
    _write(src / "vllm" / "cute_dsl" / "k2.o", "cute")  # nested in VLLM_CACHE_ROOT
    _write(src / "triton" / "abc" / "kernel.cubin", "triton")
    _write(src / "triton" / "abc" / "kernel.lock", "lock")
    _write(src / "triton" / "abc" / "partial.tmp", "tmp")
    _write(src / "home" / ".cache" / "flashinfer" / "jit.so", "fi")
    _write(src / "home" / ".cache" / "torch_extensions" / "op" / "op.so", "ext")
    # Symlink must not be packed.
    os.symlink(src / "triton" / "abc" / "kernel.cubin", src / "triton" / "sym.cubin")

    names = dict(cc.cache_dirs())
    assert "CUTE_DSL_CACHE_DIR" not in names  # deduplicated under VLLM_CACHE_ROOT
    data, files = cc.pack_caches()
    assert files == 5

    _node(monkeypatch, dst)
    _write(dst / "triton" / "abc" / "kernel.cubin", "mine")
    added, nbytes = cc.unpack_caches(data)
    assert added == 4
    assert nbytes > 0
    assert (dst / "home" / ".cache" / "torch_extensions" / "op" / "op.so").exists()
    assert (dst / "vllm" / "cute_dsl_aot" / "k1.bin").read_text() == "aot"
    assert (dst / "vllm" / "cute_dsl" / "k2.o").read_text() == "cute"
    assert (dst / "home" / ".cache" / "flashinfer" / "jit.so").read_text() == "fi"
    # Existing files preserved, .lock/.tmp/symlink excluded, mtimes preserved.
    assert (dst / "triton" / "abc" / "kernel.cubin").read_text() == "mine"
    assert not (dst / "triton" / "abc" / "kernel.lock").exists()
    assert not (dst / "triton" / "abc" / "partial.tmp").exists()
    assert not (dst / "triton" / "sym.cubin").exists()
    assert (
        int(os.stat(dst / "vllm" / "cute_dsl_aot" / "k1.bin").st_mtime) == 1_700_000_000
    )
    assert not list(dst.rglob("*.tmp"))


def test_unpack_rejects_traversal_symlinks_and_oversized(tmp_path, monkeypatch):
    _node(monkeypatch, tmp_path / "dst")
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name in (
            "TRITON_CACHE_DIR/../../escaped",
            "TRITON_CACHE_DIR/sub/../../../escaped2",
            "NOT_A_CACHE/x",
            "/abs/file",
        ):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        # Symlink entry inside a known cache dir.
        sym = tarfile.TarInfo("TRITON_CACHE_DIR/link")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tar.addfile(sym)
        # Oversized file beyond limit.
        big = tarfile.TarInfo("TRITON_CACHE_DIR/big.bin")
        big.size = 200
        tar.addfile(big, io.BytesIO(b"a" * 200))
        # Valid small file.
        ok = tarfile.TarInfo("TRITON_CACHE_DIR/ok.bin")
        ok.size = 4
        tar.addfile(ok, io.BytesIO(b"good"))

    added, nbytes = cc.unpack_caches(
        out.getvalue(), max_file_bytes=64, max_pack_bytes=128
    )
    assert (added, nbytes) == (1, 4)
    assert not (tmp_path / "escaped").exists()
    assert not (tmp_path / "escaped2").exists()
    assert not (tmp_path / "dst" / "triton" / "link").exists()
    assert not (tmp_path / "dst" / "triton" / "big.bin").exists()
    assert (tmp_path / "dst" / "triton" / "ok.bin").read_bytes() == b"good"


@pytest.mark.parametrize("enabled", [False, True])
def test_seed_transport_answers_compile_caches(enabled):
    fake_engine = _FakeMooncakeEngine()
    seed = cc.CompileCacheSeed(
        enabled=enabled,
        engine_getter=lambda: (fake_engine, "sess:1"),
        pack_fn=lambda: (b"abc", 3),
    )
    try:
        with SeedTransport(
            [seed], SeedConfig(listen=("127.0.0.1", 0), token="t"), max_workers=4
        ) as server:
            addr = server.start_listener()
            assert addr is not None
            client = SeedTransport(seed_config=SeedConfig(source=addr, token="t"))
            reply = client.request({"kind": "compile_caches"})
            assert reply is not None
            if not enabled:
                assert reply["status"] == "miss"
            else:
                assert reply["status"] == "ok"
                assert reply["payload"]["files"] == 3
                assert reply["payload"]["session"] == "sess:1"
    finally:
        seed.close()


def test_compile_cache_seed_packs_once_and_unregisters_on_close():
    fake_engine = _FakeMooncakeEngine()
    pack_calls = 0

    def fake_pack():
        nonlocal pack_calls
        pack_calls += 1
        return (b"pack-bytes", 2)

    seed = cc.CompileCacheSeed(
        engine_getter=lambda: (fake_engine, "mock-session"),
        pack_fn=fake_pack,
    )
    try:
        r1 = seed.get_seed()
        r2 = seed.get_seed()
        assert r1 is not None and r1 == r2
        assert pack_calls == 1
        assert len(fake_engine.registered) == 1
        assert fake_engine.unregistered == []
    finally:
        seed.close()

    assert fake_engine.unregistered == [fake_engine.registered[0][0]]
    assert seed.get_seed() is None


def test_pull_caches_from_peer_end_to_end(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _node(monkeypatch, src)
    _write(src / "triton" / "k.cubin", "cubin-bytes")

    fake_engine = _FakeMooncakeEngine()
    seed = cc.CompileCacheSeed(
        engine_getter=lambda: (fake_engine, "mock-session"),
    )
    with SeedTransport(
        [seed], SeedConfig(listen=("127.0.0.1", 0), token="sec"), max_workers=4
    ) as server:
        # Prime pack while pointed at src, then switch env to dst before pull.
        assert seed.get_seed() is not None
        _node(monkeypatch, dst)
        addr = server.start_listener()
        assert addr is not None
        host, port = addr
        summary = cc.pull_caches_from_peer(
            host,
            port,
            token="sec",
            engine_getter=lambda: (fake_engine, "mock-session"),
        )
        assert "1 files" in summary
        assert (dst / "triton" / "k.cubin").read_text() == "cubin-bytes"
    seed.close()


def test_pack_caches_respects_max_pack_bytes_including_tar_overhead(
    tmp_path, monkeypatch
):
    src = tmp_path / "src"
    _node(monkeypatch, src)
    # 10 files x 2 KiB = 20 KiB raw payloads, plus PAX headers & padding > 20 KiB.
    for i in range(10):
        _write(src / "triton" / f"k{i:02d}.cubin", "a" * 2048)

    limit = 20480  # 20 KiB (2 * tarfile.RECORDSIZE)
    data, files = cc.pack_caches(max_pack_bytes=limit)
    assert len(data) <= limit
    assert 0 < files < 10
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        assert len(tar.getmembers()) == files
