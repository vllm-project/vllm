# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A host that hides AVX-512 from its CPU model must get kernels without it,
and hosts with different CPU features must not share cached kernels."""

import importlib
import platform

import pytest
import regex as re
import torch

import vllm.triton_utils
from vllm.triton_utils import tl, triton

compiler = pytest.importorskip("triton.backends.cpu.compiler")
llvm = compiler.cpu.llvm
host_features = llvm.get_cpu_features()


def _double(x):
    offsets = tl.arange(0, 1024)
    tl.store(x + offsets, tl.load(x + offsets) * 2)


@pytest.mark.skipif(
    platform.machine() != "x86_64"
    or not isinstance(host_features, set)
    or "avx512f" not in host_features,
    reason="Hiding AVX-512 needs an x86-64 host whose CPU has AVX-512F, and a "
    "triton-cpu without triton-lang/triton-cpu#350.",
)
def test_hidden_avx512_compiles_without_avx512(monkeypatch, tmp_path):
    monkeypatch.setattr(
        llvm,
        "get_cpu_features",
        lambda: {f for f in host_features if not f.startswith("avx512")},
    )
    # Importing vllm.triton_utils replaces these two; monkeypatch restores them.
    monkeypatch.setattr(llvm, "set_host_target", llvm.set_host_target)
    monkeypatch.setattr(compiler.CPUBackend, "hash", compiler.CPUBackend.hash)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))

    def compile_kernel():
        x = torch.empty(1024)
        return triton.jit(_double).warmup(x, grid=(1,))

    avx512 = re.compile(r"%zmm|%k[0-7]")
    stock = compile_kernel()
    assert avx512.search(stock.asm["asm"])
    importlib.reload(vllm.triton_utils)
    fixed = compile_kernel()
    assert not avx512.search(fixed.asm["asm"])
    assert fixed.hash != stock.hash


@pytest.mark.skipif(
    platform.machine() != "x86_64" or not isinstance(host_features, set),
    reason="Needs an x86-64 host and a triton-cpu without triton-lang/triton-cpu#350.",
)
def test_cache_key_includes_cpu_features(monkeypatch):
    monkeypatch.setattr(llvm, "set_host_target", llvm.set_host_target)
    monkeypatch.setattr(compiler.CPUBackend, "hash", compiler.CPUBackend.hash)
    importlib.reload(vllm.triton_utils)
    target = triton.runtime.driver.active.get_current_target()
    host = compiler.CPUBackend(target)
    other = compiler.CPUBackend(target)
    other.cpu_features = host.cpu_features - {"avx2"}
    assert host.hash() != other.hash()
