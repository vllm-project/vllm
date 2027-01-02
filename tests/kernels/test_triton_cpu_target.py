# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A host that hides AVX-512 from its CPU model must get kernels without it,
and hosts with different CPU features must not share cached kernels."""

import os
import platform
import subprocess
import sys
import textwrap

import pytest
import regex as re

from vllm.triton_utils import triton

compiler = pytest.importorskip("triton.backends.cpu.compiler")
host_features = compiler.cpu.llvm.get_cpu_features()

# Compiles a kernel on a host that hides AVX-512 and writes its assembly to argv[1].
# Imports vLLM first if argv[2] is "vllm".
COMPILE_SCRIPT = textwrap.dedent("""\
    import sys

    import torch
    import triton
    import triton.language as tl
    from triton._C.libtriton import cpu

    features = {f for f in cpu.llvm.get_cpu_features() if not f.startswith("avx512")}
    cpu.llvm.get_cpu_features = lambda: set(features)
    if sys.argv[2] == "vllm":
        import vllm.triton_utils


    @triton.jit
    def double(x):
        offsets = tl.arange(0, 1024)
        tl.store(x + offsets, tl.load(x + offsets) * 2)


    kernel = double.warmup(torch.empty(1024), grid=(1,))
    with open(sys.argv[1], "w") as f:
        f.write(kernel.asm["asm"])
""")


@pytest.mark.skipif(
    platform.machine() != "x86_64"
    or not isinstance(host_features, set)
    or "avx512f" not in host_features,
    reason="Hiding AVX-512 needs an x86-64 host whose CPU has AVX-512F, and a "
    "triton-cpu without triton-lang/triton-cpu#350.",
)
def test_hidden_avx512_compiles_without_avx512(tmp_path):
    """Importing vLLM removes AVX-512 and ignores a stock kernel in the cache."""
    script = tmp_path / "compile_kernel.py"
    script.write_text(COMPILE_SCRIPT)
    env = os.environ | {"TRITON_CACHE_DIR": str(tmp_path / "cache")}

    def uses_avx512(mode: str) -> bool:
        asm = tmp_path / f"{mode}.s"
        subprocess.run([sys.executable, script, asm, mode], env=env, check=True)
        return re.search(r"%zmm|%k[0-7]", asm.read_text()) is not None

    assert uses_avx512("stock")
    assert not uses_avx512("vllm")


@pytest.mark.skipif(platform.machine() != "x86_64", reason="Needs an x86-64 host.")
@pytest.mark.parametrize(
    ("with_avx2", "without_avx2"),
    [({"avx", "avx2"}, {"avx"}), ({"avx2": True}, {"avx2": False})],
    ids=["set", "dict"],
)
def test_cache_key_includes_cpu_features(with_avx2, without_avx2):
    target = triton.runtime.driver.active.get_current_target()
    host = compiler.CPUBackend(target)
    other = compiler.CPUBackend(target)
    host.cpu_features = with_avx2
    other.cpu_features = without_avx2
    assert host.hash() != other.hash()
