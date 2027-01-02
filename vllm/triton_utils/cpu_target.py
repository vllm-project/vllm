# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep triton-cpu kernels free of AVX-512 on x86 hosts without AVX-512F.

triton-cpu 3.8.0 targets the host CPU by name only. A guest whose CPU model
implies AVX-512 (e.g. `skylake-avx512`) while the hypervisor hides it gets
AVX-512 kernels that die with SIGILL; triton-lang/triton-cpu#350 fixes this.
The kernel cache is keyed by `platform.machine()` alone, so hosts that share a
cache directory load each other's kernels; triton-lang/triton-cpu#354 fixes this.
Delete this file once requirements/cpu.txt pins a triton-cpu release with both.
"""

import functools
import platform
import warnings


@functools.cache
def install() -> None:
    if platform.machine() != "x86_64":
        return
    from triton._C.libtriton import cpu
    from triton.backends.cpu.compiler import CPUBackend

    stock_hash = CPUBackend.hash

    def hash_with_features(self) -> str:
        features = self.cpu_features
        # A set of the enabled features, or with triton-cpu#350 a dict of name to
        # enabled.
        if isinstance(features, dict):
            features = {name for name, enabled in features.items() if enabled}
        return f"{stock_hash(self)}-{','.join(sorted(features))}"

    CPUBackend.hash = functools.lru_cache(hash_with_features)

    features = cpu.llvm.get_cpu_features()
    # triton-cpu#350 disables the features that the host lacks itself.
    if isinstance(features, dict) or "avx512f" in features:
        return

    set_host_target = cpu.llvm.set_host_target

    def set_host_target_without_avx512(module) -> None:
        set_host_target(module)
        with warnings.catch_warnings():
            # nanobind warns once per process when it creates this iterator type.
            warnings.filterwarnings(
                "ignore", "builtin type iterator", DeprecationWarning
            )
            functions = list(module.get_functions())
        for function in functions:
            if not function.is_declaration():
                function.add_fn_target_feature("-avx512f")

    cpu.llvm.set_host_target = set_host_target_without_avx512
