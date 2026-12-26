# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.compilation.caching import (
    _capture_triton_side_table,
    _restore_triton_side_table,
)
from vllm.utils.torch_utils import is_torch_equal_or_newer

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None

try:
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
except Exception:
    kernel_side_table = None

requires_torch_2_11 = pytest.mark.skipif(
    not is_torch_equal_or_newer("2.11.0"),
    reason="torch gained Triton side-table serialization helpers in 2.11",
)
requires_triton = pytest.mark.skipif(
    triton is None or kernel_side_table is None,
    reason="requires Triton and the torch kernel side table",
)

if triton is not None:

    @triton.jit
    def _side_table_test_kernel(x_ptr, n, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n), mask=offs < n)

    @triton.autotune(configs=[triton.Config({"BLOCK": 16})], key=[])
    @triton.jit
    def _autotuned_test_kernel(x_ptr, n, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n), mask=offs < n)

    @triton.heuristics({"BLOCK": lambda _args: 16})
    @triton.jit
    def _heuristics_test_kernel(x_ptr, n, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n), mask=offs < n)

else:
    _side_table_test_kernel = None
    _autotuned_test_kernel = None
    _heuristics_test_kernel = None


@pytest.fixture
def isolated_side_table():
    assert kernel_side_table is not None
    saved_kernels = dict(kernel_side_table.id_to_kernel)
    saved_ids = dict(kernel_side_table.kernel_to_id)
    saved_args = dict(kernel_side_table.constant_args)
    kernel_side_table.reset_table()
    try:
        yield kernel_side_table
    finally:
        kernel_side_table.id_to_kernel = saved_kernels
        kernel_side_table.kernel_to_id = saved_ids
        kernel_side_table.constant_args = saved_args


def test_restore_noop_for_legacy_artifact():
    # Artifacts saved before side-table bundling carry no keys.
    _restore_triton_side_table({})


@requires_torch_2_11
def test_capture_skips_unserializable_kernel(isolated_side_table):
    isolated_side_table.id_to_kernel[0] = object()

    kernels, constant_args, ok = _capture_triton_side_table()

    assert not ok
    assert kernels == {}
    assert constant_args == {}


@requires_torch_2_11
@requires_triton
def test_capture_restore_roundtrip(isolated_side_table):
    kernel = _side_table_test_kernel
    isolated_side_table.id_to_kernel[0] = kernel
    isolated_side_table.kernel_to_id[kernel] = 0

    kernels, constant_args, ok = _capture_triton_side_table()
    assert ok

    isolated_side_table.reset_table()
    _restore_triton_side_table(
        {
            "_vllm_triton_kernels": kernels,
            "_vllm_triton_constant_args": constant_args,
        }
    )

    assert isolated_side_table.id_to_kernel[0] is kernel


@requires_torch_2_11
@requires_triton
def test_capture_restore_preserves_autotuner(isolated_side_table):
    from triton.runtime.autotuner import Autotuner

    kernel = _autotuned_test_kernel
    assert isinstance(kernel, Autotuner)
    isolated_side_table.id_to_kernel[0] = kernel
    isolated_side_table.kernel_to_id[kernel] = 0

    kernels, constant_args, ok = _capture_triton_side_table()
    assert ok

    isolated_side_table.reset_table()
    _restore_triton_side_table(
        {
            "_vllm_triton_kernels": kernels,
            "_vllm_triton_constant_args": constant_args,
        }
    )

    restored = isolated_side_table.id_to_kernel[0]
    assert restored is kernel
    assert isinstance(restored, Autotuner)


@requires_torch_2_11
@requires_triton
def test_capture_restore_unwraps_heuristics_to_jitfunction(isolated_side_table):
    from triton.runtime.autotuner import Heuristics
    from triton.runtime.jit import JITFunction

    kernel = _heuristics_test_kernel
    assert isinstance(kernel, Heuristics)
    jit_kernel = kernel.fn
    assert isinstance(jit_kernel, JITFunction)
    isolated_side_table.id_to_kernel[0] = kernel
    isolated_side_table.kernel_to_id[kernel] = 0

    kernels, constant_args, ok = _capture_triton_side_table()
    assert ok

    isolated_side_table.reset_table()
    _restore_triton_side_table(
        {
            "_vllm_triton_kernels": kernels,
            "_vllm_triton_constant_args": constant_args,
        }
    )

    restored = isolated_side_table.id_to_kernel[0]
    assert restored is jit_kernel
    assert isinstance(restored, JITFunction)
