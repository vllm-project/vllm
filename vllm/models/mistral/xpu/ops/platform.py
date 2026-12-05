# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side switches of the Mistral XPU Triton kernels (`ops/`).

The choice between the autotuned launches (with their tensor-descriptor
paths, RFC https://github.com/vllm-project/vllm/issues/42545) and the fixed
pointer launches.
"""

import functools

import torch


@functools.cache
def use_kernel_autotune() -> bool:
    """Whether the kernels autotune their launch configs: always, unless
    `VLLM_BATCH_INVARIANT` is set. A timing-based pick can differ from run
    to run, so that mode runs the fixed launch configs (the first config of
    every tuned list)."""
    from vllm import envs

    return not envs.VLLM_BATCH_INVARIANT


def use_kernel_td(use_td: bool | None = None) -> bool:
    """Whether the kernels take their tensor-descriptor paths: on the
    autotuned launch path, where `use_tensor_descriptor(use_td)` holds
    (`VLLM_TRITON_USE_TD`; unset = on for XPU). Under `VLLM_BATCH_INVARIANT`
    every kernel runs its fixed pointer launch."""
    from vllm.triton_utils import use_tensor_descriptor

    return use_kernel_autotune() and use_tensor_descriptor(use_td)


def launch_path(
    use_td: bool | None, *tensors: torch.Tensor | None
) -> tuple[bool, bool]:
    """`(td, tuned)` of a launch of the fused eager kernels.

    `use_td=None` (the model): the autotuned launch (`use_kernel_autotune`),
    on the descriptor path where `use_kernel_td()` holds and every operand in
    `tensors` can back a descriptor. An explicit `use_td` (tests,
    benchmarks) pins that path and the fixed launch config, so both paths run
    the same launch.
    """
    if use_td is not None:
        if use_td:
            from vllm.triton_utils import tensor_descriptor_compatible

            assert tensor_descriptor_compatible(*tensors)
        return use_td, False
    from vllm.triton_utils import tensor_descriptor_compatible

    tuned = use_kernel_autotune()
    return tuned and use_kernel_td() and tensor_descriptor_compatible(*tensors), tuned


def td_opt_in(td: bool, use_td: bool | None) -> bool:
    """`td` of a `launch_path` whose descriptor path is opt-in: for the model
    (`use_td=None`) only with `VLLM_TRITON_USE_TD=1`. Used where the
    descriptor path measured slower than the pointer path on XPU; an explicit
    `use_td` (tests, benchmarks) still pins either path."""
    if use_td is not None:
        return td
    from vllm import envs

    return td and envs.VLLM_TRITON_USE_TD is True
