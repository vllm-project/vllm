# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read the GPU's %globaltimer clock (ns) from a stream.

KV offload uses it instead of CUDA event timing under NVIDIA Confidential
Computing, where cudaEventElapsedTime is unreliable.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _globaltimer_kernel(out_ptr):
    # The asm needs an operand to take its shape from.
    x = tl.load(out_ptr)
    t = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;",
        "=l,l",
        [x],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )
    tl.store(out_ptr, t)


def record_globaltimer(out: torch.Tensor) -> None:
    """Enqueue a write of %globaltimer (ns) into `out`, a one-element int64
    GPU tensor, on the current stream."""
    _globaltimer_kernel[(1,)](out)
