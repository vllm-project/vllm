# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 GEMMs of long prefill chunks on the kernel of `persistent_gemm.py` (gfx950).

Off by default. With `VLLM_ROCM_PREFILL_BF16_PERSISTENT=1` the op
`rocm_unquantized_gemm` asks `try_gemm` first, and runs its other paths for every call
this module turns down.

The kernel is one persistent workgroup per CU that claims tiles of the output, so what
decides whether it wins is the number of tiles per CU, not the number of rows. Tile
size, CU count and operand checks come from the kernel's module and the device.

One compiled kernel serves every shape. The first eligible call compiles it: in a
server, the forward of `max_num_batched_tokens` rows that sizes the KV cache.
"""

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# Below this a call keeps its other path. MI350X, K from MIN_K to 19968, against hipBLASLt:
# 0.99x to 1.15x on all 17 shapes of a first sweep with 8.5 tiles per CU or more, slower on
# 13 of 16 with fewer than 6. Close to the limit it can still lose: 0.93x on 4993 rows of a
# 39936 x 6656 weight, which is 8.5 tiles per CU.
MIN_TILES_PER_CU = 8
# On a shorter K a tile's fixed cost, claiming it and storing it, weighs more.
MIN_K = 4096


def _stay_on_stock(error: Exception) -> None:
    global _kernel
    _kernel = None
    logger.warning(
        "VLLM_ROCM_PREFILL_BF16_PERSISTENT: the kernel did not load or run (%s: %s); "
        "its GEMMs stay on the other paths",
        type(error).__name__,
        error,
    )


try:
    from vllm.model_executor.kernels.linear.flydsl import persistent_gemm as _kernel
except Exception as error:  # noqa: BLE001 -- any failure -> the other paths
    _stay_on_stock(error)

_active_devices: set[int] = set()


def _jit_compile_disallowed() -> bool:
    """Avoid triggering runtime flyc.compile when --jit-monitor-mode=error is active."""
    try:
        from vllm.utils import jit_monitor

        return jit_monitor.is_active() and jit_monitor._mode == "error"
    except Exception:  # noqa: BLE001
        return False


def _is_eligible(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    if (
        not _kernel.supports(x, weight, bias)
        or x.shape[1] < MIN_K
        or x.device != weight.device
        # AITER marks a weight in its preshuffled layout this way.
        or getattr(weight, "is_shuffled", False)
        or envs.VLLM_BATCH_INVARIANT
    ):
        return False
    tile = _kernel.Tile()
    _, cus = _kernel._device_shape(x.device.index)
    tiles = -(-x.shape[0] // tile.m) * -(-weight.shape[0] // tile.n)
    return tiles >= MIN_TILES_PER_CU * cus


def try_gemm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | None:
    """`x @ weight.T`, or None where the op's other paths apply."""
    if _kernel is None:
        return None
    dev_idx = x.device.index
    if dev_idx in _active_devices:
        if not _is_eligible(x, weight, bias):
            return None
        return _kernel.bf16_prefill_gemm(x, weight)
    if not _is_eligible(x, weight, bias):
        return None
    if _jit_compile_disallowed():
        return None
    # Until the kernel has compiled and launched once on this device, a failure costs the gain only.
    try:
        out = _kernel.bf16_prefill_gemm(x, weight)
    except Exception as error:  # noqa: BLE001 -- any failure -> the other paths
        _stay_on_stock(error)
        return None
    _active_devices.add(dev_idx)
    return out
