# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build and conditionally repair a V16/KC4 DDTree on the submitting CUDA stream."""

from vllm.v1.worker.gpu.spec_decode.dflash2.hybrid_ddtree import GuardedDDTree


class DeviceGuardV16(GuardedDDTree):
    workspace_shape = (16, 7, 4, 4, 100)
    enable_env = "Q38_V16_DEVICE_DDTREE"
    library_name = "libq38_ddtree_v16_guarded.so"
    guard_symbol = "q38_ddtree_v16_guarded"
    repair_symbol = "q38_v16_repair"
    arena_words = 928
    repair_offsets = (128, 1024, 1536, 2048, 2560, 3072, 3584)
    repair_shared_bytes = 128
