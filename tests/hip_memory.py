# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP memory query that runs in a spawned child process.

Keep the imports to torch only: the child re-imports this module, and pulling
in vLLM here would cost seconds on every memory check.
"""

import torch


def read_hip_memory_usage(devices: list[int]) -> dict[int, tuple[float, float]]:
    """Return device-wide used/total GiB for HIP logical device IDs."""
    torch.cuda.init()
    output: dict[int, tuple[float, float]] = {}
    for device in devices:
        free, total = torch.accelerator.get_memory_info(device)
        output[device] = ((total - free) / 2**30, total / 2**30)
    return output
