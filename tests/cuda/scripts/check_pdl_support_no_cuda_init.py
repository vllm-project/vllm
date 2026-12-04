#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that querying PDL support does not initialize CUDA.

Model modules query it at import time, including in the API server process.
"""

import os
import sys

for key in ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]:
    os.environ.pop(key, None)

import torch  # noqa: E402

from vllm.platforms import current_platform  # noqa: E402

if current_platform.is_cuda():
    from vllm.platforms.cuda import NvmlCudaPlatform

    if not isinstance(current_platform, NvmlCudaPlatform):
        sys.exit(0)  # Skip: without NVML the capability query needs CUDA

current_platform.is_arch_support_pdl()

assert not torch.cuda.is_initialized(), (
    f"is_arch_support_pdl() initialized CUDA on {current_platform}"
)
print("OK")
