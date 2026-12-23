# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 with a shared decoder region.

The model lives in `.nvidia.model` (CUDA DSA module only) and is registered by its
module path, so the config hook can import `.common.layout` without pulling in the
CUDA model code.
"""
