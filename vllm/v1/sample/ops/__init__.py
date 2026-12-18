# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def get_triton_topk_topp_backend():
    """Return the platform's Triton filter module."""
    from vllm.platforms import current_platform

    if current_platform.is_xpu():
        from vllm.v1.sample.ops import topk_topp_triton_xpu

        return topk_topp_triton_xpu

    from vllm.v1.sample.ops import topk_topp_triton

    return topk_topp_triton
