# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


try:
    from vllm_jax.platforms import TpuPlatform  # noqa: F401
except ImportError:
    try:
        from tpu_inference.platforms import TpuPlatform  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "vllm_jax not found, please install vllm-jax-core to run vLLM on TPU"
        ) from e
