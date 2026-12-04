# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 FlyDSL Project Contributors

"""RDNA4 MXFP4 GEMM adapted from ROCm/FlyDSL PR 1374 (0556505ab587)."""

from importlib import import_module

from .config_selector import choose_config, rank_configurations

_TENSOR_API = (
    "PreparedMXFP4",
    "prepare_weights",
    "gemm",
    "get_device_capabilities",
    "get_warmup_keys",
    "compile_gemm",
)
__all__ = [*_TENSOR_API, "choose_config", "rank_configurations"]


def __getattr__(name):
    if name in _TENSOR_API:
        module = import_module(".entrypoint", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
