# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import sys

import pytest


def test_tpu_platform_missing_packages_raises_helpful_error(monkeypatch):
    """Importing the TPU platform without vllm_jax/tpu_inference fails fast.

    Previously the missing imports were only logged and the module was left
    without TpuPlatform, so platform resolution later failed with a
    confusing AttributeError. Now the import itself raises an ImportError
    pointing at the missing package.
    """
    monkeypatch.setitem(sys.modules, "vllm_jax", None)
    monkeypatch.setitem(sys.modules, "vllm_jax.platforms", None)
    monkeypatch.setitem(sys.modules, "tpu_inference", None)
    monkeypatch.setitem(sys.modules, "tpu_inference.platforms", None)
    sys.modules.pop("vllm.platforms.tpu", None)
    with pytest.raises(ImportError, match="vllm_jax not found"):
        importlib.import_module("vllm.platforms.tpu")
