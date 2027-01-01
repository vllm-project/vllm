# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The vendor switch in `common/mtp.py`: ROCm's specialized decode runs MTP as the
target's verify steps and has no draft executor, so there the draft layer's config is
None and the NVIDIA runtime is never imported. Off ROCm the draft layer takes the
NVIDIA runtime's config."""

import importlib
import sys

import pytest

import vllm.models.glm5next.common.mtp as glm_mtp
from vllm.config import VllmConfig

NVIDIA_RUNTIME = "vllm.models.glm5next.nvidia.specialized_decode.runtime"


@pytest.fixture
def load(monkeypatch):
    """`common/mtp.py` imported on ROCm (True) or off it (False)."""

    def _load(rocm):
        monkeypatch.setattr(glm_mtp.current_platform, "is_rocm", lambda: rocm)
        return importlib.reload(glm_mtp)

    yield _load
    monkeypatch.undo()
    importlib.reload(glm_mtp)


def test_rocm_draft_config_is_none_and_imports_no_nvidia_runtime(load, monkeypatch):
    vllm_config = VllmConfig()
    monkeypatch.delitem(sys.modules, NVIDIA_RUNTIME, raising=False)
    mtp = load(True)
    assert mtp.specialized_decode_config(vllm_config) is None
    assert NVIDIA_RUNTIME not in sys.modules


def test_off_rocm_the_draft_config_is_nvidias(load):
    mtp = load(False)
    runtime = importlib.import_module(NVIDIA_RUNTIME)
    assert mtp.specialized_decode_config is runtime.specialized_decode_config
