# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import patch

import pytest

from vllm.platforms.interface import Platform, PlatformEnum
from vllm.usage import usage_lib


@pytest.mark.parametrize("missing", [None, "name", "count"])
def test_torchtpu_usage(monkeypatch, tmp_path, missing):
    class TorchTPU(Platform):
        __module__ = "vllm_torchtpu.platforms.tpu_platform"
        _enum = PlatformEnum.OOT
        device_type = "tpu"

        @classmethod
        def get_device_name(cls, device_id=0):
            if missing == "name":
                raise RuntimeError("No device metadata")
            return "TPU v6e"

        @classmethod
        def device_count(cls):
            if missing == "count":
                raise RuntimeError("No chip count")
            return 4

    monkeypatch.setattr("vllm.platforms.current_platform", TorchTPU())
    path = tmp_path / "usage_stats.json"
    monkeypatch.setattr(usage_lib, "_USAGE_STATS_JSON_PATH", str(path))
    with patch("requests.Session.post"), patch("cpuinfo.get_cpu_info", return_value={}):
        usage_lib.UsageMessage()._report_usage_once(
            "TestModel", usage_lib.UsageContext.ENGINE_CONTEXT, {}
        )

    data = json.loads(path.read_text())
    assert data["gpu_type"] == ("TPU" if missing == "name" else "TPU v6e")
    assert data["gpu_count"] == (None if missing == "count" else 4)
    assert data["cuda_runtime"] == "vllm_torchtpu"
