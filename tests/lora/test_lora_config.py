# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import LoRAConfig, ParallelConfig
from vllm.lora.dp_manager import resolve_dp_lora_mode


@pytest.mark.parametrize(
    "dp_size,runtime_updates,max_cpu_loras,match",
    [
        (2, "0", 1, None),
        (4, "0", 1, None),
        (8, "0", 1, None),
        (2, "1", 1, "VLLM_ALLOW_RUNTIME_LORA_UPDATING=0"),
        (2, "0", 2, "max_cpu_loras == max_loras"),
    ],
)
def test_static_dp_lora_config(
    monkeypatch, dp_size, runtime_updates, max_cpu_loras, match
):
    monkeypatch.setenv("VLLM_ALLOW_RUNTIME_LORA_UPDATING", runtime_updates)
    lora_config = LoRAConfig(max_loras=1, max_cpu_loras=max_cpu_loras)
    parallel_config = ParallelConfig(data_parallel_size=dp_size, is_moe_model=True)
    if match is not None:
        with pytest.raises(ValueError, match=match):
            lora_config.verify_with_parallel_config(parallel_config)
    else:
        assert resolve_dp_lora_mode(lora_config, parallel_config) == "static"
        lora_config.verify_with_parallel_config(parallel_config)
