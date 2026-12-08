# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PRQ2 as one Mamba2 in_proj slice group (needs per-slice in_proj, #68464)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import vllm.model_executor.layers.mamba.mamba_mixer2 as mamba_mixer2
import vllm.model_executor.layers.quantization.modelopt_prq as prq
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    MambaMixer2,
    mamba2_in_proj_groups,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptLinearMethod,
    ModelOptMixedPrecisionConfig,
)

MIXER = "model.layers.1.mixer"


def test_prq_z_proj_and_nvfp4_x_b_c_dt_proj(monkeypatch):
    monkeypatch.setattr(prq, "_require_prq_b12x", lambda codec: None)
    monkeypatch.setattr(
        prq, "get_b12x_blockscaled", lambda: SimpleNamespace(is_supported=lambda: True)
    )
    nvfp4 = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    f"{MIXER}.z_proj": {"quant_algo": "PRQ2", "group_size": 128},
                    **{f"{MIXER}.{s}_proj": nvfp4 for s in ("x", "B", "C", "dt")},
                },
            }
        }
    )
    groups = mamba2_in_proj_groups(config, MIXER)
    assert groups == [("z",), ("x", "B", "C", "dt")]

    # The mixer's own group builder registers the NVFP4 group; the linear layers
    # are stubbed to the quant method the config gives their prefix.
    def linear(*args, quant_config, prefix, **kwargs):
        method = quant_config.get_quant_method(MagicMock(spec=LinearBase), prefix)
        return SimpleNamespace(quant_method=method)

    monkeypatch.setattr(mamba_mixer2, "ColumnParallelLinear", linear)
    monkeypatch.setattr(mamba_mixer2, "MergedColumnParallelLinear", linear)
    mixer = SimpleNamespace()
    for group in groups:
        MambaMixer2._make_group(
            mixer, group, 128, [128] * len(group), False, config, MIXER
        )
    assert isinstance(mixer.z_proj.quant_method, prq.ModelOptPrqLinearMethod)
    assert isinstance(mixer.x_B_C_dt_proj.quant_method, ModelOptLinearMethod)
    assert mixer.x_B_C_dt_proj.requires_shared_weight_global_scale
