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


def test_dual_norm_output_goes_to_the_group_that_needs_it(monkeypatch):
    """With the real group builder (z_proj PRQ2, x/B/C/dt NVFP4 W4A16): a dual
    norm output reaches the PRQ group, which flags needs_unquantized_rows after
    loading; the other group reads the unquantized rows."""
    import torch

    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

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
    seen = {}

    class Linear(torch.nn.Module):
        def __init__(self, input_size, output_sizes, *, quant_config, prefix, **kw):
            super().__init__()
            self.prefix = prefix
            self.width = (
                sum(output_sizes) if isinstance(output_sizes, list) else (output_sizes)
            )
            self.quant_method = quant_config.get_quant_method(
                MagicMock(spec=LinearBase), prefix
            )
            if isinstance(self.quant_method, prq.ModelOptPrqLinearMethod):
                # As process_weights_after_loading with mm_nvfp4_input.
                self.needs_unquantized_rows = True
                self.input_quant_key_for_step = lambda: kNvfp4Dynamic

        def forward(self, x):
            seen[self.prefix.rsplit(".", 1)[-1]] = x
            rows = x.orig_shape[0] if isinstance(x, QuantizedActivation) else len(x)
            return torch.zeros(rows, self.width), None

    monkeypatch.setattr(mamba_mixer2, "ColumnParallelLinear", Linear)
    monkeypatch.setattr(mamba_mixer2, "MergedColumnParallelLinear", Linear)
    mixer = SimpleNamespace(in_proj_groups=mamba2_in_proj_groups(config, MIXER))
    sizes = {"z": 2, "x": 2, "B": 1, "C": 1, "dt": 1}
    mixer._in_proj_local_sizes = sizes
    for group in mixer.in_proj_groups:
        MambaMixer2._make_group(
            mixer, group, 32, [sizes[n] for n in group], False, config, MIXER
        )
    y = torch.randn(3, 32)
    qa = QuantizedActivation(
        torch.zeros(3, 16, dtype=torch.uint8),
        torch.zeros(128, 4),
        y.dtype,
        y.shape,
        kNvfp4Dynamic,
        unquantized=y,
    )
    assert MambaMixer2.in_proj_linears(mixer) == [mixer.z_proj, mixer.x_B_C_dt_proj]
    gate, ssm_in = MambaMixer2._project_in(mixer, qa)
    assert seen["z_proj"] is qa and seen["x_B_C_dt_proj"] is y
    assert gate.shape == (3, 2) and ssm_in.shape == (3, 5)
