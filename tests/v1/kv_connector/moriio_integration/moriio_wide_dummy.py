# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Widen the dummy weight init for the MoRIIO dummy-weight P/D test.

The dummy loader fills float weights in +-1e-3, which keeps every activation so
small that outputs barely depend on the input, so a wrong KV prefix would go
unnoticed. The P/D test names `WideDummyWeights` as each server's
`--worker-extension-cls`. Workers import it before they load the model, which
re-registers the `dummy` load format in every worker process with a loader
that fills 16/32-bit float weights in +-`MORIIO_DUMMY_WEIGHT_RANGE`; 8-bit
weights and scales keep the default init. The format keeps the name `dummy`
so every config path that special-cases dummy weights still applies.

The test process itself never imports this module.
"""

import os

import torch

from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

_RANGE = float(os.environ["MORIIO_DUMMY_WEIGHT_RANGE"])


@register_model_loader("dummy")
class WideDummyModelLoader(DummyModelLoader):
    def _dummy_weight_kwargs(self, tensor: torch.Tensor) -> dict[str, float]:
        # Widen 16/32-bit float init; 8-bit weights and scales keep defaults.
        if tensor.is_floating_point() and torch.finfo(tensor.dtype).bits >= 16:
            return {"low": -_RANGE, "high": _RANGE}
        return {}


class WideDummyWeights:
    """Worker extension that only exists to import this module in workers."""
