# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers of the Inkling2 XPU-only tests; the shared suites in
`tests/models/inkling2/` run on XPU too and hold the shared references
(attention, conv state) and tiny configs."""

import json
from typing import Any

import torch

DEVICE = "xpu"


def device_graph():
    """An XPU graph and the context manager that captures it."""
    graph = torch.xpu.XPUGraph()
    return graph, torch.xpu.graph(graph)


# The dequant references of `tests/models/inkling2/test_moe.py`, which skips XPU
# at module level. e2m1 values of the 16 FP4 codes.
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def dequant_nvfp4(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 `[..., K]` of packed e2m1 `values` `[..., K / 2]` (low nibble
    first) times their e4m3 block `scales` `[..., K / 16]`."""
    lut = torch.tensor(E2M1, device=values.device)
    v = torch.stack([lut[(values & 0xF).long()], lut[(values >> 4).long()]], -1)
    return v.flatten(-2) * scales.float().repeat_interleave(16, -1)


def dequant_mxfp8(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 `[..., K]` of e4m3 `values` times their e8m0 block `scales`
    `[..., K / 32]` (uint8)."""
    exp2 = torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    return values.float() * exp2


def write_config(path, config: dict[str, Any]) -> str:
    """Write `config` as the `config.json` of model directory `path`."""
    (path / "config.json").write_text(json.dumps(config))
    return str(path)
