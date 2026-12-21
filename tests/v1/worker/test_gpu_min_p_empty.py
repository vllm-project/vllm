# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA or XPU required for Model Runner V2 min-p tests",
        allow_module_level=True,
    )

from vllm.v1.worker.gpu.sample import min_p as min_p_module
from vllm.v1.worker.gpu.sample.min_p import apply_min_p

DEVICE = torch.device(current_platform.device_type)
NUM_TOKENS = 4
VOCAB_SIZE = 1024


class _RecordingKernel:
    def __init__(self):
        self.grids = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.grids.append(tuple(grid))

        return launch


def _record_launches(monkeypatch, logits, expanded_idx_mapping, min_p):
    kernel = _RecordingKernel()
    monkeypatch.setattr(min_p_module, "_min_p_kernel", kernel)
    apply_min_p(logits, expanded_idx_mapping, min_p)
    return kernel.grids


def test_apply_min_p_empty_inputs_skip_launch(monkeypatch):
    """Zero-sized arguments must return before launching _min_p_kernel."""
    logits = torch.randn(NUM_TOKENS, VOCAB_SIZE, dtype=torch.float32, device=DEVICE)
    mapping = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=DEVICE)
    min_p = torch.tensor([0.2, 0.5], dtype=torch.float32, device=DEVICE)
    empty_cases = [
        (
            torch.empty(0, VOCAB_SIZE, dtype=torch.float32, device=DEVICE),
            torch.empty(0, dtype=torch.int64, device=DEVICE),
            min_p,
        ),
        (
            torch.empty(NUM_TOKENS, 0, dtype=torch.float32, device=DEVICE),
            mapping,
            min_p,
        ),
        (
            logits.clone(),
            torch.empty(0, dtype=torch.int64, device=DEVICE),
            min_p,
        ),
        (
            logits.clone(),
            mapping,
            torch.empty(0, dtype=torch.float32, device=DEVICE),
        ),
    ]
    for logits_arg, mapping_arg, min_p_arg in empty_cases:
        before = logits_arg.clone()
        grids = _record_launches(monkeypatch, logits_arg, mapping_arg, min_p_arg)
        assert grids == []
        assert torch.equal(logits_arg, before)

    # Non-empty inputs still launch once with the token grid.
    grids = _record_launches(monkeypatch, logits, mapping, min_p)
    assert grids == [(NUM_TOKENS,)]
