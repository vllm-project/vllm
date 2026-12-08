# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode import tree_dyn
from vllm.v1.worker.gpu.spec_decode.dflash2.fused_ddtree import FusedV8Tree


def buffers(device):
    rows = 3
    ws = tree_dyn.DynamicTreeWorkspace(rows, 8, 7, 2, 6, 1, torch.bfloat16, device)
    cix = torch.zeros_like(ws.par)
    topo = SimpleNamespace(
        **{
            name: torch.full(shape, -9, dtype=torch.int32, device=device)
            for name, shape in {
                "parent": (rows, 8),
                "depth": (rows, 8),
                "anc": (rows, 8, 8),
                "children": (rows, 8, 7),
            }.items()
        }
    )
    draft = torch.full((rows, 7), -9, dtype=torch.int64, device=device)
    return ws, cix, topo, draft


def test_fused_tree_cpu_falls_back(monkeypatch):
    monkeypatch.setenv("Q38_FUSED_DDTREE", "1")
    ws, cix, _, _ = buffers("cpu")
    ids = torch.zeros(3, 7, 16, dtype=torch.int64)
    scores = torch.zeros(3, 7, 16, 16)
    assert FusedV8Tree.for_model(ws, ids, scores, cix) is None


@pytest.mark.parametrize("case", ["finite", "tie"])
def test_all_five_tables(case, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 with the optional single-CTA image")
    monkeypatch.setenv("Q38_FUSED_DDTREE", "1")
    generator = torch.Generator().manual_seed(6)
    ids = torch.randint(0, 10000, (3, 7, 16), generator=generator).cuda()
    scores = torch.randn(3, 7, 16, 16, generator=generator).cuda()
    if case == "tie":
        scores.zero_()
    slot = torch.tensor([2], dtype=torch.int64, device="cuda")
    old, new = buffers("cuda"), buffers("cuda")
    tree_dyn.ddtree_build(old[0], 1, ids, scores, slot, old[1])
    tree_dyn.dyn_select(old[0], 1, old[2], old[3])
    fused = FusedV8Tree.for_model(new[0], ids, scores, new[1])
    if fused is None:
        pytest.skip("Build the optional single-CTA image to compare tree outputs")
    assert not fused.try_build(2, ids, scores, slot, new[2], new[3])
    assert fused.try_build(1, ids, scores, slot, new[2], new[3])
    for name in ("parent", "depth", "anc", "children"):
        assert torch.equal(getattr(old[2], name), getattr(new[2], name))
        assert torch.all(getattr(new[2], name)[:2] == -9)
    assert torch.equal(old[3], new[3])
    assert torch.all(new[3][1:] == -9)
