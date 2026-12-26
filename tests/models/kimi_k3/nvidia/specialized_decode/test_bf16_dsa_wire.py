# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-device checks for the DSA recipient, including mailbox reuse."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("size,rows", [(8, 60), (8, 66), (16, 24), (16, 32)])
def test_native_query_receiver(size, rows):
    _check_receiver(size, rows, False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("rows", [42, 48, 54, 60, 72, 78, 96, 128, 192, 256])
def test_direct_query_receiver(rows):
    _check_receiver(8, rows, True)


def _check_receiver(size, rows, direct):
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("GB300 only")
    pytest.importorskip("cutlass.cute")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.wire_wait import (
        prepare_wire,
    )

    # Cover exactly the logical heads, leave the 32 padded heads and any
    # inactive tokens unchanged, including on a second use of each parity.
    cap = max(96, rows) if direct else max(64, rows + 1)
    shape = (2, cap, 128, 576)
    wire = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    local = torch.zeros(shape, dtype=torch.uint8, device="cuda")
    box = SimpleNamespace(
        q_wire=wire,
        q=local,
        heads=96 // size,
        size=size,
        cap=cap,
        q_heads=128,
        rank=size - 1,
    )
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    launch = [
        prepare_wire(box, i, rows, box.heads, True, scale, full=direct) for i in (0, 1)
    ]
    data = torch.tensor(
        [0.0, -0.0, 1.0625, 1.1875, -1.0625, -1.1875, 512.0, -512.0],
        device="cuda",
        dtype=torch.bfloat16,
    ).repeat(72)
    for i in (0, 1, 0, 1):
        data = data.roll(1)
        local.fill_(0x42)
        wire.zero_()
        wire[i, :rows, :96] = data
        launch[i]()
        ref = data.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        assert (local[i, :rows, :96] == ref).all()
        assert (local[i, :rows, 96:] == 0x42).all()
        assert (local[i, rows:] == 0x42).all()
        assert (local[1 - i] == 0x42).all()
        assert (wire[i, :rows, :96].view(torch.uint8) == 0xFF).all()
        assert (wire[i, :rows, 96:] == 0).all()
        assert (wire[i, rows:] == 0).all()
        assert (wire[1 - i] == 0).all()
