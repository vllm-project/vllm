# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

LOCAL = 14


def _layer():
    def data(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")

    folded = {
        "w13": (data(LOCAL, 6144, 1792), data(LOCAL, 56, 6144).transpose(1, 2)),
        "w2": (data(LOCAL, 3584, 1536), data(LOCAL, 48, 3584).transpose(1, 2)),
    }
    return SimpleNamespace(
        num_local_experts=LOCAL,
        hidden_size=3584,
        intermediate_size=3072,
        x_static_scale=1,
        w2_input_scale=torch.ones(896, device="cuda"),
        w13_weight_scale_2=torch.rand(LOCAL, device="cuda").expand(2, -1).clone(),
        w2_weight_scale_2=torch.rand(LOCAL, device="cuda"),
        _k31_fold_weights=lambda key, compressed: folded[key],
    )


@pytest.mark.parametrize("kw", [256, 512])
def test_refill_matches_convert(kw):
    from vllm.k31_genphase.genphase_weights import convert, refill

    layer, moved = _layer(), [0, 5, 13]
    out = convert(layer, kw=kw)
    for key in ("w13", "w2"):
        for tensor in layer._k31_fold_weights(key, True):
            tensor[moved] = tensor[moved].flip(0) ^ 0x5A
        alpha = getattr(layer, key + "_weight_scale_2")
        alpha[..., moved] = alpha[..., moved].flip(-1)
    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        refill(layer, out, kw, moved)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    expected = convert(layer, kw=kw)
    assert all(torch.equal(out[name], expected[name]) for name in expected)
