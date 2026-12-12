# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""(EPLB pre-flight) hardened logical->physical lookup of the Kimi K3.1 SP decode ``route_stage`` (router top-k + MegaMoE staging in one launch,
``specialized_decode.cutedsl.moe.route_stage``) is bitwise the stock chain it
replaces: ``fused_grouped_topk`` on the FP32 router logits, the latent rounded to
BF16, then ``megamoe_rubin.staging.stage_inputs`` (NVFP4 and MXFP8 staging, padding
rows, dead rows, SF pad columns, tied scores, the route-error flag untouched).
One GPU, a few seconds."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("needs an sm_10x GPU", allow_module_level=True)

from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (  # noqa: E402
    fused_grouped_topk,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (  # noqa: E402
    eplb_map_to_physical_and_record,
)
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.staging import (  # noqa: E402
    stage_inputs,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import (  # noqa: E402
    route_stage,
)

E, TOPK, LATENT, CAP, SCALE = 896, 16, 3584, 128, 2.827


def _buffers(nvfp4, dev):
    vec = 16 if nvfp4 else 32
    g = torch.Generator(device=dev).manual_seed(7)
    x = torch.randint(0, 256, (CAP, LATENT // (2 if nvfp4 else 1)), generator=g,
                      device=dev, dtype=torch.uint8)  # fmt: skip
    sf = torch.randint(0, 256, (CAP, LATENT // vec + 4), generator=g, device=dev,
                       dtype=torch.uint8)  # fmt: skip
    idx = torch.randint(0, E, (CAP, TOPK), generator=g, device=dev, dtype=torch.int32)
    sw = torch.rand((CAP, TOPK), generator=g, device=dev)
    err = torch.zeros(2, dtype=torch.int64, device=dev)
    return [x, sf, idx, sw, err]



STICKY = 0x3F800000  # float 1.0 read as an expert id (seen on padded graph rows)


def _eplb_case(dev, n, slots, seed):
    torch.manual_seed(seed)
    y = torch.randn((n, E + LATENT), device=dev) * 3.0
    bias = (torch.randn(E, device=dev) * 0.1).float()
    phys = E * slots
    perm = torch.randperm(phys, device=dev)
    l2p = perm.view(E, slots).clone()
    return y, bias, phys, l2p


@pytest.mark.parametrize("unpadded_rows", [0, 40, 96])
def test_route_stage_eplb_hardened_map(unpadded_rows):
    """Hardened logical -> physical lookup (EPLB pre-flight): (a) a replica count
    past the map width (the sticky-flag value 0x3F800000) is clamped to the width,
    so the replica slot stays inside the map row: bitwise the stock chain with the
    count equal to the width; (b) an invalid physical id from the map (0x3F800000)
    is masked to -1 silently on padding rows (past the unpadded count) and flags the
    route error on real rows; valid rows stay bitwise."""
    dev, n, slots = torch.device("cuda"), 96, 4
    y, bias, phys, l2p = _eplb_case(dev, n, slots, 23 + unpadded_rows)
    rec = torch.tensor(True, device=dev)
    unpadded = torch.tensor(unpadded_rows, dtype=torch.int32, device=dev)

    # (a) replica counts corrupted past the map width on half the experts.
    reps_ok = torch.full((E,), slots, dtype=torch.int64, device=dev)
    reps_bad = reps_ok.clone()
    reps_bad[::2] = STICKY
    wts, ids = fused_grouped_topk(
        hidden_states=y[:, E:].to(torch.bfloat16),
        gating_output=y[:, :E].contiguous(),
        topk=TOPK,
        renormalize=True,
        e_score_correction_bias=bias,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        routed_scaling_factor=SCALE,
    )
    load_ref = torch.zeros(phys, dtype=torch.int32, device=dev)
    pids = eplb_map_to_physical_and_record(
        topk_ids=ids,
        expert_load_view=load_ref,
        logical_to_physical_map=l2p,
        logical_replica_count=reps_ok,
        record_enabled=rec,
        num_unpadded_tokens=unpadded,
    )
    ref = _buffers(True, dev)
    stage_inputs(
        y[:, E:].to(torch.bfloat16), pids, wts, *ref[:4], route_error=ref[4],
        quant_kind="nvfp4", num_experts=phys, input_norm_const=1.0, is_padding=None,
    )  # fmt: skip
    got = _buffers(True, dev)
    load = torch.zeros(phys, dtype=torch.int32, device=dev)
    route_stage._module().route_stage(
        y, E, bias, *got, None, phys, True, SCALE, True, 1.0, l2p, reps_bad, load,
        rec, unpadded,
    )  # fmt: skip
    torch.accelerator.synchronize()
    for name, a, b in zip(("x", "x_sf", "topk_idx", "topk_weights", "err"), got, ref):
        if a.dtype == torch.float32:
            a, b = a.view(torch.int32), b.view(torch.int32)
        assert torch.equal(a, b), name
    assert torch.equal(load, load_ref)

    # (b) every map entry of the experts row 0 selects replaced by the sticky id.
    l2p_bad = l2p.clone()
    hit = ids[0].long()
    l2p_bad[hit] = STICKY
    got = _buffers(True, dev)
    load = torch.zeros(phys, dtype=torch.int32, device=dev)
    route_stage._module().route_stage(
        y, E, bias, *got, None, phys, True, SCALE, True, 1.0, l2p_bad, reps_ok,
        load, rec, unpadded,
    )  # fmt: skip
    torch.accelerator.synchronize()
    sel = torch.isin(ids.long(), hit)  # routes that read a corrupted entry
    real = torch.arange(n, device=dev)[:, None] < unpadded_rows
    gi, ri = got[2], ref[2]
    # Corrupted routes are masked (-1, weight 0) everywhere; the rest bitwise.
    assert bool((gi[:n][sel] == -1).all())
    assert bool((got[3][:n][sel] == 0).all())
    assert torch.equal(gi[:n][~sel], ri[:n][~sel])
    assert torch.equal(gi[n:], ri[n:])
    assert torch.equal(got[3][:n][~sel].view(torch.int32), ref[3][:n][~sel].view(torch.int32))
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
    if bool((sel & real).any()):  # a real row read it: flagged with the id
        assert got[4].tolist() == [1, STICKY]
    else:  # padding rows only: silent
        assert got[4].tolist() == [0, 0]
    assert int(load.sum()) == int((~sel & real).sum())


def test_route_stage_eplb_is_padding_rows_never_read_map():
    """is_padding rows mask their routes before the lookup: a map that is entirely
    the sticky id is never read for them (no flag, routes -1)."""
    dev, n, slots = torch.device("cuda"), 32, 2
    y, bias, phys, l2p = _eplb_case(dev, n, slots, 5)
    pad = torch.ones(n, dtype=torch.bool, device=dev)
    reps = torch.full((E,), STICKY, dtype=torch.int64, device=dev)
    l2p_bad = torch.full_like(l2p, STICKY)
    got = _buffers(True, dev)
    load = torch.zeros(phys, dtype=torch.int32, device=dev)
    route_stage._module().route_stage(
        y, E, bias, *got, pad, phys, True, SCALE, True, 1.0, l2p_bad, reps, load,
        torch.tensor(True, device=dev), torch.tensor(n, dtype=torch.int32, device=dev),
    )  # fmt: skip
    torch.accelerator.synchronize()
    assert bool((got[2] == -1).all())
    assert got[4].tolist() == [0, 0]
    assert int(load.sum()) == 0
