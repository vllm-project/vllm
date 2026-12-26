# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx942 wide-tile prefill routed MoE of DeepSeek-V4.1-Flash
(`vllm/models/deepseek_v41/amd/largestep/prefill_ws.py`), one GPU, one TP
rank's share, against the float64 reference of the large-step tests.

x and h are quantized to FP8 with one scale a row (the large-step block uses
one a 32 values), so the bound is that block's: measured 4.65e-2 on MI325X
(TP4, 1K to 16K rows, 25 Nov 2026).

    pytest -s tests/kernels/models/amd/test_dsv41_prefill_ws_moe.py
"""

import pytest
import torch

from tests.kernels.models.amd import dsv41_largestep_reference as R
from tests.kernels.models.amd.test_dsv41_largestep_moe import (
    BLOCK_RTOL,
    ROW_FACTOR,
    _Experts,
    _flydsl,
    _plain_weights,
    _rel,
    _routing,
    _worst_row,
    needs_gfx942,
)

E, TOPK, HID = R.EXPERTS, R.TOPK, R.HIDDEN
TPS = [pytest.param(8, id="TP8-inter288"), pytest.param(4, id="TP4-inter576")]


def _block(tp, rows, seed, routing, max_rows=None):
    _flydsl()
    from vllm.models.deepseek_v41.amd.largestep.prefill_ws import PrefillWsMoE
    from vllm.models.deepseek_v41.amd.mono.weights942 import moe_copies

    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(seed)
    inter = 2304 // tp
    w13, w13_s, w2, w2_s = _plain_weights(inter, dev, g)
    copies = moe_copies(w13.clone(), w13_s, w2.clone(), w2_s, inter)
    block = PrefillWsMoE(_Experts(copies), tp, max_rows or rows, dev)
    x = (torch.randn(rows, HID, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    topk = _routing(routing, rows, g, dev)
    tw = torch.rand(rows, TOPK, generator=g, device=dev) * 0.5
    return block, (w13, w13_s, w2, w2_s, inter), x, topk, tw


@needs_gfx942
@pytest.mark.parametrize("tp", TPS)
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1024, id="M1024-min"),
        pytest.param(3000, id="M3000-not-tile-aligned"),
    ],
)
@pytest.mark.parametrize(
    "routing",
    [pytest.param("uniform", id="uniform"), pytest.param("skewed", id="skewed")],
)
def test_prefill_block_matches_fp64_reference(tp: int, rows: int, routing: str):
    block, (w13, w13_s, w2, w2_s, inter), x, topk, tw = _block(
        tp, rows, rows + tp, routing
    )
    got = block(x, topk, tw).clone()
    # A launcher still holding None recompiles on every eager prefill step.
    for name in ("sort", "qx", "s1", "qh", "s2", "combine"):
        assert getattr(block, name)._cf is not None
    want = R.routed_fp64(x, w13, w13_s, w2, w2_s, topk, tw, inter)
    err, row = _rel(got, want), _worst_row(got, want)
    print(f"TP{tp} {rows} {routing}: relative L2 {err:.3e}, worst row {row:.3e}")
    assert err < BLOCK_RTOL, f"relative L2 {err:.3e}"
    assert row < ROW_FACTOR * BLOCK_RTOL, f"worst row {row:.3e}"


@needs_gfx942
def test_tile_sort_lists_every_pick_once():
    """Every valid pick in exactly one tile of its expert, slots filled from
    0, -1 past count, padding picks (expert -1) left out."""
    block, _, x, topk, tw = _block(4, 2048, 7, "skewed")
    topk = topk.clone()
    topk[-5:] = -1  # CUDA graph padding rows
    b = block.scratch
    b.ctr.zero_()
    ids = topk.to(torch.int32).contiguous()
    block.sort(
        ids.data_ptr(),
        ids.numel(),
        b.ctr.data_ptr(),
        b.tbase.data_ptr(),
        b.table.data_ptr(),
        b.count.data_ptr(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    n = int(b.count[0])
    tab = b.table[:n].cpu()
    flat = ids.reshape(-1).cpu()
    seen = torch.zeros(flat.numel(), dtype=torch.int32)
    for t in range(n):
        e, cnt = int(tab[t, 0]), int(tab[t, 2])
        assert 1 <= cnt <= 128
        picks = tab[t, 4 : 4 + cnt]
        assert bool((tab[t, 4 + cnt :] == -1).all())
        assert bool((flat[picks.long()] == e).all())
        seen[picks.long()] += 1
    valid = flat >= 0
    assert bool((seen[valid] == 1).all()) and bool((seen[~valid] == 0).all())


@needs_gfx942
def test_padding_rows_change_nothing():
    """Rows whose picks are all -1 change no other row's output."""
    block, _, x, topk, tw = _block(4, 1536, 11, "uniform", max_rows=2048)
    ref = block(x, topk, tw).clone()
    xp = torch.cat([x, x[:64]])
    tp_ = torch.cat([topk, torch.full_like(topk[:64], -1)])
    twp = torch.cat([tw, tw[:64]])
    got = block(xp, tp_, twp)[: x.shape[0]]
    assert torch.equal(got, ref)


@needs_gfx942
def test_second_build_with_more_rows():
    """A block built for more rows after one for fewer rows (as two shapes in
    one process) must not reuse the first build's tile-sort LDS size."""
    _block(4, 1024, 3, "uniform")[0]
    block, (w13, w13_s, w2, w2_s, inter), x, topk, tw = _block(4, 3000, 3004, "skewed")
    got = block(x, topk, tw).clone()
    want = R.routed_fp64(x, w13, w13_s, w2, w2_s, topk, tw, inter)
    assert _rel(got, want) < BLOCK_RTOL


def test_folded_w13_codes_refuse_the_prefill_hook(monkeypatch):
    """A fold-encoded w13 mono copy (vllm#74922's TP8 fast build adds FOLD_TAIL
    code columns) is refused: `plain_w13_codes` is False and `build_hook`
    returns None so vLLM's MoE runs instead of this kernel reading folded
    weights. The check is the code width only, so it holds whichever of the
    two PRs lands first."""
    from types import SimpleNamespace

    from vllm.models.deepseek_v41.amd.largestep import prefill_ws

    w13 = torch.zeros(1, 2 * 576, HID // 2, dtype=torch.uint8)
    plain = torch.zeros(1, 2 * 576, HID // 32, dtype=torch.uint8)
    folded = torch.zeros(1, 2 * 576, HID // 32 + 4, dtype=torch.uint8)
    assert prefill_ws.plain_w13_codes(w13, plain)
    assert not prefill_ws.plain_w13_codes(w13, folded)

    monkeypatch.setattr(prefill_ws, "enabled", lambda: True)

    def layer_with(codes):
        experts = SimpleNamespace(mono942=(w13, codes))
        ffn = SimpleNamespace(experts=SimpleNamespace(routed_experts=experts))
        return SimpleNamespace(ffn=ffn)

    assert prefill_ws.build_hook(layer_with(folded), 4, torch.device("cpu")) is None
    # merged vllm#74922 form: codes keep the plain width and the fold bases are a
    # fifth element of mono942; build_hook must refuse it too.
    assert (
        prefill_ws.build_hook(
            SimpleNamespace(
                ffn=SimpleNamespace(
                    experts=SimpleNamespace(
                        routed_experts=SimpleNamespace(
                            mono942=(
                                w13,
                                plain,
                                plain,
                                plain,
                                torch.zeros(1, 2, 2, dtype=torch.uint8),
                            )
                        )
                    )
                )
            ),
            4,
            torch.device("cpu"),
        )
        is None
    )
    # a plain 4-tuple passes the guard and reaches the hook constructor
    assert prefill_ws.plain_w13_mono_copy((w13, plain, plain, plain))
    assert not prefill_ws.plain_w13_mono_copy(
        (w13, plain, plain, plain, torch.zeros(1, 2, 2, dtype=torch.uint8))
    )
    monkeypatch.setattr(prefill_ws, "PrefillWsHook", lambda *a, **k: "HOOK")
    assert prefill_ws.build_hook(layer_with(plain), 4, torch.device("cpu")) == "HOOK"
    # the merged vllm#74922 fold_copy output is refused as well (when the head has it)
    from vllm.models.deepseek_v41.amd.mono import weights942

    if hasattr(weights942, "fold_copy"):
        e, rows, kc = 1, 16, 16
        w = torch.zeros(e, rows, kc * 16, dtype=torch.uint8)
        c = torch.full((e, rows, kc), 127, dtype=torch.uint8)
        fw, fc, bases = weights942.fold_copy(w, c)
        ex = SimpleNamespace(mono942=(fw, fc, fw, fc, bases))
        ff = SimpleNamespace(experts=SimpleNamespace(routed_experts=ex))
        assert (
            prefill_ws.build_hook(SimpleNamespace(ffn=ff), 4, torch.device("cpu"))
            is None
        )
        assert not prefill_ws.plain_w13_mono_copy(ex.mono942)
