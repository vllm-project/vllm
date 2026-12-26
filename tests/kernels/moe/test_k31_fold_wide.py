# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 FOLD-W: the fold / staged-launch width gates of DeepGemmMegaMoEExperts, without a GPU.

Fold launches above 32 EP ranks by default when M1 is engaged (K31_FOLD_WIDE=0 opts out); wide split staging
requires an explicit hybrid shape decision plus the matching header."""

import importlib
import types

import pytest


def _experts(mod, ranks, m1=True):
    e = object.__new__(mod.DeepGemmMegaMoEExperts)
    group = types.SimpleNamespace(size=lambda: ranks)
    e.get_symm_buffer = lambda: types.SimpleNamespace(group=group)
    e.k31_m1_enabled = lambda: m1
    e.max_num_tokens = 64
    e._k31_fold_ok = None
    return e


@pytest.mark.parametrize("env", [None, "1", "0"])
@pytest.mark.parametrize("ranks", [8, 32, 48, 64, 72])
def test_fold_width_gate(monkeypatch, env, ranks):
    wide = env != "0"
    if env is None:
        monkeypatch.delenv("K31_FOLD_WIDE", raising=False)
    else:
        monkeypatch.setenv("K31_FOLD_WIDE", env)
    import vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe as mod

    mod = importlib.reload(mod)
    from vllm.model_executor.layers.fused_moe import k31_fold, k31_predispatch

    monkeypatch.setattr(k31_predispatch, "header_supports_fold", lambda: True)
    monkeypatch.setattr(k31_predispatch, "header_supports_px", lambda: True)
    monkeypatch.setattr(k31_fold, "tp_groups_are_ep_blocks", lambda g, tp: True)
    e = _experts(mod, ranks)
    assert e.k31_fold_enabled(8) == (ranks <= 32 or wide)
    assert e.k31_fold_enabled(8, 4) == (ranks <= 32 or wide)
    if ranks > 32:
        # staged launches decline before touching any tensor
        assert e.k31_px(None, None, None) is False
        assert e.k31_px_split_route(None, None, 0, 0) is False
    # no M1 -> no fold at any width
    e2 = _experts(mod, ranks, m1=False)
    assert e2.k31_fold_enabled(8) is False


def test_wide_px_requires_decode_header(monkeypatch):
    import vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe as mod
    from vllm.model_executor.layers.fused_moe import k31_predispatch

    for key in mod._K31_K9E_KNOBS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(k31_predispatch, "header_supports_px", lambda: True)
    monkeypatch.setattr(k31_predispatch, "header_supports_two_warp_px", lambda: False)
    experts = _experts(mod, 48)
    assert not experts.k31_wide_px_available()
    assert not experts.k31_px_split_route(None, None, 96, 448, wide=True)
    monkeypatch.setattr(k31_predispatch, "header_supports_two_warp_px", lambda: True)
    assert experts.k31_wide_px_available()
    assert not experts.k31_px_split_route(None, None, 96, 448)
    assert not experts.k31_px_split_route(None, None, 96, 512, wide=True)
    assert not _experts(mod, 72).k31_px_split_route(None, None, 96, 448, wide=True)
    monkeypatch.setenv("DG_K31_K9_HEADER", "1")
    assert not experts.k31_wide_px_available()


@pytest.mark.parametrize(
    "q,ep,expected",
    [
        (8, 48, (8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128)),
        (6, 48, (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96)),
        (7, 48, ()),
        (8, 64, ()),
    ],
)
@pytest.mark.parametrize("cap", (96, 128))
def test_hybrid_fold_widths(monkeypatch, q, ep, expected, cap):
    import torch

    import vllm.distributed as distributed
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    ns = types.SimpleNamespace
    group = ns(world_size=ep, device_group=object())
    monkeypatch.setattr(distributed, "get_ep_group", lambda: group)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    monkeypatch.setattr(hybrid, "_PXS", True)
    monkeypatch.setattr(hybrid, "_gb300_hybrid", lambda rt, sizes: ep // 8 in sizes)
    monkeypatch.setattr(
        torch.ops, "_moe_C", ns(k31_packed_topk=object(), k31_packed_topk_16=object())
    )
    from vllm.model_executor.layers.fused_moe import k31_predispatch

    monkeypatch.setattr(k31_predispatch, "header_supports_ep48_fold", lambda: True)
    monkeypatch.setattr(k31_predispatch, "header_supports_ep48_small_fold", lambda: True)
    rt = ns(tp=8, dcp=8, q=q, device="cpu", wide=range(1, cap + 1))
    expected = tuple(row for row in expected if row <= cap)
    pc = ns(data_parallel_size=ep // 8)
    modules = {
        i: ns(
            e4_rows=tuple(r for r in hybrid._EP48_E4_ROWS.get(q, ()) if r in expected),
            wide_px_rows=(),
            prefetch_rows=(),
            peer_scale_rows=(),
            packed_route_rows=(),
            fold_flags={},
            wide_tag_rows=(),
            mx=True,
            m1=True,
            sk_down=ns(kernels=range(1, 17)),
            fold=ns(part=448, chunks=range(1, 17), tags=object()),
            moe=ns(
                experts=ns(
                    k31_wide_px_available=lambda: True, weight_format=ns(name="nvfp4")
                )
            ),
        )
        for i in range(92)
    }
    # A single peer can veto a width without disabling the others.
    from vllm.model_executor.layers.fused_moe import k31_fold

    monkeypatch.setattr(k31_fold, "inline_norm_level", lambda layers, device: 2)
    monkeypatch.setattr(k31_fold, "pack_norm", lambda experts, fold: object())
    legacy_fold = False
    legacy_norm = False
    veto_norm = False
    veto = False
    veto_header = False

    def agree(flags, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        if veto:
            flags[0] = 0
        if legacy_norm:
            flags[-2] = 1
        if veto_norm:
            flags[-2] = 0
        if legacy_fold:
            flags[-1] = 2 if q == 6 else 1
        if veto_header:
            flags[-1] = 0

    monkeypatch.setattr(torch.distributed, "all_reduce", agree)
    hybrid._prepare_wide_fold(rt, modules, pc)
    assert all(m.wide_px_rows == expected for m in modules.values())
    tags = {
        (6, 48): (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 84, 90, 96),
        (8, 48): (8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128),
    }.get((q, ep), ())
    tags = tuple(row for row in tags if row <= cap)
    assert all(m.wide_tag_rows == tags for m in modules.values())
    packed = {
        (6, 48): (78, 90, 96),
        (8, 48): (72, 80, 88, 96, 104, 112, 120, 128),
    }.get((q, ep), ())
    packed = tuple(row for row in packed if row <= cap)
    assert all(m.packed_route_rows == packed for m in modules.values())
    assert hybrid._EP48_E4_ROWS[8] == tuple(range(32, 129, 8))
    choices = (
        {48: 3, 72: 3, 80: 8, 88: 3, 96: 3, 104: 3, 112: 3, 120: 3, 128: 3}
        if (q, ep) == (8, 48)
        else {}
    )
    assert hybrid._EP48_E4_ROWS[6] == (24, 36, 42, 48, 54, 60, 66, 72, 84, 90, 96)
    if (q, ep) == (6, 48):
        choices = {r: 3 for r in (6, 12, 18, 24, 30, 36, 42, 48, 66, 72, 84, 90, 96)}
    if (q, ep) == (8, 48):
        choices.update(dict.fromkeys((8, 16, 24, 32, 40, 56, 64), 3))
    flags = {r: v for r, v in choices.items() if r in expected}
    assert all(m.fold_flags == flags for m in modules.values())
    if (q, ep) == (6, 48):
        legacy_fold = True
        hybrid._prepare_wide_fold(rt, modules, pc)
        old_flags = {r: v for r, v in flags.items() if r not in (6, 12, 18, 24, 30, 36)}
        assert all(m.fold_flags == old_flags for m in modules.values())
        legacy_fold = False
        hybrid._prepare_wide_fold(rt, modules, pc)
    peers = (72, 80) if (q, ep) == (8, 48) else ()
    assert all(
        m.peer_scale_rows == tuple(r for r in peers if r in expected)
        for m in modules.values()
    )
    if (q, ep) == (8, 48):
        enabled = tuple(r for r in (80, 88) if r in expected)
        for m in modules.values():
            assert m.inline_norm_rows == enabled
            assert (m.fold_payload is not None) == bool(enabled)
        legacy_fold = True
        hybrid._prepare_wide_fold(rt, modules, pc)
        old_flags = {r: v for r, v in flags.items() if r not in (8, 16, 24, 32, 40)}
        assert all(m.fold_flags == old_flags for m in modules.values())
        legacy_fold = False
        legacy_norm = True
        hybrid._prepare_wide_fold(rt, modules, pc)
        fallback_rows = (80,) if 80 in expected else ()
        assert all(m.inline_norm_rows == fallback_rows for m in modules.values())
        legacy_norm = False
        veto_norm = True
        hybrid._prepare_wide_fold(rt, modules, pc)
        assert all(
            not m.inline_norm_rows and m.fold_payload is None for m in modules.values()
        )
        veto_norm = False
    targets = (56, 64, 72, 80, 88) if (q, ep) == (8, 48) else ()
    assert all(
        m.prefetch_rows == tuple(r for r in targets if r in expected)
        for m in modules.values()
    )
    monkeypatch.setattr(k31_predispatch, "header_supports_ep48_fold", lambda: False)
    hybrid._prepare_wide_fold(rt, modules, pc)
    assert all(m.fold_flags == {} for m in modules.values())
    assert all(not m.prefetch_rows and not m.peer_scale_rows for m in modules.values())
    if (q, ep) == (6, 48):
        fallback = tuple(
            r for r in (24, 36, 42, 48, 54, 60, 66, 72, 84, 96) if r in expected
        )
        assert all(m.e4_rows == fallback for m in modules.values())
    if (q, ep) == (8, 48):
        assert all(
            m.e4_rows == tuple(r for r in hybrid._EP48_E4_ROWS[8] if r in expected)
            for m in modules.values()
        )
        monkeypatch.setattr(k31_predispatch, "header_supports_ep48_fold", lambda: True)
        veto_header = True
        hybrid._prepare_wide_fold(rt, modules, pc)
        assert all(
            m.fold_flags == {} and m.wide_px_rows == expected for m in modules.values()
        )
        assert all(not m.prefetch_rows for m in modules.values())
        veto_header = False
        # A single missing tag buffer must keep the dual-hint path on stock flags.
        tags_before = modules[91].fold.tags
        modules[91].fold.tags = None
        hybrid._prepare_wide_fold(rt, modules, pc)
        assert all(not set((8, 16, 24, 32, 40, 56, 64)).intersection(m.fold_flags) for m in modules.values())
        modules[91].fold.tags = tags_before
        for m in modules.values():
            m.e4_rows = ()
        hybrid._prepare_wide_fold(rt, modules, pc)
        assert all(not set((32, 40, 48, 56, 64, 72, 112)).intersection(m.fold_flags) for m in modules.values())
        assert all(not m.prefetch_rows and not m.peer_scale_rows for m in modules.values())
    monkeypatch.setattr(torch.ops, "_moe_C", ns(k31_packed_topk=object()))
    hybrid._prepare_wide_fold(rt, modules, pc)
    old = tuple(r for r in packed if r <= 96)
    assert all(m.packed_route_rows == old for m in modules.values())
    monkeypatch.setattr(torch.ops, "_moe_C", ns())
    hybrid._prepare_wide_fold(rt, modules, pc)
    assert all(m.packed_route_rows == () for m in modules.values())
    if (q, ep) == (6, 48):
        assert all(not set(m.e4_rows).intersection((78, 90, 96)) for m in modules.values())
    veto = True
    hybrid._prepare_wide_fold(rt, modules, pc)
    assert all(m.wide_px_rows == expected[1:] for m in modules.values())


@pytest.mark.parametrize("rows", (16, 32, 40, 48, 56, 64))
def test_hybrid_k7_spread_grid(rows):
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.dcp import DcpValue

    spread = (rows + 11) // 12
    value = DcpValue(
        12,
        8,
        rows,
        sms=144,
        q=8,
        q_heads=128,
        per_row=True,
        spread=spread,
        spread_poll_all=True,
    )
    assert value.spread and value.poll_all
    assert value.grid == (12, (rows + spread - 1) // spread, 1)
    assert value.grid[0] * value.grid[1] <= 144


@pytest.mark.parametrize(
    "q,rows",
    [
        (6, (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96)),
        (8, (16, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128)),
        (7, ()),
    ],
)
def test_hybrid_quant_rows(monkeypatch, q, rows):
    import torch

    import vllm.config as config
    import vllm.distributed as distributed
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    ns = types.SimpleNamespace
    pc = ns(data_parallel_size=6)
    group = ns(world_size=48)
    rt = ns(tp=8, dcp=8, q=q, device="cpu")
    monkeypatch.setattr(
        config, "get_current_vllm_config", lambda: ns(parallel_config=pc)
    )
    monkeypatch.setattr(distributed, "get_ep_group", lambda: group)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    monkeypatch.setattr(torch.ops._C, "kimi_k3_attn_res_mxfp8", object(), raising=False)
    rt.kda_quant_rows = hybrid._kda_quant_rows(rt)
    wide = tuple(q * b for b in range(1, 17))
    block_rows = wide if q in (6, 8) else ()
    assert hybrid._kda_input_rows(rt, wide, False) == rows
    assert hybrid._kda_input_rows(rt, wide, True) == block_rows
    assert hybrid._kda_input_rows(rt, wide[::2], True) == block_rows[::2]
    pc.data_parallel_size, group.world_size = 8, 64
    assert not hybrid._kda_quant_rows(rt)


def test_hybrid_wfq_requests():
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda.prepared import (
        WFQ_REQUESTS,
    )

    assert WFQ_REQUESTS.get(48) == (8, 11, 12, 13, 16)
