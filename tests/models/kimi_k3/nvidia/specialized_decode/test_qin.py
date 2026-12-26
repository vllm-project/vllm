# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EP48 KDA panel layout and exact width dispatch. No device is required."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import qin


def test_installed_flashinfer_is_the_pinned_one():
    """The panels turn off when these sources change: after a FlashInfer bump,
    recheck the kernels and update the digests."""
    pytest.importorskip("flashinfer.gemm")
    assert qin._pinned()


def test_panel_layout_and_refresh(monkeypatch):
    src = torch.randint(256, (6288, 7168), dtype=torch.uint8)
    linear = NS(
        weight=src.view(torch.float8_e4m3fn).T,
        weight_scale=torch.zeros(6400 * 224, dtype=torch.uint8),
    )
    panel = qin.PanelProjection(linear, (96,), 6, (None, None))
    ptr = panel.mirror.data_ptr()
    monkeypatch.setattr(qin, "_supported", lambda linear, device: True)
    padded = torch.zeros(6400, 7168, dtype=torch.uint8)
    for refresh in (False, True):
        if refresh:
            src.random_(0, 256)
            panel.refresh()
        padded[:6288].copy_(src)
        expected = padded.view(25, 4, 64, 56, 128).permute(0, 3, 1, 2, 4)
        assert torch.equal(
            panel.mirror.view(torch.uint8).view(expected.shape), expected
        )
        assert panel.mirror.data_ptr() == ptr
    linear.weight_scale = linear.weight_scale.clone()
    with pytest.raises(RuntimeError, match="recapture"):
        panel.refresh()


@pytest.mark.parametrize("q,first", [(6, 6), (8, 5)])
def test_only_verified_panels(q, first):
    assert qin.panel_rows(1) == ()
    assert qin.panel_rows(q) == tuple(b * q for b in range(first, 17))
    panel = object.__new__(qin.PanelProjection)
    panel.q = q
    panel.rows = qin.panel_rows(q)
    panel.mirror = torch.empty(1)
    panel.scale = torch.empty(1)
    panel.alpha = None
    calls = []
    panel.gemm = lambda a, *args: calls.append(a.shape[0])
    x = torch.empty(144, 7168, dtype=torch.float8_e4m3fn)
    scale = torch.empty(128 * 224, dtype=torch.uint8)
    for m in range(1, 145):
        qa = NS(
            data=x[:m], scale=scale, orig_dtype=torch.bfloat16, orig_shape=x[:m].shape
        )
        for actual in (1, 6, 8):
            y = panel.run(qa, actual, m)
            assert (y is not None) == (actual == q and m in panel.rows)
        assert panel.run(None, q, m) is None
        qa.scale = scale[1:]
        assert panel.run(qa, q, m) is None
    assert tuple(calls) == panel.rows


@pytest.mark.parametrize("q,wide", [(6, (144, 192)), (8, (256,))])
def test_wide_panels(monkeypatch, q, wide):
    monkeypatch.setattr(qin, "b32_requests", {6: (24, 32, 48), 8: (32,)}.get)
    assert tuple(m for m in qin.panel_rows(q) if m > 128) == wide


@pytest.mark.parametrize(
    "limit,k5,k7",
    [(None, (), ()), (128, (), ()), (256, (24, 32), (32,)), (288, (24, 32, 48), (32,))],
)
def test_b32_requests(monkeypatch, limit, k5, k7):
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)

    requests = qin.b32_requests.__wrapped__
    ops = NS() if limit is None else NS(kimi_k3_tp8_max_rows=lambda: limit)
    monkeypatch.setattr(torch.ops, "_C", ops)
    monkeypatch.setenv("K31_HYB_KDA_B32", "1")
    assert (requests(6), requests(8)) == (k5, k7)
    monkeypatch.setenv("K31_HYB_KDA_B32", "0")
    assert requests(6) == ()


@pytest.mark.parametrize("first", [None, 48])
def test_small_requests(monkeypatch, first):
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)

    ops = NS(kimi_k3_tp8_max_rows=lambda: 288)
    if first:
        ops.kimi_k3_tp8_min_rows = lambda: first
    monkeypatch.setattr(torch.ops, "_C", ops)
    monkeypatch.setenv("K31_HYB_KDA_B32", "1")
    monkeypatch.setenv("VLLM_K31_HYB_SMALL_SEATS", "1")
    requests = qin.b32_requests.__wrapped__
    assert requests(6) == ((8, 12, 16) if first else ()) + (24, 32, 48)
    assert requests(8) == ((8, 12) if first else ()) + (32,)
    monkeypatch.setattr(qin, "b32_requests", requests)
    for q in (6, 8):
        rows = qin.panel_rows(q)
        assert len(set(rows)) == len(rows)
        for m in rows:
            small = bool(first) and m in ((48, 72, 96) if q == 6 else (64, 96))
            assert not qin.partial_scan(q, m, True)
            assert qin.partial_scan(q, m, False) == (small or (q == 8 and m >= 72))


@pytest.mark.parametrize("writer", [False, True])
def test_scan_release(monkeypatch, writer):
    import sys

    package = qin.__package__.removesuffix(".runtime")
    name = package + ".cutedsl.kda.qin_scan"
    calls = []

    def compile_gemm(device, *, at_start):
        return lambda *args: calls.append("E" if at_start else "D"), None

    monkeypatch.setitem(sys.modules, name, NS(compile_gemm=compile_gemm))
    panel = object.__new__(qin.PanelProjection)
    panel.rows = qin.panel_rows(8)
    panel.q = 8
    panel.mirror = panel.scale = torch.empty(1)
    panel.alpha = None
    panel.gemm = lambda *args: calls.append("A")
    panel.scan_gemms = {}
    a = NS(
        panel=panel,
        layer=NS(is_block_write_layer=writer),
        paired_outputs=set(panel.rows),
    )
    device = torch.device("cpu")
    qin.bind_scan_panels([a], panel.rows, device, post_rows=(48, 64))
    choices = {m: "D" for m in range(48, 120, 8)}
    choices.update({120: "E", 128: "E"})
    scale = torch.empty(128 * 224, dtype=torch.uint8)
    for m in panel.rows:
        qa = NS(
            data=torch.empty(m, 7168, dtype=torch.float8_e4m3fn),
            orig_dtype=torch.bfloat16,
            orig_shape=(m, 7168),
            scale=scale,
        )
        direct = not writer and m >= 72
        for paired, partial in ((True, False), (True, True), (False, direct)):
            assert panel.run(qa, 8, m, paired=paired, partial=partial) is not None
            expected = choices.get(m, "A") if paired and partial == direct else "A"
            assert calls.pop() == expected
        assert panel.run(qa, 6, m, paired=True, partial=not writer) is None
        assert panel.run(None, 8, m, paired=True, partial=not writer) is None
        qa.scale = scale[1:]
        assert panel.run(qa, 8, m, paired=True, partial=not writer) is None
        assert not calls
    panel.scan_gemms.clear()
    qin.bind_scan_panels([a], panel.rows, device, post_rows=(56,))
    assert (56, False) in panel.scan_gemms
    assert all(((m, False) in panel.scan_gemms) == writer for m in (48, 64))
    panel.scan_gemms.clear()
    a.paired_outputs.clear()
    qin.bind_scan_panels([a], panel.rows, device)
    assert not panel.scan_gemms


@pytest.mark.parametrize("writer", [False, True])
def test_k5_scan_release(monkeypatch, writer):
    import sys

    package = qin.__package__.removesuffix(".runtime")
    name = package + ".cutedsl.kda.qin_scan"
    calls = []

    def compile_gemm(device, *, at_start):
        return lambda *args: calls.append("E" if at_start else "D"), None

    monkeypatch.setitem(sys.modules, name, NS(compile_gemm=compile_gemm))
    panel = object.__new__(qin.PanelProjection)
    panel.rows = qin.panel_rows(6)
    panel.q = 6
    panel.mirror = panel.scale = torch.empty(1)
    panel.alpha = None
    panel.gemm = lambda *args: calls.append("A")
    panel.scan_gemms = {}
    direct = {48, 66, 72, 78, 96}
    a = NS(
        panel=panel,
        layer=NS(is_block_write_layer=writer),
        paired_outputs=set(panel.rows) - direct,
        paired_direct_rows=direct,
    )
    device = torch.device("cpu")
    qin.bind_scan_panels([a], panel.rows, device, post_rows=(72, 84, 96))
    ordinary = {
        36: "D",
        42: "D",
        48: "D",
        54: "D",
        60: "D",
        66: "D",
        72: "E",
        78: "D",
        84: "D",
        90: "E",
        96: "E",
    }
    writes = {
        36: "D",
        42: "D",
        48: "D",
        54: "D",
        60: "D",
        66: "D",
        72: "E",
        78: "D",
        84: "D",
        90: "E",
        96: "E",
    }
    choices = writes if writer else ordinary
    for m in panel.rows:
        qa = NS(
            data=torch.empty(m, 7168, dtype=torch.float8_e4m3fn),
            scale=torch.empty(128 * 224, dtype=torch.uint8),
            orig_dtype=torch.bfloat16,
            orig_shape=(m, 7168),
        )
        for paired, partial in ((True, False), (True, True), (False, False)):
            assert panel.run(qa, 6, m, paired=paired, partial=partial) is not None
            assert calls.pop() == (choices.get(m, "A") if paired and not partial else "A")
        assert panel.run(qa, 8, m, paired=True) is None
    panel.scan_gemms.clear()
    a.paired_direct_rows = set()
    qin.bind_scan_panels([a], panel.rows, device)
    assert all(m not in direct and (writer or m != 84) for m, _ in panel.scan_gemms)
