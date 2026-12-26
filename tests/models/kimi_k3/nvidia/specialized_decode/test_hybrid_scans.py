# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that the EP48 KDA scan is selected atomically across all 69 layers."""

from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def prepared(monkeypatch):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import prepared
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    monkeypatch.setattr(hybrid, "_gb300_hybrid", lambda rt, sizes: rt.dp in sizes)
    monkeypatch.setattr(hybrid, "attention_kind", lambda x: "kda")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda d: NS(multi_processor_count=152)
    )
    monkeypatch.setattr(prepared, "_hyb_values", lambda: {"0"})
    monkeypatch.setattr(prepared, "_hyb_variant", lambda: "0")
    monkeypatch.setattr(prepared, "_fuse_values", lambda: {"1"})
    monkeypatch.setattr(prepared, "_HYB_AB", [False])
    monkeypatch.setattr(prepared, "_FUSE_AB", [False])
    monkeypatch.setattr(prepared, "executable", lambda *a, **kw: kw)
    return prepared, hybrid


def _layer(p, hybrid, q, b, direct):
    key = b, q
    n = b * q
    window = q + 2
    specs = [None] * 19
    specs[0] = ((n, 4608), (6288, 1), torch.bfloat16)
    specs[3] = ((64, 4608, window), (4608 * window, window, 1), torch.bfloat16)
    specs[9] = ((64, 12, 128, 128), (), torch.float32)
    specs[10] = ((n, 1536), (1536, 1), torch.bfloat16)
    specs[15] = ((64, 12, q, 128), (), torch.float32)
    specs[16] = ((64, 12, q, 256), (), torch.bfloat16)
    op = NS(
        scan_type=p.KdaSplitWF if direct or b <= 12 else p.KdaSplitPS,
        fbfrag=True,
        quant=direct,
    )
    core = NS(
        fused=True,
        persistent_scan=False,
        flushes=set(),
        conv_dim_first=True,
        quant_keys={key} if direct else set(),
        has_bias=False,
        fb_frag=object(),
        kernels={key: op},
        exe_args={
            key: (tuple(specs), 12, 1, False, None, q, True, True, False, direct)
        },
    )
    proj = object.__new__(hybrid.MxProjection)
    proj.mx = None
    attn = NS(
        layer=NS(self_attn=object()),
        kind="kda",
        wide={n},
        projection=proj,
        output=proj,
        core=core,
    )
    if direct:
        attn.core = NS(supports_ax09=lambda b, wf_quant: wf_quant)
        attn.ax09 = {n: ("1", None, {"1": core})}
        attn.wf_quant_rows = {n}
    return attn, core


def test_hybrid_scans(prepared):
    p, hybrid = prepared
    assert p._HYBRID_SCANS
    for (q, b), (tile, ctas, direct) in p._HYBRID_SCANS.items():
        key = b, q
        pairs = [_layer(p, hybrid, q, b, direct) for _ in range(69)]
        rt = NS(
            q=q,
            dp=8,
            device="cuda",
            wide={q * b},
            attention={i: a for i, (a, _) in enumerate(pairs)},
            layers=[a.layer for a, _ in pairs],
        )
        before = [c.kernels[key] for _, c in pairs]
        p.prepare_hybrid_scans(rt)
        assert all(c.kernels[key] is op for (_, c), op in zip(pairs, before))
        rt.dp = 6
        pairs[-1][1].flushes.add(key)
        p.prepare_hybrid_scans(rt)
        assert all(c.kernels[key] is op for (_, c), op in zip(pairs, before))
        pairs[-1][1].flushes.clear()
        p.prepare_hybrid_scans(rt)
        if not tile:
            assert all(c.kernels[key] is op for (_, c), op in zip(pairs, before))
            continue
        expected = (
            {"ax09": True, "wf_quant": True} if direct else {"hyb": "0", "fuse": "1"}
        )
        assert all(
            c.kernels[key] == dict(expected, scan=(tile, ctas)) for _, c in pairs
        )


@pytest.mark.parametrize(
    "q,b,eligible",
    [(q, b, b >= 6) for q in (6, 8) for b in range(5, 17)],
)
def test_paired_scan(prepared, monkeypatch, q, b, eligible):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import dep

    p, hybrid = prepared
    key = b, q
    rows = b * q
    direct = q == 6 and b in (8, 11, 12, 13, 16)
    pairs = [_layer(p, hybrid, q, b, direct) for _ in range(69)]
    rt = NS(
        q=q,
        dp=6,
        device="cpu",
        wide={rows},
        attention={i: a for i, (a, _) in enumerate(pairs)},
        layers=[a.layer for a, _ in pairs],
    )
    monkeypatch.setattr(dep, "_flashinfer_mx_key", lambda mx: mx)
    for a, _ in pairs[:-1]:
        a.output.mx = "mx"
    p.prepare_hybrid_scans(rt)
    assert not any(a.paired_outputs for a, _ in pairs)
    for _, c in pairs:
        if isinstance(c.kernels[key], dict):
            assert not c.kernels[key].get("paired")
        else:
            assert c.kernels[key].scan_type is (p.KdaSplitWF if direct or b <= 12 else p.KdaSplitPS)

    # Rebind from fresh owners, this time with all consumers compatible.
    pairs = [_layer(p, hybrid, q, b, direct) for _ in range(69)]
    rt.attention = {i: a for i, (a, _) in enumerate(pairs)}
    rt.layers = [a.layer for a, _ in pairs]
    for a, _ in pairs:
        a.output.mx = "mx"
    p.prepare_hybrid_scans(rt)
    if not eligible:
        assert not any(a.paired_outputs for a, _ in pairs)
        assert all(c.kernels[key].scan_type is p.KdaSplitWF for _, c in pairs)
        return
    for a, c in pairs:
        if direct:
            assert c.kernels[key]["paired"]
            assert c.kernels[key]["scan"] == ((2, 2) if b > 12 else (3, 1))
            continue
        assert not c.quant_keys
        output, variant = a.paired_outputs[rows]
        assert output is pairs[0][0].paired_outputs[rows][0]
        assert output[0].shape == (rows, 1536)
        assert output[1].numel() == 128 * 48
        assert variant.kernels[key]["paired"]
        expected = (2, 2) if b > 12 else (3 if q == 6 else 1, 1)
        assert variant.kernels[key]["scan"] == expected
        assert variant.quant_keys == {key}
        assert variant.exe_args[key][-1] and not c.exe_args[key][-1]


@pytest.mark.parametrize("q,b", [(q, b) for q in (6, 8) for b in range(1, 6)])
def test_packed_verify(prepared, monkeypatch, q, b):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import dep

    p, hybrid = prepared
    monkeypatch.setattr(p, "_hyb_values", lambda: {"1"})
    monkeypatch.setattr(p, "_hyb_variant", lambda: "1")
    monkeypatch.setattr(p, "envs", NS(VLLM_KIMI_K3_LOW_LATENCY_DECODE=False))
    monkeypatch.setattr(dep, "_flashinfer_mx_key", lambda mx: mx)
    for name in ("REC4", "ABL", "TRIG_ENTRY"):
        monkeypatch.delenv("K31_KDA_" + name, raising=False)
    key, rows = (b, q), b * q
    pairs = [_layer(p, hybrid, q, b, False) for _ in range(69)]
    rt = NS(
        q=q,
        dp=6,
        device="cpu",
        wide={rows},
        attention={i: a for i, (a, _) in enumerate(pairs)},
        layers=[a.layer for a, _ in pairs],
    )
    for a, c in pairs:
        c.kernels[key] = NS(fbowned=b <= 2)
        c.fb_owned = object() if b <= 2 else None
        c.flushes.add(key)
        a.output.mx = "mx"
    pairs[-1][1].flushes.clear()
    p.prepare_hybrid_scans(rt)
    assert not any(a.paired_outputs for a, _ in pairs)
    pairs[-1][1].flushes.add(key)
    p.prepare_hybrid_scans(rt)
    if (q, b) not in p._PACKED_VERIFY:
        assert not any(a.paired_outputs for a, _ in pairs)
        return
    for a, c in pairs:
        output, variant = a.paired_outputs[rows]
        assert output[1].numel() == 128 * 48
        assert output[1].count_nonzero() == 0
        assert variant.flushes is c.flushes and key in variant.flushes
        assert not c.quant_keys and variant.quant_keys == {key}
        assert variant.kernels[key]["compact"]
        assert variant.kernels[key]["rec4"] == ("2" if b <= 2 else "0")
        assert variant.after_flush == dict(variant.kernels[key], entry_wait="1")
    monkeypatch.setenv("K31_KDA_ABL", "1")
    p.prepare_hybrid_scans(rt)
    assert not any(a.paired_outputs for a, _ in pairs)
