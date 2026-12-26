# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the fixed one-wave hybrid KDA output projection."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import qout


@pytest.mark.parametrize("q", [6, 8])
@pytest.mark.parametrize("batch", range(1, 18))
def test_early_output_contract(monkeypatch, q, batch):
    rows = q * batch
    w = torch.empty(7168, 1536, dtype=torch.float8_e4m3fn)
    layer = NS(weight=w.T, weight_scale=torch.empty(7168 * 48, dtype=torch.uint8))
    calls = []
    alpha = torch.ones(1)
    compiled = {
        m: (lambda *args, n=n: calls.append((n, args)), alpha)
        for m, n in qout._PREFIX[q].items()
    }
    op = qout.EarlyOutput(layer, compiled, q)
    monkeypatch.setattr(qout, "_supported", lambda linear, device: linear is layer)
    out = torch.empty(rows, 7168, dtype=torch.bfloat16)
    qa = NS(
        data=torch.empty(rows, 1536, dtype=torch.float8_e4m3fn),
        scale=torch.empty(128 * 48, dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=(rows, 1536),
    )
    result = op(qa, out)
    if not (9 if q == 8 else 15) <= batch <= 16:
        assert result is None and not calls
        return
    assert result is out
    ((stages, args),) = calls
    assert stages == (4 if q == 6 or batch in (11, 12) else 8)
    assert args[0] is qa.data and args[2] is out
    assert args[1].data_ptr() == w.data_ptr() and args[1].stride() == w.stride()
    assert args[3:8] == (1, 56, 12, qa.scale.data_ptr(), layer.weight_scale.data_ptr())
    assert args[8] is alpha
    assert op(qa, out.float()) is None
    qa.scale = qa.scale[1:]
    assert op(qa, out) is None
    assert len(calls) == 1


@pytest.mark.parametrize("q,small", [(6, (48, 72, 96)), (8, (64, 96))])
def test_small_column_rows(monkeypatch, q, small):
    w = torch.empty(7168, 1536, dtype=torch.float8_e4m3fn)
    layer = NS(weight=w.T, weight_scale=torch.empty(7168 * 48, dtype=torch.uint8))
    op = qout.EarlyOutput(layer, {}, q)
    columns = (lambda *args: None), torch.zeros(10, dtype=torch.int64)
    sf = torch.empty(128 * 48, dtype=torch.uint8)
    for on in (False, True):
        monkeypatch.setattr(qout, "small_rows", lambda q, on=on: small if on else ())
        for rows in small:
            a = torch.empty(rows, 1536, dtype=torch.float8_e4m3fn)
            out = torch.empty(rows, 7168, dtype=torch.bfloat16)
            if on:
                assert op.gemm(a, sf, out, columns=columns) is out
            else:
                with pytest.raises(RuntimeError, match="column projection"):
                    op.gemm(a, sf, out, columns=columns)


@pytest.mark.parametrize("writer", [False, True])
def test_paired_input_owner(writer):
    partial = not writer
    panel = NS(q=6, scan_gemms={(90, False): object(), (96, False): object()})
    a = NS(
        panel=panel,
        layer=NS(is_block_write_layer=writer),
        paired_outputs={90},
        paired_direct_rows={96},
        ax09={96: object()},
    )
    assert qout._paired_input_owner(a, 6, 90)
    assert qout._paired_input_owner(a, 6, 96)
    a.paired_direct_rows.clear()
    assert not qout._paired_input_owner(a, 6, 96)
    a.ax09[90] = object()
    assert not qout._paired_input_owner(a, 6, 90)
    panel.q = 8
    for m in (72, 80, 88):
        a.paired_outputs = {m}
        panel.scan_gemms = {(m, not partial): object()}
        assert not qout._paired_input_owner(a, 8, m)
        panel.scan_gemms = {(m, partial): object()}
        assert qout._paired_input_owner(a, 8, m)


@pytest.mark.parametrize("index", [75, 76, 80, 88, 92])
@pytest.mark.parametrize("writer", [False, True])
def test_k7_b9_direct_only(index, writer):
    layer = NS(layer_idx=index, is_block_write_layer=writer)
    compiled = {72: object(), 80: object(), 88: object()}
    kernels = qout._site_gemms(layer, compiled)
    assert (72 in kernels) == (index == 75 and not writer)
    assert 72 in compiled
    assert all(kernels[m] is compiled[m] for m in (80, 88))
