# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selection of the sm107_specialized MXFP8 producers, GEMM epilogues and prefill
AttnRes kernels (CPU): nothing engages without the backend; with it each path
is chosen per call by shape."""

from types import MethodType, SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.cpu_test


def _cfg(extra=None, kv_transfer_config=None):
    return SimpleNamespace(
        additional_config=extra if extra is not None else {},
        kernel_config=SimpleNamespace(monokernel=False),
        kv_transfer_config=kv_transfer_config,
    )


PREFILL = {"prefill_backend": "sm107_specialized"}
DECODE = {"decode_backend": "sm107_specialized"}


def test_mxfp8_producers_need_the_backend():
    from vllm.models.kimi_k3.nvidia.mxfp8 import selected

    assert not selected(None)
    assert not selected(_cfg())
    assert not selected(_cfg({"decode_backend": "latency_specialized"}))
    assert selected(_cfg(PREFILL))
    assert selected(_cfg(DECODE))
    assert selected(_cfg({**PREFILL, **DECODE}))


def test_prefill_worker_role():
    """The prefill-only weight transforms (shared SiTU GEMM rows, KDA conv GEMM)
    are installed on KV producers of the selected backend only."""
    from vllm.models.kimi_k3.nvidia.ops.prefill_glue import prefill_worker

    def kv(producer, consumer):
        return SimpleNamespace(is_kv_producer=producer, is_kv_consumer=consumer)

    assert not prefill_worker(_cfg(kv_transfer_config=kv(True, False)))
    assert not prefill_worker(_cfg(PREFILL))  # aggregated: no KV transfer
    assert prefill_worker(_cfg(PREFILL, kv(True, False)))
    assert not prefill_worker(_cfg(PREFILL, kv(False, True)))
    assert prefill_worker(_cfg(PREFILL, kv(True, True)))  # kv_both, stock decode
    # kv_both on a specialized decode backend is the decode side.
    assert not prefill_worker(_cfg({**PREFILL, **DECODE}, kv(True, True)))


def test_mlp_and_latent_norm_keep_bf16_without_the_backend():
    from vllm.model_executor.layers.activation import SituAndMul
    from vllm.models.kimi_k3.nvidia import model as km

    mlp = SimpleNamespace(
        _mxfp8_producers=False,
        gemm_rs_ar=None,
        shard_sequence_parallel=False,
        act_fn=SituAndMul.__new__(SituAndMul),
        down_proj=None,
        gate_up_proj=None,
    )
    mlp._act_mxfp8_ok = MethodType(km.KimiMLP._act_mxfp8_ok, mlp)
    assert km.KimiMLP._act_mxfp8_ok(mlp) is False
    assert km.KimiMLP._act_mxfp8(mlp, torch.empty(1, 2)) is None
    assert km.KimiMLP.mxfp8_input(mlp) is False
    transform = SimpleNamespace(
        _mxfp8_producers=False,
        _fused_norm_quant=None,
        norm=SimpleNamespace(),
        up_proj=None,
    )
    assert km.KimiRoutedOutputTransform._norm_mxfp8(transform) is False


def _decoder(selected: bool):
    return SimpleNamespace(
        specialized_prefill=selected,
        use_attn_res=True,
        use_sequence_parallel=False,
        layer_idx=5,
        self_attn=None,
    )


def test_attn_res_stock_without_the_backend(monkeypatch):
    from vllm.models.kimi_k3.nvidia import model as km

    calls = []

    def stock(prefix, delta, blocks, *args, **kwargs):
        calls.append(kwargs)
        return torch.zeros_like(prefix)

    monkeypatch.setattr(km, "attn_res", stock)
    prefix = torch.randn(4, 8)
    out, new_prefix = km.KimiDecoderLayer._attn_res(
        _decoder(False),
        prefix,
        None,
        torch.empty(4, 1, 8),
        None,
        None,
        None,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=1e-6,
        call=10,
    )
    assert new_prefix is prefix and len(calls) == 1
    assert "call" not in calls[0]  # the native op never sees the call index
    assert km.KimiDecoderLayer._attn_res_mxfp8_capability(_decoder(False)) is False


def test_attn_res_planned_prefill_takes_the_lp_kernel(monkeypatch):
    """With the backend and a planned prefill forward, the AttnRes call goes to
    attn_res_lp with its call index; the updated prefix moves to the die-local
    prefix buffer when there is one."""
    from vllm.models.kimi_k3.nvidia import model as km
    from vllm.models.kimi_k3.nvidia.specialized_prefill import (
        attn_res_dielocal,
        attn_res_lp,
    )

    monkeypatch.setattr(
        km, "attn_res", lambda *a, **k: pytest.fail("native AttnRes ran")
    )
    seen = {}
    moved = torch.empty(4, 8)

    def lp(prefix, delta, blocks, call, nb, widx, onw, oeps, **kw):
        seen.update(call=call, nb=nb, widx=widx, onw=onw, **kw)
        return torch.zeros_like(prefix), None

    monkeypatch.setattr(attn_res_lp, "active", lambda *a: True)
    monkeypatch.setattr(attn_res_lp, "attn_res", lp)
    for prefix_out in (None, moved):
        monkeypatch.setattr(
            attn_res_dielocal, "prefix_out", lambda *a, out=prefix_out: out
        )
        prefix = torch.randn(4, 8)
        onw = torch.ones(8)
        _, new_prefix = km.KimiDecoderLayer._attn_res(
            _decoder(True),
            prefix,
            torch.randn(4, 8),
            torch.empty(4, 2, 8),
            None,
            None,
            onw,
            num_blocks=2,
            block_write_idx=1,
            eps=1e-6,
            output_norm_eps=1e-5,
            call=11,
        )
        assert new_prefix is (prefix if prefix_out is None else moved)
        assert seen["call"] == 11 and seen["nb"] == 2 and seen["widx"] == 1
        assert seen["onw"] is onw and seen["prefix_out"] is prefix_out
        assert seen["bf16_out"] and not seen["quant_out"]


def test_model_prefill_rows_need_the_backend():
    from vllm.models.kimi_k3.nvidia import model as km

    model = SimpleNamespace(specialized_prefill=False)
    big = torch.empty(16384, 7168, dtype=torch.bfloat16)
    assert km.KimiLinearModel._prefill_attn_res_rows(model, big) is False
