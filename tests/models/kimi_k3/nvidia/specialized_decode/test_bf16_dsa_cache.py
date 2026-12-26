# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP Q transport is selected by the attention cache, never by the MoE weights."""

from types import SimpleNamespace as NS

import pytest


def _runtime(monkeypatch, tp, weights):
    pytest.importorskip("cutlass.cute")
    import vllm.distributed as dist
    from vllm import config
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import providers

    group = NS(world_size=tp, rank_in_group=0, device_group=object())
    cfg = NS(parallel_config=NS(cp_kv_cache_interleave_size=1))
    monkeypatch.setattr(config, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(dist, "get_dcp_group", lambda: group)

    def make_box(*args, q_wire_bf16, q_bf16, **kwargs):
        return NS(q_wire=object() if q_wire_bf16 else None, q_bf16=q_bf16)

    monkeypatch.setattr(providers, "DcpBox", make_box)
    runtime = NS(
        tp=tp,
        dcp=tp,
        device=None,
        batches=(8,),
        wide_batches=lambda _: (),
        dsa_dcp_box=None,
        dcp_box=None,
        moe_weights=weights,
    )
    return providers.dcp_box, runtime


@pytest.mark.parametrize("tp", [8, 16, 32])
@pytest.mark.parametrize("cache", ["fp8", "fp8_e4m3", "nvfp4_ds_mla"])
@pytest.mark.parametrize("weights", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("fp8_wire", [False, True])
def test_dsa_cache_format(monkeypatch, tp, cache, weights, fp8_wire):
    allocate, runtime = _runtime(monkeypatch, tp, weights)
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla import query

    monkeypatch.setattr(query, "FP8_QWIRE", fp8_wire)
    heads = 96 // tp
    args = {"dsa": True, "flashinfer": True, "kv_cache_dtype": cache}
    box = allocate(runtime, heads, **args)
    assert allocate(runtime, heads, **args) is box
    wired = (16,) if fp8_wire else (8, 16)
    want = tp in wired and cache in ("fp8", "fp8_e4m3")
    assert (box.q_wire is not None) == want
    assert not box.q_bf16  # recipient remains a local FP8 FlashInfer input
    kernel = query.MlaQuery(
        heads,
        8,
        dcp=tp,
        dsa=True,
        fp8=True,
        q_heads=128,
        nvfp4=cache == "nvfp4_ds_mla",
    )
    assert kernel.q_bf16 == want
    assert kernel.q_bytes == (2 if want else 1)
    assert kernel.nvfp4 == (cache == "nvfp4_ds_mla")
    if tp in wired:
        args["kv_cache_dtype"] = "nvfp4_ds_mla" if want else "fp8"
        with pytest.raises(ValueError, match="wire"):
            allocate(runtime, heads, **args)


def test_flashinfer_needs_explicit_cache(monkeypatch):
    allocate, runtime = _runtime(monkeypatch, 8, "mxfp4")
    with pytest.raises(ValueError, match="cache dtype"):
        allocate(runtime, 12, dsa=True, flashinfer=True)
    for dtype in ("mxfp4", "nvfp4", "fp8_ds_mla"):
        with pytest.raises(ValueError, match="cache dtype"):
            allocate(runtime, 12, dsa=True, flashinfer=True, kv_cache_dtype=dtype)
    # Dense MLA and FlashMLA sparse retain their existing storage contracts.
    assert allocate(runtime, 12).q_wire is None
    flashmla = allocate(runtime, 12, dsa=True, kv_cache_dtype="fp8_ds_mla")
    assert flashmla.q_wire is None and flashmla.q_bf16
