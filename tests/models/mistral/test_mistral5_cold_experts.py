# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the optional Mistral 5 ROCm cold-expert path."""

import json
from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia import rocm_cold_experts as cold


def test_select_hot_cold_without_counts_partitions_low_ids_hot():
    assert cold._select_hot_cold(8, 3) == ([0, 1, 2, 3, 4], [5, 6, 7])


def test_select_hot_cold_with_counts_ranks_hits_and_ties():
    counts = [1, 5, 2, 5, 3, 0, 4, 2]
    selected = cold._select_hot_cold(8, 3, counts)
    assert selected is not None
    hot, cold_ids = selected
    assert hot == [1, 3, 6, 4, 2]
    assert cold_ids == [7, 0, 5]


def test_select_hot_cold_rejects_invalid_cold_count():
    assert cold._select_hot_cold(8, 0) is None
    assert cold._select_hot_cold(8, 8) is None


def test_combined_map_maps_cold_then_hot_slots():
    combined = cold._build_combined_map(6, [4, 5], [0, 1, 2, 3])
    assert combined == [2, 3, 4, 5, 0, 1]


def test_read_layer_counts_matches_layer_name(tmp_path):
    path = tmp_path / "counts.json"
    path.write_text(
        '{"layers": [{"name": "model.layers.7.mlp.experts", "hits": [1, 2, 3, 4]}]}',
        encoding="utf-8",
    )
    layer = SimpleNamespace(
        prefix="language_model.model.layers.7.mlp.experts", layer_name=""
    )
    assert cold._read_layer_counts(str(path), layer, 4) == [1, 2, 3, 4]
    assert cold._read_layer_counts(str(path), layer, 5) is None
    assert cold._read_layer_counts(str(tmp_path / "missing.json"), layer, 4) is None


def test_quant_config_cold_experts_setting():
    from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig

    off = Mistral5QuantConfig.from_config({"mxfp8_linears": True})
    assert off.cold_experts is None

    count_only = Mistral5QuantConfig.from_config(
        {"mxfp8_linears": True, "cold_experts": 224}
    )
    assert count_only.cold_experts is not None
    assert count_only.cold_experts.count == 224
    assert count_only.cold_experts.hot_counts == ""

    with_counts = Mistral5QuantConfig.from_config(
        {
            "mxfp8_linears": True,
            "cold_experts": {"count": 224, "hot_counts": "/tmp/counts.json"},
        }
    )
    assert with_counts.cold_experts is not None
    assert with_counts.cold_experts.count == 224
    assert with_counts.cold_experts.hot_counts == "/tmp/counts.json"

    with pytest.raises(ValueError):
        Mistral5QuantConfig.from_config(
            {"mxfp8_linears": True, "cold_experts": {"count": 1, "bad": 2}}
        )
    with pytest.raises(ValueError):
        Mistral5QuantConfig.from_config(
            {"mxfp8_linears": True, "cold_experts": {"count": 0, "hot_counts": "x"}}
        )


def test_maybe_dump_counts_writes_readable_payload(tmp_path, monkeypatch):
    path = tmp_path / "counts.json"
    buf = torch.tensor([1, 0, 2, 5], dtype=torch.int32)
    monkeypatch.setattr(cold, "_COUNT_PATH", str(path))
    monkeypatch.setattr(cold, "_COUNT_BUFFERS", {"model.layers.7.mlp.experts": buf})
    monkeypatch.setattr(cold, "_COUNT_STEPS", 0)
    cold._maybe_dump_counts(force=True)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {
        "steps": 1,
        "layers": [{"name": "model.layers.7.mlp.experts", "hits": [1, 0, 2, 5]}],
    }
    layer = SimpleNamespace(prefix="model.layers.7.mlp.experts", layer_name="")
    assert cold._read_layer_counts(str(path), layer, 4) == [1, 0, 2, 5]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA/ROCm GPU is not available"
)
@torch.inference_mode()
def test_cold_pointer_matches_all_gpu_weights_gemv_and_gemm():
    from vllm.model_executor.layers.fused_moe.experts.mxfp4_fused_triton_moe import (
        fused_mxfp4_moe_align,
        invoke_fused_mxfp4_moe_gemm,
        invoke_fused_mxfp4_moe_gemv,
    )

    torch.manual_seed(0)
    experts, n_cold, n, k, top_k = 6, 2, 128, 512, 2
    w = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device="cuda")
    # The checkpoint stores E8M0 expert scales in exponents 61..126 only.
    # 0, 254 and 255 never occur there.
    # Arbitrary 0..255 test bytes let E2M1 * 2**127 overflow the fp32 sum and
    # produce NaN in both the normal and cold kernels, so they are not a
    # valid input for this comparison. Cover both real endpoints explicitly.
    ws = torch.randint(61, 127, (experts, n, k // 32), dtype=torch.uint8, device="cuda")
    ws[..., 0] = 61
    ws[..., -1] = 126
    hot_ids = [2, 3, 4, 5]
    cold_ids = [0, 1]
    hot = w[hot_ids].contiguous()
    hot_s = ws[hot_ids].contiguous()
    cold_b = w[cold_ids].contiguous()
    cold_s = ws[cold_ids].contiguous()
    combined = torch.tensor(
        cold._build_combined_map(experts, cold_ids, hot_ids),
        dtype=torch.int32,
        device="cuda",
    )
    # 1) decode GEMV
    tokens = 1
    a = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
    ids = torch.randint(0, experts, (tokens, top_k), device="cuda")
    weights = torch.rand(tokens, top_k, dtype=torch.bfloat16, device="cuda")
    ref = torch.empty((tokens, top_k, n), dtype=torch.bfloat16, device="cuda")
    got = torch.empty_like(ref)
    invoke_fused_mxfp4_moe_gemv(
        a, w, ws, ref, ids, weights, a_is_expanded=False, mul_routed_weight=True
    )
    invoke_fused_mxfp4_moe_gemv(
        a,
        hot,
        hot_s,
        got,
        ids,
        weights,
        a_is_expanded=False,
        mul_routed_weight=True,
        expert_map=combined,
        cold_b=cold_b,
        cold_b_scale=cold_s,
        n_cold=n_cold,
    )
    torch.testing.assert_close(got.float(), ref.float(), atol=0.05, rtol=0.05)
    # 2) prefill GEMM (M=17)
    tokens = 17
    a = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
    ids = torch.randint(0, experts, (tokens, top_k), device="cuda")
    weights = torch.rand(tokens, top_k, dtype=torch.bfloat16, device="cuda")
    ref = torch.empty((tokens, top_k, n), dtype=torch.bfloat16, device="cuda")
    got = torch.empty_like(ref)
    sorted_ids, expert_ids, ntpp = fused_mxfp4_moe_align(ids, 16, experts, None)
    invoke_fused_mxfp4_moe_gemm(
        a,
        w,
        ws,
        ref,
        weights,
        sorted_ids,
        expert_ids,
        ntpp,
        top_k_div=top_k,
        num_valid_tokens=tokens * top_k,
        mul_routed_weight=True,
    )
    invoke_fused_mxfp4_moe_gemm(
        a,
        hot,
        hot_s,
        got,
        weights,
        sorted_ids,
        expert_ids,
        ntpp,
        top_k_div=top_k,
        num_valid_tokens=tokens * top_k,
        mul_routed_weight=True,
        expert_map=combined,
        cold_b=cold_b,
        cold_b_scale=cold_s,
        n_cold=n_cold,
    )
    torch.testing.assert_close(got.float(), ref.float(), atol=0.05, rtol=0.05)
