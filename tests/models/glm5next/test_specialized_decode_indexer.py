# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's fused DSA indexer kernels against PyTorch and the
stock Hadamard quant kernel."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

HIDDEN, KEY, GATE, DIM = 4096, 128, 128, 128
HEADS = 32  # index_n_heads, replicated on every TP rank

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not any(current_platform.is_device_capability_family(sm) for sm in (90, 100)),
    reason="Requires SM90 or SM100",
)


@pytest.mark.parametrize("tokens", [1, 40])
def test_projection_matches_linear(tokens):
    from vllm.models.glm5next.nvidia.specialized_decode.indexer import (
        IndexerProjection,
    )

    g = torch.Generator(device="cuda").manual_seed(tokens)
    wk = (
        torch.randn(KEY + HEADS, HIDDEN, generator=g, device="cuda") * 0.02
    ).bfloat16()
    gate = (torch.randn(GATE, HIDDEN, generator=g, device="cuda") * 0.02).bfloat16()
    indexer = SimpleNamespace(
        head_dim=KEY,
        n_head=HEADS,
        index_kpool_compress_gate=SimpleNamespace(data=gate),
        wk_weights_proj=SimpleNamespace(weight=SimpleNamespace(data=wk)),
    )
    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    key, weights, gate_score = IndexerProjection(indexer)(x)

    # BF16 products are exact in FP32: only the summation order differs.
    full = x.float() @ torch.cat([wk, gate]).float().t()
    key_ref = full[:, :KEY].bfloat16()
    torch.testing.assert_close(key, key_ref, atol=2**-8, rtol=2**-7)
    torch.testing.assert_close(
        weights, full[:, KEY : KEY + HEADS], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        gate_score, full[:, KEY + HEADS :].bfloat16(), atol=2**-8, rtol=2**-7
    )


@pytest.mark.parametrize("tokens", [1, 40])
def test_query_epilogue_matches_unfused(tokens):
    from vllm.models.glm5next.nvidia.ops.kpool_compress import fwht128_quant_fp8
    from vllm.models.glm5next.nvidia.specialized_decode.indexer_query import (
        indexer_query,
    )

    g = torch.Generator(device="cuda").manual_seed(tokens)
    q = torch.randn(tokens, HEADS * DIM, generator=g, device="cuda").bfloat16()
    k = torch.randn(tokens, DIM, generator=g, device="cuda").bfloat16()
    w = torch.randn(tokens, HEADS, generator=g, device="cuda")
    norm = SimpleNamespace(
        weight=1 + 0.1 * torch.randn(DIM, generator=g, device="cuda"),
        bias=0.1 * torch.randn(DIM, generator=g, device="cuda"),
        eps=1e-6,
    )
    scale = DIM**-0.5 * HEADS**-0.5
    q_fp8, weights, key = indexer_query(q, k, w, norm, scale, 32)

    ref_q, ref_scale = fwht128_quant_fp8(q.view(-1, DIM))
    ref_scale = ref_scale.view(tokens, HEADS)
    assert torch.equal(
        q_fp8.view(torch.uint8), ref_q.view(tokens, HEADS, DIM).view(torch.uint8)
    )
    assert torch.equal(weights, w * ref_scale * scale)
    ref_key = F.layer_norm(k.float(), (DIM,), norm.weight, norm.bias, norm.eps)
    torch.testing.assert_close(key, ref_key.bfloat16(), atol=2**-7, rtol=2**-7)


@pytest.mark.parametrize("tokens", [1, 16])
def test_fused_query_matches_pair(tokens):
    """The projection kernel with the query epilogue inside writes what the
    projection and `indexer_query` write; repeated calls advance its grid
    barrier."""
    from vllm.models.glm5next.nvidia.specialized_decode.indexer import (
        IndexerProjection,
    )
    from vllm.models.glm5next.nvidia.specialized_decode.indexer_query import (
        indexer_query,
    )

    g = torch.Generator(device="cuda").manual_seed(tokens)
    wk = (
        torch.randn(KEY + HEADS, HIDDEN, generator=g, device="cuda") * 0.02
    ).bfloat16()
    gate = (torch.randn(GATE, HIDDEN, generator=g, device="cuda") * 0.02).bfloat16()
    projection = IndexerProjection(
        SimpleNamespace(
            head_dim=KEY,
            n_head=HEADS,
            index_kpool_compress_gate=SimpleNamespace(data=gate),
            wk_weights_proj=SimpleNamespace(weight=SimpleNamespace(data=wk)),
        )
    )
    norm = SimpleNamespace(
        weight=1 + 0.1 * torch.randn(DIM, generator=g, device="cuda"),
        bias=0.1 * torch.randn(DIM, generator=g, device="cuda"),
        eps=1e-6,
    )
    scale = DIM**-0.5 * HEADS**-0.5
    for _ in range(3):
        x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
        q = torch.randn(tokens, HEADS * DIM, generator=g, device="cuda").bfloat16()
        k, w, gate_score = projection(x)
        ref_q, ref_w, ref_key = indexer_query(q, k, w, norm, scale, 32)
        q_out = projection.try_fused(x, q, norm, scale, 32)
        if q_out is None:
            pytest.skip("Device does not support fused indexer cluster size")
        q_fp8, weights, key, fused_gate = q_out
        assert torch.equal(q_fp8.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(weights, ref_w)
        assert torch.equal(fused_gate, gate_score)
        torch.testing.assert_close(key, ref_key, atol=2**-7, rtol=2**-7)


@pytest.mark.parametrize("fused", [False, True])
def test_bf16_head_weights_round_fp32(fused):
    """BF16 head weights (for the SM100 MQA logits) are the FP32 ones rounded
    as `.to(torch.bfloat16)` rounds them."""
    from vllm.models.glm5next.nvidia.specialized_decode.indexer import (
        IndexerProjection,
    )
    from vllm.models.glm5next.nvidia.specialized_decode.indexer_query import (
        indexer_query,
    )

    tokens = 2
    g = torch.Generator(device="cuda").manual_seed(7)
    wk = (
        torch.randn(KEY + HEADS, HIDDEN, generator=g, device="cuda") * 0.02
    ).bfloat16()
    gate = (torch.randn(GATE, HIDDEN, generator=g, device="cuda") * 0.02).bfloat16()
    projection = IndexerProjection(
        SimpleNamespace(
            head_dim=KEY,
            n_head=HEADS,
            index_kpool_compress_gate=SimpleNamespace(data=gate),
            wk_weights_proj=SimpleNamespace(weight=SimpleNamespace(data=wk)),
        )
    )
    norm = SimpleNamespace(
        weight=1 + 0.1 * torch.randn(DIM, generator=g, device="cuda"),
        bias=0.1 * torch.randn(DIM, generator=g, device="cuda"),
        eps=1e-6,
    )
    scale = DIM**-0.5 * HEADS**-0.5
    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    q = torch.randn(tokens, HEADS * DIM, generator=g, device="cuda").bfloat16()
    outputs = []
    for dtype in (torch.float32, torch.bfloat16):
        if fused:
            res = projection.try_fused(x, q, norm, scale, 32, dtype)
            if res is None:
                pytest.skip("Device does not support fused indexer cluster size")
            outputs.append(res[1])
        else:
            k, w, _ = projection(x)
            outputs.append(indexer_query(q, k, w, norm, scale, 32, dtype)[1])
    fp32, bf16 = outputs
    assert bf16.dtype == torch.bfloat16
    assert torch.equal(bf16.view(torch.int16), fp32.bfloat16().view(torch.int16))


def test_indexer_stage_falls_back_when_cluster_unsupported(monkeypatch):
    """When the device cannot launch the fused kernel's cluster width (e.g.
    16-CTA cluster on H20), IndexerStage falls back to the 2-kernel CuTe path."""
    import vllm.models.glm5next.nvidia.specialized_decode.indexer as indexer_mod
    from vllm.models.glm5next.nvidia.specialized_decode.indexer_query import (
        indexer_query,
    )
    from vllm.models.glm5next.nvidia.specialized_decode.linear import planned_step

    tokens = 12
    g = torch.Generator(device="cuda").manual_seed(123)
    wk = (
        torch.randn(KEY + HEADS, HIDDEN, generator=g, device="cuda") * 0.02
    ).bfloat16()
    gate = (torch.randn(GATE, HIDDEN, generator=g, device="cuda") * 0.02).bfloat16()
    x = torch.randn(tokens, HIDDEN, generator=g, device="cuda").bfloat16()
    q = torch.randn(tokens, HEADS * DIM, generator=g, device="cuda").bfloat16()
    norm = SimpleNamespace(
        weight=1 + 0.1 * torch.randn(DIM, generator=g, device="cuda"),
        bias=0.1 * torch.randn(DIM, generator=g, device="cuda"),
        eps=1e-6,
    )
    scale = DIM**-0.5

    captured = {}

    def fake_indexer_op(
        hidden_states,
        q_fp8,
        k,
        weights,
        *,
        gate_score,
        compress_ape,
        index_kpool,
        positions,
    ):
        captured.update(q_fp8=q_fp8, k=k, weights=weights, gate_score=gate_score)
        return q_fp8

    ind = SimpleNamespace(
        rope_dim=0,
        head_dim=KEY,
        n_head=HEADS,
        softmax_scale=scale,
        k_norm=norm,
        index_kpool_compress_gate=SimpleNamespace(data=gate),
        wk_weights_proj=SimpleNamespace(weight=SimpleNamespace(data=wk)),
        wq_b=lambda qr: (q, None),
        indexer_op=fake_indexer_op,
        index_kpool_compress_ape=None,
        index_kpool=None,
        forward=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("should not fall back to stock")
        ),
    )

    stage = indexer_mod.IndexerStage(ind)
    monkeypatch.setattr(indexer_mod, "supports_cluster", lambda *a, **kw: False)
    monkeypatch.setattr(indexer_mod, "_compiled", {})
    monkeypatch.setattr(indexer_mod, "_fused_supported", {})

    with planned_step():
        ind.forward(x, x, None, None)

    k_ref, w_ref, gate_ref = stage.projection(x)
    q_ref, w_ref, k_ref = indexer_query(
        q, k_ref, w_ref, norm, scale * HEADS**-0.5, 32, stage.weights_dtype
    )
    assert torch.equal(captured["q_fp8"].view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(captured["weights"], w_ref)
    assert torch.equal(captured["k"], k_ref)
    assert torch.equal(captured["gate_score"], gate_ref)
