# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.models.qwen3_dspark import DSparkConfidenceHead


def _reference_confidence_head(
    head: DSparkConfidenceHead,
    hidden: torch.Tensor,
    markov_embed: torch.Tensor,
    *,
    apply_sigmoid: bool,
) -> torch.Tensor:
    x = (
        torch.cat([hidden, markov_embed], dim=-1) if head.with_markov else hidden
    ).float()
    out = head.proj(x).squeeze(-1)
    return torch.sigmoid(out) if apply_sigmoid else out


def _make_head(
    hidden_dim: int,
    markov_dim: int,
    *,
    with_markov: bool,
    bias: bool,
    device: torch.device,
) -> DSparkConfidenceHead:
    input_dim = hidden_dim + markov_dim if with_markov else hidden_dim
    head = DSparkConfidenceHead(
        input_dim=input_dim,
        prefix="confidence_head",
        bias=bias,
        with_markov=with_markov,
    ).to(device)
    gen = torch.Generator(device=device).manual_seed(42)
    with torch.no_grad():
        head.proj.weight.copy_(
            torch.randn(1, input_dim, dtype=torch.float32, device=device, generator=gen)
            * 0.02
        )
        if head.proj.bias is not None:
            head.proj.bias.copy_(
                torch.randn(1, dtype=torch.float32, device=device, generator=gen) * 0.1
            )
    return head


@pytest.mark.parametrize("with_markov", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("apply_sigmoid", [False, True])
def test_confidence_head_cpu_fallback(
    with_markov: bool, bias: bool, apply_sigmoid: bool
):
    device = torch.device("cpu")
    hidden_dim, markov_dim = 128, 32
    head = _make_head(
        hidden_dim, markov_dim, with_markov=with_markov, bias=bias, device=device
    )
    hidden = torch.randn(5, hidden_dim, dtype=torch.bfloat16, device=device)
    markov = torch.randn(5, markov_dim, dtype=torch.bfloat16, device=device)
    assert not head._can_use_fused_kernel(hidden, markov)
    actual = head(hidden, markov, apply_sigmoid=apply_sigmoid)
    expected = _reference_confidence_head(
        head, hidden, markov, apply_sigmoid=apply_sigmoid
    )
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("with_markov", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("apply_sigmoid", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hidden_dim,markov_dim", [(2048, 256), (3072, 384), (7168, 512)])
def test_confidence_head_fused_matches_reference_cuda(
    with_markov: bool,
    bias: bool,
    apply_sigmoid: bool,
    dtype: torch.dtype,
    hidden_dim: int,
    markov_dim: int,
):
    device = torch.device("cuda")
    head = _make_head(
        hidden_dim, markov_dim, with_markov=with_markov, bias=bias, device=device
    )
    gen = torch.Generator(device=device).manual_seed(123)
    # Non-contiguous rows (slice stride > hidden_dim) exercise strided loads.
    padded_hidden = torch.randn(
        17, hidden_dim + 64, dtype=dtype, device=device, generator=gen
    )
    hidden = padded_hidden[:, :hidden_dim]
    markov = torch.randn(17, markov_dim, dtype=dtype, device=device, generator=gen)

    assert head._can_use_fused_kernel(hidden, markov)
    actual = head(hidden, markov, apply_sigmoid=apply_sigmoid)
    expected = _reference_confidence_head(
        head, hidden, markov, apply_sigmoid=apply_sigmoid
    )
    assert actual.dtype == torch.float32
    assert actual.shape == (17,)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_confidence_head_empty_and_cudagraph_cuda():
    device = torch.device("cuda")
    head = _make_head(2048, 256, with_markov=True, bias=True, device=device)

    empty_h = torch.empty(0, 2048, dtype=torch.bfloat16, device=device)
    empty_m = torch.empty(0, 256, dtype=torch.bfloat16, device=device)
    empty_out = head(empty_h, empty_m, apply_sigmoid=True)
    assert empty_out.shape == (0,)
    assert empty_out.dtype == torch.float32

    h = torch.randn(8, 2048, dtype=torch.bfloat16, device=device)
    m = torch.randn(8, 256, dtype=torch.bfloat16, device=device)
    # Warmup JIT before capture.
    ref = head(h, m, apply_sigmoid=True)
    out = torch.empty_like(ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(head(h, m, apply_sigmoid=True))
    h.mul_(0.5)
    m.mul_(-1.0)
    graph.replay()
    expected = _reference_confidence_head(head, h, m, apply_sigmoid=True)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
