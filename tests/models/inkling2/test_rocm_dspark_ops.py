# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Inkling2 DSpark draft and logits kernels against the torch ops they
replace."""

import pytest
import torch

from vllm.models.inkling2.amd import is_supported_rocm_arch
from vllm.platforms import current_platform

if not (current_platform.is_rocm() and is_supported_rocm_arch()):
    pytest.skip("ROCm Inkling2 requires gfx942 or gfx950", allow_module_level=True)

from vllm.models.inkling2.amd.ops.dspark import markov_gate, markov_step  # noqa: E402
from vllm.models.inkling2.amd.ops.logits import softcap_  # noqa: E402

DEVICE = "cuda"


@pytest.mark.parametrize("rows", [1, 2, 7, 16, 17, 40, 64, 100])
@pytest.mark.parametrize("token_dtype", [torch.int64, torch.int32])
def test_markov_step_matches_torch_ops(rows, token_dtype):
    """The embedding gather, the `[state, embedding]` GEMM onto the fp32
    context and the gate in one launch match the torch ops plus
    `markov_gate`; only the GEMM's fp32 accumulation order differs."""
    g = torch.Generator().manual_seed(855 + rows)
    rank, hidden, vocab = 256, 2304, 4096
    embed = (torch.randn(vocab, rank, generator=g) * 0.5).bfloat16().to(DEVICE)
    rnn_proj = torch.randn(3 * rank, 2 * rank + 2 * hidden, generator=g)
    # A row-strided column block of `rnn_proj`, as `Inkling2MarkovHead.step`.
    weight = (rnn_proj * (2 * rank) ** -0.5).bfloat16().to(DEVICE)[:, : 2 * rank]
    state = torch.tanh(torch.randn(rows, rank, generator=g)).bfloat16().to(DEVICE)
    prev = torch.randint(0, vocab, (rows,), generator=g).to(token_dtype).to(DEVICE)
    context = torch.randn(rows, 3 * rank, generator=g).to(DEVICE)

    inputs = torch.cat([state, torch.nn.functional.embedding(prev, embed)], dim=-1)
    raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)
    ref_state, ref_latent = markov_gate(raw, state)
    new_state, latent = markov_step(state, prev, embed, weight, context)
    # The gate rounds its inputs to bf16, so a rare element moves by one ulp.
    for out, ref in ((new_state, ref_state), (latent, ref_latent)):
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out, ref, atol=2e-3, rtol=1e-2)
        assert (out != ref).float().mean().item() < 2e-3


@pytest.mark.parametrize("rows", [1, 8, 40, 324, 513])
@pytest.mark.parametrize("width", [201024, 8191])
def test_logits_softcap_matches_torch_ops(rows, width):
    """In place on fp32 logits with padded rows: the scalar division is
    torch's reciprocal product, and libdevice's tanh is within one fp32 ulp
    of torch's."""
    g = torch.Generator().manual_seed(856 + rows)
    logits = (torch.randn(rows, width + 64, generator=g) * 25).to(DEVICE)
    logits[0, :4] = torch.tensor([float("inf"), float("-inf"), 0.0, -0.0])
    view = logits[:, :width]
    ref = torch.tanh(view / 30.0) * 30.0
    out = softcap_(view, 30.0)
    assert out.data_ptr() == view.data_ptr()
    torch.testing.assert_close(out, ref, atol=0, rtol=2.4e-7)
    assert (out != ref).float().mean().item() < 0.1
