# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90)
    or not has_cutedsl(),
    reason="Requires Hopper CuTe DSL",
)


@pytest.mark.parametrize("tokens", [1, 6])
def test_absorb_query_with_rope_stride(tokens):
    from vllm.models.deepseek_v32.nvidia.glm53_decode.gemv import absorb_query

    generator = torch.Generator(device="cuda").manual_seed(tokens)
    q = torch.randn(
        tokens, 8, 256, generator=generator, device="cuda", dtype=torch.bfloat16
    )[..., :192]
    w_uk = torch.randn(
        8, 320, 512, generator=generator, device="cuda", dtype=torch.bfloat16
    )[:, :192]
    ref = torch.einsum("thp,hpl->thl", q.double(), w_uk.double())
    stock = torch.bmm(q.transpose(0, 1), w_uk).transpose(0, 1)
    actual = absorb_query(q, w_uk)
    assert (actual.double() - ref).abs().max() <= (stock.double() - ref).abs().max()


def test_value_gemv_replays_with_reloaded_weights():
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.models.deepseek_v32.nvidia.glm53_decode.attention import head_gemv
    from vllm.models.deepseek_v32.nvidia.glm53_decode.fp8 import DecodeWeights

    w_uv = torch.ones(8, 448, 512, device="cuda", dtype=torch.bfloat16)[:, 192:].mT
    weight = w_uv.contiguous()
    cache = DecodeWeights((w_uv, weight))
    x = weight.new_ones(1, 8, 512)
    out = weight.new_empty(1, 8, 256)
    head_gemv(x, weight, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        head_gemv(x, weight, out)
    for value in (2, 3):
        w_uv.fill_(value)
        finalize_model_weights(cache)
        graph.replay()
        expected = torch.bmm(x.transpose(0, 1), w_uv).transpose(0, 1)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_fp8_projection_with_256_input_width():
    from vllm.models.deepseek_v32.nvidia.glm53_decode.fp8 import (
        DecodeWeights,
        Fp8DecodeProjection,
    )

    x_blocks = torch.tensor([[0.5, -0.25], [0.25, 0.5]], device="cuda")
    scales = torch.tensor([[0.5, 2.0], [0.25, 1.0]], device="cuda").T
    x = x_blocks.repeat_interleave(128, dim=1).bfloat16()
    weight = torch.ones(256, 256, device="cuda").to(torch.float8_e4m3fn)
    projection = Fp8DecodeProjection(weight, scales, ue8m0=False)
    projection.prepare([2])

    expected = (128 * x_blocks @ scales.T).repeat_interleave(128, dim=1)
    torch.testing.assert_close(projection(x), expected.bfloat16(), atol=0, rtol=0)
    scales.mul_(2)
    DecodeWeights((scales, projection.scale)).process_weights_after_loading()
    torch.testing.assert_close(projection(x), (2 * expected).bfloat16(), atol=0, rtol=0)


def _check_route_major_norm(rank, device):
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        route_major_moe_output,
    )
    from vllm.models.deepseek_v32.nvidia.glm53_decode.all_reduce_norm import (
        Glm53AllReduceNorm,
    )
    from vllm.models.deepseek_v32.nvidia.glm53_decode.moe import RouteMajorMoEOutput
    from vllm.models.glm5next.nvidia.specialized_decode.all_reduce_norm import (
        AllReduceNorm,
    )

    tokens, hidden, top_k = 6, 6144, 8
    kwargs = dict(
        hidden_size=hidden, max_num_tokens=tokens, top_k=top_k, eps=1e-5, device=device
    )
    stock = AllReduceNorm(**kwargs)
    route_major = Glm53AllReduceNorm(**kwargs)
    generator = torch.Generator(device=device).manual_seed(rank)
    values = torch.randn(tokens, top_k, hidden, generator=generator, device=device)
    values = values.bfloat16()
    weights = torch.rand(tokens, top_k, generator=generator, device=device)
    experts = torch.arange(tokens * top_k, dtype=torch.int32, device=device)
    experts = experts.view(tokens, top_k)
    valid_ids = experts.clone()
    residual = torch.ones(tokens, hidden, dtype=torch.bfloat16, device=device)
    gamma = residual[0]

    rows = values.clone()
    output = RouteMajorMoEOutput(rows, weights, experts, residual)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = route_major(output, residual, gamma)
    for padding in (slice(None, None, 2), slice(1, None, 2)):
        experts.copy_(valid_ids)
        rows.copy_(values)
        experts[:, padding] = -1
        rows[:, padding] = float("nan")
        graph.replay()
        mapped = route_major_moe_output(rows, weights, experts, None)
        expected = stock(MoEOutput(mapped, residual), residual, gamma)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.distributed(num_gpus=4)
def test_route_major_norm_replays_with_changed_padding():
    from tests.models.glm5next.tp4 import run_tp4

    run_tp4(_check_route_major_norm)
