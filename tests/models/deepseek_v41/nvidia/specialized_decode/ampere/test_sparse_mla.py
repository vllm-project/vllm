# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The rounding of `sparse_mla` (SM80's decode attention) against FP64."""

import pytest
import torch

from vllm.platforms import current_platform

from . import reference

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and (
            current_platform.is_device_capability_family(80)
            or current_platform.is_device_capability(90)
        )
    ),
    reason="needs an SM80 or SM90 GPU",
)

DEVICE = "cuda"
BLOCK_SIZE, WINDOW, TOP_K = 64, 128, 512


def random_inputs(tokens: int, heads: int, query_scale: float):
    """Window and compressed caches of random finite records, slot lists with some
    entries -1, their lengths, and BF16 queries."""

    def e4m3(*shape):
        codes = torch.randint(0, 256, shape, dtype=torch.uint8, device=DEVICE)
        # Magnitudes below 2: no NaN, and no single key that takes all the weight.
        return torch.where((codes & 0x7F) >= 0x40, codes & 0xBF, codes)

    def slots(blocks, width):
        indices = torch.randint(
            0, blocks * BLOCK_SIZE, (tokens, width), device=DEVICE, dtype=torch.int32
        )
        indices[:, 5::40] = -1
        lens = torch.randint(
            width // 2, width + 1, (tokens,), device=DEVICE, dtype=torch.int32
        )
        return indices, lens

    window_scales = torch.randint(
        125, 129, (16, BLOCK_SIZE, 16), dtype=torch.uint8, device=DEVICE
    )
    window = torch.cat((e4m3(16, BLOCK_SIZE, 512), window_scales), dim=-1)
    values = torch.randint(
        0, 256, (32, BLOCK_SIZE, 256), dtype=torch.uint8, device=DEVICE
    )
    # E4M3 scales between 1/8 and 1/2.
    scales = torch.randint(
        0x20, 0x30, (32, BLOCK_SIZE, 32), dtype=torch.uint8, device=DEVICE
    )
    compressed = torch.cat((values, scales), dim=-1)
    q = (torch.randn(tokens, heads, 512, device=DEVICE) * query_scale).bfloat16()
    return q, window, *slots(16, WINDOW), compressed, *slots(32, TOP_K)


def exact_sparse_mla(
    q, window, window_slots, window_lens, compressed, slots, lens, sink
):
    """The attention of `sparse_mla` in FP64, with the RoPE dims left rotated."""
    keys, valid = [], []
    for cache, indices, count, decode in (
        (window, window_slots, window_lens, reference.decode_mxfp8_record),
        (compressed, slots, lens, reference.decode_nvfp4_record),
    ):
        records = cache.flatten(0, 1)[indices.clamp_min(0).long()]
        keys.append(decode(records).double())
        columns = torch.arange(indices.shape[1], device=DEVICE)
        valid.append((indices >= 0) & (columns < count[:, None]))
    k, mask = torch.cat(keys, dim=1), torch.cat(valid, dim=1)
    scores = (q.double() @ k.transpose(1, 2)) * 512**-0.5
    scores = scores.masked_fill(~mask[:, None], float("-inf"))
    total = torch.logaddexp(scores.logsumexp(-1), sink.double()[None])
    return torch.exp(scores - total[..., None]) @ k


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("tokens", [1, 6, 48])
def test_output_is_correctly_rounded(tokens, heads):
    """Nearly every output is the FP64 result rounded to BF16: the probabilities'
    rounding must not show (with one BF16 term about 3 in 10 outputs differ)."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import sparse_mla

    torch.manual_seed(tokens)
    inputs = random_inputs(tokens, heads, query_scale=1.0)
    sink = torch.randn(heads, device=DEVICE)
    out = torch.full_like(inputs[0], float("nan"))
    sparse_mla.sparse_mla(*inputs, sink, 512**-0.5, None, None, out)
    want = exact_sparse_mla(*inputs, sink).bfloat16()
    assert (out == want).double().mean() > 0.99
