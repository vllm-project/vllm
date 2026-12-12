# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

import pytest
import torch

from vllm.distributed.aux_output_connector.routed_experts_codec import (
    EliasFanoFormat,
    decode_reference,
    encode_reference,
)
from vllm.model_executor.layers.fused_moe.routed_experts_encoder import (
    RoutedExpertsRowEncoder,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="NVRTC encoder is CUDA-only"
)


@functools.cache
def _encoder(fmt: EliasFanoFormat) -> RoutedExpertsRowEncoder:
    return RoutedExpertsRowEncoder(fmt, torch.device("cuda"))


def _ids(num_rows, topk, num_experts, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.rand(num_rows, num_experts, generator=gen).argsort(-1)[:, :topk]
    kind = torch.randint(0, 6, (num_rows,), generator=gen)
    ids[kind == 0] = -1
    ids[kind == 1, 0] = num_experts
    ids[kind == 2, -1] = -3
    return ids.to(dtype)


@pytest.mark.parametrize(
    "num_experts,topk",
    [
        (512, 10),
        (516, 10),
        (64, 8),
        (8, 8),
        (2, 1),
        (256, 22),
        (65536, 3),
        (300, 16),
        (512, 22),
        (1000, 20),
        (256, 64),
    ],
)
@pytest.mark.parametrize("num_rows", [1, 33, 1000])
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.int64])
def test_kernel_matches_reference(num_experts, topk, num_rows, dtype):
    if dtype == torch.int16 and num_experts > 32767:
        pytest.skip("ids do not fit int16")
    fmt = EliasFanoFormat.create(num_experts, topk)
    ids = _ids(num_rows, topk, num_experts, dtype, seed=num_rows + topk)
    # A strided view, as the router hands over a column slice.
    wide = torch.zeros(num_rows, topk + 3, dtype=dtype)
    wide[:, 1 : topk + 1] = ids
    ids_cuda = wide.cuda()[:, 1 : topk + 1]
    # Write into the middle of wider records; the other bytes stay untouched.
    records = torch.full((num_rows, 3 * fmt.row_bytes), 0xAB, dtype=torch.uint8)
    records = records.cuda()
    out = records[:, fmt.row_bytes : 2 * fmt.row_bytes]
    _encoder(fmt)(ids_cuda, out)
    torch.accelerator.synchronize()
    expected = encode_reference(ids[:, None, :], fmt)
    assert torch.equal(out.cpu(), expected)
    assert (records[:, : fmt.row_bytes] == 0xAB).all()
    assert (records[:, 2 * fmt.row_bytes :] == 0xAB).all()
    valid = ((ids >= 0) & (ids < num_experts)).all(-1, keepdim=True)
    sorted_ids = torch.where(valid, ids.long().sort(-1).values, -1)
    assert torch.equal(decode_reference(out.cpu(), fmt, 1)[:, 0], sorted_ids)


@pytest.mark.parametrize("num_experts,topk", [(512, 10), (1000, 21)])
@pytest.mark.parametrize("num_rows", [1, 33, 4096])
def test_vectorized_kernel_matches_reference(num_experts, topk, num_rows):
    fmt = EliasFanoFormat.create(num_experts, topk)
    ids = _ids(num_rows, topk, num_experts, torch.int32, seed=num_rows)
    # Contiguous int32 rows with an even stride take the int2 load path.
    padded = torch.zeros(num_rows, topk + topk % 2, dtype=torch.int32)
    padded[:, :topk] = ids
    rb = fmt.row_bytes
    out = torch.zeros(num_rows, 3 * rb, dtype=torch.uint8, device="cuda")
    _encoder(fmt)(padded.cuda()[:, :topk], out[:, rb : 2 * rb])
    torch.accelerator.synchronize()
    assert torch.equal(
        out[:, rb : 2 * rb].cpu(), encode_reference(ids[:, None, :], fmt)
    )
    assert not out[:, :rb].any() and not out[:, 2 * rb :].any()


def test_kernel_replays_in_cuda_graph():
    fmt = EliasFanoFormat.create(512, 10)
    ids = torch.zeros(384, 10, dtype=torch.int32, device="cuda")
    out = torch.zeros(384, fmt.row_bytes, dtype=torch.uint8, device="cuda")
    encode = _encoder(fmt)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        encode(ids, out)
    for seed in range(3):
        new_ids = _ids(384, 10, 512, torch.int32, seed)
        ids.copy_(new_ids)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(out.cpu(), encode_reference(new_ids[:, None, :], fmt))
