# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch

from vllm.distributed.device_communicators.pcie_butterfly_communicator import (
    PcieButterflyCommunicator,
    butterfly_allreduce_math,
    butterfly_tp4_all_gather_math,
    butterfly_tp4_reduce_scatter_math,
)


def _make_stub_butterfly(
    world_size: int = 4,
    min_bytes: int = 8192,
    enable_tp4_ag_rs: bool = True,
) -> PcieButterflyCommunicator:
    comm = PcieButterflyCommunicator.__new__(PcieButterflyCommunicator)
    comm.disabled = False
    comm.device = torch.device("cpu")
    comm.rank = 0
    comm.world_size = world_size
    comm.min_bytes = min_bytes
    comm.enable_tp4_ag_rs = enable_tp4_ag_rs
    comm.masks = [1, 2] if world_size == 4 else [1, 2, 4]
    return comm


def test_butterfly_tp8_allreduce_exact_and_fp32_accum():
    torch.manual_seed(42)

    # 1. Exact integer BF16 permutation & reduction check (sums <= 144 <= 256)
    exact_inputs = [
        ((torch.arange(64, dtype=torch.bfloat16) % 4) + 1).reshape(8, 8)
        * (r + 1)
        for r in range(8)
    ]
    exact_ref = sum(exact_inputs)
    exact_out = butterfly_allreduce_math(exact_inputs, [1, 2, 4])
    for r in range(8):
        assert torch.equal(exact_out[r], exact_ref)

    # 2. Gaussian BF16 tensors with FP32 intermediate accumulation
    gauss_inputs = [
        torch.randn(32, 64, dtype=torch.bfloat16) for _ in range(8)
    ]
    ref = sum(x.float() for x in gauss_inputs).to(torch.bfloat16)
    out = butterfly_allreduce_math(gauss_inputs, [1, 2, 4])
    for r in range(8):
        assert out[r].shape == (32, 64)
        delta = out[r].float() - ref.float()
        rel_l2 = float(
            (delta.square().mean() / ref.float().square().mean()).sqrt().item()
        )
        assert rel_l2 < 0.005
        assert float(delta.abs().max().item()) <= 0.125


def test_butterfly_tp4_reduce_scatter_and_all_gather_parity():
    torch.manual_seed(7)
    inputs = [torch.randn(40, 32, dtype=torch.bfloat16) for _ in range(4)]
    ref_sum = sum(x.float() for x in inputs).to(torch.bfloat16)

    shards = butterfly_tp4_reduce_scatter_math(inputs)
    for r in range(4):
        assert shards[r].shape == (10, 32)
        expected = ref_sum[r * 10 : (r + 1) * 10]
        max_diff = float(
            (shards[r].float() - expected.float()).abs().max().item()
        )
        assert max_diff <= 0.125

    gathered = butterfly_tp4_all_gather_math(shards)
    concat_ref = torch.cat(shards, dim=0)
    for r in range(4):
        assert gathered[r].shape == (40, 32)
        assert torch.equal(gathered[r], concat_ref)


def test_butterfly_dispatch_gates_reject_small_or_non_cuda_tensors():
    comm = _make_stub_butterfly(world_size=4, min_bytes=8192)
    cpu_tensor = torch.ones(64, 128, dtype=torch.bfloat16)
    assert not comm.should_all_reduce(cpu_tensor)
    assert not comm.should_tp4_reduce_scatter(cpu_tensor, dim=0)
    assert not comm.should_tp4_all_gather(cpu_tensor, dim=0)

    fake_small_cuda = SimpleNamespace(
        is_cuda=True,
        device=comm.device,
        dtype=torch.bfloat16,
        is_contiguous=lambda: True,
        numel=lambda: 1024,
        dim=lambda: 2,
        shape=(16, 64),
    )
    assert not comm.should_all_reduce(fake_small_cuda)  # type: ignore[arg-type]
