# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch tests for the BF16 grouped wo_a projection."""

import pytest
import torch

from vllm.models.deepseek_v4.nvidia.ops import o_proj


class _Platform:
    def __init__(self, *, is_cuda: bool, capability: int):
        self._is_cuda = is_cuda
        self._capability = capability

    def is_cuda(self) -> bool:
        return self._is_cuda

    def is_device_capability_family(self, capability: int) -> bool:
        return self._capability // 10 == capability // 10


@pytest.mark.parametrize(
    ("capability", "is_cuda", "num_tokens", "n_groups", "use_grouped"),
    [
        (120, True, 2, 2, True),
        (120, True, 4, 2, True),
        (120, True, 64, 2, True),
        (121, True, 4, 2, True),
        (120, True, 1, 2, False),
        (120, True, 65, 2, False),
        (120, True, 4, 8, False),
        (100, True, 4, 2, False),
        (120, False, 4, 2, False),
    ],
)
def test_grouped_wo_a_dispatch(
    monkeypatch, capability, is_cuda, num_tokens, n_groups, use_grouped
) -> None:
    torch.manual_seed(0)
    heads_per_group, head_dim = 2, 64
    nope_dim, rope_dim = 48, 16
    o_lora_rank = 32
    input_size = heads_per_group * head_dim

    wo_a = torch.nn.Module()
    wo_a.weight = torch.nn.Parameter(
        torch.randn(n_groups * o_lora_rank, input_size, dtype=torch.bfloat16),
        requires_grad=False,
    )
    o_proj_input = torch.randn(num_tokens, n_groups, input_size, dtype=torch.bfloat16)
    monkeypatch.setattr(
        o_proj, "current_platform", _Platform(is_cuda=is_cuda, capability=capability)
    )
    monkeypatch.setattr(
        o_proj,
        "fused_inv_rope_fp8_quant",
        lambda *args, **kwargs: (o_proj_input, torch.empty(0)),
    )

    grouped_weight = wo_a.weight.view(n_groups, o_lora_rank, input_size)
    expected = torch.empty(num_tokens, n_groups, o_lora_rank, dtype=torch.bfloat16)
    for g in range(n_groups):
        torch.mm(o_proj_input[:, g, :], grouped_weight[g].t(), out=expected[:, g, :])
    expected = expected.flatten(1)

    calls = []
    if use_grouped:
        orig_mm = torch.mm

        def spy_mm(*args, **kwargs):
            calls.append(args[0].shape)
            return orig_mm(*args, **kwargs)

        def fail_bmm(*args, **kwargs):
            raise AssertionError("grouped wo_a should not call torch.bmm")

        monkeypatch.setattr(torch, "mm", spy_mm)
        monkeypatch.setattr(torch, "bmm", fail_bmm)
    else:
        orig_bmm = torch.bmm

        def spy_bmm(*args, **kwargs):
            calls.append(args[0].shape)
            return orig_bmm(*args, **kwargs)

        def fail_mm(*args, **kwargs):
            raise AssertionError("batched wo_a should not call torch.mm")

        monkeypatch.setattr(torch, "bmm", spy_bmm)
        monkeypatch.setattr(torch, "mm", fail_mm)

    out = o_proj.deep_gemm_fp8_o_proj(
        torch.empty(
            num_tokens, n_groups * heads_per_group, head_dim, dtype=torch.bfloat16
        ),
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.float32),
        wo_a,
        lambda z: z,
        n_groups=n_groups,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        o_lora_rank=o_lora_rank,
        einsum_recipe=(1, 1, 128),
        tma_aligned_scales=True,
    )

    assert len(calls) == (n_groups if use_grouped else 1)
    torch.testing.assert_close(out, expected)
