# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AMD sublayer boundary on its stock path (no fused `amd_kernels`
route): a decode-size step all-reduces the routed and the shared expert
partials in one call and gives the same output as two calls."""

import pytest
import ray
import torch

from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce

HIDDEN = 8192


@ray.remote(num_gpus=1, max_calls=1)
def _packed_matches_two_all_reduces(
    monkeypatch, tp_size, pp_size, rank, distributed_init_port
):
    from vllm.models.ergo.amd.ops import norm

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        # The partials differ per rank; the rest of the boundary is replicated.
        partials = torch.Generator(device=device).manual_seed(rank)
        replicated = torch.Generator(device=device).manual_seed(tp_size)

        def randn(*shape, generator=replicated):
            return torch.randn(*shape, generator=generator, device=device)

        post_weight, branch_coef, residual_coef, next_weight, shared_scale = (
            randn(HIDDEN) for _ in range(5)
        )
        reduced = []

        def recording_all_reduce(x):
            reduced.append(tuple(x.shape))
            return tensor_model_parallel_all_reduce(x)

        m.setattr(norm, "tensor_model_parallel_all_reduce", recording_all_reduce)
        boundary = norm.AllReduceBoundary("ergo_boundary_ffn")
        # The model turns packing on for gfx950 without xGMI only; this compares
        # the packed path wherever the test runs.
        boundary.packed_max_rows = norm.PACKED_MAX_ROWS
        for rows in (1, 56, norm.PACKED_MAX_ROWS):
            branch, shared = randn(2, rows, HIDDEN, generator=partials).bfloat16()
            args = (randn(rows, HIDDEN), post_weight, branch_coef, residual_coef)
            args += (next_weight, 1e-6)
            reduced.clear()
            packed = boundary(branch, *args, shared=shared, shared_scale=shared_scale)
            assert reduced == [(2 * rows, HIDDEN)]
            # With two ranks every element is the same sum either way.
            reference = norm.residual_norm(
                tensor_model_parallel_all_reduce(branch),
                *args,
                shared=tensor_model_parallel_all_reduce(shared),
                shared_scale=shared_scale,
            )
            for out, ref in zip(packed, reference):
                assert torch.equal(out, ref), rows


def test_packed_partials_match_two_all_reduces(monkeypatch):
    if torch.accelerator.device_count() < 2:
        pytest.skip("Requires two GPUs")
    multi_process_parallel(monkeypatch, 2, 1, _packed_matches_two_all_reduces)
