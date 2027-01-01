# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TP all-reduce fused with the wide-residual write, reads, RMSNorm and MXFP8
quantization, against float64 and an all-gather."""

import pytest
import torch
from torch.multiprocessing import spawn

from tests.utils import (
    ensure_current_vllm_config,
    init_test_distributed_environment,
    multi_gpu_marks,
)
from vllm.distributed import cleanup_dist_env_and_memory, get_tp_group
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.models.mistral.mistral5.nvidia import all_reduce_wide_residual as fused
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

TP, HIDDEN, STREAMS, MAX_FORGET, EPS = 4, 5632, 3, 0.1, 1e-5
pytestmark = [
    pytest.mark.skipif(
        not (current_platform.is_cuda() and current_platform.has_device_capability(90)),
        reason="needs Hopper or newer GPUs",
    ),
    *multi_gpu_marks(num_gpus=TP),
]
# Both protocols and every Hopper / Blackwell kernel geometry.
ROWS = (1, 3, 8, 9, 16, 17, 32, 33, 64, 65, 200)


def _randn(*shape: int, seed: int) -> torch.Tensor:
    g = torch.Generator("cuda").manual_seed(seed)
    return torch.randn(*shape, generator=g, device="cuda")


def _partial(rows: int, seed: int) -> torch.Tensor:
    x = _randn(rows, HIDDEN, seed=seed * TP + get_tp_group().rank_in_group).bfloat16()
    # Packed +0/-0 pairs collide with the Lamport sentinel.
    x[:, :16] = 0
    x[:, 9:16:2] = -0.0
    return x


def _all_reduced(partial: torch.Tensor) -> torch.Tensor:
    """FP32 sum in rank order, rounded once."""
    total, *others = get_tp_group().all_gather(partial[None], dim=0).float()
    for other in others:
        total = total + other
    return total.bfloat16()


def _boundary(streams, partial, extra, write, retention, max_forget, reads, flags):
    _, store1, quantize1, read2, store2, quantize2 = flags
    second = reads[1] if read2 else (None, None)
    return torch.ops.vllm.mistral5_fused_allreduce_wide_write_read_rms_norm(
        streams, partial, extra, write, retention, max_forget,
        *reads[0], EPS, store1, quantize1, *second, EPS, store2, quantize2,
    )  # fmt: skip


def _check_outputs(dtype: torch.dtype) -> None:
    """Every output within its roundings of the float64 result."""
    write, retention, *read = _randn(4, STREAMS, seed=0).unbind()
    gamma = [(1 + 0.1 * _randn(HIDDEN, seed=s)).bfloat16() for s in (1, 2)]
    reads = list(zip(read, gamma, strict=True))
    unit = torch.finfo(dtype).eps / 2
    variants = (
        fused._MISTRAL5_BF16_VARIANTS + fused._MISTRAL5_MXFP8_VARIANTS
        if current_platform.has_device_capability(100)
        else fused._MISTRAL5_BF16_VARIANTS
    )
    for rows in ROWS:
        streams = _randn(rows, STREAMS, HIDDEN, seed=rows).to(dtype)
        partial, extra = _partial(rows, rows), _randn(rows, HIDDEN, seed=3).bfloat16()
        update = _all_reduced(partial).double()
        for flags in variants:
            inputs = streams.flatten(1), partial, extra if flags[0] else None
            weights = write, retention, MAX_FORGET, reads
            stored_flags = (flags[0], True, *flags[2:4], flags[3], flags[5])
            new, *outputs = _boundary(*inputs, *weights, flags)
            _, *stored = _boundary(*inputs, *weights, stored_flags)
            new = new.view_as(streams).double()
            u = (update + extra.double() if flags[0] else update).unsqueeze(1)
            w = 2 * write.double().sigmoid()[:, None]
            r = 1 - MAX_FORGET * (-retention.double()).sigmoid()[:, None]
            slack = 2.0**-21 * ((u * w).abs() + (streams * r).abs())
            exact = u * w + streams * r
            assert ((new - exact).abs() <= unit * exact.abs() + slack).all()

            for i, (logit, norm) in enumerate(reads[: 1 + flags[3]]):
                store, quantize = flags[1 + 3 * i : 3 + 3 * i]
                _, q, scales = outputs[3 * i : 3 * i + 3]
                normed = stored[3 * i]
                terms = logit.sigmoid().to(dtype).double()[:, None] * new
                mix, magnitude = terms.sum(1), terms.abs().sum(1)
                rstd = (mix.square().mean(-1, keepdim=True) + EPS).rsqrt()
                exact = mix * rstd * norm.double()
                # BF16 roundings of the mix, of the RMS through it and of the result.
                bound = 3.01 * 2.0**-8 * exact.abs()
                bound += 2.0**-20 * magnitude * rstd * norm.double()
                assert ((normed.double() - exact).abs() <= bound).all()
                if store:
                    assert torch.equal(outputs[3 * i], normed)
                if quantize:
                    want, want_scales = mxfp8_e4m3_quantize(normed, True)
                    assert torch.equal(q.view(torch.uint8), want.view(torch.uint8))
                    assert torch.equal(scales, want_scales.view(-1))


def _check_order(dtype: torch.dtype) -> None:
    """Boundaries chained in replayed graphs as in a model: each reads the streams of
    the one before, and every other one all-reduces the norm that it wrote. Each adds
    its all-reduced update to its streams, bit for bit."""
    zeros = torch.zeros(STREAMS, device="cuda")
    reads = [(zeros, torch.ones(HIDDEN, device="cuda").bfloat16())]
    # Write and retention weights of one; one read, stored in BF16.
    args = None, zeros, zeros + torch.inf, 1.0, reads, (False, True, *[False] * 4)

    def chain(streams, partials):
        links = []
        for x in partials:
            for _ in range(2):
                out, normed, *_ = _boundary(streams, x, *args)
                links.append((streams, x, out))
                streams, x = out, normed
        return links

    graphs = []
    for rows in ROWS:
        streams = _randn(rows, STREAMS * HIDDEN, seed=rows).to(dtype)
        partials = [_partial(rows, seed) for seed in range(4)]
        chain(streams, partials)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            links = chain(streams, partials)
        graphs.append((graph, partials, links))
    for step in range(200):
        for graph, partials, links in graphs:
            for x in partials:
                x.copy_(x.roll(1 + step, dims=1))
            graph.replay()
            for streams, x, out in links:
                want = streams.float() + _all_reduced(x).float().repeat(1, STREAMS)
                assert torch.equal(out, want.to(dtype))


@ensure_current_vllm_config()
def _worker(rank: int, port: str, dtype: torch.dtype) -> None:
    torch.accelerator.set_device_index(rank)
    init_test_distributed_environment(TP, 1, rank, port, local_rank=rank)
    assert fused.warmup_fused_allreduce_wide_residual(
        hidden_size=HIDDEN, num_streams=STREAMS, stream_dtype=dtype
    )
    _check_outputs(dtype)
    _check_order(dtype)
    cleanup_dist_env_and_memory()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_all_reduce_wide_residual(dtype: torch.dtype):
    spawn(_worker, args=(str(get_open_port()), dtype), nprocs=TP)
