# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.split_ag_rs import (
    _piece_sizes,
    _reserve_unsplit_workspace,
    _supports_layout,
    try_split,
)


@pytest.mark.parametrize(
    "sizes,width,expected",
    [
        ([15360, 15360, 17408, 17408], 5120, True),
        ([15360, 15360, 17408, 17408], 1280, False),
        ([15360, 15360, 17408, 17408], 2560, True),
        ([30720, 30720, 34816, 34816], 2560, True),
        ([8192] * 4, 5120, True),
        ([8191, 8192, 8192, 8192], 5120, False),
        ([20480, 16384, 16384, 12288], 5120, True),
        ([20481, 16384, 16384, 12287], 5120, True),
        ([1, 32768, 32768, 32768], 5120, False),
        ([0, 32768, 32768, 32768], 5120, False),
        ([32768, 32769], 5120, True),
        ([16384, 16384], 5120, True),
        ([16384, 16383], 5120, False),
        ([65536], 5120, False),
    ],
)
def test_layout(sizes, width, expected):
    assert _supports_layout(sizes, width, 2) is expected


@pytest.mark.parametrize(
    "sizes,chunks,min_tokens,expected",
    [
        ([3, 65536], 3, None, True),
        ([2, 65536], 3, None, False),
        ([32768, 32768], 1, None, False),
        ([2048, 2048], 3, 4096, True),
        ([2048, 2047], 3, 4096, False),
    ],
)
def test_layout_slices_and_token_gate(sizes, chunks, min_tokens, expected):
    """Every rank needs a row per slice; a token gate replaces the byte gate."""
    assert _supports_layout(sizes, 5120, 2, chunks, min_tokens) is expected


def test_restore_sizes_on_nested_error():
    original = [5, 6, 7, 8]
    first = [2, 3, 3, 4]
    metadata = SimpleNamespace(local_sizes=original)
    with _piece_sizes(metadata, first):
        with pytest.raises(ValueError), _piece_sizes(metadata, [1, 1, 1, 2]):
            raise ValueError
        assert metadata.local_sizes is first
    assert metadata.local_sizes is original


def test_no_forward_context():
    assert try_split(*(None,) * 10) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU allocator")
def test_whole_fallback_fits_after_split_warmup():
    from vllm.v1.worker.workspace import WorkspaceManager

    manager = WorkspaceManager(torch.device("cuda"))
    width = 5120
    full = [8192] * 4
    smaller = [8191] * 4
    dtype = torch.bfloat16
    assert _supports_layout(full, width, dtype.itemsize)
    assert not _supports_layout(smaller, width, dtype.itemsize)
    _reserve_unsplit_workspace(manager, sum(full), width, dtype)
    manager.get_simultaneous(((sum(full) // 2, width), dtype))
    manager.lock()
    (fallback,) = manager.get_simultaneous(((sum(smaller), width), dtype))
    assert fallback.shape == (sum(smaller), width)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm"
)
def test_pynccl_and_device_see_same_stream():
    from vllm.model_executor.layers.fused_moe.split_ag_rs import _make_comm_stream
    from vllm.utils.torch_utils import current_stream

    previous = current_stream()
    side = _make_comm_stream(previous.device)
    with torch.cuda.stream(side):
        assert current_stream().cuda_stream == side.cuda_stream
        assert torch.cuda.current_stream().cuda_stream == side.cuda_stream
    assert current_stream().cuda_stream == previous.cuda_stream


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm"
)
def test_comm_stream_with_all_cus_is_plain_stream():
    from vllm.model_executor.layers.fused_moe.split_ag_rs import _make_comm_stream

    device = torch.cuda.current_stream().device
    side = _make_comm_stream(device)
    assert not isinstance(side, torch.cuda.ExternalStream)
    assert side.cuda_stream != torch.cuda.current_stream(device).cuda_stream


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm"
)
def test_queue_survives_allocator_reuse():
    import gc

    from vllm.model_executor.layers.fused_moe.split_ag_rs import _make_comm_stream

    compute = torch.cuda.current_stream()
    device = compute.device
    for value in (3, 7):
        side = _make_comm_stream(device)
        handle = side.cuda_stream
        with torch.cuda.stream(side):
            buf = torch.full((32768,), value, device=device)
        compute.wait_stream(side)
        buf.record_stream(compute)
        actual = buf.sum()
        del buf, side
        gc.collect()
        torch.accelerator.empty_cache()
        assert actual.item() == 32768 * value
        assert _make_comm_stream(device).cuda_stream == handle


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm"
)
@pytest.mark.parametrize(
    ("uses_alias", "fail_second"), [(True, False), (False, False), (True, True)]
)
@pytest.mark.parametrize(("sizes", "chunks"), [([5, 3, 7, 6], 2), ([5, 7], 3)])
def test_split_workspace_lifetime(monkeypatch, uses_alias, fail_second, sizes, chunks):
    from vllm.model_executor.layers.fused_moe import split_ag_rs

    metadata = SimpleNamespace(local_sizes=sizes)
    monkeypatch.setattr(
        split_ag_rs,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=metadata),
    )
    device = torch.device("cuda", torch.accelerator.current_device_index())
    hidden = torch.arange(20, dtype=torch.float32, device=device).reshape(5, 4)
    scratch = hidden.new_empty((sum(sizes), 4))
    seen_alias = []
    failed = False

    def prepare(x, weights, ids, *_args):
        assert x.shape[0] == metadata.local_sizes[0]
        return x, None, None, ids, weights

    def compute(*, a1q, output_alias, **_kwargs):
        nonlocal failed
        seen_alias.append(None if output_alias is None else tuple(output_alias.shape))
        dest = output_alias if uses_alias and output_alias is not None else scratch
        dest = dest[: a1q.shape[0]]
        torch.add(a1q, 3, out=dest)
        if fail_second and output_alias is None:
            failed = True
            raise RuntimeError("injected second expert failure")
        return dest

    def finalize(output, result, *_args):
        output.copy_(result)

    kernel = SimpleNamespace(
        _prepare=prepare,
        _fused_experts=compute,
        _finalize=finalize,
        fused_experts=SimpleNamespace(output_hidden_dim=lambda width: width),
    )
    route = hidden[:, :1].contiguous()
    side = split_ag_rs._make_comm_stream(device)
    args = (
        kernel,
        *(hidden, hidden, hidden, route, route, None, 1, None, 0, sizes, side),
        chunks,
    )
    if fail_second:
        cleanup = []
        original_wait = torch.cuda.Stream.wait_stream

        def observe_wait(stream, other):
            if failed:
                cleanup.append((stream.cuda_stream, other.cuda_stream))
            return original_wait(stream, other)

        monkeypatch.setattr(torch.cuda.Stream, "wait_stream", observe_wait)
        with pytest.raises(RuntimeError, match="injected second expert failure"):
            split_ag_rs._split(*args)
        main = torch.cuda.current_stream().cuda_stream
        assert cleanup == [(side.cuda_stream, main), (main, side.cuda_stream)]
    else:
        output = split_ag_rs._split(*args)
        scratch.fill_(-100)
        torch.testing.assert_close(output, hidden + 3)
    # Every slice but the last gets a private output; the last may use the
    # shared workspace because its combine is joined before returning.
    slice_rows = [
        sum(n * (k + 1) // chunks - n * k // chunks for n in sizes)
        for k in range(chunks)
    ]
    assert seen_alias == [(rows, 4) for rows in slice_rows[:-1]] + [None]
    assert metadata.local_sizes is sizes


def _split_vs_whole_worker(rank, dp_port, cases):
    """One DP rank: the real naive prepare/finalize and AG/RS manager around a
    row-wise experts stand-in, split vs whole."""
    import types

    import vllm.distributed.device_communicators.all2all as all2all
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.model_executor.layers.fused_moe import split_ag_rs
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEKernelModularImpl,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP,
    )
    from vllm.platforms import current_platform

    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=2,
            data_parallel_rank=rank,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            _data_parallel_master_port_list=[dp_port],
        )
    )
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=rank,
            backend=current_platform.dist_backend,
        )
        ensure_model_parallel_initialized(1, 1)

        metadata = SimpleNamespace(local_sizes=None)
        metadata.get_chunk_sizes_across_dp_rank = lambda: metadata.local_sizes
        context = SimpleNamespace(dp_metadata=metadata)
        all2all.get_forward_context = lambda: context
        split_ag_rs.get_forward_context = lambda: context

        width = 256
        scratch = torch.empty((8192 * width,), dtype=torch.bfloat16, device=device)

        def experts(*, a1q, topk_weights, topk_ids, output_alias, **_kwargs):
            # Row-wise and rank-dependent, so the reduce-scatter matters. Like
            # a workspace, the shared scratch is reused by every call.
            out = output_alias
            if out is None:
                out = scratch[: a1q.numel()].view(a1q.shape)
            scale = topk_weights.sum(-1, keepdim=True) + topk_ids[:, :1] + rank
            torch.mul(a1q, scale.to(a1q.dtype), out=out)
            return out

        kernel = SimpleNamespace(
            prepare_finalize=MoEPrepareAndFinalizeNaiveDPEPModular(),
            fused_experts=SimpleNamespace(
                quant_config=None,
                expects_unquantized_inputs=True,
                finalize_weight_and_reduce_impl=TopKWeightAndReduceNoOP,
                output_hidden_dim=lambda w: w,
            ),
            _fused_experts=experts,
        )
        for name in ("_prepare", "_finalize"):
            method = getattr(FusedMoEKernelModularImpl, name)
            setattr(kernel, name, types.MethodType(method, kernel))
        side = split_ag_rs._make_comm_stream(device)

        # The shared-expert window runs the real DeepSeek-V4 shared MLP in two
        # stages (BF16 weights; the same on both ranks).
        from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
            SharedExperts,
        )
        from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

        mlp = DeepseekV4MLP(width, 384, "silu", reduce_results=False)
        cpu_gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for param in mlp.parameters():
                param.copy_(torch.randn(param.shape, generator=cpu_gen) * 0.05)
        mlp = mlp.to(device=device, dtype=torch.bfloat16)
        shared = SharedExperts(mlp, None, False, lambda: True)

        for sizes, chunks in cases:
            gen = torch.Generator(device=device).manual_seed(1000 * rank + chunks)
            n = sizes[rank]
            hidden = torch.randn(
                (n, width), generator=gen, device=device, dtype=torch.bfloat16
            )
            weights = torch.rand((n, 4), generator=gen, device=device)
            ids = torch.randint(0, 8, (n, 4), generator=gen, device=device)
            ids = ids.to(torch.int32)

            metadata.local_sizes = sizes
            q, _, _, gathered_ids, gathered_weights = kernel._prepare(
                hidden, weights, ids, 8, None, False
            )
            whole = hidden.new_empty(hidden.shape)
            fused = experts(
                a1q=q,
                topk_weights=gathered_weights,
                topk_ids=gathered_ids,
                output_alias=None,
            )
            kernel._finalize(
                whole, fused, hidden, gathered_weights, gathered_ids, False, None, None
            )
            split = split_ag_rs._split(
                kernel, hidden, hidden, hidden, ids, weights, None, 8, None,
                rank, sizes, side, chunks,
            )  # fmt: skip
            torch.accelerator.synchronize()
            assert metadata.local_sizes is sizes
            assert torch.equal(split, whole), (sizes, chunks)

            reference = mlp(hidden)
            staged = mlp.forward_down(mlp.forward_gate_up(hidden))
            assert torch.equal(staged, reference)
            split = split_ag_rs._split(
                kernel, hidden, hidden, hidden, ids, weights, None, 8, None,
                rank, sizes, side, chunks, (shared, hidden),
            )  # fmt: skip
            torch.accelerator.synchronize()
            assert torch.equal(split, whole), (sizes, chunks, "window")
            assert torch.equal(shared.output, reference), (sizes, chunks)

            # Shared experts handed to a layer that is not split run inline.
            assert not split_ag_rs.try_split(
                kernel, hidden, hidden, hidden, ids, weights, None, 8, None,
                False, shared, hidden,
            )  # fmt: skip
            assert torch.equal(shared.output, reference), (sizes, chunks)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.hip
    or torch.accelerator.device_count() < 2,
    reason="requires two ROCm GPUs",
)
def test_split_matches_whole_on_two_ranks():
    from vllm.utils.network_utils import get_open_port

    cases = [
        ([37, 29], 2),
        ([37, 29], 3),
        ([64, 64], 3),
        ([3, 4000], 3),
        ([4096, 3001], 2),
        ([4096, 3001], 3),
    ]
    torch.multiprocessing.spawn(
        _split_vs_whole_worker, args=(get_open_port(), cases), nprocs=2
    )
