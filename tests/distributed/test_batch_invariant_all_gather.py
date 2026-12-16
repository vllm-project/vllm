# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Under batch invariance the TP all-gathers run on a second NCCL communicator
without the batch-invariance pins; reductions stay on the pinned one."""

import pytest
import ray
import torch

import vllm.utils.nccl as nccl_utils
from vllm.distributed.parallel_state import get_tp_group, graph_capture
from vllm.model_executor.determinism import batch_invariant as bi

from ..utils import (
    cuda_communicator,
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)


def _shard(rank: int, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000 * rows + rank)
    if dtype == torch.int64:
        return torch.randint(-(2**40), 2**40, (rows, cols), generator=gen)
    shard = torch.randn(rows, cols, generator=gen).to(dtype)
    # Negative zeros, alone and next to a positive zero.
    shard[0, :4] = torch.tensor([-0.0, 0.0, -0.0, -0.0])
    return shard


_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _assert_same_bits(out: torch.Tensor, ref: torch.Tensor, case: str) -> None:
    bits = _BITS.get(out.dtype)
    if bits is not None:
        out, ref = out.view(bits), ref.view(bits)
    assert torch.equal(out.cpu(), ref), case


_NCCL_OPS = (
    "all_reduce",
    "all_gather",
    "all_gatherv",
    "all_to_all_single",
    "reduce_scatter",
    "reduce_scatterv",
    "reduce",
    "scatter",
    "broadcast",
)


def _record_nccl_calls(m: pytest.MonkeyPatch, comms: dict) -> list[tuple[str, str]]:
    """Wrap each communicator's collectives to record (communicator, op)."""
    calls: list[tuple[str, str]] = []

    def recorder(name: str, op: str, call):
        def record(*args, **kwargs):
            calls.append((name, op))
            return call(*args, **kwargs)

        return record

    for name, comm in comms.items():
        for op in _NCCL_OPS:
            m.setattr(comm, op, recorder(name, op, getattr(comm, op)))
    return calls


@ray.remote(num_gpus=1, max_calls=1)
def bi_tp_all_gather(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        bi.override_envs_for_invariance()
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        tp = get_tp_group()
        gather_comm = cuda_communicator(tp).gather_comm
        pinned_comm = cuda_communicator(tp).pynccl_comm
        assert gather_comm is not None and gather_comm is not pinned_comm
        # Gathers give the same bits on either communicator, so the bit checks
        # alone cannot catch a gather routed back to the pinned one.
        calls = _record_nccl_calls(m, {"gather": gather_comm, "pinned": pinned_comm})

        def routed(expected: set[tuple[str, str]], case: str, collective, *args):
            calls.clear()
            out = collective(*args)
            assert set(calls) == expected, f"{case}: NCCL calls {calls}"
            return out

        gather = {("gather", "all_gather")}
        gatherv = {("gather", "all_gatherv")}

        cols = 4096
        for dtype in [torch.bfloat16, torch.float32, torch.int64]:
            for rows in [1, 32, 300]:
                case = f"{dtype}, {rows} rows"
                x = _shard(rank, rows, cols, dtype).to(device)
                shards = [_shard(r, rows, cols, dtype) for r in range(tp_size)]
                out = routed(gather, case, tp.all_gather, x, -1)
                _assert_same_bits(out, torch.cat(shards, dim=-1), case)
                out = routed(gather, case, tp.all_gather, x, 0)
                _assert_same_bits(out, torch.cat(shards), case)

        sizes = [3 + r for r in range(tp_size)]
        shards = [_shard(r, sizes[r], 256, torch.bfloat16) for r in range(tp_size)]
        x = shards[rank].to(device)
        out = routed(gatherv, "gatherv", tp.all_gatherv, x, 0, sizes)
        _assert_same_bits(out, torch.cat(shards), "gatherv")
        outs = routed(gatherv, "gatherv list", tp.all_gatherv, [x, x.float()], 0, sizes)
        _assert_same_bits(outs[0], torch.cat(shards), "gatherv list")
        _assert_same_bits(outs[1], torch.cat(shards).float(), "gatherv list")

        x = _shard(rank, 32, cols, torch.bfloat16).to(device)
        shards = [_shard(r, 32, cols, torch.bfloat16) for r in range(tp_size)]
        with graph_capture(device=device) as ctx:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                graph_out = routed(gather, "CUDA graph", tp.all_gather, x, -1)
        graph.replay()
        torch.accelerator.synchronize()
        _assert_same_bits(graph_out, torch.cat(shards, dim=-1), "CUDA graph")

        # Reductions stay on the pinned communicator. The inputs are small
        # integers, which sum exactly in any order. The custom all-reduce
        # declines int64 and sizes that are not a multiple of 16 bytes, so
        # these all-reduces fall through to NCCL.
        def full(*shape: int, dtype=torch.float32) -> torch.Tensor:
            return torch.full(shape, rank + 1, dtype=dtype, device=device)

        total = tp_size * (tp_size + 1) // 2

        def assert_total(out: torch.Tensor, case: str) -> None:
            assert torch.equal(out, torch.full_like(out, total)), case

        all_reduce = {("pinned", "all_reduce")}
        for case, x in [
            ("all_reduce int64", full(4, 8, dtype=torch.int64)),
            ("all_reduce 20 bytes", full(5)),
        ]:
            assert_total(routed(all_reduce, case, tp.all_reduce, x), case)

        # Under batch invariance a floating-point reduce_scatter exchanges rows
        # with an all-to-all and sums them in a fixed order; reduce_scatterv
        # reduces to rank 0 and scatters above two ranks.
        x = full(4 * tp_size, 8)
        case = "reduce_scatter"
        expected = {("pinned", "all_to_all_single")}
        assert_total(routed(expected, case, tp.reduce_scatter, x, 0), case)
        case = "reduce_scatter int64"
        expected = {("pinned", "reduce_scatter")}
        out = routed(expected, case, tp.reduce_scatter, x.long(), 0)
        assert_total(out, case)
        reduce_scatter = {("pinned", "reduce_scatter")}
        root_scatter = {("pinned", "reduce"), ("pinned", "scatter")}
        case = "reduce_scatterv"
        expected = root_scatter if tp_size > 2 else reduce_scatter
        assert_total(routed(expected, case, tp.reduce_scatterv, x, 0), case)
        case = "reduce_scatterv sizes"
        expected = root_scatter if tp_size > 2 else {("pinned", "reduce_scatterv")}
        out = routed(expected, case, tp.reduce_scatterv, full(sum(sizes), 8), 0, sizes)
        assert out.shape[0] == sizes[rank], case
        assert_total(out, case)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_bi_tp_all_gather(monkeypatch: pytest.MonkeyPatch, tp_size):
    if tp_size > torch.accelerator.device_count():
        pytest.skip("Not enough GPUs to run the test.")
    if not nccl_utils._nccl_has_no_cache():
        pytest.skip("Needs NCCL >= 2.29.7 to lift the batch-invariance pins.")
    multi_process_parallel(monkeypatch, tp_size, 1, bi_tp_all_gather)
