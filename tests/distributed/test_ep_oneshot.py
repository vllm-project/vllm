# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The one-shot all-gather / reduce-scatter of the MoE dispatch / combine must
match NCCL bit for bit, or decline the call so that the caller uses NCCL.

The CPU tests check that `--all2all-backend allgather_reducescatter_oneshot` is
an all-gather / reduce-scatter choice, and drive the reduce-scatter order probe
with simulated NCCL orders (the real order cannot be forced). The GPU test
compares the one-shot collectives with PyNccl on 4 ranks, including the calls
they must decline.
"""

import random
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from transformers import PreTrainedConfig

from vllm.config import ParallelConfig
from vllm.config.kernel import (
    FLASHINFER_MOE_EP_BACKENDS,
    bind_passthrough_all2all_backend,
)
from vllm.distributed.device_communicators import ep_oneshot
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.parallel_state import (
    get_world_group,
    init_distributed_environment,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.network_utils import get_open_port
from vllm.utils.system_utils import update_environment_variables

ONESHOT = "allgather_reducescatter_oneshot"
WORLD = 4
CPU = torch.device("cpu")
PROBE_SIZES = [1, 3, 64]
PROBE_WIDTH = 256


def _probe_rs(rank: int, order_for_rows):
    """A CPU reduce-scatter of the probe inputs that sums this rank's chunk in
    the order `order_for_rows(rows)` returns: ("chain", (a, b, c, d)) for
    `((a + b) + c) + d` or ("tree", (a, b, c, d)) for `(a + b) + (c + d)`."""

    def rs(out: torch.Tensor, inp: torch.Tensor) -> None:
        rows = out.shape[0]
        xs = ep_oneshot.probe_inputs(rows, PROBE_WIDTH, out.device)
        assert torch.equal(xs[rank], inp)
        v = [x[rank * rows : (rank + 1) * rows] for x in xs]
        kind, (a, b, c, d) = order_for_rows(rows)
        if kind == "chain":
            out.copy_(((v[a] + v[b]) + v[c]) + v[d])
        else:
            out.copy_((v[a] + v[b]) + (v[c] + v[d]))

    return rs


@pytest.mark.parametrize("rank", range(WORLD))
def test_probe_identifies_ring_order(rank: int):
    # NCCL's ring reduce-scatter sums rank c's chunk starting at the next rank.
    a, b, c = ((rank + i) % WORLD for i in (1, 2, 3))
    rs = _probe_rs(rank, lambda rows: ("chain", (a, b, c, rank)))
    order = ep_oneshot.probe_order(rs, rank, PROBE_WIDTH, PROBE_SIZES, CPU)
    assert order is not None
    assert set(order[:2]) == {a, b} and order[2:] == (c, rank)


def test_probe_rejects_tree_order():
    rs = _probe_rs(0, lambda rows: ("tree", (0, 1, 2, 3)))
    assert ep_oneshot.probe_order(rs, 0, PROBE_WIDTH, PROBE_SIZES, CPU) is None


def test_probe_rejects_order_that_changes_with_size():
    rs = _probe_rs(
        0, lambda rows: ("chain", (1, 2, 3, 0) if rows < 64 else (2, 3, 1, 0))
    )
    assert ep_oneshot.probe_order(rs, 0, PROBE_WIDTH, PROBE_SIZES, CPU) is None


def test_probe_rejects_mixed_orders():
    # e.g. two NCCL channels whose rings run in opposite directions
    def rs(out: torch.Tensor, inp: torch.Tensor) -> None:
        rows = out.shape[0]
        v = [x[:rows] for x in ep_oneshot.probe_inputs(rows, PROBE_WIDTH, CPU)]
        out.copy_(((v[1] + v[2]) + v[3]) + v[0])
        half = PROBE_WIDTH // 2
        out[:, half:] = (((v[3] + v[2]) + v[1]) + v[0])[:, half:]

    assert ep_oneshot.probe_order(rs, 0, PROBE_WIDTH, PROBE_SIZES, CPU) is None


def test_probe_inputs_separate_all_association_classes():
    xs = ep_oneshot.probe_inputs(64, PROBE_WIDTH, CPU)
    classes = ep_oneshot.association_classes([x[:64] for x in xs])
    results = [r.view(torch.int16) for _, _, r in classes]
    assert len(results) == 15
    for i, r in enumerate(results):
        assert not any(torch.equal(r, other) for other in results[i + 1 :])


def test_moe_combine_width_prefers_the_latent_width():
    latent = PreTrainedConfig(hidden_size=1024, moe_latent_size=256)
    assert ep_oneshot.moe_combine_width(latent) == 256
    assert ep_oneshot.moe_combine_width(PreTrainedConfig(hidden_size=1024)) == 1024


def test_oneshot_backend_is_an_allgather_reducescatter_choice():
    """The choice parses on the CLI, survives config resolution, and MoE layers
    take it for the all-gather / reduce-scatter backend."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    backend = parser.parse_args(["--all2all-backend", ONESHOT]).all2all_backend
    parallel_config = ParallelConfig(
        all2all_backend=backend,
        enable_expert_parallel=True,
        data_parallel_size=WORLD,
        distributed_executor_backend="mp",
    )
    assert parallel_config.all2all_backend == ONESHOT
    moe_parallel_config = replace(
        FusedMoEParallelConfig.make_no_parallel(),
        dp_size=WORLD,
        ep_size=WORLD,
        use_ep=True,
        all2all_backend=backend,
    )
    assert moe_parallel_config.use_ag_rs_all2all_kernels


def test_moe_backends_that_communicate_themselves_reject_the_choice():
    """MoE backends that dispatch and combine themselves bind `passthrough`
    only when the all2all backend is left at its default; an explicit one-shot
    choice is rejected like any other explicit backend."""
    parallel_config = ParallelConfig(all2all_backend=ONESHOT)
    for moe_backend in FLASHINFER_MOE_EP_BACKENDS:
        with pytest.raises(ValueError, match="cannot be paired"):
            bind_passthrough_all2all_backend(moe_backend, parallel_config)


WIDTH = 256
MIN_ROWS = ep_oneshot.MIN_ROWS_PER_RANK
MAX_ROWS = 512
AG_ROW_BYTES = 2 * WIDTH + 256


def _rs_input(rows: int, gen: torch.Generator, special: bool = False):
    x = torch.randn((WORLD * rows, WIDTH), generator=gen, device="cuda")
    scale = torch.randint(-8, 9, (WORLD * rows, 1), generator=gen, device="cuda")
    x = (x * torch.exp2(scale.float())).to(torch.bfloat16)
    if special:
        # signed zeros, subnormals, values that overflow to inf, a NaN row
        bits = x.view(torch.int16).view(-1)
        n = bits.numel()
        idx = torch.randint(0, n, (n // 50,), generator=gen, device="cuda")
        pats = [0, -32768, 1, -32767, 0x7F7F, -129, 0x7F80, 0x0080]
        pats_t = torch.tensor(pats, dtype=torch.int16, device="cuda")
        pick = torch.randint(0, len(pats), idx.shape, generator=gen, device="cuda")
        bits[idx] = pats_t[pick]
        if rows > 4:
            x[3] = float("nan")
    return x


def _ag_inputs(rows: int, gen: torch.Generator, quantized: bool = True):
    """A dispatch: activations (packed 4-bit with 8-bit block scales, or bf16),
    top-k weights and ids."""
    weights = torch.rand((rows, 8), generator=gen, device="cuda")
    if not quantized:
        acts = torch.randn((rows, WIDTH), generator=gen, device="cuda")
        ids = torch.randint(0, 64, (rows, 8), generator=gen, device="cuda")
        return [acts.to(torch.bfloat16), weights, ids.to(torch.int32)]
    acts = torch.randint(0, 256, (rows, WIDTH // 2), generator=gen, device="cuda")
    scales = torch.randint(0, 256, (rows, WIDTH // 16), generator=gen, device="cuda")
    ids = torch.randint(0, 64, (rows, 8), generator=gen, device="cuda")
    scales = scales.to(torch.uint8).view(torch.float8_e4m3fn)
    return [acts.to(torch.uint8), weights, ids, scales]


def _same(a: torch.Tensor | None, b: torch.Tensor) -> bool:
    return (
        a is not None
        and a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        )
    )


def _oneshot_worker(local_rank: int, port: int):
    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(WORLD),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": str(port),
        }
    )
    torch.accelerator.set_device_index(local_rank)
    init_distributed_environment()
    group = get_world_group()
    pynccl = PyNcclCommunicator(group.cpu_group, device=group.device)
    rank = group.rank_in_group
    channel = ep_oneshot.create_channel(
        group.cpu_group, rank, pynccl.reduce_scatter, MAX_ROWS, WIDTH, AG_ROW_BYTES
    )
    assert channel is not None and channel.use_rs
    gen = torch.Generator(device="cuda").manual_seed(100 + rank)
    failures: list[str] = []

    def nccl_rs(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0] // WORLD, WIDTH), dtype=x.dtype, device="cuda")
        pynccl.reduce_scatter(out, x)
        return out

    def nccl_ag(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        outs = []
        for t in tensors:
            shape = (WORLD * t.shape[0], *t.shape[1:])
            out = torch.empty(shape, dtype=t.dtype, device="cuda")
            pynccl.all_gather(out.view(torch.uint8), t.contiguous().view(torch.uint8))
            outs.append(out)
        return outs

    def check_rs(name: str, x: torch.Tensor, out: torch.Tensor | None) -> None:
        if not _same(out, nccl_rs(x)):
            failures.append(name)

    def check_ag(name: str, ts: list[torch.Tensor], outs) -> None:
        refs = nccl_ag(ts)
        if outs is None or not all(_same(o, r) for o, r in zip(outs, refs)):
            failures.append(name)

    # NCCL agrees with itself, so a bitwise comparison with it is meaningful.
    for rows in (MIN_ROWS, 333, MAX_ROWS):
        x = _rs_input(rows, gen, special=True)
        if not _same(nccl_rs(x), nccl_rs(x)):
            failures.append(f"nccl-vs-nccl {rows}")

    # Eager calls over a size sweep, with and without special values.
    for rows in (MIN_ROWS, MIN_ROWS + 1, 300, 333, 401, MAX_ROWS - 1, MAX_ROWS):
        for special in (False, True):
            x = _rs_input(rows, gen, special)
            check_rs(f"rs {rows} {special}", x, channel.reduce_scatter(x))
            out = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device="cuda")
            res = channel.reduce_scatter(x, out)
            check_rs(f"rs into {rows} {special}", x, res if res is out else None)
        for quantized in (True, False):
            ts = _ag_inputs(rows, gen, quantized)
            check_ag(f"ag {rows} {quantized}", ts, channel.all_gather(ts))

    # A long call sequence (the same on every rank) under random rank skew.
    order_rng, skew_rng = random.Random(7), random.Random(1000 + rank)
    for i in range(200):
        rows = order_rng.choice([MIN_ROWS, MIN_ROWS + 1, 300, 333, 400, 480, MAX_ROWS])
        torch.cuda._sleep(skew_rng.randint(0, 100_000))
        if i % 2:
            ts = _ag_inputs(rows, gen, quantized=i % 4 == 1)
            check_ag(f"sequence ag {i}", ts, channel.all_gather(ts))
        else:
            x = _rs_input(rows, gen)
            check_rs(f"sequence rs {i}", x, channel.reduce_scatter(x))

    # CUDA graph replays of a mixed-size sequence, with fresh inputs each time.
    sizes = [300, MIN_ROWS + 1, MAX_ROWS, MIN_ROWS, 333]
    xs = [_rs_input(rows, gen) for rows in sizes]
    ag_args = [_ag_inputs(rows, gen) for rows in sizes]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):  # warm up (compile) before the capture
        for x, a in zip(xs, ag_args):
            channel.reduce_scatter(x)
            channel.all_gather(a)
    torch.cuda.current_stream().wait_stream(stream)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [
            (channel.reduce_scatter(x), channel.all_gather(a))
            for x, a in zip(xs, ag_args)
        ]
    for replay in range(10):
        for x, a in zip(xs, ag_args):
            x.copy_(_rs_input(x.shape[0] // WORLD, gen, special=replay % 3 == 2))
            for t, new in zip(a, _ag_inputs(a[0].shape[0], gen)):
                t.copy_(new)
        graph.replay()
        for (rs_out, ag_outs), x, a in zip(outs, xs, ag_args):
            check_rs(f"graph rs {replay}", x, rs_out)
            check_ag(f"graph ag {replay}", a, ag_outs)

    # Calls the channel declines, so the caller uses NCCL.
    def zeros(*shape: int, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device="cuda")

    ag = _ag_inputs(MIN_ROWS, gen)
    declined = [
        channel.reduce_scatter(_rs_input(MIN_ROWS - 1, gen)),  # too few rows
        channel.reduce_scatter(_rs_input(MAX_ROWS + 1, gen)),  # too many rows
        channel.reduce_scatter(_rs_input(MIN_ROWS, gen).to(torch.float16)),
        channel.reduce_scatter(
            zeros(WORLD * MIN_ROWS, WIDTH + 2, dtype=torch.bfloat16)
        ),
        channel.all_gather(_ag_inputs(MIN_ROWS - 1, gen)),
        channel.all_gather(_ag_inputs(MAX_ROWS + 1, gen)),
        channel.all_gather(ag + ag[:1]),  # 5 tensors
        channel.all_gather([zeros(MIN_ROWS, AG_ROW_BYTES + 4)]),  # over the budget
        channel.all_gather([zeros(MIN_ROWS, 3)]),  # rows of 3 bytes
    ]
    if any(d is not None for d in declined):
        failures.append("fallbacks")

    # Negative control: a wrong summation order must not match NCCL.
    order = channel.order
    assert order is not None
    channel.order = (order[1], order[2], order[0], order[3])
    x = _rs_input(333, gen)
    wrong, ref = channel.reduce_scatter(x), nccl_rs(x)
    if wrong is None or _same(wrong, ref):
        failures.append("negative control")
    channel.order = order

    dist.barrier(group=group.cpu_group)
    assert not failures, f"rank {rank}: {failures}"


@pytest.mark.skipif(
    torch.accelerator.device_count() < WORLD
    or not current_platform.is_cuda()
    or not current_platform.has_device_capability(90),
    reason="Needs 4 GPUs with compute capability 9.0 or newer.",
)
def test_ep_oneshot_matches_nccl():
    torch.multiprocessing.spawn(_oneshot_worker, args=(get_open_port(),), nprocs=WORLD)
