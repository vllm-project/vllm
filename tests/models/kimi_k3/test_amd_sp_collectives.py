# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The sequence-parallel prefill collectives must match torch.distributed.

Each rank holds a different bf16 partial; the reduce-scatters must equal the
fp32 sum rounded to bf16 (up to the summation order), and the all-gather must
be exact, also for the block-cyclic chunked variants. Shapes are the Kimi-K3
TP8 ones (hidden 7168, latent 3584), with fewer valid rows than padded ones.
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.utils import multi_gpu_test
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="The sequence-parallel prefill is only wired up on ROCm",
)

ROWS = 1024  # padded rows, a multiple of world x 8
VALID = 1000  # rows the producer actually has
TAIL_CR = 768  # rs_chunk's _TAIL_MIN_CR: own rows per chunk that split the tail


def _close(got: torch.Tensor, want: torch.Tensor) -> None:
    # One bf16 ulp: both sides round an fp32 sum of the same bf16 inputs.
    torch.testing.assert_close(got.float(), want.float(), atol=1e-2, rtol=8e-3)


def _worker(rank: int, world: int, port: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    from vllm.models.kimi_k3.amd.ops.sp_collectives import SPCollectives

    tail_rows = TAIL_CR * 2 * world
    comm = SPCollectives(dist.group.WORLD.group_name, rank, world, tail_rows, dev)
    R = ROWS // world
    own = slice(rank * R, (rank + 1) * R)
    gen = torch.Generator(device=dev).manual_seed(rank)

    # rs_rows: rows past VALID are zero on every rank.
    x = torch.randn(VALID, 7168, device=dev, generator=gen).bfloat16()
    full = torch.zeros(ROWS, 7168, device=dev)
    full[:VALID] = x.float()
    dist.all_reduce(full)
    _close(comm.rs_rows(x, "p", 64, ROWS), full[own])

    # rs_cols: own column block of the sum and its per-row sum of squares.
    lat_cols = 448 * world
    lat = torch.randn(ROWS, lat_cols, device=dev, generator=gen).bfloat16()
    lat_sum = lat.float()
    dist.all_reduce(lat_sum)
    cols, ss = comm.rs_cols(lat, "p", 64)
    _close(cols, lat_sum[:, rank * 448 : (rank + 1) * 448])
    torch.testing.assert_close(ss, cols.float().pow(2).sum(1), rtol=1e-5, atol=1e-3)

    # allreduce_vec
    v = torch.randn(ROWS, device=dev, generator=gen)
    v_sum = v.clone()
    dist.all_reduce(v_sum)
    torch.testing.assert_close(comm.allreduce_vec(v, "v"), v_sum)

    # ag_rows: exact, and repeatable on the same buffer.
    for step in range(2):
        mine = torch.full((R, 7168), float(rank + step), device=dev).bfloat16()
        want = torch.empty(ROWS, 7168, device=dev, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(want, mine)
        assert torch.equal(comm.ag_rows(mine, "x", 64), want)
    # Block-cyclic chunks (k = 2): rank r owns rows [j C + r Cr, j C + (r+1) Cr).
    k, C = 2, ROWS // 2
    Cr = C // world
    mine = [slice(j * C + rank * Cr, j * C + (rank + 1) * Cr) for j in range(k)]
    out = torch.empty(R, 7168, device=dev, dtype=torch.bfloat16)
    for j in range(k):
        comm.rs_chunk(x[j * C : min((j + 1) * C, VALID)], "p", 64, j, k, R, out)
    _close(out, torch.cat([full[m] for m in mine]))
    local = torch.randn(R, 7168, device=dev, generator=gen).bfloat16()
    want = torch.empty(world, R, 7168, device=dev, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(want, local)
    want = want.view(world, k, Cr, 7168).transpose(0, 1).reshape(ROWS, 7168)
    got = torch.empty(ROWS, 7168, device=dev, dtype=torch.bfloat16)
    comm.ag_stage(local, "x")
    for j in range(k):
        comm.ag_pull("x", got, j, k, R, 64)
    assert torch.equal(got, want)
    _rs_chunk_sequences(comm, rank, world, dev, gen, tail_rows)
    torch.cuda.synchronize()
    dist.destroy_process_group()


def _rs_chunk_sequences(comm, rank, world, dev, gen, tail_rows):
    """rs_chunk paths the single sequence above misses, each checked against
    the reduced sum, with the barriers each sequence runs counted: the tail
    split (Cr >= TAIL_CR), the chunk-0 barrier skip after a same-key sequence
    and its absence after another key, another collective or begin_forward,
    the fallback path (ctas % world != 0), defer_sum=False, and a captured
    sequence replayed after an eager one of another key."""
    k = 2
    barriers = []
    barrier = comm._barrier
    comm._barrier = lambda b: (barriers.append(b), barrier(b))

    def make(rows, valid):
        x = torch.randn(valid, 7168, device=dev, generator=gen).bfloat16()
        full = torch.zeros(rows, 7168, device=dev)
        full[:valid] = x.float()
        dist.all_reduce(full)
        C, Cr = rows // k, rows // k // world
        want = torch.cat(
            [full[j * C + rank * Cr : j * C + (rank + 1) * Cr] for j in range(k)]
        )
        out = torch.empty(rows // world, 7168, device=dev, dtype=torch.bfloat16)
        return x, want, out

    def run(rows, x, out, ctas=64, defer_sum=True):
        C, n = rows // k, len(barriers)
        for j in range(k):
            part = x[j * C : min((j + 1) * C, x.shape[0])]
            comm.rs_chunk(part, "p", ctas, j, k, rows // world, out, defer_sum)
        return len(barriers) - n

    def seq(rows, valid, **kw):
        x, want, out = make(rows, valid)
        n = run(rows, x, out, **kw)
        _close(out, want)
        return n

    # Entry barrier (unless skipped), one per chunk, one more for the tail.
    comm.begin_forward()
    assert seq(tail_rows, tail_rows - 40) == 4
    assert seq(tail_rows, tail_rows - 40) == 3  # same key: no entry barrier
    assert seq(ROWS, VALID) == 3  # another R
    assert seq(ROWS, VALID) == 2
    comm.begin_forward()
    assert seq(ROWS, VALID) == 3  # a new forward
    assert seq(ROWS, VALID, ctas=63) == 2  # fallback path, same key
    assert seq(ROWS, VALID, defer_sum=False) == 2
    assert seq(tail_rows, tail_rows - 40, defer_sum=False) == 3  # no tail split
    comm.rs_rows(torch.zeros(VALID, 7168, device=dev).bfloat16(), "p", 64, ROWS)
    assert seq(ROWS, VALID) == 3  # another collective used the buffer

    # The path is fixed at chunk 0: a fast sequence cannot fall back midway.
    x, _, out = make(ROWS, VALID)
    comm.rs_chunk(x[: ROWS // k], "p", 64, 0, k, ROWS // world, out)
    with pytest.raises(AssertionError):
        comm.rs_chunk(x[ROWS // k :], "p", 63, 1, k, ROWS // world, out)

    # Captured after begin_forward, the graph holds the entry barrier, so a
    # replay after an eager sequence of another key still waits for peers.
    x, want, out = make(ROWS, VALID)
    run(ROWS, x, out)  # leaves the ROWS tag, which begin_forward must drop
    comm.begin_forward()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        assert run(ROWS, x, out) == 3
    seq(tail_rows, tail_rows - 40)
    out.zero_()
    g.replay()
    _close(out, want)
    comm._barrier = barrier


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("world", [2, 8])
def test_sp_collectives(world: int) -> None:
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_worker, args=(world, 29511 + world), nprocs=world, join=True)


@pytest.mark.parametrize("shards", [2, 8])
@pytest.mark.parametrize("rows", [1, 48, 256, 2304])
def test_replicated_gate_up_reuses_shards(shards: int, rows: int) -> None:
    """Storage sharing must preserve both local TP rows and full SiTU output."""
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SituAndMul
    from vllm.models.kimi_k3.amd.sequence_parallel import (
        _Bf16ReplicatedGateUp,
        _share_tp_rows,
    )

    torch.manual_seed(42)
    local_rows, hidden = 768, 7168
    pieces = [
        torch.nn.Parameter(
            torch.randn(2 * local_rows, hidden, device="cuda", dtype=torch.bfloat16),
            requires_grad=False,
        )
        for _ in range(shards)
    ]
    saved = [p.detach().clone() for p in pieces]
    gathered = torch.cat([p.detach() for p in pieces], dim=0)
    reference_weight = (
        gathered.view(shards, 2, local_rows, hidden).transpose(0, 1).reshape(-1, hidden)
    )
    replicated = _Bf16ReplicatedGateUp(gathered, shards)
    for rank, piece in enumerate(pieces):
        _share_tp_rows(piece, gathered, rank)
        assert piece.is_contiguous()
        assert piece.untyped_storage().data_ptr() == gathered.data_ptr()
        assert torch.equal(piece, saved[rank])
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["+situ_and_mul"])
    )
    with set_current_vllm_config(config):
        act = SituAndMul(beta=4.0, linear_beta=25.0)
        expected = act(torch.nn.functional.linear(x, reference_weight))
        actual = replicated.activate(x, act)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_replicated_up_reuses_rows() -> None:
    """The fallback TP GEMM keeps its contiguous original weights as a view."""
    from vllm.models.kimi_k3.amd.sequence_parallel import _share_tp_rows

    full = torch.randn(7168, 3584, device="cuda", dtype=torch.bfloat16)
    shard = torch.nn.Parameter(full[3 * 896 : 4 * 896].clone(), requires_grad=False)
    x = torch.randn(48, 3584, device="cuda", dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x, shard)
    _share_tp_rows(shard, full, 3)
    assert shard.is_contiguous()
    assert shard.untyped_storage().data_ptr() == full.data_ptr()
    torch.testing.assert_close(
        torch.nn.functional.linear(x, shard), expected, rtol=0, atol=0
    )


def _aux_worker(rank: int, world: int, port: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.models.kimi_k3.amd.sequence_parallel import (
        _AuxHiddenStates,
        _SPState,
    )

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(world, rank, f"tcp://127.0.0.1:{port}", rank)
        initialize_model_parallel(tensor_model_parallel_size=world)
        sp = _SPState(18432)
        for valid in (1000, 18424):
            rows = (valid + 127) // 128 * 128
            shape = (rows // world, 7168)
            gen = torch.Generator(device=device).manual_seed(42 + rank)
            initial = torch.randn(
                shape, device=device, dtype=torch.bfloat16, generator=gen
            )
            delta = torch.randn(
                shape, device=device, dtype=torch.bfloat16, generator=gen
            )
            # Warm both real symmetric buffers before measuring retained live.
            for name in ("p", "x"):
                warm = sp.ag(initial, name)
                del warm
            for include_embedding in (False, True):
                embedding = sp.ag(initial)[:valid] if include_embedding else None
                expected = [] if embedding is None else [embedding.cpu()]
                hidden, change = initial.clone(), delta.clone()
                for _ in range(5):
                    # The exact eager schedule being replaced, with the same
                    # BF16 addition, gather and truncation; keep references on CPU.
                    expected.append(sp.ag(hidden + change)[:valid].cpu())
                    hidden.add_(1)
                    change.mul_(0.5)
                expected_output = sp.ag(hidden).cpu()
                del hidden, change
                hidden, change = initial.clone(), delta.clone()
                aux = _AuxHiddenStates(sp, valid, embedding)
                before = torch.cuda.memory_allocated()
                for _ in range(5):
                    aux.append(hidden, change)
                    hidden.add_(1)
                    change.mul_(0.5)
                retained = torch.cuda.memory_allocated() - before
                assert retained == 5 * initial.numel() * initial.element_size()
                # The final output gather now precedes the auxiliary gathers;
                # this must not overwrite their own-row inputs or reorder rows.
                output = sp.ag(hidden)
                torch.testing.assert_close(
                    output.cpu(), expected_output, rtol=0, atol=0
                )
                actual = aux.gather()
                assert len(actual) == len(expected)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
                if embedding is not None:
                    assert actual[0] is embedding
                del got, want, actual, expected, output, aux, hidden, change, embedding
                del expected_output
            del initial, delta
        assert _AuxHiddenStates(sp, 1000, None).gather() == []
        torch.cuda.synchronize()
        destroy_model_parallel()
        destroy_distributed_environment()


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("world", [2, 8])
def test_aux_hidden_states_stay_sharded_until_gather(world: int) -> None:
    """Five auxiliary states must retain only own rows and match eager outputs."""
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_aux_worker, args=(world, 29551 + world), nprocs=world, join=True)
