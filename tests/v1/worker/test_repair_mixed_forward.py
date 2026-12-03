# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mixed full-forward repair step on the worker side (CPU).

A mixed step carries one repair work beside ordinary requests. Its
contract on every rank: the work is authorized before any write (the
repair-only path's preflight and TP consensus), ONE ordinary full-depth
forward runs for the whole batch, the verdict is settled after the
device writes, the repaired request's rows never yield a token, and a
refused preflight leaves the request's blocks untouched (its rows are
made inert: their KV writes go to the null block) while the healthy
requests keep their results.

The layers below write K/V exactly where the Core attention write path
does -- row by row, through the forward context's per-layer slot
mapping into the shared [blocks, heads, block_size, channels] cache --
so the tests observe the writes the fence is responsible for. The
model-runner tests run the real GPUModelRunner.execute_model and
sample_tokens over such a batch; only the device-bound seams (input
preparation, attention metadata, the sampler and the async output copy)
are replaced, as no accelerator exists on this host.
"""

import contextlib
import itertools
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch

from tests.v1.core.test_scheduler_repair_mixed import (
    EXTENT,
    build_mixed_scheduler,
    deliver_step_output,
    make_mixed_scheduler,
    mixed_scenario,
)
from tests.v1.core.test_scheduler_repair_mixed import SPAN as SCHED_SPAN
from tests.v1.core.test_scheduler_repair_mixed_async import (
    block_ids_of,
    make_mixed_async_scheduler,
)
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_vllm_config,
)
from tests.v1.worker.test_repair_tp_consensus import _run_distributed
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.v1.attention.backends.cpu_attn import CPUAttentionMetadata
from vllm.v1.core.sched.output import (
    CachedRequestData,
    RepairWork,
    SchedulerOutput,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.outputs import KVConnectorOutput, SamplerOutput
from vllm.v1.worker.gpu import model_runner as model_runner_module
from vllm.v1.worker.gpu import repair_executor
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.model_runner import GPUModelRunner, sort_batch_req_ids
from vllm.v1.worker.gpu.repair_executor import (
    core_logical_repair_binding,
    execute_repair_only,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class _ExclusiveScheduler(Scheduler):
    """The published exclusive repair-only step: the mixed full-forward
    switch is OFF (the A2 production class turns it on by default, so the
    exclusive control must be explicit)."""

    REPAIR_MIXED_FORWARD = False

BS = 16
N_LAYERS = 4
HEADS, CHANNEL = 2, 8
NULL_BLOCK, SPAN_BLOCK, FOREIGN_BLOCK = 0, 6, 12
DECODES = ("req-a", "req-b")
REPAIR, PREFILL = "req-x", "req-c"
SPAN = (BS, 2 * BS)
# The canonical mixed step: two decodes, the repair span, a 64-token prefill.
TOKENS = {DECODES[0]: 1, DECODES[1]: 1, REPAIR: BS, PREFILL: 64}
# request -> (its blocks, the position of its first scheduled row)
LAYOUT = {
    DECODES[0]: ([3], 10),
    DECODES[1]: ([11, 4], 20),
    REPAIR: ([5, 6], BS),
    PREFILL: ([7, 8, 9, 10], 0),
}
# The dispatcher the runner calls, kept before any test wraps it.
_REAL_DISPATCH = model_runner_module.dispatch_cg_and_sync_dp
# The Core binding of the views the layers below carry: one row-major
# [blocks, heads, block_size, channels] tensor per layer.
BINDING = core_logical_repair_binding(BS, "HND")
# Each distributed test spawns processes that import vllm (10-20 s) before
# their first collective; the watchdog keeps the suite from hanging.
_WATCHDOG_S = 300.0
_PG_TIMEOUT_S = 20


def _layer_names(n_layers: int) -> list[str]:
    return [f"model.layers.{i}" for i in range(n_layers)]


def _kv_cache_config(n_layers: int = N_LAYERS) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                _layer_names(n_layers),
                AttentionSpec(
                    block_size=BS,
                    num_kv_heads=HEADS,
                    head_size=CHANNEL // 2,
                    dtype=torch.float32,
                ),
            )
        ],
    )


class _CoreLayer:
    """A decoder layer that writes its K/V rows where the Core attention
    write path does: through the forward context's per-layer slot
    mapping, into the shared [blocks, heads, block_size, channels] cache
    (K in the first half of the channel dim, V in the second)."""

    def __init__(self, layer_name: str, calls: list[str], num_blocks: int = 32):
        attn = SimpleNamespace(
            kv_cache=torch.zeros(num_blocks, HEADS, BS, CHANNEL),
            layer_name=layer_name,
        )
        self.self_attn = SimpleNamespace(attn=attn)
        self._calls = calls

    @property
    def cache(self) -> torch.Tensor:
        return self.self_attn.attn.kv_cache

    def __call__(self, positions, hidden_states, residual):
        self._calls.append(self.self_attn.attn.layer_name)
        slot_mapping = get_forward_context().slot_mapping[
            self.self_attn.attn.layer_name
        ]
        half = CHANNEL // 2
        for row, slot in enumerate(slot_mapping.tolist()):
            if slot < 0:  # padding
                continue
            block, offset = divmod(slot, BS)
            self.cache[block, :, offset, :half] = hidden_states[row, :half]
            self.cache[block, :, offset, half:] = hidden_states[row, half:]
        return hidden_states + 1.0, residual


class _CoreModel:
    """The model-zoo shape the repair executor resolves (model.layers)
    with an ordinary full-depth forward."""

    def __init__(self, n_layers: int = N_LAYERS, num_blocks: int = 32):
        self.calls: list[str] = []
        self.forwards = 0
        self.model = SimpleNamespace(
            layers=[
                _CoreLayer(name, self.calls, num_blocks)
                for name in _layer_names(n_layers)
            ],
            # Non-zero, so layer 0's own K/V writes are observable too.
            embed_input_ids=lambda input_ids: torch.ones(input_ids.shape[0], CHANNEL),
        )

    @property
    def layers(self) -> list:
        return self.model.layers

    def compute_logits(self, hidden_states):
        return hidden_states

    def __call__(self, input_ids, positions, inputs_embeds, intermediate_tensors, **_):
        self.forwards += 1
        hidden_states = self.model.embed_input_ids(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        return hidden_states


class _CollectiveModel(_CoreModel):
    """The model of the distributed tests: every layer enters a REAL
    collective after its write, as a TP layer's projections do."""

    def __init__(self, n_layers: int = N_LAYERS, num_blocks: int = 32):
        super().__init__(n_layers=n_layers, num_blocks=num_blocks)
        for layer in self.layers:
            layer.__class__ = _CollectiveLayer


class _CollectiveLayer(_CoreLayer):
    def __call__(self, positions, hidden_states, residual):
        hidden_states, residual = super().__call__(positions, hidden_states, residual)
        torch.distributed.all_reduce(torch.ones(1))
        return hidden_states, residual


def _step_output(
    tokens: dict[str, int], *, layer_end: int = N_LAYERS, works=None
) -> SchedulerOutput:
    """A step scheduling `tokens`. The repair request, when scheduled,
    carries a full-depth work over its span whose write set is the
    span's block, unless `works` says otherwise."""
    if works is None:
        works = (
            {}
            if REPAIR not in tokens
            else {
                REPAIR: RepairWork(
                    request_id=REPAIR,
                    repair_span=SPAN,
                    layer_end=layer_end,
                    restored_extent=64,
                    plan_id=1,
                    epoch=7,
                    expected_write_block_ids=(SPAN_BLOCK,),
                )
            }
        )
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens=dict(tokens),
        total_num_scheduled_tokens=sum(tokens.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        repair_works=works or None,
    )


def _batch(tokens: dict[str, int], layout: dict = LAYOUT):
    """The runner's batch for a step: the request order (the runner's
    own), the row starts, the positions and the honest slot mapping."""
    batch = sort_batch_req_ids(tokens, {}, 1)
    row_start = [0]
    positions, owners = [], []
    for req_id in batch:
        row_start.append(row_start[-1] + tokens[req_id])
        blocks, first = layout[req_id]
        positions += range(first, first + tokens[req_id])
        owners += [blocks] * tokens[req_id]
    slots = [
        owner[position // BS] * BS + position % BS
        for position, owner in zip(positions, owners)
    ]
    return (
        batch,
        row_start,
        torch.tensor(positions, dtype=torch.int64),
        torch.tensor(slots, dtype=torch.int64),
    )


def _metadata(
    batch: list[str],
    row_start: list[int],
    slots: torch.Tensor,
    layout: dict = LAYOUT,
) -> CPUAttentionMetadata:
    """Real CPU attention metadata over the batch: one block-table row
    per request and the slot mapping itself (the object the forward's
    writes read)."""
    rows = [torch.tensor(layout[req_id][0]) for req_id in batch]
    width = max(len(row) for row in rows)
    table = torch.zeros(len(rows), width, dtype=torch.int32)
    for i, row in enumerate(rows):
        table[i, : len(row)] = row
    lengths = [b - a for a, b in itertools.pairwise(row_start)]
    return CPUAttentionMetadata(
        num_actual_tokens=slots.shape[0],
        max_query_len=max(lengths),
        query_start_loc=torch.tensor(row_start, dtype=torch.int32),
        max_seq_len=max(lengths),
        seq_lens=torch.tensor(
            [layout[req_id][1] + length for req_id, length in zip(batch, lengths)],
            dtype=torch.int32,
        ),
        block_table=table,
        slot_mapping=slots,
        scheduler_metadata=None,
    )


def _geometry(tokens: dict[str, int], *, layout: dict = LAYOUT, n_layers=N_LAYERS):
    """The runner's CPU stand-ins for a step's batch: the persistent slot
    mapping buffer (the metadata and every layer's mapping are views of
    it), the per-layer mappings and the attention metadata."""
    batch, row_start, positions, slots = _batch(tokens, layout)
    buffer = torch.zeros(1, positions.shape[0], dtype=torch.int64)
    buffer[0] = slots
    slot_mappings = buffer[:, :]
    by_layer = build_slot_mappings_by_layer(slot_mappings, _kv_cache_config(n_layers))
    # Every layer of the single KV cache group shares ONE metadata object,
    # as the runner's build_attn_metadata assigns in production.
    meta = _metadata(batch, row_start, slot_mappings[0], layout)
    attn_metadata = dict.fromkeys(_layer_names(n_layers), meta)
    return SimpleNamespace(
        batch=batch,
        row_start=row_start,
        positions=positions,
        slot_mappings=slot_mappings,
        by_layer=by_layer,
        attn_metadata=attn_metadata,
    )


def _mixed_step(model, output: SchedulerOutput, *, geo=None):
    """One rank's mixed step at the executor seam: authorize before any
    write, the ONE ordinary forward in the live forward context, then
    settle. Returns the steps and the verdicts."""
    geo = geo if geo is not None else _geometry(output.num_scheduled_tokens)
    steps = repair_executor.prepare_mixed_repair(
        model,
        output,
        geo.batch,
        geo.row_start,
        geo.positions,
        geo.positions.clone(),
        attn_metadata=geo.attn_metadata,
        slot_mapping=geo.by_layer,
        slot_mapping_buffer=geo.slot_mappings[0],
        view_binding=BINDING,
    )
    with set_forward_context(
        geo.attn_metadata,
        create_vllm_config(model="facebook/opt-125m"),
        slot_mapping=geo.by_layer,
    ):
        model(geo.positions.clone(), geo.positions, None, None)
    return steps, [step.settle() for step in steps]


def _assert_span_written(model) -> None:
    assert all(float(layer.cache[SPAN_BLOCK].abs().max()) > 0 for layer in model.layers)


def _assert_span_untouched(model) -> None:
    assert all(
        float(layer.cache[SPAN_BLOCK].abs().max()) == 0 for layer in model.layers
    )


def _assert_healthy_written(model) -> None:
    """The decodes' rows and every prefill block of req-c were written;
    the repaired request's own healthy prefix block was not (no row of
    the step maps to it)."""
    for layer in model.layers:
        cache = layer.cache
        assert float(cache[3, :, 10].abs().max()) > 0  # req-a's decode row
        assert float(cache[4, :, 4].abs().max()) > 0  # req-b's decode row
        assert float(cache[7].abs().max()) > 0  # req-c's first prefill block
        assert float(cache[10].abs().max()) > 0  # req-c's last prefill block
        assert float(cache[5].abs().max()) == 0  # req-x's prefix block
        assert float(cache[11].abs().max()) == 0  # req-b's preceding block


def test_mixed_step_runs_one_full_depth_forward_and_commits():
    """(d) The authorized work is executed by the ONE ordinary forward:
    every layer runs exactly once, the span's rows land in every layer's
    cache, the healthy rows are written, and the settled verdict carries
    a fully green commit check with the work's identity."""
    model = _CoreModel()

    steps, verdicts = _mixed_step(model, _step_output(TOKENS))

    (step,) = steps
    (verdict,) = verdicts
    assert model.forwards == 1
    assert model.calls == _layer_names(N_LAYERS)
    assert step.authorized and not step.inert
    _assert_span_written(model)
    _assert_healthy_written(model)
    assert verdict.structural_check and not verdict.aborted
    assert verdict.executed_layers == N_LAYERS
    assert (verdict.request_id, verdict.plan_id, verdict.epoch) == (REPAIR, 1, 7)
    assert verdict.span == SPAN
    assert verdict.commit_check is not None and all(verdict.commit_check.values())


def test_mixed_verdict_reports_the_repair_only_commit_check():
    """The mixed verdict carries exactly the repair-only path's commit
    check, field for field, with the same green values on a clean run of
    the same work."""
    (mixed,) = _mixed_step(_CoreModel(), _step_output(TOKENS))[1]

    tokens = {REPAIR: BS}
    model = _CoreModel()
    geo = _geometry(tokens)
    with set_forward_context(
        geo.attn_metadata,
        create_vllm_config(model="facebook/opt-125m"),
        slot_mapping=geo.by_layer,
    ):
        (repair_only,) = execute_repair_only(
            model,
            _step_output(tokens),
            geo.positions.clone(),
            geo.positions,
            geo.batch,
            view_binding=BINDING,
        )

    assert set(mixed.commit_check) == set(repair_only.commit_check)
    assert mixed.commit_check == repair_only.commit_check
    assert (mixed.structural_check, mixed.executed_layers) == (
        repair_only.structural_check,
        repair_only.executed_layers,
    )


def test_mixed_preflight_refusal_makes_the_rows_inert_and_keeps_healthy_writes():
    """(c) A rank-local fence refusal -- the span's slots name a foreign
    block -- writes nothing into the request's blocks: the refused rows
    are redirected to the null block, the healthy rows are written as on
    an authorized step, the forward still runs exactly once, and the
    verdict is the abort the scheduler's recompute fallback consumes."""
    _, _, _, honest = _batch(TOKENS)
    foreign = honest.clone()
    foreign[2 : 2 + BS] = torch.arange(
        FOREIGN_BLOCK * BS, (FOREIGN_BLOCK + 1) * BS, dtype=torch.int64
    )
    geo = _geometry(TOKENS)
    geo.slot_mappings[0, 2 : 2 + BS] = foreign[2 : 2 + BS]
    model = _CoreModel()

    steps, verdicts = _mixed_step(model, _step_output(TOKENS), geo=geo)

    (step,) = steps
    (verdict,) = verdicts
    assert not step.authorized and step.inert
    assert model.forwards == 1
    # The refused rows now target the null block, one per span position;
    # every other row kept its slot.
    assert geo.slot_mappings[0, 2 : 2 + BS].tolist() == [
        position % BS for position in range(*SPAN)
    ]
    assert geo.slot_mappings[0, :2].tolist() == honest[:2].tolist()
    assert geo.slot_mappings[0, 18:].tolist() == honest[18:].tolist()
    _assert_span_untouched(model)
    _assert_healthy_written(model)
    for layer in model.layers:
        assert float(layer.cache[FOREIGN_BLOCK].abs().max()) == 0
        assert float(layer.cache[NULL_BLOCK].abs().max()) > 0  # absorbed them
    assert verdict.aborted and not verdict.structural_check
    assert verdict.executed_layers == 0
    assert verdict.commit_check["preflight_agree"] is False
    assert verdict.commit_check["transfer_complete"] is False


def test_partial_layer_work_never_rides_the_mixed_step():
    """(4) A layer-limited work cannot be executed by an ordinary
    full-depth forward: the mixed step refuses it before any write (its
    rows are made inert) and reports the abort."""
    model = _CoreModel()

    steps, verdicts = _mixed_step(model, _step_output(TOKENS, layer_end=2))

    assert not steps[0].authorized and steps[0].inert
    assert model.forwards == 1
    _assert_span_untouched(model)
    _assert_healthy_written(model)
    (verdict,) = verdicts
    assert verdict.aborted and not verdict.structural_check
    assert verdict.error_detail is not None and "full-depth" in verdict.error_detail


def test_mixed_step_refuses_two_works_without_pairing_a_collective(monkeypatch):
    """One repair per step is the contract. A non-conforming step that
    carries two works beside ordinary requests is refused from the
    broadcast shape alone -- identically on every rank, so no collective
    is issued -- both works' rows are inert, both verdicts abort, and the
    healthy rows are still written."""
    collectives: list[str] = []
    monkeypatch.setattr(
        repair_executor,
        "_ranks_repair_preflight_agree",
        lambda pf: collectives.append("preflight") or True,
    )
    monkeypatch.setattr(
        repair_executor,
        "_ranks_repair_agree",
        lambda *args, **kwargs: collectives.append("verdict") or True,
    )
    tokens = {DECODES[0]: 1, REPAIR: BS, PREFILL: 32}
    output = _step_output(
        tokens,
        works={
            REPAIR: RepairWork(
                request_id=REPAIR,
                repair_span=SPAN,
                layer_end=N_LAYERS,
                restored_extent=64,
                plan_id=1,
                epoch=7,
                expected_write_block_ids=(SPAN_BLOCK,),
            ),
            PREFILL: RepairWork(
                request_id=PREFILL,
                repair_span=(0, 32),
                layer_end=N_LAYERS,
                restored_extent=64,
                plan_id=2,
                epoch=7,
                expected_write_block_ids=(7, 8),
            ),
        },
    )
    model = _CoreModel()

    steps, verdicts = _mixed_step(model, output)

    assert collectives == []
    assert [step.work.request_id for step in steps] == [REPAIR, PREFILL]
    assert all(step.inert and not step.authorized for step in steps)
    assert all(verdict.aborted for verdict in verdicts)
    assert all("exactly one repair work" in v.error_detail for v in verdicts)
    assert model.forwards == 1
    _assert_span_untouched(model)
    assert float(model.layers[0].cache[7].abs().max()) == 0  # req-c's rows: inert
    assert float(model.layers[0].cache[3, :, 10].abs().max()) > 0


def scheduler_layout(scheduler, requests, out) -> dict:
    """The runner's layout of a real scheduler step, straight from the
    scheduler's tables: request -> (its blocks, the position of its first
    scheduled row)."""
    return {
        request.request_id: (
            scheduler.kv_cache_manager.get_block_ids(request.request_id)[0],
            request.num_computed_tokens - out.num_scheduled_tokens[request.request_id],
        )
        for request in requests
    }


def cache_blocks(layout: dict) -> int:
    """Enough cache blocks for the largest block id the layout names."""
    return 1 + max(max(blocks) for blocks, _first in layout.values())


def test_the_real_scheduler_work_authorizes_the_mixed_forward():
    """The contract across the seam, end to end on CPU: the RepairWork
    the real scheduler admits in a mixed step (its span, the full depth,
    the scheduler-authoritative write set) is exactly what the runner's
    preflight authorizes for the scheduler's own block tables; the
    committed verdict then advances the request exactly as on an
    exclusive step, beside the healthy requests' own outputs."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler, c_len=64)
    out = scheduler.schedule()
    work = out.repair_works[x.request_id]
    (x_blocks,) = scheduler.kv_cache_manager.get_block_ids(x.request_id)
    assert work.expected_write_block_ids == (x_blocks[96],)

    layout = scheduler_layout(scheduler, (a, b, c, x), out)
    model = _CoreModel(n_layers=work.layer_end, num_blocks=cache_blocks(layout))
    geo = _geometry(out.num_scheduled_tokens, layout=layout, n_layers=work.layer_end)

    steps, verdicts = _mixed_step(model, out, geo=geo)

    assert steps[0].authorized and verdicts[0].structural_check
    assert all(
        float(layer.cache[x_blocks[96], :, :16].abs().max()) > 0
        for layer in model.layers
    )
    deliver_step_output(scheduler, out, [a, b, c, x], verdicts=verdicts)
    assert x.num_computed_tokens == EXTENT and x.num_output_tokens == 0
    assert a.num_output_tokens == b.num_output_tokens == 2
    assert scheduler.recovery_plans == {}


# ---- Distributed: the collective sequence is identical on every rank ----


def _mixed_worker(rank, world_size, port, result_queue, refuse_rank):
    """One rank's mixed step over gloo. Reports, in order, every
    collective it entered (the preflight consensus, every layer's
    all-reduce inside the forward, the verdict consensus), the verdict,
    and what its caches hold afterwards."""
    import os

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=_PG_TIMEOUT_S),
    )
    try:
        events: list[str] = []

        def recorded(name, real):
            def call(*args, **kwargs):
                events.append(name)
                return real(*args, **kwargs)

            return call

        dist.all_gather = recorded("all_gather", dist.all_gather)
        dist.all_reduce = recorded("all_reduce", dist.all_reduce)
        model = _CollectiveModel()
        geo = _geometry(TOKENS)
        if rank == refuse_rank:
            # This rank alone: the span's slots consistently name a
            # foreign block (metadata and forward read the same buffer).
            geo.slot_mappings[0, 2 : 2 + BS] = FOREIGN_BLOCK * BS + torch.arange(
                BS, dtype=torch.int64
            )
        steps, verdicts = _mixed_step(model, _step_output(TOKENS), geo=geo)
        (verdict,) = verdicts
        result_queue.put(
            (
                rank,
                None,
                {
                    "events": events,
                    "inert": steps[0].inert,
                    "span_written": float(
                        model.layers[0].cache[SPAN_BLOCK].abs().max()
                    ),
                    "healthy_written": float(model.layers[0].cache[7].abs().max()),
                    "verdict": (
                        verdict.aborted,
                        verdict.structural_check,
                        verdict.executed_layers,
                        verdict.commit_check["ranks_agree"],
                    ),
                },
            )
        )
    except BaseException as exc:  # noqa: BLE001 - recorded for the parent
        result_queue.put((rank, f"{type(exc).__name__}: {exc}", None))
    finally:
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


@pytest.mark.parametrize("world_size,refuse_rank", [(2, None), (2, 1), (3, 2), (3, 1)])
def test_mixed_step_keeps_collective_parity_on_a_rank_local_refusal(
    world_size, refuse_rank
):
    """(c) Over real gloo collectives: every rank enters the SAME ordered
    sequence -- one preflight consensus, the forward's per-layer
    all-reduces, one verdict consensus -- whether the work is consented
    or one rank's fence refuses. A rank-local refusal refuses the work on
    every rank before any write: the span stays untouched everywhere, the
    healthy rows are written everywhere, and all ranks derive the same
    verdict."""
    results = _run_distributed(_mixed_worker, world_size, extra=(refuse_rank,))

    by_rank = {rank: (err, payload) for rank, err, payload in results}
    for rank, err, _payload in results:
        assert err is None, f"rank {rank} raised: {err}"
    # The identical collective sequence on every rank.
    expected = ("all_gather", *["all_reduce"] * N_LAYERS, "all_gather")
    assert {tuple(by_rank[rank][1]["events"]) for rank in range(world_size)} == {
        expected
    }
    verdicts = {by_rank[rank][1]["verdict"] for rank in range(world_size)}
    assert len(verdicts) == 1, f"split verdict across ranks: {verdicts}"
    spans = {by_rank[rank][1]["span_written"] for rank in range(world_size)}
    inerts = {by_rank[rank][1]["inert"] for rank in range(world_size)}
    for rank in range(world_size):
        assert by_rank[rank][1]["healthy_written"] > 0
    if refuse_rank is None:
        assert verdicts == {(False, True, N_LAYERS, True)}
        assert inerts == {False}
        assert all(span > 0 for span in spans)
    else:
        assert verdicts == {(True, False, 0, False)}
        assert inerts == {True}
        assert spans == {0.0}


# ---- Model-runner level: the real execute_model / sample_tokens ----


class _RecordingGraphManager:
    """A cudagraph manager stand-in: records that the dispatcher consulted
    it and answers with the mode the test chooses."""

    def __init__(self, cg_mode: CUDAGraphMode):
        self.calls = 0
        self.replays = 0
        self.cg_mode = cg_mode
        # Set by the harness: the model and what a captured graph reads.
        self.model = None
        self.context: tuple = ()
        self.batch = None

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, **_):
        self.calls += 1
        return BatchExecutionDescriptor(
            cg_mode=self.cg_mode,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=0,
        )

    def run_pw_graph(self, model, model_inputs):
        # What a piecewise graph does, minus the graph: the model forward.
        return model(**model_inputs)

    def run_fullgraph(self, batch_desc):
        # What a full-graph replay does, minus the graph: the forward over
        # the staged input buffers, under the context the capture baked in.
        self.replays += 1
        attn_metadata, vllm_config, slot_mapping = self.context
        with set_forward_context(attn_metadata, vllm_config, slot_mapping=slot_mapping):
            return self.model(self.batch.input_ids, self.batch.positions, None, None)


class _CapturedOutput:
    """AsyncOutput's CPU stand-in: keeps what the runner handed over and
    applies get_output's per-request truncation to num_sampled."""

    instances: ClassVar[list["_CapturedOutput"]] = []

    def __init__(self, model_runner_output, sampler_output, num_sampled_tokens, **_):
        self.model_runner_output = model_runner_output
        self.sampled_token_ids = sampler_output.sampled_token_ids.tolist()
        self.num_sampled = num_sampled_tokens.tolist()
        self.__class__.instances.append(self)

    def get_output(self):
        for token_ids, num_sampled in zip(self.sampled_token_ids, self.num_sampled):
            del token_ids[num_sampled:]
        self.model_runner_output.sampled_token_ids = self.sampled_token_ids
        return self.model_runner_output


def _runner(
    monkeypatch,
    tokens: dict[str, int],
    *,
    cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    layout: dict = LAYOUT,
    n_layers: int = N_LAYERS,
    num_blocks: int = 32,
    prompt_lens: dict | None = None,
):
    """A GPUModelRunner whose device-bound seams are replaced by the
    batch's own CPU tensors, so the real execute_model and
    sample_tokens run over them with the real batch gathering and
    dispatch. The batch is the canonical one unless a layout (request ->
    its blocks, the position of its first scheduled row), a depth and a
    cache size come from a real scheduler step. Returns the runner, its
    model and the harness (the graph manager, the dispatch keyword
    arguments, the step's geometry, the sampler's view of the step)."""
    prompt_lens = prompt_lens or {
        DECODES[0]: 10,
        DECODES[1]: 20,
        REPAIR: 100,
        PREFILL: 100,
    }
    geo = _geometry(tokens, layout=layout, n_layers=n_layers)
    vllm_config = create_vllm_config(model="facebook/opt-125m")
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = vllm_config
    runner.parallel_config = vllm_config.parallel_config
    runner.model = model = _CoreModel(n_layers=n_layers, num_blocks=num_blocks)
    runner.model_config = vllm_config.model_config
    runner.kv_cache_config = _kv_cache_config(n_layers)
    # The binding of the views the layers carry (a platform runner
    # overrides the same method for its own views).
    runner._repair_view_binding = lambda: BINDING
    runner.cudagraph_manager = manager = _RecordingGraphManager(cg_mode)
    manager.model = model
    manager.context = (geo.attn_metadata, vllm_config, geo.by_layer)
    runner.ubatch_runner = None
    runner.observability_config = SimpleNamespace(cudagraph_metrics=False)
    runner.dcp_size = 1
    runner.attn_groups = []
    runner.uses_inputs_embeds = False
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = True
    runner.use_aux_hidden_state_outputs = False
    runner.pp_handler = None
    runner.pcp_manager = None
    runner.adaptive_verification = None
    runner.is_encoder_decoder = False
    runner.lora_config = None
    runner.encoder_cache = None
    runner.aux_output_connector = None
    runner.speculator = None
    runner.num_speculative_steps = 0
    runner.use_pp = False
    runner.decode_query_len = 1
    runner.req_states = SimpleNamespace(
        req_id_to_index={req_id: i for i, req_id in enumerate(geo.batch)},
        prefill_len=SimpleNamespace(np=np.array([prompt_lens[r] for r in geo.batch])),
        num_computed_prefill_tokens=np.array(
            [layout[req_id][1] for req_id in geo.batch]
        ),
        num_computed_tokens=SimpleNamespace(
            gpu=torch.tensor([layout[req_id][1] for req_id in geo.batch])
        ),
        all_token_ids=SimpleNamespace(gpu=None),
        prompt_len=SimpleNamespace(np=np.array([prompt_lens[r] for r in geo.batch])),
    )

    def noop(*args, **kwargs):
        return None

    runner.execute_model_state = None
    # No streams or EP fault flag exist here; the output copy is captured.
    monkeypatch.setattr(GPUModelRunner, "main_stream", property(lambda self: None))
    runner.output_copy_stream = None
    runner.check_ep_fault = False
    runner.draft_tokens_handler = SimpleNamespace(begin_step=noop)
    runner.update_pp_decode_requests = noop
    runner.finish_requests = noop
    runner.free_states = noop
    runner.add_requests = noop
    runner.update_requests = noop
    runner.block_tables = SimpleNamespace(apply_staged_writes=noop)
    runner.eplb = SimpleNamespace(prepare_forward=noop, step=noop)
    runner.step_timing = SimpleNamespace(record_batch=noop, forward_start=noop)
    runner.kv_connector = SimpleNamespace(
        pre_forward=noop,
        finish_forward=noop,
        post_forward=lambda *args, **kwargs: KVConnectorOutput(),
    )
    runner.prompt_logprobs_worker = SimpleNamespace(
        compute_prompt_logprobs=lambda *args, **kwargs: {},
        compute_prompt_token_id_logprobs=lambda *args, **kwargs: {},
    )
    input_batch = SimpleNamespace(
        req_ids=geo.batch,
        num_reqs=len(geo.batch),
        num_tokens=geo.positions.shape[0],
        num_tokens_after_padding=geo.positions.shape[0],
        query_start_loc=torch.tensor(geo.row_start, dtype=torch.int32),
        query_start_loc_np=np.array(geo.row_start),
        positions=geo.positions,
        input_ids=geo.positions.clone(),
        is_padding=torch.zeros(geo.positions.shape[0], dtype=torch.bool),
        idx_mapping=torch.arange(len(geo.batch)),
    )

    def prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras):
        assert list(batch_req_state.req_ids) == geo.batch
        return input_batch

    monkeypatch.setattr(runner, "prepare_inputs", prepare_inputs)
    monkeypatch.setattr(runner, "prepare_attn", lambda batch: ((), geo.slot_mappings))
    monkeypatch.setattr(
        runner,
        "model_state",
        raising=False,
        value=SimpleNamespace(
            preprocess_state=noop,
            prepare_inputs=lambda *args, **kwargs: {},
            prepare_attn=lambda *args, **kwargs: geo.attn_metadata,
        ),
    )
    dispatch_kwargs: dict = {}

    def dispatch(*args, **kwargs):
        dispatch_kwargs.update(kwargs)
        return _REAL_DISPATCH(*args, **kwargs)

    monkeypatch.setattr(model_runner_module, "dispatch_cg_and_sync_dp", dispatch)
    _CapturedOutput.instances.clear()
    monkeypatch.setattr(model_runner_module, "AsyncOutput", _CapturedOutput)
    sampler_view: dict = {}

    def sample(hidden_states, input_batch, grammar_output):
        # A sampler that returns a token for EVERY row, as an ordinary
        # final-chunk sampler would: the runner must still deliver none
        # for the repaired request.
        num_reqs = input_batch.num_reqs
        sampled = SamplerOutput(
            sampled_token_ids=torch.arange(num_reqs).view(num_reqs, 1) + 100,
            logprobs_tensors=None,
        )
        return (
            sampled,
            torch.ones(num_reqs, dtype=torch.int32),
            torch.zeros(num_reqs, dtype=torch.int32),
        )

    monkeypatch.setattr(runner, "sample", sample)

    def postprocess_sampled(idx_mapping, sampled_tokens, num_sampled, *args, **kwargs):
        sampler_view["num_sampled"] = num_sampled.tolist()

    monkeypatch.setattr(runner, "postprocess_sampled", postprocess_sampled)
    manager.batch = input_batch
    harness = SimpleNamespace(
        manager=manager,
        dispatch_kwargs=dispatch_kwargs,
        geo=geo,
        view=sampler_view,
    )
    return runner, model, harness


def test_runner_dispatches_a_mixed_step_as_an_ordinary_batch(monkeypatch):
    """(d) Through the real execute_model and sample_tokens: a mixed step
    is NOT forced to eager -- the dispatcher is consulted (answering
    PIECEWISE here) with microbatching disabled -- the full-depth forward
    runs exactly once, the work is authorized before it, exactly one
    verdict rides the step's connector output, and the repaired request
    delivers no token while the healthy requests deliver theirs."""
    runner, model, harness = _runner(
        monkeypatch, TOKENS, cg_mode=CUDAGraphMode.PIECEWISE
    )

    assert runner.execute_model(_step_output(TOKENS)) is None
    (verdict,) = runner.execute_model_state.repair_results
    assert runner.execute_model_state.repair_rows == (2,)
    assert harness.dispatch_kwargs["need_eager"] is False
    assert harness.dispatch_kwargs["allow_ubatching"] is False
    assert harness.manager.calls == 1
    assert model.forwards == 1
    assert model.calls == _layer_names(N_LAYERS)
    _assert_span_written(model)
    _assert_healthy_written(model)
    assert verdict.structural_check and verdict.executed_layers == N_LAYERS

    output = runner.sample_tokens(None).get_output()

    assert output.req_ids == list(TOKENS)  # decodes first, then by length
    assert output.sampled_token_ids == [[100], [101], [], [103]]
    assert harness.view["num_sampled"] == [1, 1, 0, 1]  # the worker-side state too
    assert output.kv_connector_output.repair_results == [verdict]


def test_runner_makes_the_rows_inert_on_a_refused_mixed_step(monkeypatch):
    """(c) Through the real runner: a refused work leaves the request's
    blocks untouched (its rows write the null block), the healthy
    requests keep their tokens, and the aborted verdict still rides the
    output exactly once."""
    runner, model, harness = _runner(monkeypatch, TOKENS)
    harness.geo.slot_mappings[0, 2 : 2 + BS] = FOREIGN_BLOCK * BS + torch.arange(
        BS, dtype=torch.int64
    )

    assert runner.execute_model(_step_output(TOKENS)) is None
    (verdict,) = runner.execute_model_state.repair_results
    assert harness.dispatch_kwargs["need_eager"] is False
    assert model.forwards == 1
    _assert_span_untouched(model)
    _assert_healthy_written(model)
    assert harness.geo.slot_mappings[0, 2 : 2 + BS].tolist() == [
        position % BS for position in range(*SPAN)
    ]

    output = runner.sample_tokens(None).get_output()

    assert output.sampled_token_ids == [[100], [101], [], [103]]
    assert verdict.aborted and not verdict.structural_check
    assert output.kv_connector_output.repair_results == [verdict]


def test_runner_keeps_a_layer_limited_exclusive_repair_step_eager_and_unsplit(
    monkeypatch,
):
    """Control: a LAYER-LIMITED repair work alone in the step keeps the
    published exclusive repair-only step -- eager by force (the
    dispatcher is never consulted), the layer replay instead of the
    model forward, no sampled tokens, and the verdict on the connector
    output. A layer-limited work cannot ride the ordinary full-depth
    forward, so it must stay on this guarded path (mission 5.2 keeps
    unsupported configurations guarded)."""
    tokens = {REPAIR: BS}
    runner, model, harness = _runner(monkeypatch, tokens, cg_mode=CUDAGraphMode.FULL)

    output = runner.execute_model(_step_output(tokens, layer_end=N_LAYERS - 1))

    assert harness.dispatch_kwargs["need_eager"] is True
    assert harness.dispatch_kwargs["allow_ubatching"] is False
    assert harness.manager.calls == 0
    assert model.forwards == 0
    assert model.calls == _layer_names(N_LAYERS - 1)
    # the layer-limited replay writes exactly the layers [0, layer_end)
    assert all(
        float(layer.cache[SPAN_BLOCK].abs().max()) > 0
        for layer in model.layers[: N_LAYERS - 1]
    )
    assert float(model.layers[-1].cache[SPAN_BLOCK].abs().max()) == 0
    assert output.req_ids == [REPAIR]
    assert output.sampled_token_ids is None
    (verdict,) = output.kv_connector_output.repair_results
    assert verdict.structural_check and verdict.executed_layers == N_LAYERS - 1
    assert runner.execute_model_state is None


def test_runner_dispatches_a_standalone_full_depth_repair_as_an_ordinary_batch(
    monkeypatch,
):
    """The mission-5.2 target: an isolated full-depth repair batch (ONE
    repair request, no healthy rows beside it) is NOT forced eager. It is
    an ordinary native batch: the dispatcher is consulted (answering FULL
    here), the captured graph replays the repair forward, the work is
    authorized before it, the verdict is settled after the device writes,
    and the step still samples nothing -- its only product is the verdict
    on the connector output. This is what makes a standalone full-depth
    repair eligible for the same standard forward and FULL graph replay as
    any ordinary batch."""
    tokens = {REPAIR: BS}
    runner, model, harness = _runner(monkeypatch, tokens, cg_mode=CUDAGraphMode.FULL)

    output = runner.execute_model(_step_output(tokens))

    assert harness.dispatch_kwargs["need_eager"] is False
    assert harness.dispatch_kwargs["allow_ubatching"] is False
    assert harness.manager.calls == 1
    assert harness.manager.replays == 1
    assert model.forwards == 1
    assert model.calls == _layer_names(N_LAYERS)
    _assert_span_written(model)
    assert output.req_ids == [REPAIR]
    assert output.sampled_token_ids is None
    (verdict,) = output.kv_connector_output.repair_results
    assert verdict.structural_check and verdict.executed_layers == N_LAYERS
    assert runner.execute_model_state is None


@pytest.mark.parametrize("refused", [False, True], ids=["consented", "refused"])
def test_runner_settles_a_full_graph_mixed_step_around_the_replay(monkeypatch, refused):
    """The harness captures full graphs for prefill token counts, so a
    mixed batch can be dispatched FULL. Through the real execute_model
    with a replay stand-in: the preflight (and, on a refusal, the inert
    redirect) run before the replay and act on the very buffers the
    replay reads; the verdict is settled after it; the healthy requests
    keep their tokens and the repaired request delivers none."""
    runner, model, harness = _runner(monkeypatch, TOKENS, cg_mode=CUDAGraphMode.FULL)
    if refused:
        harness.geo.slot_mappings[0, 2 : 2 + BS] = FOREIGN_BLOCK * BS + torch.arange(
            BS, dtype=torch.int64
        )

    assert runner.execute_model(_step_output(TOKENS)) is None
    (verdict,) = runner.execute_model_state.repair_results

    assert harness.dispatch_kwargs["need_eager"] is False
    assert harness.manager.calls == 1 and harness.manager.replays == 1
    assert model.forwards == 1 and model.calls == _layer_names(N_LAYERS)
    _assert_healthy_written(model)
    if refused:
        _assert_span_untouched(model)
        for layer in model.layers:
            assert float(layer.cache[FOREIGN_BLOCK].abs().max()) == 0
            assert float(layer.cache[NULL_BLOCK].abs().max()) > 0
        assert harness.geo.slot_mappings[0, 2 : 2 + BS].tolist() == [
            position % BS for position in range(*SPAN)
        ]
        assert verdict.aborted and not verdict.structural_check
    else:
        _assert_span_written(model)
        assert verdict.structural_check and verdict.executed_layers == N_LAYERS

    output = runner.sample_tokens(None).get_output()

    assert output.sampled_token_ids == [[100], [101], [], [103]]
    assert output.kv_connector_output.repair_results == [verdict]


# ---- Engine level: the synchronous EngineCore.step ----


class _ExecutorStandIn:
    """The engine core's executor seam over the model runner built for the
    step: execute_model and sample_tokens are the runner's real ones, and
    the sampling calls are counted."""

    def __init__(self, runner_for_step):
        self._runner_for_step = runner_for_step
        self.sampled = 0
        self.runner = None

    def execute_model(self, scheduler_output, non_block=False):
        self.runner = self._runner_for_step(scheduler_output)
        future: Future = Future()
        future.set_result(self.runner.execute_model(scheduler_output))
        return future

    def sample_tokens(self, grammar_output, non_block=False):
        self.sampled += 1
        return self.runner.sample_tokens(grammar_output).get_output()


class _QueueExecutorStandIn(_ExecutorStandIn):
    """The same seam for the batch queue: sample_tokens answers a future
    too, as the executor's non-blocking call does. Each step's runner runs
    synchronously when its RPC arrives, as a worker serves its RPCs in
    order; the scheduler outputs are kept for the test."""

    def __init__(self, runner_for_step):
        super().__init__(runner_for_step)
        self.scheduled: list[SchedulerOutput] = []

    def execute_model(self, scheduler_output, non_block=False):
        self.scheduled.append(scheduler_output)
        return super().execute_model(scheduler_output, non_block)

    def sample_tokens(self, grammar_output, non_block=False):
        self.sampled += 1
        future: Future = Future()
        future.set_result(self.runner.sample_tokens(grammar_output).get_output())
        return future


def _engine_core(
    monkeypatch, scheduler, *, executor_cls=_ExecutorStandIn, batch_queue: bool = False
) -> tuple[EngineCore, list]:
    """A bare EngineCore around the real scheduler: step() (or, with
    `batch_queue`, step_with_batch_queue()) is the real method, only its
    telemetry and the abort plumbing are stubbed. The executor seam builds
    a model runner for each step from the scheduler's own block tables,
    with a model as deep as the scheduler's. Returns the core and the list
    that collects the model outputs update_from_output receives."""
    n_layers = scheduler.vllm_config.model_config.hf_config.num_hidden_layers

    def runner_for_step(scheduler_output):
        requests = [
            scheduler.requests[req_id]
            for req_id in scheduler_output.num_scheduled_tokens
        ]
        layout = scheduler_layout(scheduler, requests, scheduler_output)
        runner, _model, _harness = _runner(
            monkeypatch,
            scheduler_output.num_scheduled_tokens,
            layout=layout,
            n_layers=n_layers,
            num_blocks=cache_blocks(layout),
            prompt_lens={r.request_id: r.num_prompt_tokens for r in requests},
        )
        return runner

    core = EngineCore.__new__(EngineCore)
    core.scheduler = scheduler
    core.num_executed_steps = 0
    core.prefill_schedule_interval = 1
    core.deferred_step = None
    core.model_executor = executor_cls(runner_for_step)
    if batch_queue:
        # What step_with_batch_queue reads besides the stubs below: the
        # FIFO of (future, scheduler output, execute future) per step, its
        # depth (max_concurrent_batches = pp_size + 1 under async
        # scheduling), and the wait for a step's output.
        core.batch_queue = deque()
        core.batch_queue_size = 2
        core.is_mm_encoder_only = False
        core.is_pooling_model = False
    # The publication-base EngineCore.step/step_with_batch_queue telemetry
    # seams (a bare core has no config-driven state); the names follow this
    # tree's EngineCore, not the campaign's capture_iteration_details alias.
    stubs = {
        "log_error_detail": lambda output: nullcontext(),
        "_wait_for_output": lambda future: future.result(),
        "_wait_for_new_request": lambda batch_queue: False,
        "_untimed_iteration_details": lambda *args: None,
        "_process_aborts_queue": lambda: None,
        "_attach_iteration_details": lambda *args: None,
        "_attach_weight_version": lambda *args: None,
        "_should_throttle_prefills": lambda: False,
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(core, name, stub, raising=False)
    model_outputs: list = []
    real_update = scheduler.update_from_output

    def update_from_output(scheduler_output, model_output):
        model_outputs.append(model_output)
        return real_update(scheduler_output, model_output)

    monkeypatch.setattr(scheduler, "update_from_output", update_from_output)
    return core, model_outputs


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed", "exclusive-control"])
def test_sync_engine_core_step_samples_a_mixed_step_and_carries_the_verdict(
    monkeypatch, mixed
):
    """(1) Through the real synchronous EngineCore.step: a mixed step
    returns None from execute_model, so the step samples exactly once for
    the healthy rows and the verdict rides the sampled output to
    update_from_output; the repaired request yields no token and no
    output placeholder. The exclusive repair-only control returns its
    verdict-carrying output from execute_model and is not sampled."""
    scheduler = (
        make_mixed_scheduler()
        if mixed
        else build_mixed_scheduler(_ExclusiveScheduler)
    )
    a, b, c, x = mixed_scenario(scheduler, c_len=64)
    core, model_outputs = _engine_core(monkeypatch, scheduler)

    outputs, model_executed = core.step()

    assert model_executed
    (model_output,) = model_outputs
    (verdict,) = model_output.kv_connector_output.repair_results
    assert (
        verdict.structural_check
        and verdict.executed_layers
        == scheduler.vllm_config.model_config.hf_config.num_hidden_layers
    )
    assert x.num_computed_tokens == EXTENT
    assert x.num_output_tokens == 0 and x.num_output_placeholders == 0
    assert scheduler.recovery_plans == {}
    if mixed:
        assert core.model_executor.sampled == 1
        assert model_output.req_ids == [
            a.request_id,
            b.request_id,
            x.request_id,
            c.request_id,
        ]
        assert model_output.sampled_token_ids == [[100], [101], [], [103]]
        assert a.num_output_tokens == 2 and b.num_output_tokens == 2
        assert c.num_output_tokens == 1
        assert {o.request_id for o in outputs[0].outputs} == {
            a.request_id,
            b.request_id,
            c.request_id,
        }
    else:
        assert core.model_executor.sampled == 0
        assert model_output.req_ids == [x.request_id]
        assert model_output.sampled_token_ids is None
        assert a.num_output_tokens == b.num_output_tokens == 1  # held
        # The repair-only step delivers no request output.
        assert all(not engine_outputs.outputs for engine_outputs in outputs.values())


# ---- Engine level: the batch queue with both switches on ----


def test_batch_queue_engine_core_step_samples_a_mixed_step_and_carries_the_verdict(
    monkeypatch,
):
    """Through the real EngineCore.step_with_batch_queue, the real
    AsyncScheduler with both switches and the real model runner (queue
    depth 2): i1 schedules the mixed step, the runner executes it (None
    from execute_model) and the engine samples it exactly once; i2
    schedules the next step ahead of the verdict (the repaired request is
    deferred) and then processes the mixed step's output: the healthy
    rows' tokens and the verdict reach update_from_output on that one
    output, the repaired request yields no token and no placeholder; i3
    schedules the repaired request's ordinary resumption only now."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = mixed_scenario(scheduler, c_len=64)
    core, model_outputs = _engine_core(
        monkeypatch, scheduler, executor_cls=_QueueExecutorStandIn, batch_queue=True
    )

    assert EngineCore.step_with_batch_queue(core) == (None, True)  # i1

    outputs, model_executed = EngineCore.step_with_batch_queue(core)  # i2

    assert model_executed
    executor = core.model_executor
    mixed, ahead = executor.scheduled
    assert list(mixed.repair_works) == [x.request_id]
    assert ahead.repair_works is None
    assert x.request_id not in ahead.num_scheduled_tokens
    assert executor.sampled == 2
    (model_output,) = model_outputs
    (verdict,) = model_output.kv_connector_output.repair_results
    depth = scheduler.vllm_config.model_config.hf_config.num_hidden_layers
    assert verdict.structural_check and verdict.executed_layers == depth
    assert model_output.req_ids == [
        a.request_id,
        b.request_id,
        x.request_id,
        c.request_id,
    ]
    assert model_output.sampled_token_ids == [[100], [101], [], [103]]
    assert x.num_computed_tokens == EXTENT
    assert x.num_output_tokens == 0 and x.num_output_placeholders == 0
    assert scheduler.recovery_plans == {}
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert c.num_output_tokens == 1
    assert {o.request_id for o in outputs[0].outputs} == {
        a.request_id,
        b.request_id,
        c.request_id,
    }

    EngineCore.step_with_batch_queue(core)  # i3

    resumed = executor.scheduled[2]
    assert resumed.repair_works is None
    assert resumed.num_scheduled_tokens[x.request_id] == x.num_tokens - EXTENT
    assert x.request_id in resumed.rewound_req_ids
    assert a.num_output_tokens == 3 and b.num_output_tokens == 3
    assert c.num_output_tokens == 2
    assert x.num_output_tokens == 0  # its resumption's output is not processed yet
    assert len(model_outputs) == 2


# ---- Distributed: the ranks' verdicts of a real step aggregate to one ----


def _scheduler_mixed_worker(
    rank,
    world_size,
    port,
    result_queue,
    step,
    tokens,
    layout,
    foreign_block,
    refuse_rank,
):
    """One rank's share of a REAL scheduler step (its work, the layout of
    its batch from the scheduler's own block tables) over gloo: the
    preflight consensus, the forward with its per-layer all-reduces, the
    verdict consensus. Reports the rank's verdict object and what its
    caches hold; `refuse_rank` alone corrupts the span's slots in its
    metadata."""
    import os

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=_PG_TIMEOUT_S),
    )
    try:
        (work,) = step.repair_works.values()
        model = _CollectiveModel(n_layers=work.layer_end, num_blocks=foreign_block + 1)
        geo = _geometry(tokens, layout=layout, n_layers=work.layer_end)
        row = geo.batch.index(work.request_id)
        lo, hi = geo.row_start[row], geo.row_start[row] + tokens[work.request_id]
        if rank == refuse_rank:
            geo.slot_mappings[0, lo:hi] = foreign_block * BS + torch.arange(
                hi - lo, dtype=torch.int64
            )
        steps, verdicts = _mixed_step(model, step, geo=geo)
        (x_blocks, _first) = layout[work.request_id]
        span_block = x_blocks[SCHED_SPAN[0] // BS]
        result_queue.put(
            (
                rank,
                None,
                {
                    "verdict": verdicts[0],
                    "inert": steps[0].inert,
                    "span_written": float(
                        model.layers[0].cache[span_block].abs().max()
                    ),
                    "foreign_written": float(
                        model.layers[0].cache[foreign_block].abs().max()
                    ),
                },
            )
        )
    except BaseException as exc:  # noqa: BLE001 - recorded for the parent
        result_queue.put((rank, f"{type(exc).__name__}: {exc}", None))
    finally:
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


@pytest.mark.parametrize("world_size,refuse_rank", [(2, None), (2, 1), (3, 1)])
def test_ranks_verdicts_of_a_real_mixed_step_aggregate_into_one_disposition(
    world_size, refuse_rank
):
    """(one rank consenting everywhere, and a preflight failing on one
    rank) Across the seam, end to end: the work the real AsyncScheduler
    admits (both switches) runs on every rank of a gloo group with the
    scheduler's own block tables. Each rank's verdict -- committed when
    every rank consents, aborted when one rank's preflight refuses before
    any write -- is merged by the real KVOutputAggregator beside rank 0's
    sampled tokens, and the real scheduler applies that one output: the
    plan is consumed exactly once (a commit publishing the confirmed
    extent, or an abort that publishes nothing), and the healthy rows'
    tokens land in both cases."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = mixed_scenario(scheduler, c_len=64)
    mixed = scheduler.schedule()
    (work,) = mixed.repair_works.values()
    requests = [scheduler.requests[req_id] for req_id in mixed.num_scheduled_tokens]
    layout = scheduler_layout(scheduler, requests, mixed)
    foreign_block = cache_blocks(layout)
    # What a rank's executor seam reads of the step: its work and its
    # token counts (kept small and plain for the spawned processes).
    step = SimpleNamespace(
        repair_works={x.request_id: work},
        num_scheduled_tokens=dict(mixed.num_scheduled_tokens),
    )

    results = _run_distributed(
        _scheduler_mixed_worker,
        world_size,
        extra=(step, mixed.num_scheduled_tokens, layout, foreign_block, refuse_rank),
    )

    by_rank = {rank: payload for rank, err, payload in results if err is None}
    assert {rank for rank, err, _payload in results if err is not None} == set()
    assert len(by_rank) == world_size
    verdicts = [by_rank[rank]["verdict"] for rank in range(world_size)]
    # Every rank's verdict echoes the admitted work's identity.
    for verdict in verdicts:
        assert (verdict.request_id, verdict.plan_id, verdict.epoch) == (
            work.request_id,
            work.plan_id,
            work.epoch,
        )
        assert verdict.span == work.repair_span
    for rank in range(world_size):
        assert by_rank[rank]["foreign_written"] == 0
    if refuse_rank is None:
        assert all(
            verdict.structural_check and not verdict.aborted for verdict in verdicts
        )
        assert all(by_rank[rank]["span_written"] > 0 for rank in range(world_size))
        assert {by_rank[rank]["inert"] for rank in range(world_size)} == {False}
    else:
        assert all(verdict.aborted for verdict in verdicts)
        assert {by_rank[rank]["span_written"] for rank in range(world_size)} == {0.0}
        assert {by_rank[rank]["inert"] for rank in range(world_size)} == {True}

    def rank_output(rank: int):
        output = create_model_runner_output(reqs=[a, b, x, c], use_eos=False)
        output.sampled_token_ids = [[7], [7], [], [7]]
        output.kv_connector_output = KVConnectorOutput(repair_results=[verdicts[rank]])
        return output

    aggregated = KVOutputAggregator(expected_finished_count=world_size).aggregate(
        [rank_output(rank) for rank in range(world_size)], output_rank=0
    )

    assert aggregated.kv_connector_output.repair_results == verdicts
    scheduler.update_from_output(mixed, aggregated)

    assert scheduler.recovery_plans == {}
    assert x.num_output_tokens == 0 and x.num_output_placeholders == 0
    assert scheduler._delayed_repair_txn_pubs == set()
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert c.num_output_tokens == 1
    pool = scheduler.kv_cache_manager.block_pool
    x_blocks = block_ids_of(scheduler, x)
    published = EXTENT // BS if refuse_rank is None else 0
    assert [pool.blocks[block_id].block_hash is not None for block_id in x_blocks] == [
        i < published for i in range(len(x_blocks))
    ]
    assert x.num_computed_tokens == (EXTENT if refuse_rank is None else SCHED_SPAN[0])
