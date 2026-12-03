# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fixtures for the multi-region recovery suites (Holemiss P2).

Every scenario starts from real connector reports through the real
Scheduler (the KV cache manager, the prefix cache and the Request objects
are real); only the connector and the runner output are fakes, exactly as
in tests/v1/core/test_scheduler_repair_mixed.py whose fixtures these
helpers reuse. A request's DISTINCT blockwise failure reports of one
transfer attempt become the ordered, disjoint recovery regions of ONE
plan when the harness switches REPAIR_MULTI_REGION on; the production
class keeps the published single-region contract.
"""

import torch

from tests.v1.core.test_scheduler_repair_budget import (
    _terminal_attestation,
    admit_sync_external_hit,
)
from tests.v1.core.test_scheduler_repair_mixed import (
    BS,
    EXTENT,
    N_LAYERS,
    sampled_tokens,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_vllm_config,
)
from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.outputs import (
    KVConnectorOutput,
    KVLoadFailureReport,
    RepairResultReport,
)
from vllm.v1.structured_output import StructuredOutputManager

# Two failed blocks of X's 192-block external claim (3072 tokens at BS=16):
# one hole in the first third, one in the last sixth.
HOLES = (64, 160)
CLAIM_BLOCKS = EXTENT // BS


def span_of(block: int) -> tuple[int, int]:
    """The token span of one block of the claim."""
    return (block * BS, (block + 1) * BS)


class MultiRegionScheduler(Scheduler):
    """The harness shape: the mixed full-forward switch and the
    multi-region switch, both opt-in (the production class leaves them
    off)."""

    REPAIR_MIXED_FORWARD = True
    REPAIR_MULTI_REGION = True


def make_multi_scheduler(
    scheduler_cls: type[Scheduler] = MultiRegionScheduler,
    *,
    tp_size: int = 1,
    max_num_batched_tokens: int = 4096,
    enable_prefix_caching: bool = True,
):
    """The repair-policy scheduler built like the published mixed fixture,
    as the given switch-carrying subclass, with an evidence gate over
    tp_size TP ranks."""
    vllm_config = create_vllm_config(
        model="facebook/opt-125m",
        hf_overrides={"num_hidden_layers": N_LAYERS, "max_position_embeddings": 8192},
        max_num_batched_tokens=max_num_batched_tokens,
        kv_load_failure_policy="repair",
    )
    vllm_config.scheduler_config.async_scheduling = False
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    vllm_config.cache_config.num_gpu_blocks = 10000
    vllm_config.parallel_config.tensor_parallel_size = tp_size
    block_size = vllm_config.cache_config.block_size
    num_blocks = 10000
    scheduler = scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        ),
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        hash_block_size=None,
    )
    assert scheduler._evidence_tp_size == tp_size
    return scheduler


def block_faults(
    scheduler: Scheduler,
    request,
    blocks,
    *,
    rank: int = 0,
    healthy_above_span: bool = True,
    layers: list[int] | None = None,
    rollbacks: dict[int, int] | None = None,
) -> list[KVLoadFailureReport]:
    """One blockwise failure report per failed block, stamped with the
    attempt's identity and the reporting rank. The rollback boundary is
    the failed block's start unless given: the multi-region producer
    contract says every block before a later failed block loaded (or is
    itself a reported region)."""
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    rollbacks = rollbacks or {}
    return [
        KVLoadFailureReport(
            request_id=request.request_id,
            failed_block_ids=[block_ids[block]],
            token_span=span_of(block),
            rollback_boundary=rollbacks.get(block, block * BS),
            observed_failed_layers=(
                list(range(N_LAYERS)) if layers is None else list(layers)
            ),
            healthy_above_span=healthy_above_span,
            restored_extent=EXTENT,
            source_rank=rank,
            transfer_generation=scheduler._req_transfer_generation[request.request_id],
        )
        for block in blocks
    ]


def faults_evidence(reports: list[KVLoadFailureReport], *, tp_size: int = 1):
    """The connector output carrying the reports, with the CONFORMING
    positive half of the evidence: one terminal, fully certified
    attestation per TP rank, reconciled with that rank's own reports
    (its failed cells = its failed blocks x the failed layers)."""
    generation = reports[0].transfer_generation
    request_id = reports[0].request_id
    attestations = []
    for rank in range(tp_size):
        failed = sum(
            len(report.failed_block_ids) * len(report.observed_failed_layers)
            for report in reports
            if (report.source_rank or 0) == rank
        )
        attestations.append(
            _terminal_attestation(
                request_id,
                rank=rank,
                loaded=CLAIM_BLOCKS * N_LAYERS - failed,
                failed=failed,
                certified=CLAIM_BLOCKS * N_LAYERS - failed,
                expected=CLAIM_BLOCKS * N_LAYERS,
                generation=generation,
            )
        )
    return KVConnectorOutput(
        load_failure_reports=list(reports), load_attestations=attestations
    )


def deliver_faults(
    scheduler: Scheduler, out, reqs: list, reports: list[KVLoadFailureReport]
) -> None:
    """update_from_output carrying the failure reports of one request with
    the conforming attestations; every other scheduled request samples."""
    output = create_model_runner_output(reqs=list(reqs), use_eos=False)
    output.sampled_token_ids = sampled_tokens(list(reqs))
    output.kv_connector_output = faults_evidence(
        reports, tp_size=scheduler._evidence_tp_size
    )
    scheduler.update_from_output(out, output)


def deliver_reports(
    scheduler: Scheduler, out, reqs: list, reports: list[KVLoadFailureReport]
) -> dict:
    """update_from_output carrying ONLY the failure reports of one request
    (no attestations, no verdicts), for the re-delivery and divergence
    scenarios whose evidence is judged against an open plan."""
    output = create_model_runner_output(reqs=list(reqs), use_eos=False)
    output.sampled_token_ids = sampled_tokens(list(reqs))
    output.kv_connector_output = KVConnectorOutput(load_failure_reports=list(reports))
    return scheduler.update_from_output(out, output)


def damaged_scenario(
    scheduler: Scheduler,
    *,
    blocks=HOLES,
    with_prefill: bool = True,
    c_len: int = 8000,
    decode_max_tokens: int = 8,
    common_prefix_len: int = 0,
    reports: list[KVLoadFailureReport] | None = None,
    **fault_kwargs,
):
    """Step 1: the decodes A and B sample once, the damaged X takes a sync
    external hit and its failure reports arrive with the step's output
    (the published sync shape), the prefill C waits (absent when
    `with_prefill` is False: C is None then). `common_prefix_len` gives X
    a block-shareable prompt prefix (a later same-prefix request can match
    its published blocks)."""
    a = create_request(num_tokens=10, max_tokens=decode_max_tokens)
    b = create_request(num_tokens=10, max_tokens=decode_max_tokens)
    x = create_request(num_tokens=3328, common_prefix_len=common_prefix_len)
    for request in (a, b, x):
        scheduler.add_request(request)
    admit_sync_external_hit(scheduler, x, EXTENT)
    out = scheduler.schedule()
    if reports is None:
        reports = block_faults(scheduler, x, blocks, **fault_kwargs)
    deliver_faults(scheduler, out, [a, b, x], reports)
    c = None
    if with_prefill:
        c = create_request(num_tokens=c_len)
        scheduler.add_request(c)
    return a, b, c, x


def region_verdict(
    x,
    out,
    *,
    structural_check: bool = True,
    region_index: int | None = None,
    **overrides,
) -> RepairResultReport:
    """The worker verdict of X's work of the step: a clean full-depth
    execution (or a refused one), echoing the work's identity -- plan,
    epoch, span and region index -- unless `region_index` is forced."""
    work = out.repair_works[x.request_id]
    fields = dict(
        request_id=x.request_id,
        plan_id=work.plan_id,
        epoch=work.epoch,
        structural_check=structural_check,
        executed_layers=N_LAYERS if structural_check else 0,
        span=work.repair_span,
        aborted=not structural_check,
        region_index=work.region_index if region_index is None else region_index,
    )
    fields.update(overrides)
    return RepairResultReport(**fields)


def scheduled_window(out, request) -> tuple[int, int]:
    """The token positions a step schedules for a cached request:
    [num_computed_tokens, + num_scheduled_tokens) -- what its rows of the
    forward compute."""
    data = out.scheduled_cached_reqs
    row = data.req_ids.index(request.request_id)
    start = data.num_computed_tokens[row]
    return start, start + out.num_scheduled_tokens[request.request_id]


def blocks_of(scheduler: Scheduler, request) -> list[int]:
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    return list(block_ids)
